"""One cancellable analysis process, with all preparation off the Qt thread."""
import json
from pathlib import Path
import os
import tempfile
import numpy as np
from PyQt6.QtCore import QObject, QThread, QProcess, pyqtSignal
from .seg_process import worker_entry, external_environment
from .worker_lifecycle import release_worker_files, stop_worker


class PrepareAlignment(QThread):
    def __init__(self, folder, manifest, images, parent):
        super().__init__(parent)
        self.folder, self.manifest, self.images = folder, manifest, images
        self.error = None

    def run(self):
        try:
            for name, image in self.images.items():
                if self.isInterruptionRequested():
                    return
                np.save(self.folder / name, image, allow_pickle=False)
            (self.folder / "job.json").write_text(json.dumps(self.manifest), encoding="utf-8")
        except Exception as exc:
            self.error = str(exc)


class AlignProcess(QObject):
    status = pyqtSignal(str)
    item_completed = pyqtSignal(object)
    ranking = pyqtSignal(object)
    stage = pyqtSignal(object)
    prepared = pyqtSignal(object)
    completed = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.running = False
        self.preparing = None
        self._preload = None
        self._using_preload = False
        self._attach(QProcess(self))

    def _attach(self, process):
        self.process = process
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.readyReadStandardError.connect(self._stderr)
        self.process.finished.connect(self._finish)
        self.process.errorOccurred.connect(self._error)

    def _configure(self, process, python):
        env = external_environment(python)
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env.insert(key, "1")
        # One alignment worker runs at a time. Bound its inlier scoring and
        # verification pool independently of BLAS and the Cellpose process.
        cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
        env.insert("NUMBA_NUM_THREADS", str(min(cpus, 8)))
        process.setProcessEnvironment(env)
        process.setWorkingDirectory(str(worker_entry().parent))

    def preload(self, python):
        """Import the analysis stack while the segmentation worker is busy.

        Use a fresh, isolated child for this run only. No images, masks,
        CUDA context or UI events are exchanged during the import.
        """
        if self.running or self._preload is not None or os.environ.get("TRUFACT_NO_PRELOAD") == "1":
            return
        process = QProcess(self)
        self._preload = process
        self._configure(process, python)
        process.start(str(Path(python).resolve()), ["-I", "-u", str(worker_entry()), "--alignment", "-"])

    def offer_mask(self, role, path, config):
        """Send a local cache path only. The final job always supplies all arrays."""
        child = self._preload
        if (child is None or child.state() != QProcess.ProcessState.Running
                or os.environ.get("TRUFACT_SERIAL_SEARCH") == "1"):
            return
        try:
            line = json.dumps(dict(role=role, path=path, config=config)) + "\n"
            if child.write(line.encode("ascii")) != len(line):
                self.discard_preload()
        except (TypeError, ValueError, OSError):
            self.discard_preload()

    def discard_preload(self):
        process, self._preload = self._preload, None
        if process is not None:
            if process.state() != QProcess.ProcessState.NotRunning:
                stop_worker(process)
                process.waitForFinished(1000)
            process.deleteLater()

    def start(self, python, manifest, images):
        if self.running:
            raise RuntimeError("Alignment is already running.")
        self.running, self.cancelled = True, False
        self._using_preload = False
        self.failure, self.final = None, None
        self.worker_source = None
        self.buffer = self.stderr = ""
        self.python = python
        self.analysis = manifest["config"].get("somaprint") is not None
        self.temp = tempfile.TemporaryDirectory(prefix="trufact-alignment-")
        self.folder = Path(self.temp.name)
        self.preparing = PrepareAlignment(self.folder, manifest, images, self)
        self.preparing.finished.connect(self._prepared)
        self.status.emit("Preparing images and saved masks...")
        self.preparing.start()

    def _prepared(self):
        thread, self.preparing = self.preparing, None
        self.failure = thread.error
        thread.deleteLater()
        if self.cancelled or self.failure:
            self._finish(-1)
            return
        self.status.emit("Running alignment + SomaPrint..." if self.analysis else "Starting alignment...")
        child = self._preload
        if (child is not None and child.program() == str(Path(self.python).resolve())
                and child.state() == QProcess.ProcessState.Running):
            message = (json.dumps(str(self.folder)) + "\n").encode("ascii")
            if child.write(message) == len(message):
                child.closeWriteChannel()
                self._preload = None
                self.process.deleteLater()
                self._using_preload = True
                self._attach(child)
                return
        self.discard_preload()
        self._launch()

    def _launch(self):
        self._using_preload = False
        self._configure(self.process, self.python)
        self.process.start(str(Path(self.python).resolve()),
                           ["-I", "-u", str(worker_entry()), "--alignment", str(self.folder)])

    def stop(self):
        self.discard_preload()
        if self.running:
            self.cancelled = True
            self.status.emit("Stopping analysis...")
            if self.preparing is not None:
                self.preparing.requestInterruption()
            else:
                stop_worker(self.process)

    def _stderr(self):
        self.stderr = (self.stderr + bytes(self.process.readAllStandardError()).decode("utf-8", "replace"))[-12000:]

    def _read(self):
        self.buffer += bytes(self.process.readAllStandardOutput()).decode("utf-8", "replace")
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get("event")
            if kind == "source":
                self.worker_source = event["path"]
            elif kind == "stage":
                self.stage.emit(event)
            elif kind == "plane":
                self.item_completed.emit(event["result"])
            elif kind == "ranking":
                self.ranking.emit(event["planes"])
            elif kind == "prepared":
                self.prepared.emit(event)
                phase = "Alignment + SomaPrint" if self.analysis else "Alignment"
                self.status.emit(f"{phase} | In-vivo cells: {event['n_in']}")
            elif kind == "progress":
                self.status.emit(f"Processed {event['done']}/{event['total']} | {event['label']}")
            elif kind == "done":
                self.final = event
            elif kind == "error":
                self.failure = event["error"]

    def _error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.failure = f"Could not start the analysis environment: {self.process.errorString()}"
            self._finish(-1)

    def _finish(self, code, _status=None):
        if not self.running:
            return
        self.discard_preload()
        self._read()
        self._stderr()
        if (self._using_preload and not self.cancelled and self.worker_source is None
                and self.final is None and self.failure is None):
            # A speculative loader can exit between its state check and
            # receipt of the final job. Retry once before any plane events.
            self.buffer = self.stderr = ""
            self._launch()
            return
        result = self.final or {}
        if self.cancelled:
            result = dict(cancelled=True)
        elif self.failure or code != 0 or self.final is None:
            result = dict(error=self.failure or self.stderr or f"Analysis exited with code {code}.")
        elif result.get("completed") == 0 and result.get("failed", 0) > 0:
            result = dict(result, error=f"No planes aligned ({result['failed']} failed). See plane results for reasons.")
        self.running = False
        release_worker_files(self.temp)
        self.temp = None
        self.completed.emit(result)
