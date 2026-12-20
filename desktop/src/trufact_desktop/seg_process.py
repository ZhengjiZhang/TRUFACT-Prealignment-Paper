"""Qt transport for the shared segmentation worker's job/cache/JSON protocol."""
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from PyQt6.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, QThread, pyqtSignal

from trufact_alignment.seg_cache import SegCache, image_key
from trufact_alignment.model_identity import model_identity
from .worker_lifecycle import release_worker_files, stop_worker


def worker_entry():
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "segmentation_worker" / "entry.py"
    return Path(__file__).resolve().parents[2] / "worker" / "entry.py"


def external_environment(python):
    env = QProcessEnvironment()
    for key, value in os.environ.items():
        if key.upper().startswith(("PYTHON", "QT", "QML", "PYQTGRAPH", "_PYI", "CONDA")):
            continue
        if key.upper() in ("_MEIPASS2", "VIRTUAL_ENV", "TRUFACT_SEG_STANDIN"):
            continue
        env.insert(key, value)
    home = Path(python).resolve().parent
    windows = Path(os.environ.get("SystemRoot", "C:/Windows"))
    env.insert("PATH", os.pathsep.join(str(p) for p in
               (home, home / "Library/bin", home / "DLLs", windows / "System32", windows)))
    env.insert("PYTHONIOENCODING", "utf-8")
    if env.value("CELLPOSE_LOCAL_MODELS_PATH"):
        env.insert("CELLPOSE_LOCAL_MODELS_PATH", str(Path(env.value("CELLPOSE_LOCAL_MODELS_PATH")).expanduser().resolve()))
    return env


class PrepareJob(QThread):
    """Hash and serialize input arrays off the GUI thread."""
    def __init__(self, items, path, use_cache, parent):
        super().__init__(parent)
        self.items, self.path, self.use_cache = items, path, use_cache
        self.keys, self.error = [], None

    def run(self):
        try:
            manifest, arrays, identities = [], {}, {}
            for index, item in enumerate(self.items):
                if self.isInterruptionRequested():
                    return
                key = image_key(item["image"])
                name = item["params"].model
                if name not in identities:
                    # Refresh the UI's fingerprint memo off the GUI thread.
                    # The external worker still resolves its own authoritative identity.
                    identities[name] = model_identity(name)
                self.keys.append(key)
                manifest.append(dict(index=index, key=key, source_name=item.get("source_name", ""),
                                     params=item["params"].to_dict()))
                arrays[f"img_{index}"] = item["image"]
            np.savez(self.path, manifest=json.dumps(dict(use_cache=self.use_cache, items=manifest)), **arrays)
        except Exception as exc:
            self.error = str(exc)


class SegProcess(QObject):
    status = pyqtSignal(str)
    completed = pyqtSignal(object)  # dict with error, environment or masks
    item_completed = pyqtSignal(int, object)
    item_started = pyqtSignal(int)
    mask_file_ready = pyqtSignal(int, str, str)
    progress = pyqtSignal(int, int)

    def __init__(self, parent=None, cache_root=None):
        super().__init__(parent)
        self.cache = SegCache(cache_root)
        self.process = QProcess(self)
        self.process.readyReadStandardOutput.connect(self._read_stdout)
        self.process.readyReadStandardError.connect(self._read_stderr)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._process_error)
        self.timeout = QTimer(self)
        self.timeout.setSingleShot(True)
        self.timeout.timeout.connect(self._probe_timeout)
        self.running = False
        self.temp = None
        self.preparing = None
        self._checking_segment = False

    def _start(self, python, arguments):
        self.running = True
        self.buffer = ""
        self.stderr = ""
        self.events = {}
        self.cancelled = False
        self.failure = None
        self.process.setProcessEnvironment(external_environment(python))
        self.process.setWorkingDirectory(str(worker_entry().parent))
        executable = Path(python).resolve()
        if sys.platform == "win32" and executable.suffix.lower() == ".exe":
            # An ordinary file named *.exe can block CreateProcess in a Windows
            # error dialog before the asynchronous environment timeout starts.
            # Leave inaccessible paths / Windows execution aliases to QProcess.
            try:
                with executable.open("rb") as stream:
                    signature = stream.read(2)
            except OSError:
                pass
            else:
                if signature and signature != b"MZ":
                    self.failure = "Could not start Python. Select python.exe from the compute environment."
                    QTimer.singleShot(0, lambda: self._finished(-1))
                    return
        self.process.start(str(executable), ["-I", "-u", str(worker_entry()), *arguments])

    def probe(self, python, *, models_only=False, for_run=False):
        if self.running:
            raise RuntimeError("A segmentation task is already running.")
        self.kind = "probe"
        action = "--run-check" if for_run else "--probe"
        self._start(python, ["--list-models" if models_only else action])
        self.timeout.start(60000)

    def segment(self, python, image, params, *, use_cache=True, source_name="", standin=None):
        self.segment_many(python, [dict(image=image, params=params, source_name=source_name)],
                          use_cache=use_cache, standin=standin, single=True)

    def segment_many(self, python, items, *, use_cache=True, standin=None, single=False, prechecked=False):
        if self.running:
            raise RuntimeError("A segmentation task is already running.")
        if not items:
            raise ValueError("Select at least one image.")
        self.kind = "segment" if single else "batch"
        self.items = list(items)
        self.results = {}
        self.model_loads = 0
        self.running, self.cancelled, self.failure = True, False, None
        self.events, self.buffer, self.stderr = {}, "", ""
        self.temp = tempfile.TemporaryDirectory(prefix="trufact-desktop-seg-")
        folder = Path(self.temp.name)
        self.result_root = self.cache.root if use_cache else folder / "cache"
        job = folder / "job.npz"
        arguments = ["--job", str(job), "--cache", str(self.result_root), "--local-models-only"]
        if standin is not None:  # Explicit test driver only, never an inherited environment switch.
            arguments += ["--standin", str(standin)]
        self._launch_args = python, arguments
        self._needs_check = standin is None and not prechecked
        self.preparing = PrepareJob(self.items, job, use_cache, self)
        self.preparing.finished.connect(self._prepared)
        self.status.emit("Preparing selected images...")
        self.progress.emit(0, len(self.items))
        self.preparing.start()

    def _prepared(self):
        worker, self.preparing = self.preparing, None
        self.keys = worker.keys
        self.failure = worker.error
        worker.deleteLater()
        if self.cancelled or self.failure:
            self._finished(-1)
        else:
            if self._needs_check:
                self._checking_segment = True
                self.status.emit("Checking Cellpose before segmentation...")
                self._start(self._launch_args[0], ["--run-check"])
                self.timeout.start(60000)
            else:
                self._start(*self._launch_args)

    def stop(self):
        if self.running:
            self.cancelled = True
            self.status.emit("Stopping...")
            if self.preparing is not None:
                self.preparing.requestInterruption()
            else:
                stop_worker(self.process)

    def _probe_timeout(self):
        self.failure = "Environment check timed out. Check the selected Python environment."
        stop_worker(self.process)

    def _read_stderr(self):
        self.stderr = (self.stderr + bytes(self.process.readAllStandardError()).decode("utf-8", "replace"))[-16000:]

    def _read_stdout(self):
        self.buffer += bytes(self.process.readAllStandardOutput()).decode("utf-8", "replace")
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict) or "event" not in event:
                continue
            kind = event["event"]
            self.events[kind] = event
            if kind == "start":
                self.status.emit("Checking segmentation cache...")
            elif kind == "import":
                self.status.emit("Loading Cellpose model...")
            elif kind == "model":
                self.model_loads += 1
                device = str(event.get("device", "unknown"))
                self.status.emit(f"Segmenting on {'GPU' if device.startswith('cuda') else device.upper()}...")
            elif kind == "done":
                self._receive_item(event)
            elif kind == "error" and "index" in event:
                self._receive_item(event)
            elif kind == "image":
                self.item_started.emit(event["index"])
                self.status.emit(f"Segmenting {self.items[event['index']].get('source_name', '')}...")

    def _receive_item(self, event):
        index = event["index"]
        if index in self.results:
            return
        try:
            if event["event"] == "error":
                raise RuntimeError(event["error"])
            item = self.items[index]
            version = self.events["start"]["cellpose_version"]
            cache = SegCache(self.result_root, cellpose_version=version)
            masks = cache.get(item["image"], item["params"], key=self.keys[index],
                              model_identity=event["model_identity"])
            if masks is None:
                raise RuntimeError("The worker did not return readable masks.")
            path = cache.path_for(item["image"], item["params"], key=self.keys[index],
                                  model_identity=event["model_identity"])
            self.mask_file_ready.emit(index, str(path), event["source"])
            result = dict(masks=masks, source=event["source"], cellpose_version=version,
                          model_identity=event["model_identity"],
                          device=None if event["source"] == "cache" else self.events.get("model", {}).get("device"),
                          worker_source=self.events.get("worker_source", {}).get("path"),
                          seconds=event.get("seconds", 0))
        except Exception as exc:
            result = {"error": str(exc)}
        self.results[index] = result
        self.item_completed.emit(index, result)
        self.progress.emit(len(self.results), len(self.items))

    def _process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.failure = f"Could not start Python: {self.process.errorString()}"
            self._finished(-1)

    def _finished(self, exit_code, _status=None):
        if not self.running:
            return
        self.timeout.stop()
        self._read_stdout()
        self._read_stderr()
        if self._checking_segment:
            self._checking_segment = False
            if not self.cancelled and not self.failure and exit_code == 0:
                report = self.events.get("environment", {})
                if report.get("cellpose_available"):
                    self._start(*self._launch_args)
                    return
                self.failure = ("Cellpose is required to segment images without masks but is unavailable. "
                                "Set up the compute environment or provide all required masks. "
                                + str(report.get("cellpose_error", "Environment check failed.")))
        try:
            if self.cancelled:
                raise RuntimeError("Cancelled. The previous result is unchanged.")
            error = self.failure
            if "index" not in self.events.get("error", {}):
                error = error or self.events.get("error", {}).get("error")
            if error or exit_code != 0:
                raise RuntimeError(error or self.stderr.strip() or f"Worker exited with code {exit_code}.")
            if self.kind == "probe":
                result = {"environment": self.events["environment"]}
            elif self.kind == "segment":
                result = self.results.get(0, {"error": "The worker did not return a result."})
            else:
                if len(self.results) != len(self.items):
                    raise RuntimeError("The worker exited before all selected images were processed.")
                result = dict(batch=True)
        except Exception as exc:
            result = {"error": str(exc)}
        finally:
            self.running = False
            self.items = []
            if self.temp is not None:
                release_worker_files(self.temp)
                self.temp = None
        if self.kind == "batch":
            result.update(batch=True, cancelled=self.cancelled, model_loads=self.model_loads)
        elif self.cancelled:
            result["cancelled"] = True
        self.completed.emit(result)
