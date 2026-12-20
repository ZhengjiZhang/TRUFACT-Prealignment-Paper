"""Existing-mask controls, cancellable import and explicit per-plane assignments."""
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from PyQt6.QtCore import QObject, QThread, QTimer, Qt
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFileDialog, QSizePolicy)
from .seg_process import worker_entry, external_environment
from .mask_state import is_imported
from .worker_lifecycle import stop_worker


class ImportMasks(QThread):
    def __init__(self, python, loaded, paths, mode, plane, parent, payload=None):
        super().__init__(parent)
        self.python, self.loaded = python, loaded
        self.paths, self.mode, self.plane = paths, mode, plane
        self.records, self.error, self.cancelled = {}, None, False
        self.payload, self.entries = payload or {}, []

    def run(self):
        try:
            with tempfile.TemporaryDirectory(prefix="trufact-masks-") as folder_name:
                folder = Path(folder_name)
                job = dict(paths=[str(Path(p).resolve()) for p in self.paths],
                    mode=self.mode, plane=self.plane,
                    shapes=[list(p.arr.shape) for p in self.loaded.stack])
                job.update(self.payload)
                (folder / "job.json").write_text(json.dumps(job), encoding="utf-8")
                env = external_environment(self.python)
                if self.isInterruptionRequested():
                    self.cancelled = True
                    return
                process = subprocess.Popen(
                    [self.python, "-I", "-u", str(worker_entry()), "--masks", str(folder)],
                    cwd=worker_entry().parent, env={key: env.value(key) for key in env.keys()},
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                while True:
                    if self.isInterruptionRequested():
                        self.cancelled = True
                        stop_worker(process)
                        process.communicate()
                        return
                    try:
                        _, stderr = process.communicate(timeout=.1)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                if process.returncode:
                    raise ValueError(stderr.decode("utf-8", "replace").strip()
                                     or f"Mask reader exited with code {process.returncode}.")
                metadata = json.loads((folder / "result.json").read_text(encoding="utf-8"))
                self.entries = metadata.get("entries", [])
                for item in metadata["records"]:
                    if self.isInterruptionRequested():
                        self.cancelled = True
                        self.records.clear()
                        return
                    masks = np.load(folder / item.pop("filename"), allow_pickle=False)
                    self.records[item["plane"]] = dict(item, masks=masks, source="masks",
                        loaded=self.loaded, signature=None, model_identity=None,
                        summary=f'Cells: {item["count"]}  |  Source: Imported')
        except Exception as exc:
            self.error = str(exc)
            self.records.clear()


class MaskMessage(QLabel):
    """Empty status text must not reserve space in the compact input panel."""
    def setText(self, text):
        super().setText(text)
        self.setVisible(bool(text))


class MaskPanel(QWidget):
    def __init__(self, role):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        row = QHBoxLayout()
        row.setSpacing(4)
        self.choose = QPushButton("Add masks...")
        row.addWidget(self.choose)
        self.assignments = QPushButton("Assign...")
        self.assignments.setToolTip("Preview and assign mask files to image planes.")
        self.remove = QPushButton("Remove mask")
        self.remove.setToolTip("Remove the imported mask from the current plane.")
        for button in (self.choose, self.assignments, self.remove):
            button.setObjectName("maskAction")
        row.addWidget(self.assignments)
        row.addWidget(self.remove)
        layout.addLayout(row)
        self.summary = QLabel("No imported masks.")
        self.summary.setWordWrap(True)
        self.summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.summary)
        self.message = MaskMessage("")
        self.message.hide()
        self.message.setWordWrap(True)
        self.message.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.message)


class MaskInputs(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window, self.thread = window, None
        self.callback, self.editor = None, None
        self.catalogs = {}
        self.panels = {role: MaskPanel(role) for role in ("invivo", "exvivo")}
        for role, panel in self.panels.items():
            panel.choose.clicked.connect(lambda checked=False, r=role: self.choose(r))
            panel.remove.clicked.connect(lambda checked=False, r=role: self.remove(r))
            panel.assignments.clicked.connect(lambda checked=False, r=role: self.show_assignments(r))

    @property
    def running(self):
        return self.thread is not None

    def choose(self, role):
        paths, _ = QFileDialog.getOpenFileNames(self.window, "Add mask files", "",
            "Cell masks (*.npy *.zip);;Cellpose masks (*.npy);;ImageJ ROI sets (*.zip)")
        if paths:
            self.open_editor(role, paths)

    def open_editor(self, role, paths=()):
        from .mask_editor import MaskAssignmentDialog
        if self.window.busy or role not in self.window.loaded or self.window._close_pending:
            return None
        if self.editor is not None:
            self.editor.raise_()
            return self.editor
        dialog = MaskAssignmentDialog(self, role)
        self.editor = dialog
        dialog.finished.connect(lambda: setattr(self, "editor", None))
        dialog.open()
        if paths:
            dialog.add_files(paths)
        return dialog

    def read_request(self, role, mode, paths, callback, assignments=None):
        w = self.window
        if w.busy or w._close_pending:
            return False
        try:
            python = str(Path(w._python_path()).resolve())
            self.role, self.callback, self.cancelled = role, callback, False
            self.thread = ImportMasks(python, w.loaded[role], list(paths), mode, 1, self,
                                      payload={"assignments": assignments or []})
            self.thread.finished.connect(self._done)
            self.thread.start()
            w._refresh_segmentation()
            return True
        except Exception as exc:
            self.callback, self.thread = None, None
            callback(None, str(exc))
            return False

    def import_files(self, role, paths, mode="stack", *, plane=None):
        w = self.window
        if w.busy or w._close_pending or role not in w.loaded or not paths:
            return False
        panel = self.panels[role]
        try:
            python = str(Path(w._python_path()).resolve())
            loaded = w.loaded[role]
            plane = plane or w.panels[role].plane.value()
            if mode not in ("stack", "current") or not 1 <= plane <= len(loaded.stack):
                raise ValueError("Select a valid mask mapping and plane.")
            self.role = role
            self.cancelled = False
            self.thread = ImportMasks(python, loaded, list(paths), mode, plane, self)
            self.thread.finished.connect(self._done)
            self.thread.start()
            panel.message.setText("Reading and checking masks...")
            w.statusBar().showMessage("Importing masks...")
            w._refresh_segmentation()
            return True
        except Exception as exc:
            panel.message.setText(str(exc))
            return False

    def stop(self):
        if self.thread is not None:
            self.cancelled = True
            self.thread.requestInterruption()

    def _done(self):
        thread, self.thread = self.thread, None
        w, role = self.window, self.role
        callback, self.callback = self.callback, None
        if callback is not None:
            error = ("Mask reading stopped." if self.cancelled or thread.cancelled or w._close_pending else
                     "Input changed; masks were not applied." if w.loaded.get(role) is not thread.loaded else
                     thread.error)
            callback(thread, error)
            thread.deleteLater()
            w._refresh_segmentation()
            if w._close_pending and not w.busy:
                QTimer.singleShot(0, w.close)
            return
        if self.cancelled or thread.cancelled or w._close_pending:
            message = "Mask import stopped; previous masks retained."
        elif thread.error:
            message = "Could not import masks:\n" + thread.error
        elif w.loaded.get(role) is not thread.loaded:
            message = "Input changed; masks were not applied."
        else:
            for plane, record in thread.records.items():
                w.segment_results[role, plane] = record
                w.segment_states.pop((role, plane), None)
            message = f"Imported masks for {len(thread.records)} plane(s)."
        self.panels[role].message.setText(message)
        w.statusBar().showMessage(message)
        thread.deleteLater()
        w._refresh_segmentation()
        if w._close_pending and not w.busy:
            QTimer.singleShot(0, w.close)

    def remove(self, role, planes=None):
        w = self.window
        if w.busy:
            return
        planes = planes if planes is not None else [w.panels[role].plane.value()]
        for plane in planes:
            if is_imported(w.segment_results.get((role, plane)), w.loaded.get(role)):
                del w.segment_results[role, plane]
                w.segment_states.pop((role, plane), None)
        self.panels[role].message.setText("Imported masks removed; other masks retained.")
        w._refresh_segmentation()

    def refresh(self):
        w = self.window
        for role, panel in self.panels.items():
            loaded = w.loaded.get(role)
            if role in self.catalogs and self.catalogs[role][0] is not loaded:
                del self.catalogs[role]
            panel.summary.setVisible(loaded is not None)
            ready = loaded is not None and not w.busy and not w._close_pending
            panel.choose.setEnabled(ready)
            panel.assignments.setEnabled(ready)
            current = w.panels[role].plane.value()
            panel.remove.setEnabled(ready and is_imported(w.segment_results.get((role, current)), loaded))
            if loaded is None:
                panel.summary.setText("No imported masks.")
                continue
            imported = sum(is_imported(w.segment_results.get((role, p)), loaded)
                           for p in range(1, len(loaded.stack) + 1))
            panel.summary.setText(f"{imported}/{len(loaded.stack)} planes have imported masks.")

    def show_assignments(self, role):
        return self.open_editor(role)
