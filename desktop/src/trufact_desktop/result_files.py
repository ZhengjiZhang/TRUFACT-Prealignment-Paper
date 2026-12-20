"""Save/open actions; background archive I/O, separate review windows."""
from pathlib import Path
from PyQt6.QtCore import QThread, QStandardPaths
from PyQt6.QtWidgets import QDialog, QVBoxLayout, QLabel, QProgressBar, QFileDialog, QMessageBox
from .result_archive import capture_archive, write_archive, read_archive
from .result_review import ReviewWindow


class FileTask(QThread):
    def __init__(self, operation, parent):
        super().__init__(parent)
        self.operation, self.value, self.error = operation, None, None

    def run(self):
        try:
            self.value = self.operation()
        except Exception as exc:
            self.error = str(exc)


class FileProgress(QDialog):
    def __init__(self, title, operation, parent):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(340)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(title + "…"))
        progress = QProgressBar()
        progress.setRange(0, 0)
        layout.addWidget(progress)
        self.task = FileTask(operation, self)
        self.task.finished.connect(self.accept)
        self.task.start()

    def reject(self):
        if not self.task.isRunning():
            super().reject()

    def closeEvent(self, event):
        if self.task.isRunning():
            event.ignore()
        else:
            super().closeEvent(event)


def run_file_task(parent, title, operation):
    dialog = FileProgress(title, operation, parent)
    dialog.exec()
    dialog.task.wait()
    try:
        if dialog.task.error:
            raise ValueError(dialog.task.error)
        return dialog.task.value
    finally:
        dialog.deleteLater()


class ResultFiles:
    def __init__(self, window):
        self.window = window
        self.reviews = []
        menu = window.menuBar().addMenu("File")
        self.open_action = menu.addAction("Open saved results…", self.open)
        self.open_action.setShortcut("Ctrl+O")
        self.save_action = menu.addAction("Save results for reopening…", self.save)
        self.save_action.setShortcut("Ctrl+Shift+S")
        self.save_action.setEnabled(False)
        menu.addSeparator()
        menu.addAction(window.export_action)

    def refresh(self):
        w = self.window
        self.open_action.setEnabled(not w.busy and not w._close_pending)
        self.save_action.setEnabled(w.aligner.export_payload is not None and not w.busy and not w._close_pending)

    def folder(self):
        settings = self.window.seg_panel.settings
        return settings.value("results/last_folder", settings.value("export/last_folder",
            QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)))

    def save(self):
        w = self.window
        if w.busy or w.aligner.export_payload is None:
            return
        chosen, _ = QFileDialog.getSaveFileName(w, "Save results for reopening", str(Path(self.folder()) / "TRUFACT_results.trufact"),
            "TRU-FACT saved results (*.trufact)", options=QFileDialog.Option.DontConfirmOverwrite)
        if not chosen:
            return
        path = Path(chosen)
        if path.suffix.lower() != ".trufact":
            path = Path(str(path) + ".trufact")
        if path.exists() and QMessageBox.question(w, "Replace saved results?", str(path),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        try:
            manifest, arrays = capture_archive(w.aligner, w.result_navigations[0].number.value(), w.tabs.currentIndex())
            run_file_task(w, "Saving results", lambda: write_archive(path, manifest, arrays))
            w.seg_panel.settings.setValue("results/last_folder", str(path.parent))
            w.statusBar().showMessage(f"Saved results: {path}", 15000)
            QMessageBox.information(w, "Results saved", "Open this file with File → Open saved results.\n\n" + str(path))
        except Exception as exc:
            QMessageBox.warning(w, "Could not save results", str(exc))

    def open(self):
        if self.window.busy:
            return
        chosen, _ = QFileDialog.getOpenFileName(self.window, "Open saved results", str(self.folder()), "TRU-FACT saved results (*.trufact)")
        if chosen:
            self.open_path(chosen)

    def open_path(self, path):
        w = self.window
        try:
            manifest, arrays = run_file_task(w, "Opening saved results", lambda: read_archive(path))
            review = ReviewWindow(path, manifest, arrays, w.seg_panel.settings, w)
            self.reviews.append(review)
            review.destroyed.connect(lambda: self.reviews.remove(review) if review in self.reviews else None)
            w.seg_panel.settings.setValue("results/last_folder", str(Path(path).parent))
            screen = w.screen().availableGeometry()
            review.resize(min(1200, screen.width()), min(800, screen.height()))
            review.show()
            return review
        except Exception as exc:
            QMessageBox.warning(w, "Could not open saved results", str(exc))
            return None
