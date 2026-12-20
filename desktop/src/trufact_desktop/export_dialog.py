"""English export dialog, remembered destination and background file writing."""
from datetime import datetime
from pathlib import Path
from PyQt6.QtCore import QStandardPaths, QThread, QUrl, Qt
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLineEdit, QPushButton, QCheckBox, QLabel, QFileDialog, QMessageBox)
from .export_data import report_targets, write_export


class ExportWriter(QThread):
    def __init__(self, payload, paths, overwrite, parent):
        super().__init__(parent)
        self.payload, self.paths, self.overwrite = payload, paths, overwrite
        self.error = None
        self.written = []

    def run(self):
        try:
            self.written = write_export(self.payload, self.paths, overwrite=self.overwrite)
        except Exception as exc:
            self.error = str(exc)


class ExportDialog(QDialog):
    def __init__(self, payload, settings, parent=None):
        super().__init__(parent)
        self.payload, self.settings = payload, settings
        self.writer = None
        self.saved_paths = []
        self.setWindowTitle("Export results")
        self.setMinimumWidth(600)
        layout = QVBoxLayout(self)
        counts = payload["counts"]
        layout.addWidget(QLabel(f'{len(payload["planes"])} planes · {counts["completed"]} aligned · '
            f'{counts["failed"]} failed · {counts["cancelled"] + counts["not_completed"]} unfinished'))
        layout.addWidget(QLabel("Exports the selected run, using its original settings."))
        form = QFormLayout()
        docs = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
        default = str(Path(docs or str(Path.home())) / "TRU-FACT" / "Exports")
        self.folder = QLineEdit(str(settings.value("export/last_folder", default)))
        self.browse = QPushButton("Browse...")
        self.browse.clicked.connect(self.choose_folder)
        row = QHBoxLayout()
        row.addWidget(self.folder, 1)
        row.addWidget(self.browse)
        form.addRow("Export folder", row)
        self.name = QLineEdit("TRUFACT_" + datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
        form.addRow("Result name", self.name)
        formats = QHBoxLayout()
        self.csv, self.json = QCheckBox("CSV (plane summary)"), QCheckBox("JSON (full results)")
        self.pairs = QCheckBox("CSV (final cell pairs)")
        self.pairs.setToolTip("One row per final pair across the selected planes.")
        for box in (self.csv, self.pairs, self.json):
            box.setChecked(True)
            formats.addWidget(box)
        form.addRow("Formats", formats)
        layout.addLayout(form)
        self.message = QLabel("")
        self.message.setWordWrap(True)
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.message)
        buttons = QHBoxLayout()
        self.open_folder = QPushButton("Open folder")
        self.open_folder.hide()
        self.open_folder.clicked.connect(self.reveal)
        buttons.addWidget(self.open_folder)
        buttons.addStretch()
        self.export = QPushButton("Export")
        self.export.setObjectName("primaryExport")
        self.export.setDefault(True)
        self.export.clicked.connect(self.save)
        self.cancel = QPushButton("Cancel")
        self.cancel.clicked.connect(self.reject)
        buttons.addWidget(self.export)
        buttons.addWidget(self.cancel)
        layout.addLayout(buttons)

    @property
    def running(self):
        return self.writer is not None

    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose export folder", self.folder.text())
        if folder:
            self.folder.setText(folder)

    def save(self):
        if self.running or self.saved_paths:
            return
        try:
            formats = [ext for ext, box in (("csv", self.csv), ("pairs", self.pairs), ("json", self.json)) if box.isChecked()]
            paths = report_targets(self.folder.text(), self.name.text(), formats)
        except ValueError as exc:
            self.message.setText(str(exc))
            return
        existing = [p for p in paths if p.exists()]
        if existing and QMessageBox.question(self, "Replace existing files?",
                "Replace these files?\n" + "\n".join(map(str, existing)),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        self.message.setText("Saving results...")
        self.set_controls(False)
        self.writer = ExportWriter(self.payload, paths, bool(existing), self)
        self.writer.finished.connect(self.finished_writing)
        self.writer.start()

    def set_controls(self, enabled):
        for widget in (self.folder, self.browse, self.name, self.csv, self.pairs, self.json, self.cancel, self.export):
            widget.setEnabled(enabled)

    def finished_writing(self):
        writer, self.writer = self.writer, None
        self.set_controls(True)
        if writer.error:
            self.message.setText("Export failed: " + writer.error)
        else:
            self.saved_paths = writer.written
            self.settings.setValue("export/last_folder", str(self.saved_paths[0].parent))
            self.settings.sync()
            self.message.setText("Saved:\n" + "\n".join(map(str, self.saved_paths)))
            for widget in (self.folder, self.browse, self.name, self.csv, self.pairs, self.json, self.export):
                widget.setEnabled(False)
            self.cancel.setText("Close")
            self.open_folder.show()
        # Long output paths need extra height after the initially compact dialog.
        self.layout().activate()
        self.message.setMinimumHeight(max(0, self.message.heightForWidth(self.message.width())))
        self.adjustSize()
        writer.deleteLater()

    def reveal(self):
        if self.saved_paths and not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.saved_paths[0].parent))):
            self.message.setText("Could not open the folder.\n" + str(self.saved_paths[0].parent))

    def reject(self):
        if not self.running:
            super().reject()

    def closeEvent(self, event):
        if self.running:
            event.ignore()
        else:
            super().closeEvent(event)
