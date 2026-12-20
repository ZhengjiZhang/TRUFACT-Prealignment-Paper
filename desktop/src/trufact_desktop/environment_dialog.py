"""Two-entry compute setup: private installation or explicit, read-only reuse."""
from pathlib import Path
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
                            QComboBox, QFileDialog, QStackedWidget, QWidget, QProgressBar)
from .compute_environment import existing_candidates, managed_root, summary, RuntimeCheck
from .environment_install import InstallEnvironment


class EnvironmentDialog(QDialog):
    def __init__(self, current="", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Set Up Compute Environment")
        self.resize(620, 410)
        self.selected = None
        self.report = None
        self.installer = None
        self._cancel_requested = False
        self.checker = RuntimeCheck(self)
        layout = QVBoxLayout(self)
        title = QLabel("Prepare Cellpose and analysis")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)
        self.install_choice = QPushButton("Install Recommended Environment")
        self.install_choice.setObjectName("primaryAction")
        self.existing_choice = QPushButton("Use an Existing Environment")
        layout.addWidget(self.install_choice)
        layout.addWidget(self.existing_choice)
        self.pages = QStackedWidget()
        self.pages.addWidget(QWidget())
        layout.addWidget(self.pages)
        install_page = QWidget()
        install = QVBoxLayout(install_page)
        note = QLabel("Downloads Python, Cellpose and analysis dependencies into a dedicated folder. "
                      "Compatible local cpsam weights are reused. Internet access is required.")
        note.setWordWrap(True)
        install.addWidget(note)
        destination = QLabel(str(managed_root()))
        destination.setWordWrap(True)
        destination.setTextFormat(Qt.TextFormat.PlainText)
        install.addWidget(destination)
        self.device = QComboBox()
        self.device.addItem("Automatic GPU support / CPU fallback", "auto")
        self.device.addItem("CPU only", "cpu")
        install.addWidget(self.device)
        self.install_button = QPushButton("Install")
        install.addWidget(self.install_button)
        self.pages.addWidget(install_page)
        existing_page = QWidget()
        existing = QVBoxLayout(existing_page)
        existing.addWidget(QLabel("Select Python for computation. Existing environments are not modified."))
        self.paths = QComboBox()
        self.paths.setEditable(True)
        self.paths.addItems(existing_candidates(current))
        existing.addWidget(self.paths)
        row = QHBoxLayout()
        self.browse = QPushButton("Browse...")
        self.check = QPushButton("Check Environment")
        row.addWidget(self.browse)
        row.addWidget(self.check)
        existing.addLayout(row)
        self.use = QPushButton("Use This Environment")
        self.use.setEnabled(False)
        existing.addWidget(self.use)
        self.pages.addWidget(existing_page)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.info.setTextFormat(Qt.TextFormat.PlainText)
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.info)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        layout.addWidget(self.progress)
        self.cancel = QPushButton("Cancel")
        layout.addWidget(self.cancel, alignment=Qt.AlignmentFlag.AlignRight)
        self.install_choice.clicked.connect(lambda: self.pages.setCurrentIndex(1))
        self.existing_choice.clicked.connect(lambda: self.pages.setCurrentIndex(2))
        self.browse.clicked.connect(self._browse)
        self.check.clicked.connect(self._check)
        self.paths.currentTextChanged.connect(self._invalidate)
        self.use.clicked.connect(self._use)
        self.install_button.clicked.connect(self._install)
        self.cancel.clicked.connect(self.reject)

    @property
    def working(self):
        return self.checker.running or (self.installer is not None and self.installer.isRunning())

    def _busy(self, busy):
        for control in (self.install_choice, self.existing_choice, self.paths, self.browse,
                        self.check, self.device, self.install_button):
            control.setEnabled(not busy)
        self.use.setEnabled(not busy and self.report is not None and self.report.get("analysis_available", False))
        self.progress.setVisible(busy)

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Compute Python", "", "Python (python.exe);;All files (*)")
        if path:
            self.paths.setCurrentText(path)

    def _invalidate(self):
        self.report = None
        self.use.setEnabled(False)
        self.info.setText("Check this environment before using it.")

    def _check(self):
        python = self.paths.currentText().strip()
        if not Path(python).is_file():
            self.info.setText("Select an existing Python executable.")
            return
        python = str(Path(python).resolve())
        self.paths.setCurrentText(python)
        self.report = None
        self.checked_python = python
        self.info.setText("Checking analysis dependencies, Cellpose and GPU support...")
        self._busy(True)
        self.checker.start(python, self._checked)

    def _checked(self, result):
        if self._cancel_requested:
            self._busy(False)
            super().reject()
            return
        if self.paths.currentText().strip() == self.checked_python:
            self.report = result.get("environment")
            self.info.setText(summary(self.report) if self.report else result.get("error", "Check failed."))
        self._busy(False)

    def _use(self):
        if self.report and self.report.get("analysis_available") and self.paths.currentText().strip() == self.checked_python:
            self.selected = dict(python=self.checked_python, environment=self.report)
            self.accept()

    def _install(self):
        self.report = None
        self._busy(True)
        self.installer = InstallEnvironment(self, device=self.device.currentData())
        self.installer.message.connect(self.info.setText)
        self.installer.finished.connect(self._installed)
        self.installer.start()

    def _installed(self):
        installer, self.installer = self.installer, None
        self._busy(False)
        if self._cancel_requested:
            super().reject()
        elif installer.result:
            self.selected = installer.result
            self.accept()
        else:
            self.info.setText("Setup did not complete. " + str(installer.error) +
                              "\nThe previous environment is unchanged. Logs and partial files: " + str(installer.root))
        installer.deleteLater()

    def reject(self):
        self._cancel_requested = True
        if self.working:
            self.checker.stop()
            if self.installer is not None:
                self.installer.requestInterruption()
            self.info.setText("Stopping setup; please wait...")
            return
        super().reject()

    def closeEvent(self, event):
        if self.working:
            self.reject()
            event.ignore()
        else:
            event.accept()
