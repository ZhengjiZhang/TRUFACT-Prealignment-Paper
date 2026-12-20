"""Opt-in native EXE acceptance for the two-entry setup and external probe."""
import json
from pathlib import Path
import sys
import time
import traceback
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import QPushButton
from .environment_dialog import EnvironmentDialog
from . import environment_dialog
from .environment_install import InstallEnvironment


class EnvironmentSmoke:
    def __init__(self, app, window, manifest):
        self.app, self.window, self.manifest = app, window, manifest
        self.request = json.loads(manifest.read_text(encoding="utf-8"))
        self.dialog = EnvironmentDialog(self.request["python"], window)
        self.dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        self.dialog.show()
        self.started = time.monotonic()
        self.timer = QTimer(window)
        self.timer.timeout.connect(self.tick)

    def start(self):
        self.dialog.grab().save(str(self.manifest.with_suffix(".choices.png")))
        if self.request.get("install_device"):
            environment_dialog.InstallEnvironment = lambda parent, device: InstallEnvironment(
                parent, device=device, root=Path(self.request["install_root"]))
            self.dialog.install_choice.click()
            self.dialog.device.setCurrentIndex(self.dialog.device.findData(self.request["install_device"]))
            self.dialog.install_button.click()
        else:
            self.dialog.existing_choice.click()
            self.dialog.paths.setCurrentText(self.request["python"])
            self.dialog.check.click()
        self.timer.start(50)

    def tick(self):
        try:
            if time.monotonic() - self.started > (2300 if self.request.get("install_device") else 120):
                raise TimeoutError("Setup check timed out.")
            if self.dialog.working:
                return
            installing = bool(self.request.get("install_device"))
            report = self.dialog.selected["environment"] if installing and self.dialog.selected else self.dialog.report
            assert report and report["analysis_available"], self.dialog.info.text()
            if self.request.get("require_gpu"):
                assert report.get("gpu_available") and report.get("alignment_gpu_available"), report
            if not installing:
                assert self.dialog.selected is None  # Discovery/checking alone never binds.
                assert self.dialog.use.isEnabled()
            labels = [b.text() for b in self.dialog.findChildren(QPushButton)]
            assert "Install Recommended Environment" in labels
            assert not any("browsing" in b.lower() for b in labels)
            self.dialog.grab().save(str(self.manifest.with_suffix(".checked.png")))
            if not installing:
                self.dialog.use.click()
                assert Path(self.dialog.selected["python"]) == Path(self.request["python"])
            assert "torch" not in sys.modules and "cellpose" not in sys.modules
            self.finish(dict(ok=True, frozen=bool(getattr(sys, "frozen", False)), environment=report))
        except Exception:
            self.finish(dict(ok=False, error=traceback.format_exc()))

    def finish(self, report):
        self.timer.stop()
        self.manifest.with_suffix(".result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        self.app.exit(0 if report["ok"] else 1)
