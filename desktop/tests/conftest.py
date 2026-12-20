"""Real Qt widgets with an offscreen platform; no pytest-qt dependency required."""
import os
from pathlib import Path
import time

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest
from PyQt6.QtTest import QTest
from PyQt6.QtGui import QFont, QFontDatabase
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QSettings


@pytest.fixture(scope="session")
def app():
    application = QApplication.instance() or QApplication([])
    # Qt's Windows offscreen plugin does not discover system fonts automatically.
    font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "segoeui.ttf"
    if not QFontDatabase.families() and font.exists():
        QFontDatabase.addApplicationFont(str(font))
        application.setFont(QFont("Segoe UI", 9))
    application.setStyle("Fusion")
    application.setQuitOnLastWindowClosed(False)
    return application


@pytest.fixture
def wait_until(app):
    def wait(predicate, timeout=10):
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() >= deadline:
                pytest.fail("Timed out waiting for the desktop event loop.")
            QTest.qWait(10)
        app.processEvents()
    return wait


@pytest.fixture
def window(app, wait_until, tmp_path):
    from trufact_desktop.window import MainWindow
    widget = MainWindow(settings=QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat),
                        cache_root=tmp_path / "cache")
    widget.show()
    app.processEvents()
    yield widget
    wait_until(lambda: not widget.busy)
    widget.close()
    widget.deleteLater()
    app.processEvents()
