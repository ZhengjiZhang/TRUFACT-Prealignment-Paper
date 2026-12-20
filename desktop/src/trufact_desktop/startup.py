"""Small startup log for the windowed executable, which has no terminal output."""
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import sys


from .version import DISPLAY_NAME


def configure_logging():
    local = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    path = local / "TRUFACT" / "DesktopPreview" / "logs" / "preview.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("trufact.desktop")
    logger.setLevel(logging.INFO)
    handler = RotatingFileHandler(path, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.info("Starting %s; frozen=%s; executable=%s", DISPLAY_NAME, getattr(sys, "frozen", False), sys.executable)
    return logger, path


def show_startup_error(message):
    # Qt itself may have failed to import, so use the Windows error dialog.
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, message, "Pre-alignment could not start", 0x10)
    elif sys.stderr is not None:
        print(message, file=sys.stderr)
