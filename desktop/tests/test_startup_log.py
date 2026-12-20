"""The windowed app keeps a readable diagnostic even without a console."""
import logging

from trufact_desktop.version import DISPLAY_NAME
from trufact_desktop.startup import configure_logging


def test_startup_log_uses_user_data_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    existing = set(logging.getLogger("trufact.desktop").handlers)
    logger, path = configure_logging()
    try:
        logger.error("Example startup failure")
        text = path.read_text(encoding="utf-8")
        assert path == tmp_path / "TRUFACT" / "DesktopPreview" / "logs" / "preview.log"
        assert f"Starting {DISPLAY_NAME}" in text
        assert "Example startup failure" in text
    finally:
        for handler in set(logger.handlers) - existing:
            logger.removeHandler(handler)
            handler.close()
