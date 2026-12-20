"""Native desktop entry for both source launches and the windowed bundle."""
import argparse
import json
from pathlib import Path
import sys
import traceback


from .version import DISPLAY_NAME, VERSION


def main(argv=None):
    parser = argparse.ArgumentParser(description=DISPLAY_NAME)
    parser.add_argument("--smoke-test", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    logger = None
    log_path = None
    try:
        from .startup import configure_logging
        logger, log_path = configure_logging()
        from PyQt6.QtCore import Qt, QTimer, QSettings
        from PyQt6.QtWidgets import QApplication
        from .window import MainWindow
        app = QApplication(sys.argv[:1])
        app.setApplicationName("TRU-FACT")
        app.setApplicationDisplayName(DISPLAY_NAME)
        app.setApplicationVersion(VERSION)
        app.setOrganizationName("TRU-FACT")
        app.setStyle("Fusion")
        # Automated acceptance must not overwrite the user's environment/layout choices.
        settings = QSettings(str(args.smoke_test.with_suffix(".ui.ini")), QSettings.Format.IniFormat) if args.smoke_test else None
        window = MainWindow(settings=settings)
        if args.smoke_test:
            # Exercise the real Windows Qt backend without opening a visible window.
            window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
            request = json.loads(args.smoke_test.read_text(encoding="utf-8"))
            if request.get("review_archive"):
                from ._review_smoke import ReviewCheck
                check = ReviewCheck(app, window, args.smoke_test)
            elif request.get("environment_setup"):
                from ._environment_smoke import EnvironmentSmoke
                check = EnvironmentSmoke(app, window, args.smoke_test)
            elif request.get("alignment"):
                from ._align_smoke import AlignmentCheck
                check = AlignmentCheck(app, window, args.smoke_test)
            elif request.get("segmentation"):
                from ._seg_smoke import SegmentationCheck
                check = SegmentationCheck(app, window, args.smoke_test)
            else:
                from ._smoke import SmokeCheck
                check = SmokeCheck(app, window, args.smoke_test)
            check.start()
        window.show_saved_layout()
        if not args.smoke_test and not Path(window.seg_panel.python.text().strip()).is_file():
            QTimer.singleShot(0, window.setup_environment)
        logger.info("Window created; Qt platform=%s", app.platformName())
        result = app.exec()
        logger.info("Pre-alignment exited with code %s", result)
        return result
    except Exception:
        detail = traceback.format_exc()
        if logger is not None:
            logger.error("Startup failed\n%s", detail)
        if args.smoke_test:
            args.smoke_test.with_suffix(".result.json").write_text(
                json.dumps({"ok": False, "error": detail}), encoding="utf-8")
        else:
            from .startup import show_startup_error
            show_startup_error(f"{DISPLAY_NAME} could not start.\n\n{detail.splitlines()[-1]}\n\nLog: {log_path}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
