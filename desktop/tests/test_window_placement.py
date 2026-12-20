"""Window placement and access to image controls on smaller logical desktops."""
import pytest
from PyQt6.QtCore import QRect, QSettings
from trufact_desktop.window import MainWindow
from trufact_desktop.window_placement import fit_rect


@pytest.mark.parametrize("available", [QRect(0, 0, 1366, 728), QRect(0, 0, 1280, 680),
                                      QRect(-1280, 0, 1280, 680), QRect(0, 0, 911, 480)])
def test_normal_frame_fits_current_available_desktop(available):
    for rect in [QRect(2000, 900, 1320, 840), QRect(-2000, -500, 1000, 700)]:
        assert available.contains(fit_rect(rect, available))


def test_first_launch_maximizes_and_restores_user_normal_window(app, tmp_path):
    settings = QSettings(str(tmp_path / "window.ini"), QSettings.Format.IniFormat)
    widget = MainWindow(settings=settings)
    widget.show_saved_layout()
    app.processEvents()
    assert widget.isMaximized()
    assert not widget.results_action.isChecked()
    widget.showNormal()
    widget.resize(760, 500)
    app.processEvents()
    expected = widget.size()
    widget.close()
    restored = MainWindow(settings=settings)
    restored.show_saved_layout()
    app.processEvents()
    assert not restored.isMaximized()
    assert restored.size() == expected
    assert restored.screen().availableGeometry().contains(restored.frameGeometry())
    restored.showMaximized()
    app.processEvents()
    restored.close()
    maximized = MainWindow(settings=settings)
    maximized.show_saved_layout()
    app.processEvents()
    assert maximized.isMaximized()
    maximized.close()
    for w in (widget, restored, maximized):
        w.deleteLater()


@pytest.mark.parametrize("size", [(920, 600), (800, 450)])
def test_small_window_image_bottom_controls_can_be_reached(window, app, size):
    window.resize(*size)
    app.processEvents()
    scroll = window.image_scroll
    assert window.size().width() <= size[0] and window.size().height() <= size[1]
    for viewer in window.viewers.values():
        scroll.ensureWidgetVisible(viewer.outlines_on)
        app.processEvents()
        point = viewer.outlines_on.mapTo(scroll.viewport(), viewer.outlines_on.rect().center())
        assert scroll.viewport().rect().contains(point)
    assert window.statusBar().geometry().bottom() < window.height()
