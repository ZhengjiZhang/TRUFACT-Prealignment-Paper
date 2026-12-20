"""Persist window placement using Qt logical coordinates and available screen space."""
from PyQt6.QtCore import QRect, QSize, Qt
from PyQt6.QtGui import QGuiApplication


def fit_rect(rect, available):
    """Keep a normal window inside an available desktop, including negative origins."""
    width = min(rect.width(), available.width())
    height = min(rect.height(), available.height())
    x = min(max(rect.x(), available.x()), available.right() - width + 1)
    y = min(max(rect.y(), available.y()), available.bottom() - height + 1)
    return QRect(x, y, width, height)


def show_saved_window(window, settings):
    saved = settings.value("layout/window_geometry")
    restored = saved is not None and window.restoreGeometry(saved)
    screen = QGuiApplication.screenAt(window.frameGeometry().center()) or window.screen()
    available = screen.availableGeometry()
    # Leave room for the native title bar and resize borders in normal mode.
    margins = window.windowHandle().frameMargins() if window.windowHandle() else None
    horizontal = margins.left() + margins.right() if margins else 16
    vertical = margins.top() + margins.bottom() if margins else 48
    normal_area = available.adjusted(8, 32, -max(8, horizontal), -max(8, vertical - 32))
    window.setMinimumSize(min(760, normal_area.width()), min(400, normal_area.height()))
    rect = window.normalGeometry() if restored else QRect(
        available.topLeft(), QSize(min(1320, normal_area.width()), min(840, normal_area.height())))
    window.setWindowState(Qt.WindowState.WindowNoState)
    window.setGeometry(fit_rect(rect, normal_area))
    if settings.value("layout/window_maximized", not restored, type=bool):
        window.showMaximized()
    else:
        window.show()
    # Native decorations are known after show; constrain the actual outer frame.
    if not window.isMaximized():
        frame = window.frameGeometry()
        target = fit_rect(frame, available)
        if frame.size() != target.size():
            window.resize(window.width() - (frame.width() - target.width()),
                          window.height() - (frame.height() - target.height()))
        window.move(target.topLeft())


def save_window(window, settings):
    settings.setValue("layout/window_geometry", window.saveGeometry())
    settings.setValue("layout/window_maximized", window.isMaximized())
