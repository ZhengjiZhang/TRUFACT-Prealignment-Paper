"""Empty input canvases use the existing pickers without intercepting loaded images."""
import threading

import numpy as np
import pytest
import tifffile
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QFileDialog, QLabel

from trufact_desktop.loading import read_image
from trufact_desktop.viewer import ImageViewer


@pytest.mark.parametrize("role", ["invivo", "exvivo"])
def test_empty_canvas_opens_correct_picker_and_releases_loaded_view(window, wait_until, tmp_path, monkeypatch, role):
    paths = [tmp_path / f"sample_{n}.tif" for n in (1, 2)]
    pixels = np.arange(24 * 32, dtype=np.uint16).reshape(24, 32)
    for n, path in enumerate(paths):
        tifffile.imwrite(path, pixels + n, photometric="minisblack")
    calls = []
    def choose(parent, title, directory, filters):
        calls.append(title)
        assert ("in-vivo" if role == "invivo" else "ex-vivo") in title
        assert "*.tif" in filters
        return ([str(p) for p in paths] if role == "exvivo" else str(paths[0])), ""
    monkeypatch.setattr(QFileDialog, "getOpenFileNames" if role == "exvivo" else "getOpenFileName", choose)
    viewer = window.viewers[role]
    # A corner away from the central text is still part of the clickable surface.
    pos = QPoint(12, 12)
    assert viewer.canvas.viewport().childAt(pos) is viewer.empty_hint
    QTest.mouseClick(viewer.empty_hint, Qt.MouseButton.LeftButton, pos=pos)
    wait_until(lambda: not window.busy)
    assert len(calls) == 1
    assert len(window.loaded[role].stack) == (2 if role == "exvivo" else 1)
    np.testing.assert_array_equal(viewer.image.image, pixels)
    assert viewer.empty_hint.isHidden()
    QTest.mouseClick(viewer.canvas.viewport(), Qt.MouseButton.LeftButton, pos=pos)
    assert len(calls) == 1  # Loaded pixels retain ordinary graphics-view interaction.
    assert viewer.fit_button.isEnabled()


@pytest.mark.parametrize("role", ["invivo", "exvivo"])
def test_cancel_keeps_full_canvas_action_and_keyboard_access(window, monkeypatch, role):
    calls = []
    def cancel(*args):
        calls.append(role)
        return ([] if role == "exvivo" else ""), ""
    monkeypatch.setattr(QFileDialog, "getOpenFileNames" if role == "exvivo" else "getOpenFileName", cancel)
    viewer = window.viewers[role]
    window.resize(1400, 900)
    QApplication.processEvents()
    assert viewer.empty_hint.geometry() == viewer.canvas.viewport().rect()
    pos = QPoint(viewer.empty_hint.width() - 12, viewer.empty_hint.height() - 12)
    assert viewer.canvas.viewport().childAt(pos) is viewer.empty_hint
    QTest.mouseClick(viewer.empty_hint, Qt.MouseButton.LeftButton, pos=pos)
    viewer.empty_hint.setFocus()
    QTest.keyClick(viewer.empty_hint, Qt.Key.Key_Space)
    assert calls == [role, role]
    assert not window.loaded
    assert viewer.empty_hint.isVisible() and viewer.empty_hint.isEnabled()


def test_loading_disables_empty_action_and_failed_load_can_retry(window, wait_until, tmp_path, monkeypatch):
    path = tmp_path / "retry.tif"
    tifffile.imwrite(path, np.ones((20, 20), np.uint16), photometric="minisblack")
    release = threading.Event()
    entered = threading.Event()
    def blocked_reader(*args):
        entered.set()
        assert release.wait(10)
        raise ValueError("Unreadable image")
    window.reader = blocked_reader
    calls = []
    def choose(*args):
        calls.append(True)
        return str(path), ""
    monkeypatch.setattr(QFileDialog, "getOpenFileName", choose)
    hint = window.viewers["invivo"].empty_hint
    try:
        hint.click()
        wait_until(entered.is_set)
        assert not hint.isEnabled()
        assert window.viewers["exvivo"].empty_hint.isEnabled()
        hint.click()
        assert len(calls) == 1
    finally:
        release.set()
    wait_until(lambda: not window.busy)
    assert "Unreadable image" in window.panels["invivo"].message.text()
    assert hint.isVisible() and hint.isEnabled()
    window.reader = read_image
    hint.click()
    wait_until(lambda: not window.busy)
    assert len(calls) == 2
    assert hint.isHidden()


def test_assignment_preview_remains_passive(app):
    viewer = ImageViewer("Assignment preview")
    try:
        assert isinstance(viewer.empty_hint, QLabel)
        assert viewer.empty_hint.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    finally:
        viewer.deleteLater()
