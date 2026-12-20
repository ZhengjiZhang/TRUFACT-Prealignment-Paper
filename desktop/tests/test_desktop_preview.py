"""Channel/plane identity, rendered orientation, display isolation and load lifecycle."""
from pathlib import Path
import subprocess
import sys
import threading

import numpy as np
import pytest
import tifffile
from PIL import Image
from PyQt6.QtCore import QPointF, QTimer, QSettings
from PyQt6.QtWidgets import QFileDialog

from trufact_alignment.planes import Plane, Stack
from trufact_desktop.loading import LoadedImage, read_image
from trufact_desktop.window import MainWindow


@pytest.mark.parametrize("role", ["invivo", "exvivo"])
@pytest.mark.parametrize("suffix,mode", [(".png", "RGBA"), (".png", "I;16"),
                                        (".jpg", "RGB"), (".JPEG", "RGB"), (".bmp", "L")])
def test_image_picker_loads_shared_grayscale_pixels(window, wait_until, tmp_path, monkeypatch, role, suffix, mode):
    values = np.arange(12 * 18, dtype=np.uint16).reshape(12, 18)
    if mode == "I;16":
        pixels = values * 201
    elif mode == "L":
        pixels = values.astype(np.uint8)
    else:
        pixels = np.stack([values % 70, values % 130, values], axis=-1).astype(np.uint8)
        if mode == "RGBA":
            pixels = np.concatenate([pixels, np.full((12, 18, 1), 255, np.uint8)], axis=-1)
    path = tmp_path / ("image sample" + suffix)
    Image.fromarray(pixels).save(path)
    with Image.open(path) as image:
        decoded = np.array(image)  # JPEG comparison uses decoded, not original lossy pixels.
    expected = decoded[..., :3].max(axis=-1) if decoded.ndim == 3 else decoded

    def choose_file(parent, title, directory, filters):
        assert f"*{suffix.lower()}" in filters
        return ([str(path)] if role == "exvivo" else str(path)), ""
    monkeypatch.setattr(QFileDialog, "getOpenFileNames" if role == "exvivo" else "getOpenFileName", choose_file)
    window.panels[role].open_button.click()
    wait_until(lambda: not window.busy)
    panel, viewer = window.panels[role], window.viewers[role]
    np.testing.assert_array_equal(viewer.image.image, expected.astype(np.float32))
    assert panel.plane.maximum() == 1
    assert not panel.channel.isEnabled()
    assert "Grayscale" in viewer.info.text()
    assert "unknown" not in panel.message.text().lower()
    assert window.loaded[role].channel_used is None  # No fictitious TIFF channel selection.


@pytest.fixture
def hyperstack(tmp_path):
    # Distinct channels, depths and non-square asymmetric pixels catch transposition.
    data = np.arange(3 * 2 * 12 * 18, dtype=np.uint16).reshape(3, 2, 12, 18)
    path = tmp_path / "channel planes.tif"
    tifffile.imwrite(path, data, metadata={"axes": "ZCYX"}, photometric="minisblack")
    return path, data


@pytest.mark.parametrize("role", ["invivo", "exvivo"])
def test_real_tiff_channel_plane_and_navigation(window, wait_until, hyperstack, role):
    path, expected = hyperstack
    calls = []
    def reader(path, channel):
        calls.append((path, channel, threading.get_ident()))
        return read_image(path, channel)
    window.reader = reader
    window.load_path(role, path)
    wait_until(lambda: not window.busy)
    panel, viewer = window.panels[role], window.viewers[role]
    assert panel.channel.maximum() == 1
    assert panel.plane.maximum() == 3
    assert calls[0][2] != threading.get_ident()
    np.testing.assert_array_equal(viewer.image.image, expected[0, 0])
    panel.channel.setValue(1)
    wait_until(lambda: not window.busy)
    viewer.plane_slider.setValue(3)
    assert panel.plane.value() == viewer.plane.value() == 3
    np.testing.assert_array_equal(viewer.image.image, expected[2, 1])
    assert "Channel 1" in viewer.info.text()
    assert "18 × 12" in viewer.info.text()
    assert len(calls) == 2  # Browsing decoded planes does not reread the file.

    viewer.view.setRange(xRange=(4, 10), yRange=(3, 9), padding=0)
    view_before = np.array(viewer.view.viewRange())
    pixels_before = window.loaded[role].stack[1].arr.copy()
    panel.plane.setValue(2)
    viewer.contrast.setValue(240)
    viewer.color.setCurrentText("Green")
    np.testing.assert_allclose(viewer.view.viewRange(), view_before)
    np.testing.assert_array_equal(window.loaded[role].stack[1].arr, pixels_before)
    assert viewer.plane_slider.value() == 2
    viewer.fit_button.click()
    assert not np.allclose(viewer.view.viewRange(), view_before)


def test_rendered_pixels_are_not_mirrored_or_transposed(window, wait_until, tmp_path, app):
    data = np.zeros((40, 70), np.uint16)
    data[3:13, 4:19] = 255  # Single bright patch in the upper left.
    path = tmp_path / "orientation.tif"
    tifffile.imwrite(path, data, photometric="minisblack")
    window.load_path("invivo", path)
    wait_until(lambda: not window.busy)
    viewer = window.viewers["invivo"]
    app.processEvents()
    rendered = viewer.canvas.viewport().grab().toImage()
    def intensity(x, y):
        scene = viewer.image.mapToScene(QPointF(x, y))
        pixel = viewer.canvas.mapFromScene(scene)
        return rendered.pixelColor(pixel).red()
    assert viewer.image.axisOrder == "row-major"
    assert viewer.image.width() == 70 and viewer.image.height() == 40
    assert intensity(10, 8) > 240
    assert intensity(60, 8) < 10
    assert intensity(10, 32) < 10
    upper = viewer.image.mapToScene(QPointF(10, 8))
    lower = viewer.image.mapToScene(QPointF(10, 32))
    assert upper.y() < lower.y()


def test_failed_replacement_keeps_previous_identity_and_pixels(window, wait_until, hyperstack):
    path, _ = hyperstack
    window.load_path("exvivo", path, 1)
    wait_until(lambda: not window.busy)
    old = window.loaded["exvivo"]
    window.load_path("exvivo", path.parent / "missing.tif")
    wait_until(lambda: not window.busy)
    assert window.loaded["exvivo"] is old
    assert window.viewers["exvivo"].filename.text() == path.name
    assert window.panels["exvivo"].channel.value() == 1
    assert "previous image is still displayed" in window.panels["exvivo"].message.text()
    assert window.panels["exvivo"].open_button.isEnabled()
    # Invalid channel errors from the core are also preserved, not silently clamped.
    window.load_path("exvivo", path, 8)
    wait_until(lambda: not window.busy)
    assert window.loaded["exvivo"] is old
    assert "Channel 8" in window.panels["exvivo"].message.text()
    assert window.panels["exvivo"].channel.value() == 1


def test_empty_and_initial_error_states(window, wait_until, tmp_path):
    assert window.tabs.isTabEnabled(0)
    assert window.tabs.isTabEnabled(1)
    assert window.tabs.isTabEnabled(2)
    assert window.tabs.isTabEnabled(3)
    # Before a run the page shows one sentence in the middle of its canvas and nothing else.
    across = window.aligner.across
    assert across.coverage.text() == "" and across.empty.text() == "Select Run to compare planes."
    assert not across.empty.isHidden() and across.notice.isHidden()
    assert not window.viewers["invivo"].fit_button.isEnabled()
    path = tmp_path / "broken.tif"
    path.write_bytes(b"not a TIFF")
    window.load_path("invivo", path)
    wait_until(lambda: not window.busy)
    assert "invivo" not in window.loaded
    assert window.viewers["invivo"].filename.text() == "No image loaded"
    assert "Could not load broken.tif" in window.panels["invivo"].message.text()
    assert not window.panels["invivo"].progress.isVisible()
    window.settings_action.setChecked(False)
    assert not window.sidebar.isVisible()
    window.settings_action.setChecked(True)
    assert window.sidebar.isVisible()


def test_unresolved_channel_is_not_presented_as_channel_zero(window, wait_until):
    stack = Stack([Plane(0, "page 1", np.ones((12, 18), np.float32))], "stack", "unknown.tif",
                  {"n_channels": None, "channel_used": None, "warnings": ["Unknown layout"]})
    window.reader = lambda path, channel: LoadedImage(Path(path), stack, channel)
    window.load_path("invivo", "unknown.tif")
    wait_until(lambda: not window.busy)
    assert "Channel unknown" in window.viewers["invivo"].info.text()
    assert "Unknown layout" in window.panels["invivo"].message.text()
    assert not window.panels["invivo"].channel.isEnabled()


def test_long_filename_does_not_clip_sidebar_controls(window, wait_until, hyperstack, app):
    original, _ = hyperstack
    path = original.with_name("long_name_" * 8 + ".tif")
    original.rename(path)
    window.resize(1040, 720)
    window.splitter.setSizes([260, 780])
    window.load_path("invivo", path)
    wait_until(lambda: not window.busy)
    app.processEvents()
    assert window.settings_tabs.currentWidget().widget().width() <= window.settings_tabs.currentWidget().viewport().width()
    assert window.panels["invivo"].filename.toolTip() == str(path)
    assert window.viewers["invivo"].filename.text() == path.name


def test_event_loop_and_close_remain_safe_during_load(app, wait_until, hyperstack, tmp_path):
    path, _ = hyperstack
    release = threading.Event()
    def reader(path, channel):
        assert release.wait(timeout=10)
        return read_image(path, channel)
    widget = MainWindow(reader=reader, settings=QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat))
    widget.show()
    try:
        widget.load_path("invivo", path)
        ticks = []
        QTimer.singleShot(0, lambda: ticks.append(True))
        wait_until(lambda: bool(ticks))
        assert widget.busy
        assert not widget.panels["invivo"].open_button.isEnabled()
        assert widget.panels["exvivo"].open_button.isEnabled()
        widget.close()
        assert widget.isVisible()  # Owner remains alive until the read finishes.
        release.set()
        wait_until(lambda: not widget.busy and not widget.isVisible())
    finally:
        release.set()
        wait_until(lambda: not widget.busy)
        widget.close()
        widget.deleteLater()


def test_native_entry_import_does_not_load_analysis_or_web_stack():
    desktop = Path(__file__).resolve().parents[1]
    script = (
        "import sys; "
        f"sys.path[:0] = [{str(desktop / 'src')!r}, {str(desktop.parent)!r}]; "
        "from trufact_desktop.__main__ import main; "
        "assert callable(main); "
        "assert not {'torch', 'cellpose', 'streamlit', 'somaprint', "
        "'trufact_alignment.pipeline'}.intersection(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", script], check=True, timeout=30)
