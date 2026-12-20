"""Real process/cache integration with the shared threshold stand-in, not Cellpose accuracy."""
from pathlib import Path
import sys
import numpy as np
import pytest
import tifffile
from PyQt6.QtCore import QTimer

from trufact_alignment.preview import mask_boundaries


@pytest.mark.parametrize("mode", ["RGBA", "P"])
def test_palette_and_transparency_pixels_reach_segmentation(window, wait_until, tmp_path, mode):
    from PIL import Image
    values = np.zeros((32, 48), np.uint8)
    values[3:8, 4:10] = 1   # bright RGB underneath fully transparent pixels
    values[15:22, 20:29] = 2
    colours = np.array([[0, 0, 0, 255], [255, 0, 0, 0], [0, 180, 0, 128]], np.uint8)
    options = {}
    if mode == "RGBA":
        image = Image.fromarray(colours[values])
    else:
        image = Image.fromarray(values).convert("P")
        palette = np.zeros((256, 3), np.uint8)
        palette[:3] = colours[:, :3]
        image.putpalette(palette.ravel().tolist())
        options["transparency"] = bytes(colours[:, 3])
    path = tmp_path / f"alpha-{mode}.png"
    image.save(path, **options)
    expected = np.zeros(values.shape, np.float32)
    expected[values == 2] = np.float32(180) * (np.float32(128) / 255)
    window.load_path("invivo", path)
    wait_until(lambda: not window.busy)
    np.testing.assert_array_equal(window.viewers["invivo"].image.image, expected)
    window.seg_panel.python.setText(sys.executable)
    window.start_segmentation("invivo", standin=50)
    wait_until(lambda: not window.busy, timeout=30)
    masks = window.segment_results["invivo", 1]["masks"]
    np.testing.assert_array_equal(masks > 0, values == 2)
    assert masks.max() == 1


def load(window, wait_until, tmp_path):
    images = np.zeros((2, 48, 64), np.uint16)
    images[0, 5:12, 7:16] = 3000
    images[0, 30:39, 40:51] = 3000
    images[1, 10:25, 20:40] = 3000
    path = tmp_path / "two planes.tif"
    tifffile.imwrite(path, images, photometric="minisblack", metadata={"axes": "ZYX"})
    window.load_path("exvivo", path)
    wait_until(lambda: not window.busy)
    window.seg_panel.python.setText(sys.executable)
    return path, images


@pytest.mark.parametrize("batch", [False, True])
def test_replaced_model_invalidates_masks_and_result_signature(window, wait_until, tmp_path, batch):
    import os

    image_path, _ = load(window, wait_until, tmp_path)
    weights = tmp_path / "local model.pt"
    weights.write_bytes(b"weights-A")
    window.seg_panel.recipes["exvivo"][0].setText(str(weights))
    if batch:
        window.load_path("invivo", image_path)
        wait_until(lambda: not window.busy)
        window.seg_panel.recipes["invivo"][0].setText(str(weights))

    def run(threshold):
        if batch:
            window.start_batch(standin=threshold)
        else:
            window.start_segmentation("exvivo", standin=threshold)
        wait_until(lambda: not window.busy, timeout=30)
        return window.segment_results["exvivo", 1]

    first = run(1000)
    assert first["source"] == "cellpose" and first["count"] > 0
    assert first["signature"][-1] == first["model_identity"]
    assert run(5000)["source"] == "cache"
    stamp = weights.stat()
    weights.write_bytes(b"weights-B")
    os.utime(weights, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1_000_000_000))
    window._refresh_segmentation()
    assert "Settings changed" in window.viewers["exvivo"].mask_info.text()
    fresh = run(5000)
    assert fresh["source"] == "cellpose" and fresh["count"] == 0
    assert fresh["model_identity"] != first["model_identity"]
    assert "Settings changed" not in window.viewers["exvivo"].mask_info.text()
    if batch:
        assert len(window.segment_results) == 3
        assert all(record["model_identity"] == fresh["model_identity"]
                   for record in window.segment_results.values())


def test_process_cache_overlay_and_plane_identity(window, wait_until, tmp_path):
    _, images = load(window, wait_until, tmp_path)
    ticks = []
    window.start_segmentation("exvivo", standin=1000)
    QTimer.singleShot(0, lambda: ticks.append(True))
    wait_until(lambda: bool(ticks))
    window.set_plane("exvivo", 2)
    wait_until(lambda: not window.busy, timeout=30)
    assert ("exvivo", 1) in window.segment_results
    viewer = window.viewers["exvivo"]
    assert viewer._mask is None  # Completed plane 1 is not displayed over plane 2.
    window.set_plane("exvivo", 1)
    record = window.segment_results["exvivo", 1]
    assert record["source"] == "cellpose"
    assert "Detected: 2" in viewer.mask_info.text()
    np.testing.assert_array_equal(record["masks"] > 0, images[0] > 1000)
    np.testing.assert_array_equal(viewer.mask_item.image[..., 3] > 0, mask_boundaries(record["masks"]))
    viewer.masks_on.setChecked(True)
    viewer.outlines_on.setChecked(False)
    np.testing.assert_array_equal(viewer.mask_item.image[..., 3] > 0, images[0] > 1000)
    np.testing.assert_array_equal(viewer.image.image, images[0])
    window.start_segmentation("exvivo", standin=1000)
    wait_until(lambda: not window.busy, timeout=30)
    assert window.segment_results["exvivo", 1]["source"] == "cache"
    assert "Source: Cached" in viewer.mask_info.text()
    window.seg_panel.diameter_checks["exvivo"].setChecked(True)
    window.seg_panel.recipes["exvivo"][1].setValue(21)
    assert "Settings changed" in viewer.mask_info.text()
    assert not {"torch", "cellpose"}.intersection(sys.modules)


def test_normalization_reaches_worker_and_restoring_defaults_reuses_mask(window, wait_until, tmp_path, monkeypatch):
    from test_batch_segmentation import wrapper

    load(window, wait_until, tmp_path)
    def segment(threshold):
        window.start_segmentation("exvivo", standin=threshold)
        wait_until(lambda: not window.busy, timeout=30)
        return window.segment_results["exvivo", 1]

    baseline = segment(1000)
    assert baseline["source"] == "cellpose" and baseline["count"] == 2
    low, high, local, size = window.seg_panel.normalize_controls["exvivo"]
    low.setValue(2)
    high.setValue(97)
    local.setChecked(True)
    size.setValue(120)
    assert "Settings changed" in window.viewers["exvivo"].mask_info.text()
    wrapper(tmp_path, monkeypatch, """
original_eval = seg_worker._Standin.eval
def check_normalization(self, image, **kwargs):
    assert kwargs['normalize']['percentile'] == [2, 97]
    assert kwargs['normalize']['tile_norm_blocksize'] == 120
    return original_eval(self, image, **kwargs)
seg_worker._Standin.eval = check_normalization
""")
    changed = segment(5000)
    assert changed["source"] == "cellpose" and changed["count"] == 0
    low.setValue(1)
    high.setValue(99)
    local.setChecked(False)
    restored = segment(5000)
    assert restored["source"] == "cache"
    np.testing.assert_array_equal(restored["masks"], baseline["masks"])


def test_replacement_during_segmentation_discards_old_result(window, wait_until, tmp_path, monkeypatch):
    _, images = load(window, wait_until, tmp_path)
    old = window.loaded["exvivo"]
    slow = tmp_path / "slow.py"
    slow.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    monkeypatch.setattr("trufact_desktop.seg_process.worker_entry", lambda: slow)
    window.start_segmentation("exvivo", standin=1000)
    wait_until(lambda: window.segmenter.process.state().name == "Running")
    replacement = tmp_path / "replacement.tif"
    tifffile.imwrite(replacement, images + 1, photometric="minisblack", metadata={"axes": "ZYX"})
    window.load_path("exvivo", replacement)
    wait_until(lambda: not window.busy, timeout=30)
    assert window.loaded["exvivo"] is not old
    assert window.segmenter.cancelled
    assert window.segmenter.process.state().name == "NotRunning"
    assert not window.segment_results
    assert window.viewers["exvivo"]._mask is None
    assert window.seg_panel.messages["exvivo"].text() == "Ready to segment current plane."
    assert "Cancelled" not in window.seg_panel.messages["exvivo"].toolTip()
    assert "previous image" in window.statusBar().currentMessage()


def test_cache_disabled_and_empty_masks_are_valid(window, wait_until, tmp_path):
    load(window, wait_until, tmp_path)
    window.seg_panel.use_cache.setChecked(False)
    window.start_segmentation("exvivo", standin=5000)
    wait_until(lambda: not window.busy, timeout=30)
    assert "Detected: 0" in window.viewers["exvivo"].mask_info.text()
    assert not window.segmenter.cache.root.exists()
    assert window.segmenter.temp is None
    assert window.segment_results["exvivo", 1]["source"] == "cellpose"


def test_stop_and_worker_failure_preserve_previous_mask(window, wait_until, tmp_path, monkeypatch):
    load(window, wait_until, tmp_path)
    window.start_segmentation("exvivo", standin=1000)
    wait_until(lambda: not window.busy, timeout=30)
    previous = window.segment_results["exvivo", 1]
    slow = tmp_path / "slow.py"
    slow.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    monkeypatch.setattr("trufact_desktop.seg_process.worker_entry", lambda: slow)
    window.start_segmentation("exvivo", standin=1000)
    window.stop_action.trigger()
    wait_until(lambda: not window.busy)
    assert window.segment_results["exvivo", 1] is previous
    assert "Cancelled" in window.seg_panel.messages["exvivo"].text()
    slow.write_text("raise RuntimeError('deliberate worker failure')\n", encoding="utf-8")
    window.start_segmentation("exvivo", standin=1000)
    wait_until(lambda: not window.busy)
    assert "deliberate worker failure" in window.seg_panel.messages["exvivo"].text()
    assert window.segment_results["exvivo", 1] is previous


@pytest.mark.parametrize("recovery", ["replacement", "retry", "batch_retry"])
def test_success_clears_previous_segmentation_error_tooltip(window, wait_until, tmp_path, monkeypatch, recovery):
    _, images = load(window, wait_until, tmp_path)
    previous = window.loaded["exvivo"]
    if recovery == "batch_retry":
        # Both inputs must already be loaded: loading the other image after
        # failure would refresh away the stale text before the batch retry.
        window.load_path("invivo", previous.path)
        wait_until(lambda: not window.busy)
    failing = tmp_path / "failure.py"
    failing.write_text("raise RuntimeError('previous segmentation failed')\n", encoding="utf-8")
    with monkeypatch.context() as patch:
        patch.setattr("trufact_desktop.seg_process.worker_entry", lambda: failing)
        window.start_segmentation("exvivo", standin=1000)
        wait_until(lambda: not window.busy)
    label = window.seg_panel.messages["exvivo"]
    assert "previous segmentation failed" in label.text()
    error = label.toolTip()
    assert "previous segmentation failed" in error

    if recovery == "replacement":
        broken = tmp_path / "broken.tif"
        broken.write_bytes(b"not a TIFF")
        window.load_path("exvivo", broken)
        wait_until(lambda: not window.busy)
        assert window.loaded["exvivo"] is previous
        assert label.toolTip() == error  # A failed replacement keeps the old image.
        replacement = tmp_path / "replacement.tif"
        tifffile.imwrite(replacement, images + 1, photometric="minisblack", metadata={"axes": "ZYX"})
        window.load_path("exvivo", replacement)
        wait_until(lambda: not window.busy)
        assert window.loaded["exvivo"] is not previous
        assert label.text() == "Ready to segment current plane."
    elif recovery == "retry":
        window.start_segmentation("exvivo", standin=1000)
        wait_until(lambda: not window.busy, timeout=30)
        assert "completed" in label.text()
        assert window.segment_results["exvivo", 1]["count"] == 2
    else:
        window.start_batch(standin=1000)
        wait_until(lambda: not window.busy, timeout=30)
        assert window.last_batch["completed"] == 3
        assert window.segment_results["exvivo", 1]["count"] == 2
        assert "Plane 1 completed." in label.text()
        assert "Cells: 2" in label.text()
    assert "previous segmentation failed" not in label.text()
    assert label.toolTip() == ""


def test_close_stops_worker_and_missing_python_is_actionable(window, wait_until, tmp_path, monkeypatch):
    load(window, wait_until, tmp_path)
    window.seg_panel.python.setText(str(tmp_path / "missing.exe"))
    window.check_environment()
    assert "Choose an existing Python" in window.seg_panel.environment_info.text()
    window.seg_panel.python.setText(sys.executable)
    slow = tmp_path / "slow.py"
    slow.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    monkeypatch.setattr("trufact_desktop.seg_process.worker_entry", lambda: slow)
    window.check_environment()
    window.close()
    wait_until(lambda: not window.busy and not window.isVisible())
    assert not window.segmenter.running
