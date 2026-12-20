"""Batch lifecycle through real worker transport, using explicit threshold stand-ins."""
from pathlib import Path
import sys
import numpy as np
import tifffile
from PIL import Image
from PyQt6.QtCore import QTimer


def inputs(window, wait_until, tmp_path, many=False):
    image = np.zeros((32, 40), np.uint16)
    image[5:12, 6:14] = 3000
    invivo = tmp_path / "in.tif"
    tifffile.imwrite(invivo, image, photometric="minisblack")
    arrays = [np.roll(image, shift, axis=0) for shift in (0, 4, 8)]
    if many:
        paths = [tmp_path / f"slice{n}.png" for n in (10, 2, 1)]
        for path, arr in zip(paths, arrays):
            Image.fromarray(arr).save(path)
        exvivo = paths
    else:
        exvivo = tmp_path / "stack.tif"
        tifffile.imwrite(exvivo, np.stack(arrays), photometric="minisblack", metadata={"axes": "ZYX"})
    window.load_path("invivo", invivo)
    window.load_path("exvivo", exvivo)
    wait_until(lambda: not window.busy)
    window.seg_panel.python.setText(sys.executable)
    return invivo, exvivo


def test_batch_range_reuses_model_and_reports_cache(window, wait_until, tmp_path):
    inputs(window, wait_until, tmp_path)
    panel = window.panels["exvivo"]
    panel.range_enabled.setChecked(True)
    panel.range_step.setValue(2)
    ticks = []
    window.start_batch(standin=1000)
    QTimer.singleShot(0, lambda: ticks.append(True))
    wait_until(lambda: bool(ticks))
    window.set_plane("exvivo", 2)
    # Changes apply to the next run, not the submitted snapshot.
    window.seg_panel.diameter_checks["exvivo"].setChecked(True)
    window.seg_panel.recipes["exvivo"][1].setValue(21)
    wait_until(lambda: not window.busy, timeout=30)
    assert window.last_batch["completed"] == 3
    assert window.last_batch["model_loads"] == 1
    assert window.segmenter.process.state().name == "NotRunning"
    assert set(window.segment_results) == {("invivo", 1), ("exvivo", 1), ("exvivo", 3)}
    assert window.viewers["exvivo"]._mask is None
    window._show_batch_plane(2)
    assert window.panels["exvivo"].plane.value() == 3
    assert "Settings changed" in window.viewers["exvivo"].mask_info.text()
    window.seg_panel.diameter_checks["exvivo"].setChecked(False)
    window.start_batch(standin=1000)
    wait_until(lambda: not window.busy, timeout=30)
    assert window.last_batch["model_loads"] == 0
    assert all(r["source"] == "cache" for r in window.segment_results.values())
    assert window.seg_panel.batch_progress.value() == window.seg_panel.batch_progress.maximum() == 3
    assert "torch" not in sys.modules


def test_multifile_order_and_replacement(window, wait_until, tmp_path):
    invivo, paths = inputs(window, wait_until, tmp_path, many=True)
    loaded = window.loaded["exvivo"]
    assert [loaded.plane_path(i).name for i in range(3)] == ["slice1.png", "slice2.png", "slice10.png"]
    assert not window.panels["exvivo"].channel.isEnabled()
    window.start_batch(standin=1000)
    wait_until(lambda: not window.busy, timeout=30)
    for plane in range(1, 4):
        window.set_plane("exvivo", plane)
        np.testing.assert_array_equal(window.viewers["exvivo"]._mask > 0, loaded.stack[plane - 1].arr > 1000)
        assert window.viewers["exvivo"].filename.text() == loaded.plane_path(plane - 1).name
    window.load_path("exvivo", [paths[0], tmp_path / "bad.png"])
    wait_until(lambda: not window.busy)
    assert window.loaded["exvivo"] is loaded
    # Multiple stacks are not silently truncated to their first plane.
    tifffile.imwrite(tmp_path / "two.tif", np.zeros((2, 20, 24)), photometric="minisblack")
    window.load_path("exvivo", [invivo, tmp_path / "two.tif"])
    wait_until(lambda: not window.busy)
    assert window.loaded["exvivo"] is loaded
    assert "one plane per file" in window.panels["exvivo"].message.text()


def wrapper(tmp_path, monkeypatch, body):
    root = Path(__file__).resolve().parents[2]
    path = tmp_path / "test_worker.py"
    path.write_text(f"import sys\nsys.path.insert(0, {str(root)!r})\n"
                    "from trufact_alignment import seg_worker\n" + body +
                    "\nraise SystemExit(seg_worker.main(sys.argv[1:]))\n", encoding="utf-8")
    monkeypatch.setattr("trufact_desktop.seg_process.worker_entry", lambda: path)


def test_cancel_keeps_completed_and_resume_uses_cache(window, wait_until, tmp_path, monkeypatch):
    inputs(window, wait_until, tmp_path)
    from trufact_desktop.seg_process import worker_entry
    entry = worker_entry()
    wrapper(tmp_path, monkeypatch, """
import time
emit = seg_worker._emit
def slow(**event):
    emit(**event)
    if event['event'] == 'done':
        time.sleep(60)
seg_worker._emit = slow
""")
    window.start_batch(standin=1000)
    wait_until(lambda: ("invivo", 1) in window.segment_results, timeout=30)
    assert window.busy  # Already viewable before the worker exits.
    first = window.segment_results["invivo", 1]["masks"].copy()
    window.stop_action.trigger()
    wait_until(lambda: not window.busy)
    assert window.last_batch["cancelled"]
    assert window.last_batch["completed"] == 1
    assert "Cancelled" in window.segment_states["exvivo", 2]
    monkeypatch.setattr("trufact_desktop.seg_process.worker_entry", lambda: entry)
    window.start_batch(standin=1000)
    wait_until(lambda: not window.busy, timeout=30)
    assert window.last_batch["completed"] == 4
    assert window.segment_results["invivo", 1]["source"] == "cache"
    np.testing.assert_array_equal(first, window.segment_results["invivo", 1]["masks"])
    assert not window.segment_states


def test_one_plane_fails_others_complete_without_cache(window, wait_until, tmp_path, monkeypatch):
    inputs(window, wait_until, tmp_path)
    wrapper(tmp_path, monkeypatch, """
from trufact_alignment import segmentation
original = segmentation.segment_array
calls = 0
def run(*args, **kwargs):
    global calls
    calls += 1
    if calls == 2:
        raise ValueError('test plane failure')
    return original(*args, **kwargs)
segmentation.segment_array = run
""")
    window.seg_panel.use_cache.setChecked(False)
    window.start_batch(standin=1000)
    wait_until(lambda: not window.busy, timeout=30)
    assert window.last_batch["completed"] == 3
    assert window.last_batch["failed"] == 1
    assert window.seg_panel.batch_progress.value() == 4
    window.set_plane("exvivo", 1)
    assert "test plane failure" in window.viewers["exvivo"].mask_info.text()
    assert "test plane failure" in window.seg_panel.messages["exvivo"].text()
    assert window.viewers["exvivo"]._mask is None
    assert ("exvivo", 3) in window.segment_results
    assert window.segmenter.temp is None
    assert not window.segmenter.cache.root.exists()


def test_batch_replaced_input_and_two_models(window, wait_until, tmp_path):
    invivo, paths = inputs(window, wait_until, tmp_path)
    window.seg_panel.recipes["exvivo"][0].setText("second-test-model")
    window.start_batch(standin=1000)
    window.load_path("exvivo", invivo)
    wait_until(lambda: not window.busy, timeout=30)
    assert window.last_batch["cancelled"]
    assert window.segmenter.process.state().name == "NotRunning"
    assert set(window.segment_results) <= {("invivo", 1)}
    assert window.viewers["exvivo"]._mask is None


def test_close_during_preparation(window, wait_until, tmp_path):
    inputs(window, wait_until, tmp_path)
    window.start_batch(standin=1000)
    window.close()
    wait_until(lambda: not window.busy and not window.isVisible())
    assert window.segmenter.preparing is None
    assert window.segmenter.temp is None


def test_cached_results_survive_model_failure(window, wait_until, tmp_path, monkeypatch):
    inputs(window, wait_until, tmp_path)
    window.start_segmentation("invivo", standin=1000)
    wait_until(lambda: not window.busy, timeout=30)
    # Only the in-vivo recipe is cached; all ex-vivo entries need a different model.
    window.seg_panel.recipes["exvivo"][0].setText("missing-model")
    wrapper(tmp_path, monkeypatch, """
def fail(*args):
    raise RuntimeError('model unavailable')
seg_worker._Standin = fail
""")
    window.start_batch(standin=1000)
    wait_until(lambda: not window.busy, timeout=30)
    assert window.last_batch["completed"] == 1
    assert window.last_batch["failed"] == 3
    assert window.segment_results["invivo", 1]["source"] == "cache"
    assert "model unavailable" in window.segment_states["exvivo", 3]


def test_multifile_channels_show_each_files_actual_selection(window, wait_until, tmp_path):
    multi = tmp_path / "plane1.tif"
    single = tmp_path / "plane2.tif"
    ordinary = tmp_path / "plane3.png"
    tifffile.imwrite(multi, np.stack([np.ones((20, 25)), np.full((20, 25), 7)]),
                     photometric="minisblack", metadata={"axes": "CYX"})
    tifffile.imwrite(single, np.ones((20, 25)), photometric="minisblack")
    Image.fromarray(np.zeros((20, 25), np.uint8)).save(ordinary)
    window.load_path("exvivo", [multi, single, ordinary])
    wait_until(lambda: not window.busy)
    assert window.panels["exvivo"].channel.maximum() == 1
    window.panels["exvivo"].channel.setValue(1)
    wait_until(lambda: not window.busy)
    assert "Channel 1" in window.viewers["exvivo"].info.text()
    assert np.all(window.viewers["exvivo"].image.image == 7)
    window.set_plane("exvivo", 2)
    assert "Channel 0" in window.viewers["exvivo"].info.text()
    window.set_plane("exvivo", 3)
    assert "Grayscale" in window.viewers["exvivo"].info.text()


def test_batch_table_is_not_clipped_by_wrapped_status(window, app):
    window.resize(1040, 720)
    window.splitter.setSizes([260, 780])
    window.settings_tabs.setCurrentIndex(1)
    window.seg_panel.selection.setText("Next run: in-vivo plane 1 + 32 ex-vivo plane(s)")
    window.seg_panel.batch_message.setText("Finished: 33/33 completed, 0 failed, 0 unprocessed.")
    window.seg_panel.batch_table.setRowCount(33)
    for _ in range(5):
        app.processEvents()
    table = window.seg_panel.batch_table
    assert table.geometry().bottom() < table.parentWidget().height()
    assert table.height() >= 130
    assert window.settings_tabs.currentWidget().widget().width() <= window.settings_tabs.currentWidget().viewport().width()
