"""Actual external mask loading, mapping, preview and pipeline reuse."""
from pathlib import Path
import sys
import zipfile
import numpy as np
import pytest
from test_alignment import prepare
from test_batch_segmentation import inputs
from trufact_desktop.mask_state import is_imported


def load_masks(window, wait_until, role, paths, mode="stack", plane=None):
    assert window.mask_inputs.import_files(role, paths, mode, plane=plane)
    wait_until(lambda: not window.busy, timeout=30)
    return window.mask_inputs.panels[role].message.text()


def mask(path, value=1, shape=(32, 40)):
    arr = np.zeros(shape, np.int32)
    arr[3:12, 4:13] = value
    np.save(path, dict(masks=arr))
    return arr


def imported_fixture(window, wait_until, tmp_path):
    case = prepare(window, wait_until, tmp_path)
    window.segment_results.clear()
    assert "Imported" in load_masks(window, wait_until, "invivo", [case["in_mask"]], "current")
    volume = tmp_path / "whole_stack.npy"
    np.save(volume, np.stack([np.load(p) for p in case["ex_masks"]]))
    assert "Imported" in load_masks(window, wait_until, "exvivo", [volume])
    return case


def test_numbered_partial_masks_follow_image_order_and_preview(window, wait_until, tmp_path):
    inputs(window, wait_until, tmp_path, many=True)
    a, b = tmp_path / "z003_cells.npy", tmp_path / "cells_z001_seg.npy"
    m3, m1 = mask(a, 33), mask(b, 11)
    text = load_masks(window, wait_until, "exvivo", [a, b])
    assert "2 plane(s)" in text
    assert ("exvivo", 2) not in window.segment_results
    for plane, expected in ((1, m1), (3, m3)):
        window.set_plane("exvivo", plane)
        np.testing.assert_array_equal(window.viewers["exvivo"]._mask, expected)
        rec = window.segment_results["exvivo", plane]
        assert rec["count"] == 1 and len(rec["mask_sha256"]) == 64
        assert rec["mask_plane"] == 1
        assert is_imported(rec, window.loaded["exvivo"])
    window.set_plane("exvivo", 2)
    assert window.viewers["exvivo"]._mask is None
    assert "2/3" in window.mask_inputs.panels["exvivo"].summary.text()


def test_explicit_current_plane_does_not_follow_later_navigation(window, wait_until, tmp_path):
    inputs(window, wait_until, tmp_path)
    source = tmp_path / "any_name.npy"
    expected = mask(source)
    window.set_plane("exvivo", 2)
    assert window.mask_inputs.import_files("exvivo", [source], "current")
    window.set_plane("exvivo", 3)
    wait_until(lambda: not window.busy)
    assert set(window.segment_results) == {("exvivo", 2)}
    window.set_plane("exvivo", 2)
    np.testing.assert_array_equal(window.viewers["exvivo"]._mask, expected)


@pytest.mark.parametrize("failure", ["shape", "duplicate", "number", "volume", "corrupt"])
def test_rejected_batch_preserves_previous_masks(window, wait_until, tmp_path, failure):
    inputs(window, wait_until, tmp_path)
    good = tmp_path / "z001_good.npy"
    mask(good)
    load_masks(window, wait_until, "exvivo", [good])
    previous = window.segment_results["exvivo", 1]
    bad = tmp_path / "bad_z002.npy"
    if failure == "shape":
        mask(bad, shape=(31, 40))
    elif failure == "duplicate":
        bad = tmp_path / "other_z001.npy"
        mask(bad)
    elif failure == "number":
        bad = tmp_path / "unknown.npy"
        mask(bad)
    elif failure == "volume":
        np.save(bad, np.zeros((2, 32, 40), np.int32))
    else:
        bad.write_bytes(b"not a mask")
    text = load_masks(window, wait_until, "exvivo", [bad] if failure == "volume" else [good, bad])
    assert "Could not import" in text
    assert window.segment_results == {("exvivo", 1): previous}
    assert window.run_action.isEnabled()


def test_roi_zip_uses_shared_reader_without_gui_scientific_imports(window, wait_until, tmp_path):
    roifile = pytest.importorskip("roifile")
    inputs(window, wait_until, tmp_path)
    source = tmp_path / "cells.zip"
    roi = roifile.ImagejRoi.frompoints(np.array([[3, 4], [10, 4], [10, 12], [3, 12]]))
    with zipfile.ZipFile(source, "w") as zf:
        zf.writestr("cell.roi", roi.tobytes())
    assert "Imported" in load_masks(window, wait_until, "invivo", [source], "current")
    rec = window.segment_results["invivo", 1]
    assert rec["count"] == 1 and rec["masks"][8, 6] == 1
    assert not {"cellpose", "torch", "somaprint", "skimage"}.intersection(sys.modules)


@pytest.mark.parametrize("entry", ["pipeline", "analysis", "alignment"])
def test_all_imported_skip_models_and_cellpose_but_export_provenance(window, wait_until, tmp_path, monkeypatch, entry):
    imported_fixture(window, wait_until, tmp_path)
    for role in ("invivo", "exvivo"):
        window.seg_panel.recipes[role][0].setText(str(tmp_path / "missing-weights.pt"))
        window.seg_panel.diameter_checks[role].setChecked(True)
        window.seg_panel.recipes[role][1].setValue(40)
        window.seg_panel.normalize_controls[role][2].setChecked(True)
    old_masks = {key: rec["masks"] for key, rec in window.segment_results.items()}
    def forbidden(*args, **kwargs):
        raise AssertionError("Imported masks must not request model files or Cellpose.")
    monkeypatch.setattr(window.segmenter, "segment_many", forbidden)
    monkeypatch.setattr("trufact_desktop.model_check.model_identity", forbidden)
    assert "Settings changed" not in window.viewers["invivo"].mask_info.text()
    window.start_batch()
    assert not window.busy and "no segmentation needed" in window.seg_panel.batch_message.text()
    if entry == "pipeline":
        window.run_action.trigger()
    else:
        window.aligner.start(analysis=entry == "analysis")
    wait_until(lambda: not window.busy, timeout=90)
    assert not window.aligner.last_run.get("error"), window.aligner.last_run
    assert window.aligner.records[1]["final_verify"] >= 50
    if entry != "alignment":
        assert window.aligner.records[1]["sp_n_final"] == 65
    for key, arr in old_masks.items():
        assert window.segment_results[key]["masks"] is arr
    exported = window.aligner.export_payload
    assert len(exported["masks"]) == 4
    assert all(r["source"] == "masks" and r["mask_file"] and r["mask_sha256"]
               and r["model_identity"] is None for r in exported["masks"])


def test_partial_import_segments_only_missing_and_preserves_manual_masks(window, wait_until, tmp_path):
    case = prepare(window, wait_until, tmp_path)
    window.segment_results.clear()
    load_masks(window, wait_until, "invivo", [case["in_mask"]], "current")
    load_masks(window, wait_until, "exvivo", [case["ex_masks"][2]], "current", plane=3)
    original = window.segment_results["exvivo", 3]
    window.seg_panel.recipes["invivo"][0].setText(str(tmp_path / "missing.pt"))
    window.pipeline_flow.start(standin=1000)
    wait_until(lambda: not window.busy, timeout=90)
    result = window.pipeline_flow.last_result
    assert not result["error"], result
    assert result["reused"] == 2 and result["segmentation"]["completed"] == 2
    assert window.segment_results["exvivo", 3] is original
    assert window.aligner.records[3]["sp_n_final"] == 65
    window.set_plane("exvivo", 3)
    window.start_segmentation("exvivo", standin=1000)
    assert not window.busy and window.segment_results["exvivo", 3] is original


def test_import_removal_marks_old_results_and_requires_new_masks(window, wait_until, tmp_path):
    imported_fixture(window, wait_until, tmp_path)
    window.run_action.trigger()
    wait_until(lambda: not window.busy, timeout=90)
    previous_export = window.aligner.export_payload
    window.mask_inputs.remove("exvivo", [1])
    assert ("exvivo", 1) not in window.segment_results
    assert "changed" in window.aligner.view.notice.text()
    assert window.aligner.export_payload is previous_export
    window.aligner.start(analysis=True)
    wait_until(lambda: not window.busy)
    assert "Segment exvivo plane 1 first" in window.aligner.panel.message.text()


def test_assignment_table_lists_missing_and_removes_only_imported(window, wait_until, tmp_path):
    inputs(window, wait_until, tmp_path)
    path = tmp_path / "z002.npy"
    mask(path)
    load_masks(window, wait_until, "exvivo", [path])
    dialog = window.mask_inputs.show_assignments("exvivo")
    dialog.timer.stop()
    assert [dialog.table.item(i, 2).text() for i in range(3)] == [
        "Use cache / Cellpose", "Imported", "Use cache / Cellpose"]
    dialog.table.selectRow(1)
    dialog.clear_selected()
    assert ("exvivo", 2) in window.segment_results  # staged, not yet applied
    dialog.apply()
    assert not window.segment_results



@pytest.mark.parametrize("action", ["stop", "close", "replace"])
def test_cancel_or_replace_during_import_preserves_ownership(window, wait_until, tmp_path, monkeypatch, action):
    invivo, _ = inputs(window, wait_until, tmp_path)
    source = tmp_path / "mask.npy"
    mask(source)
    script = tmp_path / "slow_reader.py"
    ready = tmp_path / "reader_ready"
    script.write_text(f"from pathlib import Path\nimport time\nPath({str(ready)!r}).touch()\ntime.sleep(60)\n")
    monkeypatch.setattr("trufact_desktop.mask_inputs.worker_entry", lambda: script)
    window.mask_inputs.import_files("invivo", [source], "current")
    wait_until(ready.exists)
    assert window.stop_action.isEnabled() and not window.run_action.isEnabled()
    if action == "close":
        window.close()
    elif action == "replace":
        window.load_path("invivo", invivo)
        window.stop_tasks()
    else:
        window.stop_tasks()
    wait_until(lambda: not window.busy)
    assert not window.segment_results and window.mask_inputs.thread is None
    if action == "close":
        assert not window.isVisible()


def test_invivo_volume_tracks_selected_plane_and_reloading_clears_import(window, wait_until, tmp_path):
    import tifffile
    invivo, exvivo = inputs(window, wait_until, tmp_path)
    window.load_path("invivo", exvivo)
    wait_until(lambda: not window.busy)
    path = tmp_path / "volume.npy"
    volume = np.zeros((3, 32, 40), np.int32)
    for i in range(3):
        volume[i, 3+i:8+i, 5:10] = i + 1
    np.save(path, dict(masks=volume))
    assert "Imported" in load_masks(window, wait_until, "invivo", [path], "stack")
    window.set_plane("invivo", 2)
    np.testing.assert_array_equal(window.viewers["invivo"]._mask, volume[1])
    assert window.segment_results["invivo", 2]["mask_plane"] == 2
    snap = window.aligner.capture(analysis=True)
    assert snap["in_plane"] == 2 and "invivo" not in snap["model_roles"]
    window.load_path("invivo", invivo)
    wait_until(lambda: not window.busy)
    assert all(role != "invivo" for role, plane in window.segment_results)
    assert window.viewers["invivo"]._mask is None
