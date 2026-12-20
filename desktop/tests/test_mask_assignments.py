"""Batch pool, explicit mapping and atomic Apply through real isolated readers."""
import sys
import zipfile
from pathlib import Path
import numpy as np
import pytest
from test_batch_segmentation import inputs
from test_mask_inputs import mask, load_masks
from test_alignment import prepare
from trufact_desktop.mask_mapping import entry_key, suggest


def idle(dialog, wait_until):
    wait_until(lambda: not dialog.reading and not dialog.timer.isActive(), timeout=40)


def open_files(window, wait_until, role, paths):
    dialog = window.mask_inputs.open_editor(role, paths)
    idle(dialog, wait_until)
    return dialog


def choose(dialog, plane, path, source_plane=1):
    key = (str(Path(path).resolve()), source_plane)
    combo = dialog.table.cellWidget(plane - 1, 1)
    combo.setCurrentIndex(next(i for i in range(combo.count()) if combo.itemData(i) == key))
    assert dialog.choices[plane] == key


def apply(dialog, window, wait_until):
    dialog.apply()
    wait_until(lambda: window.mask_inputs.editor is None, timeout=40)
    assert not window.busy


def test_multiselect_auto_name_order_and_preview_before_apply(window, wait_until, tmp_path, monkeypatch):
    inputs(window, wait_until, tmp_path, many=True)
    a, b = tmp_path / "slice10_seg.npy", tmp_path / "slice1_masks.npy"
    m3, m1 = mask(a, 3), mask(b, 1)
    monkeypatch.setattr("trufact_desktop.mask_inputs.QFileDialog.getOpenFileNames",
                        lambda *args: ([str(a), str(b)], ""))
    window.mask_inputs.choose("exvivo")
    dialog = window.mask_inputs.editor
    idle(dialog, wait_until)
    assert dialog.choices[1] == (str(b), 1) and dialog.choices[3] == (str(a), 1)
    assert dialog.choices[2] is None
    assert not window.segment_results
    np.testing.assert_array_equal(dialog.preview._mask, m1)
    assert dialog.table.item(0, 3).text() == "1"
    apply(dialog, window, wait_until)
    assert set(window.segment_results) == {("exvivo", 1), ("exvivo", 3)}
    np.testing.assert_array_equal(window.segment_results["exvivo", 3]["masks"], m3)


def test_long_image_name_keeps_mask_and_status_columns_readable(window, wait_until, tmp_path):
    inputs(window, wait_until, tmp_path)
    dialog = window.mask_inputs.open_editor("exvivo")
    long_name = "plane_" + "very_long_" * 30 + ".tif"
    dialog.table.item(0, 0).setText("1 " + long_name)
    dialog.resize(900, 650)
    header = dialog.table.horizontalHeader()
    assert header.sectionSize(0) == 210
    assert header.sectionSize(1) >= 120
    assert header.sectionSize(2) >= 100
    assert dialog.table.item(0, 0).toolTip()
    dialog.reject()


def test_multiple_adds_manual_mapping_duplicates_and_cancel(window, wait_until, tmp_path):
    inputs(window, wait_until, tmp_path)
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    a, b = a / "cells.npy", b / "cells.npy"
    mask(a, 11); mask(b, 22)
    dialog = open_files(window, wait_until, "exvivo", [a])
    assert dialog.unassigned.count() == 1
    choose(dialog, 2, a)
    idle(dialog, wait_until)
    dialog.add_files([b])
    idle(dialog, wait_until)
    assert dialog.choices[2] == (str(a), 1)
    assert str(a.parent) in dialog.label((str(a), 1))
    choose(dialog, 3, a)
    assert not dialog.apply_button.isEnabled()
    assert len(dialog.errors()) == 2
    choose(dialog, 3, b)
    idle(dialog, wait_until)
    np.testing.assert_array_equal(dialog.preview._mask, np.load(b, allow_pickle=True).item()["masks"])
    assert dialog.apply_button.isEnabled()
    dialog.reject()
    wait_until(lambda: window.mask_inputs.editor is None)
    assert not window.segment_results


def test_conflicting_names_numbers_remain_unassigned(window, wait_until, tmp_path):
    inputs(window, wait_until, tmp_path)
    paths = [tmp_path / name for name in ("one_z002.npy", "two_z002.npy", "z004.npy", "z001_z003.npy")]
    for path in paths:
        mask(path)
    dialog = open_files(window, wait_until, "exvivo", paths)
    assert all(key is None for key in dialog.choices.values())
    assert dialog.unassigned.count() == 4
    assert "Multiple masks" in dialog.reasons[str(paths[0]), 1]
    # A filename and its z-token suggesting different image positions cannot be guessed.
    class Loaded:
        stack = [None, None]
        def plane_path(self, i):
            return [Path("z002.tif"), Path("other.tif")][i]
    entry = dict(path="z002_seg.npy", mask_plane=1, volume=False)
    proposed, reasons = suggest({entry_key(entry): entry}, Loaded())
    assert not proposed and "Conflicting" in reasons[entry_key(entry)]
    dialog.reject()


@pytest.mark.parametrize("bad", ["shape", "corrupt", "volume"])
def test_invalid_new_masks_preserve_original(window, wait_until, tmp_path, bad):
    inputs(window, wait_until, tmp_path)
    previous = tmp_path / "z001.npy"
    mask(previous)
    load_masks(window, wait_until, "exvivo", [previous])
    original = window.segment_results["exvivo", 1]
    new = tmp_path / "new_z002.npy"
    if bad == "shape":
        mask(new, shape=(20, 20))
    elif bad == "volume":
        np.save(new, np.zeros((2, 32, 40), np.int32))
    else:
        new.write_bytes(b"bad")
    dialog = open_files(window, wait_until, "exvivo", [new])
    if bad == "shape":
        assert "size mismatch" in dialog.errors()[2]
        assert not dialog.apply_button.isEnabled()
    else:
        assert len(dialog.entries) == 1 and "Files added" not in dialog.message.text()
    assert window.segment_results == {("exvivo", 1): original}
    dialog.reject()


def test_changed_file_rejected_atomically_then_readd_recovers(window, wait_until, tmp_path):
    inputs(window, wait_until, tmp_path)
    old, new = tmp_path / "z001.npy", tmp_path / "z002.npy"
    mask(old); mask(new, 2)
    load_masks(window, wait_until, "exvivo", [old])
    original = window.segment_results["exvivo", 1]
    dialog = open_files(window, wait_until, "exvivo", [new])
    dialog.table.selectRow(0)
    dialog.clear_selected()
    idle(dialog, wait_until)
    mask(new, 22)  # content changed after catalog
    dialog.apply()
    wait_until(lambda: not dialog.reading, timeout=30)
    assert "file changed" in dialog.message.text()
    assert dialog.table.isEnabled() and dialog.apply_button.isEnabled()
    assert window.segment_results == {("exvivo", 1): original}
    dialog.add_files([new])
    idle(dialog, wait_until)
    apply(dialog, window, wait_until)
    assert set(window.segment_results) == {("exvivo", 2)}
    assert window.segment_results["exvivo", 2]["masks"].max() == 22
    # Same path and same target, but newly added content must refresh the preview and record.
    mask(new, 33)
    dialog = open_files(window, wait_until, "exvivo", [new])
    dialog.table.selectRow(1)
    idle(dialog, wait_until)
    assert dialog.preview._mask.max() == 33
    apply(dialog, window, wait_until)
    assert window.segment_results["exvivo", 2]["masks"].max() == 33


def test_volume_slices_can_be_reassigned_with_source_provenance(window, wait_until, tmp_path):
    inputs(window, wait_until, tmp_path)
    volume = np.zeros((3, 32, 40), np.int32)
    for i in range(3):
        volume[i, 5:10, 5:10] = i + 1
    path = tmp_path / "all.npy"
    np.save(path, dict(masks=volume))
    dialog = open_files(window, wait_until, "exvivo", [path])
    assert all(dialog.choices[p] == (str(path), p) for p in (1, 2, 3))
    choose(dialog, 1, path, 3)
    choose(dialog, 3, path, 1)
    idle(dialog, wait_until)
    apply(dialog, window, wait_until)
    assert window.segment_results["exvivo", 1]["mask_plane"] == 3
    np.testing.assert_array_equal(window.segment_results["exvivo", 1]["masks"], volume[2])


def test_roi_manual_mapping_preview_and_apply(window, wait_until, tmp_path):
    roifile = pytest.importorskip("roifile")
    inputs(window, wait_until, tmp_path)
    path = tmp_path / "manual.zip"
    roi = roifile.ImagejRoi.frompoints(np.array([[3, 4], [10, 4], [10, 12], [3, 12]]))
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("cell.roi", roi.tobytes())
    dialog = open_files(window, wait_until, "exvivo", [path])
    choose(dialog, 2, path)
    idle(dialog, wait_until)
    assert dialog.preview._mask[8, 6] == 1
    apply(dialog, window, wait_until)
    assert window.segment_results["exvivo", 2]["count"] == 1
    assert not {"torch", "cellpose", "somaprint", "skimage"}.intersection(sys.modules)


@pytest.mark.parametrize("action", ["cancel", "stop", "close", "replace"])
def test_pending_reads_cancel_safely(window, wait_until, tmp_path, monkeypatch, action):
    invivo, _ = inputs(window, wait_until, tmp_path)
    path = tmp_path / "mask.npy"
    mask(path)
    script, ready = tmp_path / "slow.py", tmp_path / "ready"
    script.write_text(f"from pathlib import Path\nimport time\nPath({str(ready)!r}).touch()\ntime.sleep(60)\n")
    monkeypatch.setattr("trufact_desktop.mask_inputs.worker_entry", lambda: script)
    dialog = window.mask_inputs.open_editor("invivo", [path])
    wait_until(ready.exists)
    assert window.stop_action.isEnabled()
    if action == "cancel":
        dialog.reject()
    elif action == "close":
        window.close()
    elif action == "replace":
        window.load_path("invivo", invivo)
        window.mask_inputs.stop()
    else:
        dialog.stop_button.click()
    wait_until(lambda: not window.busy)
    assert not window.segment_results
    if action in ("cancel", "close"):
        wait_until(lambda: window.mask_inputs.editor is None)
    else:
        assert dialog.add_button.isEnabled()
        dialog.reject()


@pytest.mark.parametrize("partial", [False, True])
def test_assigned_masks_pipeline_reuse_and_old_export_snapshot(window, wait_until, tmp_path, monkeypatch, partial):
    case = prepare(window, wait_until, tmp_path)
    window.segment_results.clear()
    dialog = open_files(window, wait_until, "invivo", [case["in_mask"]])
    apply(dialog, window, wait_until)
    paths = case["ex_masks"][-1:] if partial else case["ex_masks"]
    dialog = open_files(window, wait_until, "exvivo", paths)
    for plane, path in zip([3] if partial else [1, 2, 3], paths):
        choose(dialog, plane, path)
    idle(dialog, wait_until)
    apply(dialog, window, wait_until)
    if not partial:
        def forbidden(*args, **kwargs):
            raise AssertionError("All assigned masks must bypass Cellpose.")
        monkeypatch.setattr(window.segmenter, "segment_many", forbidden)
    window.pipeline_flow.start(standin=1000)
    wait_until(lambda: not window.busy, timeout=90)
    result = window.pipeline_flow.last_result
    assert not result["error"], result
    assert result["reused"] == (2 if partial else 4)
    assert window.aligner.records[3]["sp_n_final"] == 65
    exported = window.aligner.export_payload
    old_record = window.segment_results["exvivo", 3]
    assert any(r["mask_file"] == old_record["mask_file"] for r in exported["masks"] if r["source"] == "masks")
    dialog = window.mask_inputs.open_editor("exvivo")
    dialog.timer.stop()
    dialog.table.selectRow(2)
    dialog.clear_selected()
    dialog.apply()
    wait_until(lambda: window.mask_inputs.editor is None)
    assert ("exvivo", 3) not in window.segment_results
    assert "changed" in window.aligner.view.notice.text()
    assert window.aligner.export_payload is exported



def test_assignment_pool_reopens_but_does_not_retain_replaced_images(window, wait_until, tmp_path):
    invivo, stack = inputs(window, wait_until, tmp_path)
    path = tmp_path / "unassigned.npy"
    mask(path)
    dialog = open_files(window, wait_until, "exvivo", [path])
    apply(dialog, window, wait_until)
    dialog = window.mask_inputs.open_editor("exvivo")
    assert dialog.unassigned.count() == 1
    dialog.reject()
    wait_until(lambda: window.mask_inputs.editor is None)
    window.load_path("exvivo", invivo)
    wait_until(lambda: not window.busy)
    assert "exvivo" not in window.mask_inputs.catalogs
    dialog = window.mask_inputs.open_editor("exvivo")
    assert not dialog.entries
    dialog.reject()
