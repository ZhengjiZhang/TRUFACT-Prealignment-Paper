"""Trace actual exported identities through filtering, mirroring and ZIP rasterization."""
import csv
import numpy as np
from PyQt6.QtCore import Qt
from roifile import ImagejRoi, roiwrite

from test_alignment import prepare
from trufact_desktop.export_data import cell_pair_rows
from trufact_desktop.export_dialog import ExportDialog


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def square(cx, cy, radius, name):
    return ImagejRoi.frompoints(np.array([
        [cx-radius, cy-radius], [cx+radius, cy-radius],
        [cx+radius, cy+radius], [cx-radius, cy+radius]]), name=name)


def test_pair_exports_trace_to_native_cells(window, wait_until, tmp_path, monkeypatch):
    case = prepare(window, wait_until, tmp_path)
    original = np.load(case["in_mask"])
    invivo = np.where(original > 0, original * 10 + 7, 0)
    invivo[3, 3] = 21  # between the first two valid labels, below area threshold
    in_path = tmp_path / "input_labels.npy"
    np.save(in_path, invivo)
    ex = np.load(case["ex_masks"][0])
    rois = [square(5, 5, 1, "small-excluded")]
    for label in range(int(ex.max()), 0, -1):
        cy, cx = np.argwhere(ex == label).mean(axis=0).astype(int)
        rois.append(square(cx, cy, 2, f"EX-{label:03}"))
    ex_path = tmp_path / "source_rois.zip"
    roiwrite(ex_path, rois)
    for role, path in (("invivo", in_path), ("exvivo", ex_path)):
        assert window.mask_inputs.import_files(role, [str(path)], mode="current", plane=1)
        wait_until(lambda: not window.busy)
        assert window.segment_results[role, 1]["mask_file"] == str(path)
    window.run_action.trigger()
    wait_until(lambda: not window.busy, timeout=90)
    ctrl = window.aligner
    payload = ctrl.export_payload
    assert payload and payload["completion"]["sp_completed"] == 2
    dialog = ExportDialog(payload, window.seg_panel.settings, window)
    dialog.folder.setText(str(tmp_path))
    dialog.name.setText("example")
    dialog.export.click()
    wait_until(lambda: not dialog.running)
    assert len(dialog.saved_paths) == 3, dialog.message.text()
    rows = read_rows(tmp_path / "example_cell_pairs.csv")
    assert len(rows) == 130
    plane1 = [r for r in rows if r["exvivo_plane"] == "1"]
    assert len(plane1) == 65
    assert {r["exvivo_plane"] for r in rows} == {"1", "3"}
    assert all(r["exvivo_roi_label"] == "" for r in rows if r["exvivo_plane"] == "3")
    for row in rows:
        ix, iy = (float(row[f"invivo_{d}_px"]) for d in "xy")
        label = int(row["invivo_mask_label"])
        assert label == int(row["invivo_roi_label"]) == invivo[int(iy), int(ix)]
        np.testing.assert_array_equal(np.argwhere(invivo == label).mean(axis=0), [iy, ix])
        identity = (label - 7) // 10
        ex_original = ex if row["exvivo_plane"] == "1" else np.load(case["ex_masks"][2])
        x, y = (float(row[f"exvivo_{d}_px"]) for d in "xy")
        np.testing.assert_array_equal(np.argwhere(ex_original == identity).mean(axis=0), [y, x])
        if row["exvivo_plane"] == "1":
            assert row["exvivo_roi_label"] == f"EX-{identity:03}"
            assert int(row["exvivo_mask_label"]) == 67 - identity
        assert row["pair_type"] == "final" and row["score"]
    window.set_plane("exvivo", 1)
    details = ctrl.cells.pair_details
    ctrl.cells.detail_tabs.setCurrentWidget(details)
    details.table.sortItems(0, Qt.SortOrder.DescendingOrder)
    single = tmp_path / "plane_001_final_cell_pairs.csv"
    monkeypatch.setattr("trufact_desktop.pair_table.QFileDialog.getSaveFileName",
                        lambda *args: (str(single), "CSV (*.csv)"))
    assert details.save_csv.isEnabled()
    details.save_csv.click()
    assert read_rows(single) == list(reversed(plane1))
    dialog.close()


def test_candidate_rows_never_enter_final_report():
    soma = dict(candidate_id1=[1], candidate_id2=[3], candidate_iteration=4,
                candidate_pairs=[dict(score=8., exvivo_roi_label="EX-17")])
    rec = dict(sp_status="failed", soma=soma)
    assert list(cell_pair_rows(rec)) == []
    row, = cell_pair_rows(rec, candidate=True)
    assert (row["pair_type"], row["candidate_iteration"], row["invivo_cell_id"],
            row["exvivo_cell_id"], row["exvivo_roi_label"]) == ("candidate", 4, 2, 4, "EX-17")
