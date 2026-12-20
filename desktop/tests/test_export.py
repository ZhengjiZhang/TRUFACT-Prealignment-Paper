"""Export contracts and actual Qt save interactions, including stopped runs."""
import csv
import json
from pathlib import Path
import pytest
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QMessageBox
from test_alignment import prepare
from trufact_desktop.export_data import freeze_export, targets, write_export, ExportError
from trufact_desktop.export_dialog import ExportDialog


def partial(window, wait_until, tmp_path, *, cancelled=True):
    prepare(window, wait_until, tmp_path)
    snapshot = window.aligner.capture(analysis=True)
    snapshot["mask_records"] = dict(window.segment_results)
    records = {
        1: dict(plane=1, ok=True, scale=1.3, theta=27., tx=0., ty=-2.,
                flip=True, final_verify=50, sp_status="done", sp_n_final=1,
                soma=dict(id1=[0], id2=[2], pairs=[dict(score=8.)])),
        2: dict(plane=2, ok=False, error="Too few cells"),
    }
    result = dict(cancelled=True) if cancelled else dict(error="Worker exited")
    return snapshot, records, freeze_export(snapshot, records, {1: 1}, result)


def test_partial_roundtrip_preserves_missing_failed_zero_and_original_settings(window, wait_until, tmp_path):
    snapshot, records, payload = partial(window, wait_until, tmp_path)
    snapshot["config"]["lock_scale"] = 99
    records[1]["soma"]["id1"][0] = 99
    paths = targets(tmp_path / "结果 with spaces", "test", ["csv", "json"])
    write_export(payload, paths)
    doc = json.loads(paths[1].read_text(encoding="utf-8"))
    assert doc["submitted_config"]["lock_scale"] == 1.3
    assert doc["planes"][0]["soma"]["id1"] == [0]
    assert doc["counts"] == dict(completed=1, failed=1, cancelled=1, not_completed=0)
    assert doc["run_status"] == "stopped" and not doc["ranking_complete"]
    assert [p["execution_status"] for p in doc["planes"]] == ["completed", "failed", "cancelled"]
    with paths[0].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["plane"] for r in rows] == ["1", "2", "3"]
    assert float(rows[0]["tx"]) == 0 and float(rows[0]["ty"]) == -2
    assert rows[1]["tx"] == rows[2]["final_verify"] == rows[2]["sp_n_final"] == ""
    assert rows[1]["error"] == "Too few cells"
    assert doc["inputs"]["invivo"]["selected_planes"][0]["plane"] == 1
    assert doc["masks"][0]["model_identity"]
    assert "masks" not in doc["masks"][0]


@pytest.mark.parametrize("name", ["../escape", r"a\b", "CON", "x:", "bad.", "trailing ", ""])
def test_result_name_cannot_leave_chosen_folder(tmp_path, name):
    with pytest.raises(ValueError):
        targets(tmp_path, name, ["json"])


def test_no_overwrite_or_truncation_on_staging_failure(tmp_path):
    a, b = targets(tmp_path, "result", ["csv", "json"])
    a.write_text("original", encoding="utf-8")
    with pytest.raises(ExportError):
        write_export(dict(planes=[]), [a, b])
    assert a.read_text() == "original" and not b.exists()
    with pytest.raises(ExportError):
        write_export(dict(planes=[], bad=object()), [a, b], overwrite=True)
    assert a.read_text() == "original" and not b.exists()
    assert not list(tmp_path.glob(".trufact-export-*"))


def test_dialog_cancel_validation_success_remember_and_open_folder(window, wait_until, tmp_path, monkeypatch):
    _, _, payload = partial(window, wait_until, tmp_path)
    settings = window.seg_panel.settings
    destination = tmp_path / "exported 结果"
    dialog = ExportDialog(payload, settings, window)
    dialog.folder.setText(str(destination))
    dialog.reject()
    assert not destination.exists() and not settings.contains("export/last_folder")
    dialog.show()
    dialog.csv.setChecked(False)
    dialog.pairs.setChecked(False)
    dialog.json.setChecked(False)
    dialog.save()
    assert "Select at least one" in dialog.message.text() and not destination.exists()
    dialog.json.setChecked(True)
    dialog.name.setText("result")
    dialog.export.click()
    dialog.reject()  # Escape/close during writing must not destroy a live thread.
    wait_until(lambda: not dialog.running)
    assert dialog.saved_paths == [destination / "result.json"]
    assert settings.value("export/last_folder") == str(destination)
    assert dialog.open_folder.isVisible()
    opened = []
    monkeypatch.setattr("trufact_desktop.export_dialog.QDesktopServices.openUrl",
                        lambda url: opened.append(url.toLocalFile()) or True)
    dialog.open_folder.click()
    assert Path(opened[0]) == destination
    next_dialog = ExportDialog(payload, settings, window)
    assert next_dialog.folder.text() == str(destination)
    next_dialog.reject()
    dialog.close()


def test_dialog_confirm_overwrite_and_failed_folder_not_remembered(window, wait_until, tmp_path, monkeypatch):
    _, _, payload = partial(window, wait_until, tmp_path)
    settings = window.seg_panel.settings
    dialog = ExportDialog(payload, settings, window)
    dialog.folder.setText(str(tmp_path))
    dialog.name.setText("exists")
    target = tmp_path / "exists.csv"
    target.write_text("original")
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.No)
    dialog.save()
    assert not dialog.running and target.read_text() == "original"
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Yes)
    dialog.save()
    wait_until(lambda: not dialog.running)
    assert len(dialog.saved_paths) == 3 and target.read_text(encoding="utf-8-sig").startswith("rank,")
    bad = ExportDialog(payload, settings, window)
    bad.folder.setText(str(target))  # An existing file cannot contain result files.
    bad.save()
    wait_until(lambda: not bad.running)
    assert "Export failed" in bad.message.text()
    assert settings.value("export/last_folder") == str(tmp_path)
    bad.close()
    dialog.close()


def test_actual_pipeline_export_snapshot_sorted_view_and_rejected_preflight(window, wait_until, tmp_path, monkeypatch):
    prepare(window, wait_until, tmp_path)
    assert not window.export_action.isEnabled()
    window.run_action.trigger()
    assert not window.export_action.isEnabled()
    wait_until(lambda: not window.busy, timeout=90)
    assert window.export_action.isEnabled()
    payload = window.aligner.export_payload
    assert payload["counts"]["completed"] == 2 and payload["counts"]["failed"] == 1
    assert payload["pipeline_config"]["lock_scale"] == 1.3
    assert payload["pipeline_config"]["rule"]["method"] == "somaprint"
    assert len(payload["planes"][0]["soma"]["id1"]) == 65
    assert payload["planes"][0]["tx"] == window.aligner.records[1]["tx"]
    original = json.dumps(payload)
    window.aligner.panel.lock_scale.setValue(2.4)
    window.aligner.view.sort_order.setCurrentIndex(1)
    window.set_plane("exvivo", 3)
    assert json.dumps(window.aligner.export_payload) == original
    # Failed preflight must not attach its error to an earlier completed run.
    window.aligner._models_checked(window.aligner.result_snapshot, "Failed model check", False)
    assert window.aligner.last_run["error"] == "Failed model check"
    assert json.dumps(window.aligner.export_payload) == original
    opened = []
    def inspect():
        dialog = window.findChild(ExportDialog)
        assert dialog is not None and dialog.payload is payload
        opened.append(True)
        dialog.reject()
    QTimer.singleShot(0, inspect)
    window.export_action.trigger()
    assert opened
    window.aligner.inputs_changed()
    window.aligner.refresh()
    assert window.aligner.export_payload is None and not window.export_action.isEnabled()


def test_worker_failure_marks_unfinished_separately(window, wait_until, tmp_path):
    _, _, payload = partial(window, wait_until, tmp_path, cancelled=False)
    assert payload["run_status"] == "failed"
    assert payload["planes"][2]["execution_status"] == "not_completed"
    assert payload["planes"][2]["ok"] is None


@pytest.mark.parametrize("cancelled", [True, False])
def test_unreceived_planes_keep_status_and_reason_in_every_result_view(
        window, wait_until, tmp_path, cancelled):
    snapshot, _, _ = partial(window, wait_until, tmp_path, cancelled=cancelled)
    ctrl = window.aligner
    ctrl.snapshot = ctrl.result_snapshot = snapshot
    ctrl.view.reset([1, 2, 3])
    ctrl.across.reset([1, 2, 3])
    ctrl._item(dict(plane=1, ok=False, error="Too few cells"))
    window.set_plane("exvivo", 3)
    result = dict(cancelled=True) if cancelled else dict(error="Worker exited")
    ctrl._done(result)
    status = "Cancelled" if cancelled else "Not completed"
    row = ctrl.export_payload["planes"][2]
    assert row["ok"] is None and row["sp_n_final"] is None
    assert row["execution_status"] == ("cancelled" if cancelled else "not_completed")
    for plane in (3, 1, 2, 3):
        window.set_plane("exvivo", plane)
        expected = "not aligned" if plane == 1 else ("Stopped" if cancelled else "Incomplete")
        # The not-aligned plane shows a plain sentence; its raw message stays in the record.
        error = "could not be processed" if plane == 1 else row["error"]
        for label in (ctrl.view.summary, ctrl.cells.summary, ctrl.across.summary):
            assert expected in label.text() and error in label.toolTip()
        assert ctrl.view.table.item(ctrl.view.rows[plane], 1).text() == ("Failed" if plane == 1 else status)
    assert set(ctrl.records) == {1}  # Missing results never become computed failures.
    assert ctrl.export_payload["counts"]["failed"] == 1


def test_export_retains_requested_channels_and_original_stack_selection(window, wait_until, tmp_path):
    import numpy as np
    import tifffile
    prepare(window, wait_until, tmp_path)
    masks = dict(window.segment_results)
    inv = window.loaded["invivo"].stack[0].arr
    ex = np.stack([p.arr for p in window.loaded["exvivo"].stack])
    in_path, ex_path = tmp_path / "two_channel_in.tif", tmp_path / "two_channel_ex.tif"
    inv_c = np.stack([np.zeros_like(inv), inv])
    tifffile.imwrite(in_path, np.stack([inv_c, inv_c]), photometric="minisblack", metadata={"axes": "ZCYX"})
    tifffile.imwrite(ex_path, np.stack([np.zeros_like(ex), ex], axis=1),
                     photometric="minisblack", metadata={"axes": "ZCYX"})
    window.load_path("invivo", in_path, channel=1)
    window.load_path("exvivo", ex_path, channel=1)
    wait_until(lambda: not window.busy)
    window.set_plane("invivo", 2)
    window.segment_results["invivo", 2] = masks["invivo", 1]
    window.segment_results["exvivo", 3] = masks["exvivo", 3]
    panel = window.panels["exvivo"]
    panel.range_enabled.setChecked(True)
    panel.range_start.setValue(3)
    panel.range_end.setValue(3)
    window.aligner.start(analysis=True)
    wait_until(lambda: not window.busy, timeout=90)
    assert not window.aligner.last_run.get("error"), window.aligner.last_run
    payload = window.aligner.export_payload
    cfg = payload["pipeline_config"]
    assert (cfg["in_channel"], cfg["ex_channel"], cfg["in_plane"], cfg["z_range"]) == (1, 1, 1, [3, 3, 1])
    assert payload["inputs"]["invivo"]["selected_planes"][0]["channel_used"] == 1
    assert payload["inputs"]["exvivo"]["selected_planes"][0]["plane"] == 3
    assert payload["inputs"]["exvivo"]["requested_channel"] == 1
    assert [r["plane"] for r in payload["planes"]] == [3]
    assert payload["planes"][0]["ok"]
