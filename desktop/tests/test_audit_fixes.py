"""Audit regressions: model-content checks before reuse and all-failed analysis."""
import os
import sys
import threading
import numpy as np
import pytest
from PyQt6.QtCore import QTimer
from test_alignment import prepare


def local_masks(window, wait_until, tmp_path):
    prepare(window, wait_until, tmp_path)
    path = tmp_path / "model.pt"
    path.write_bytes(b"model-A")
    for role in ("invivo", "exvivo"):
        window.seg_panel.recipes[role][0].setText(str(path))
    for (role, _), rec in window.segment_results.items():
        rec["signature"] = window.seg_panel.signature(role)
    return path


def replace_contents(path):
    stamp = path.stat()
    path.write_bytes(b"model-B")
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    after = path.stat()
    if sys.platform == "win32":
        fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        assert all(getattr(stamp, k) == getattr(after, k) for k in fields)


@pytest.mark.parametrize("analysis", [False, True])
def test_manual_analysis_rejects_same_stamp_new_weights(window, wait_until, tmp_path, analysis):
    weights = local_masks(window, wait_until, tmp_path)
    old = window.segment_results["invivo", 1]["signature"]
    replace_contents(weights)
    if sys.platform == "win32":
        assert window.seg_panel.signature("invivo") == old
    window.aligner.start(analysis=analysis)
    wait_until(lambda: not window.busy)
    assert "settings changed" in window.aligner.panel.message.text()
    assert getattr(window.aligner.process, "worker_source", None) is None
    assert not window.aligner.records
    assert window.segment_results["invivo", 1]["signature"] == old


def test_pipeline_resegments_new_weights_then_reuses_verified_masks(window, wait_until, tmp_path, monkeypatch):
    weights = local_masks(window, wait_until, tmp_path)
    old = window.segment_results["invivo", 1]["signature"][-1]
    replace_contents(weights)
    window.pipeline_flow.start(standin=1000)
    wait_until(lambda: not window.busy, timeout=90)
    result = window.pipeline_flow.last_result
    assert not result["error"], result
    assert result["reused"] == 0
    assert result["segmentation"]["completed"] == 4
    assert window.segment_results["invivo", 1]["signature"][-1] != old
    assert all(r["signature"][-1] == r["model_identity"] for r in window.segment_results.values())
    calls = []
    from trufact_desktop import model_check
    original = model_check.model_identity
    def counted(name, **kwargs):
        calls.append((name, kwargs))
        return original(name, **kwargs)
    monkeypatch.setattr(model_check, "model_identity", counted)
    originals = {k: id(v["masks"]) for k, v in window.segment_results.items()}
    window.pipeline_flow.start()
    wait_until(lambda: not window.busy, timeout=90)
    assert window.pipeline_flow.last_result["reused"] == 4
    assert len(calls) == 1 and calls[0][1]["refresh"] is True
    assert {k: id(v["masks"]) for k, v in window.segment_results.items()} == originals


@pytest.mark.parametrize("entry", ["pipeline", "alignment", "analysis"])
def test_all_planes_failed_is_overall_failure(window, wait_until, tmp_path, entry):
    prepare(window, wait_until, tmp_path)
    panel = window.panels["exvivo"]
    panel.range_enabled.setChecked(True)
    panel.range_end.setValue(2)
    panel.range_start.setValue(2)  # Fixture plane 2 has a valid, empty mask.
    if entry == "pipeline":
        window.pipeline_flow.start()
    else:
        window.aligner.start(analysis=entry == "analysis")
    wait_until(lambda: not window.busy, timeout=90)
    result = window.aligner.last_run
    assert result["completed"] == 0 and result["failed"] == 1
    assert window.export_action.isEnabled()
    assert window.aligner.export_payload["run_status"] == "failed"
    assert window.aligner.export_payload["counts"]["failed"] == 1
    assert "No planes aligned" in result["error"]
    assert "need >= 4" in window.aligner.records[2]["error"]
    assert "failed" in window.aligner.panel.message.text()
    assert np.isnan(window.aligner.across.values("final_verify")).all()
    if entry == "pipeline":
        assert window.pipeline_flow.last_result["error"]
        assert window.pipeline_flow.last_result["analysis"]["failed"] == 1
        assert window.pipeline_progress.format().startswith("Failed")


@pytest.mark.parametrize("action", ["stop", "close", "replace", "manual_stop"])
def test_model_check_cancellation_never_starts_workers(window, wait_until, tmp_path, monkeypatch, action):
    local_masks(window, wait_until, tmp_path)
    from trufact_desktop import model_check
    entered, release = threading.Event(), threading.Event()
    original = model_check.model_identity
    def slow(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return original(*args, **kwargs)
    monkeypatch.setattr(model_check, "model_identity", slow)
    if action == "manual_stop":
        window.aligner.start(analysis=True)
    else:
        window.pipeline_flow.start()
    try:
        wait_until(entered.is_set)
        ticks = []
        QTimer.singleShot(0, lambda: ticks.append(True))
        wait_until(lambda: bool(ticks))
        assert window.busy and window.stop_action.isEnabled()
        if action == "close":
            window.close()
        elif action == "replace":
            window.load_path("invivo", str(tmp_path / "in.tif"))
            wait_until(lambda: not window._workers)
        else:
            window.stop_action.trigger()
    finally:
        release.set()
    wait_until(lambda: not window.busy)
    assert not window.segmenter.running and not window.aligner.process.running
    assert not window.aligner.records
    if action == "manual_stop":
        assert window.aligner.last_run["cancelled"]
    else:
        assert window.pipeline_flow.last_result["cancelled"]


def test_hash_read_error_blocks_reuse(window, wait_until, tmp_path, monkeypatch):
    local_masks(window, wait_until, tmp_path)
    def failed(*args, **kwargs):
        raise OSError("Test unreadable weights")
    monkeypatch.setattr("trufact_desktop.model_check.model_identity", failed)
    window.pipeline_flow.start()
    wait_until(lambda: not window.busy)
    assert "Test unreadable weights" in window.pipeline_flow.last_result["error"]
    assert not window.aligner.records
