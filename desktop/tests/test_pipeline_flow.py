"""One-click stage handoff, cache reuse, cancellation and fixed run parameters."""
from pathlib import Path
import sys
import numpy as np
from test_alignment import prepare
from test_batch_segmentation import wrapper


def fresh(window, wait_until, tmp_path):
    case = prepare(window, wait_until, tmp_path)
    window.segment_results.clear()
    window.seg_panel.gpu.setChecked(False)
    window._refresh_segmentation()
    return case


def test_one_click_segments_then_analyzes_cache_and_memory_reuse(window, wait_until, tmp_path, monkeypatch):
    fresh(window, wait_until, tmp_path)
    flow = window.pipeline_flow
    window.results_action.setChecked(False)
    segmentation_progress = []
    window.segmenter.completed.connect(lambda result: segmentation_progress.append(
        (window.pipeline_progress.value(), window.pipeline_progress.maximum())))
    flow.start(standin=1000)
    assert window.busy and not window.run_action.isEnabled()
    wait_until(lambda: not window.busy, timeout=90)
    assert not flow.last_result["error"], flow.last_result
    assert flow.last_result["segmentation"]["completed"] == 4
    assert flow.last_result["analysis"]["sp_completed"] == 2
    assert segmentation_progress == [(4, 4)]
    assert window.pipeline_progress.value() == window.pipeline_progress.maximum() == 3
    assert window.aligner.records[1]["sp_n_final"] == 65
    assert not window.aligner.records[2]["ok"]  # Successful blank mask, alignment cannot run.
    assert window.pipeline_progress.format().startswith("Completed ·")
    assert window.pipeline_progress.isHidden()
    assert window.aligner.view.progress.isHidden()
    assert window.aligner.panel.message.isHidden()
    assert window.aligner.soma_panel.note.isHidden()
    assert "See Plane results" in window.run_status.status_label.text()
    assert not window.statusBar().currentMessage()
    assert "2 aligned, 1 not aligned" in window.run_status.full_detail
    assert window.results_action.isChecked() and window.aligner.view.results_widget.isVisible()
    assert "2 aligned, 1 not aligned" in window.aligner.panel.message.text()
    window.segment_results.clear()
    flow.start(standin=1000)
    wait_until(lambda: not window.busy, timeout=90)
    assert not flow.last_result["error"]
    assert window.last_batch["model_loads"] == 0
    assert all(r["source"] == "cache" for r in window.segment_results.values())
    original = {key: id(r["masks"]) for key, r in window.segment_results.items()}
    def unexpected(*args, **kwargs):
        raise AssertionError("Valid current masks must not launch segmentation.")
    monkeypatch.setattr(window.segmenter, "segment_many", unexpected)
    window.run_action.trigger()
    wait_until(lambda: not window.busy, timeout=90)
    assert not flow.last_result["error"], flow.last_result
    assert flow.last_result["reused"] == 4
    assert {key: id(r["masks"]) for key, r in window.segment_results.items()} == original
    assert all(name not in sys.modules for name in ("torch", "somaprint", "trufact_alignment.pipeline"))


def test_pipeline_uses_starting_settings_across_both_stages(window, wait_until, tmp_path):
    fresh(window, wait_until, tmp_path)
    low, _, local, size = window.seg_panel.normalize_controls["exvivo"]
    low.setValue(3.)
    local.setChecked(True)
    size.setValue(120)
    window.pipeline_flow.start(standin=1000)
    local.setChecked(False)
    window.aligner.panel.lock_scale.setValue(2.4)
    window.pixel_calibration.fields["invivo"].setValue(1.7)
    window.seg_panel.diameter_checks["exvivo"].setChecked(True)
    window.seg_panel.recipes["exvivo"][1].setValue(21)
    window.set_plane("exvivo", 3)
    wait_until(lambda: not window.busy, timeout=90)
    assert not window.pipeline_flow.last_result["error"], window.pipeline_flow.last_result
    snap = window.aligner.result_snapshot
    assert snap["config"]["lock_scale"] == 1.3
    assert snap["config"]["somaprint"]["in_pixel_um"] == 1.31
    assert snap["config"]["seg_exvivo"]["diameter"] is None
    assert window.aligner.export_payload["method"]["registration_defaults"] is False
    first = window.aligner.export_payload["planes"][0]
    assert first["search"]["scored"] == first["search"]["clustered"]
    assert first["coarse_transform"]["s"] > 0 and first["final_transform"]["s"] == first["scale"]
    exported = window.aligner.export_payload["submitted_config"]
    assert exported["seg_exvivo"]["normalize"]["percentile"] == [3., 99.]
    assert exported["seg_exvivo"]["normalize"]["tile_norm_blocksize"] == 120
    assert exported["seg_invivo"]["normalize"]["tile_norm_blocksize"] == 0
    assert abs(window.aligner.records[1]["scale"] - 1.3) < .015
    assert "changed" in window.aligner.cells.notice.text()


def test_stop_in_handoff_does_not_launch_analysis(window, wait_until, tmp_path):
    prepare(window, wait_until, tmp_path)
    window.run_action.trigger()
    assert window.pipeline_flow.active and window.busy
    window.stop_action.trigger()
    wait_until(lambda: not window.busy)
    assert window.pipeline_flow.last_result["cancelled"]
    assert window.aligner.last_run is None
    assert not window.aligner.process.running


def test_segmentation_failure_stops_pipeline_and_retains_masks(window, wait_until, tmp_path, monkeypatch):
    fresh(window, wait_until, tmp_path)
    wrapper(tmp_path, monkeypatch, """
from trufact_alignment import segmentation
original = segmentation.segment_array
calls = 0
def fail_second(*args, **kwargs):
    global calls
    calls += 1
    if calls == 2:
        raise ValueError('Test one-click segmentation failure')
    return original(*args, **kwargs)
segmentation.segment_array = fail_second
""")
    window.pipeline_flow.start(standin=1000)
    wait_until(lambda: not window.busy, timeout=40)
    result = window.pipeline_flow.last_result
    assert "Test one-click segmentation failure" in result["error"]
    assert result["stage"] == "segmentation"
    assert window.aligner.last_run is None
    assert len(window.segment_results) == 3
    assert "Failed" in window.pipeline_progress.format()
    assert window.run_action.isEnabled()


def test_stop_during_segmentation_keeps_completed_no_analysis(window, wait_until, tmp_path, monkeypatch):
    fresh(window, wait_until, tmp_path)
    wrapper(tmp_path, monkeypatch, """
import time
original = seg_worker._emit
def pause(**event):
    original(**event)
    if event['event'] == 'done':
        time.sleep(60)
seg_worker._emit = pause
""")
    window.pipeline_flow.start(standin=1000)
    wait_until(lambda: ("invivo", 1) in window.segment_results, timeout=30)
    window.stop_action.trigger()
    wait_until(lambda: not window.busy)
    assert window.pipeline_flow.last_result["cancelled"]
    assert window.aligner.last_run is None
    assert ("invivo", 1) in window.segment_results
    assert window.segmenter.process.state().name == "NotRunning"


def test_replacement_during_handoff_aborts_old_pipeline(window, wait_until, tmp_path):
    case = prepare(window, wait_until, tmp_path)
    window.run_action.trigger()
    window.load_path("invivo", case["invivo"])
    wait_until(lambda: not window.busy)
    result = window.pipeline_flow.last_result
    assert result["cancelled"] or "Inputs changed" in result["error"]
    assert not window.aligner.records
    assert window.aligner.last_run is None


def test_close_during_pipeline_preparation(window, wait_until, tmp_path):
    fresh(window, wait_until, tmp_path)
    window.pipeline_flow.start(standin=1000)
    window.close()
    wait_until(lambda: not window.busy and not window.isVisible())
    assert window.pipeline_flow.last_result["cancelled"]
    assert window.segmenter.temp is None


def test_stop_during_pipeline_analysis_keeps_pairs(window, wait_until, tmp_path, monkeypatch):
    prepare(window, wait_until, tmp_path)
    root = Path(__file__).resolve().parents[2]
    script = tmp_path / "pause_analysis.py"
    script.write_text(
        "import sys, time, runpy\n"
        f"sys.path.insert(0, {str(root)!r})\n"
        "import trufact_alignment.pipeline as core\n"
        "original = core.run_pipeline\n"
        "def pause(*args, **kwargs):\n"
        "    callback = kwargs['on_aligned']\n"
        "    def receive(rec):\n"
        "        callback(rec)\n"
        "        time.sleep(60)\n"
        "    kwargs['on_aligned'] = receive\n"
        "    return original(*args, **kwargs)\n"
        "core.run_pipeline = pause\n"
        f"runpy.run_path({str(root / 'desktop/worker/entry.py')!r}, run_name='__main__')\n",
        encoding="utf-8")
    monkeypatch.setattr("trufact_desktop.align_process.worker_entry", lambda: script)
    window.run_action.trigger()
    wait_until(lambda: 1 in window.aligner.records, timeout=90)
    window.stop_action.trigger()
    wait_until(lambda: not window.busy)
    assert window.pipeline_flow.last_result["cancelled"]
    assert window.aligner.export_payload["run_status"] == "stopped"
    assert window.aligner.export_payload["counts"] == dict(completed=1, failed=1, cancelled=1, not_completed=0)
    assert window.export_action.isEnabled()
    assert window.aligner.records[1]["sp_n_final"] == 65
    assert window.aligner.process.process.state().name == "NotRunning"
    assert window.run_action.isEnabled()


def test_analysis_process_failure_releases_pipeline(window, wait_until, tmp_path, monkeypatch):
    prepare(window, wait_until, tmp_path)
    monkeypatch.setattr("trufact_desktop.align_process.worker_entry", lambda: tmp_path / "missing-worker.py")
    window.run_action.trigger()
    # The real, isolated Python/CUDA probe runs first and can take over
    # 10 s on a cold start. Keep the same allowance as the other Run tests.
    wait_until(lambda: not window.busy, timeout=90)
    assert window.pipeline_flow.last_result["stage"] == "analysis"
    assert "Analysis failed" in window.pipeline_flow.last_result["error"]
    assert window.pipeline_flow.snapshot is None
    assert window.run_action.isEnabled()
    assert not window.stop_action.isEnabled()


def test_mixed_current_masks_and_segmentation_without_somaprint(window, wait_until, tmp_path):
    prepare(window, wait_until, tmp_path)
    original = window.segment_results["invivo", 1]["masks"]
    window.segment_results = {("invivo", 1): window.segment_results["invivo", 1]}
    window.aligner.soma_panel.enabled.setChecked(False)
    window.pipeline_flow.start(standin=1000)
    wait_until(lambda: not window.busy, timeout=90)
    result = window.pipeline_flow.last_result
    assert not result["error"], result
    assert result["reused"] == 1 and result["segmentation"]["completed"] == 3
    assert window.segment_results["invivo", 1]["masks"] is original
    assert not result["analysis"]["sp_enabled"]
    assert not window.aligner.view.ranks
    assert all(r["sp_status"] == "off" for r in window.aligner.records.values() if r["ok"])


def test_old_handoff_callback_cannot_start_a_new_runs_analysis(window, wait_until, tmp_path, monkeypatch):
    prepare(window, wait_until, tmp_path)
    flow = window.pipeline_flow
    queued = []
    with monkeypatch.context() as patch:
        patch.setattr("trufact_desktop.pipeline_flow.QTimer.singleShot",
                      lambda delay, callback: queued.append(callback))
        flow.start()  # Environment preflight precedes the queued stage handoff.
        wait_until(lambda: len(queued) == 1, timeout=90)
        flow.stop()
        window.segment_results.clear()
        flow.start(standin=1000)  # New run needs segmentation before analysis.
        assert len(queued) == 1
        queued[0]()  # Deliver the cancelled run's callback after the new run starts.
        assert flow.active and flow.phase == "segmentation"
        assert window.aligner.last_run is None
    wait_until(lambda: not window.busy, timeout=90)
    assert not flow.last_result["error"], flow.last_result
    assert flow.last_result["analysis"]["sp_completed"] == 2


def test_preloaded_analysis_handoff_abort_and_fallback(window, wait_until, tmp_path, monkeypatch):
    monkeypatch.delenv("TRUFACT_NO_PRELOAD", raising=False)
    prepare(window, wait_until, tmp_path)
    analysis = window.aligner.process
    # Cancelling during segmentation must also release the waiting interpreter.
    analysis.preload(sys.executable)
    child = analysis._preload
    assert child.waitForStarted()
    assert not analysis.running
    analysis.stop()
    assert analysis._preload is None
    assert child.state().name == "NotRunning"
    # Simulate an early process crashing just as it receives the job.
    from trufact_desktop import align_process
    real = align_process.worker_entry()
    wrapper = tmp_path / "early worker.py"
    wrapper.write_text("import sys,runpy\n"
                       "if sys.argv[-1]=='-':\n"
                       "    sys.stdin.buffer.readline()\n"
                       "    sys.exit(7)\n"
                       f"runpy.run_path({str(real)!r}, run_name='__main__')\n", encoding="utf-8")
    monkeypatch.setattr(align_process, "worker_entry", lambda: wrapper)
    analysis.preload(sys.executable)
    assert analysis._preload.waitForStarted()
    window.aligner.start()
    wait_until(lambda: not window.busy, timeout=120)
    assert analysis._preload is None
    assert analysis.process.state().name == "NotRunning"
    assert window.aligner.records[1]["ok"] and not window.aligner.records[2]["ok"]
    assert window.aligner.export_payload is not None


def test_preloaded_real_worker_ignores_obsolete_cache_and_waits_for_full_job(
        window, wait_until, tmp_path, monkeypatch):
    monkeypatch.delenv("TRUFACT_NO_PRELOAD", raising=False)
    prepare(window, wait_until, tmp_path)
    analysis = window.aligner.process
    analysis.preload(sys.executable)
    assert analysis._preload.waitForStarted()
    pid = analysis._preload.processId()
    snapshot = window.aligner.capture(analysis=True)
    analysis.offer_mask("invivo", str(tmp_path / "missing mask.npz"), snapshot["config"])
    assert not analysis.running and not window.aligner.records
    window.aligner.start()
    wait_until(lambda: analysis.running and analysis._preload is None, timeout=60)
    assert analysis.process.processId() == pid
    wait_until(lambda: not window.busy, timeout=120)
    assert window.aligner.export_payload is not None
    assert analysis.process.state().name == "NotRunning"
