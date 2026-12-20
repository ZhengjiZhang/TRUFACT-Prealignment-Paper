"""Desktop transport, final pair inspection and lifecycle with the real shared core."""
from pathlib import Path
import sys
import numpy as np
import pytest
from test_alignment import prepare


def test_analysis_final_pairs_ranking_navigation_and_snapshots(window, wait_until, tmp_path):
    prepare(window, wait_until, tmp_path)
    masks = {key: id(value["masks"]) for key, value in window.segment_results.items()}
    window.run_action.trigger()
    wait_until(lambda: not window.busy, timeout=90)
    ctrl, view = window.aligner, window.aligner.view
    assert not ctrl.last_run.get("error"), ctrl.last_run
    assert ctrl.last_run["sp_completed"] == 2
    records = [ctrl.records[p] for p in (1, 3)]
    for record in records:
        assert record["sp_status"] == "done" and record["assessment"] == "correct"
        assert record["sp_n_final"] == 65
        soma = record["soma"]
        assert len(set(soma["id1"])) == len(set(soma["id2"])) == 65
        assert all(stat["score"] is not None for stat in soma["pairs"])
        a, b = np.array(soma["xy_in"]), np.array(soma["xy_ex"])
        # True one-to-one synthetic cells are geometrically coincident after mirror/pose.
        assert np.max(np.linalg.norm(a[soma["id1"]] - b[soma["id2"]], axis=1)) < 2
    expected = sorted(records, key=lambda r: (r["sp_n_final"], r["final_verify"]), reverse=True)
    assert ctrl.last_run["ranking"] == [r["plane"] for r in expected]
    assert view.ranks == {r["plane"]: i + 1 for i, r in enumerate(expected)}
    view.table.selectRow(view.rows[3])
    cells = ctrl.cells
    assert cells.record is ctrl.records[3]
    assert len(cells.matched_ex.points()) == 65
    assert cells.pair.text() == "1"
    cells.pair.setValue(0)
    assert cells.highlight.getData()[0] is None
    cells.pair.setValue(17)
    np.testing.assert_allclose(cells.highlight.getData()[0],
        [cells.a[cells.ia[16], 0], cells.b[cells.ib[16], 0]])
    cells.lines_on.setChecked(True)
    assert cells.lines.isVisible()
    cells.unmatched_on.setChecked(False)
    assert not cells.unmatched_ex.isVisible()
    cells.canvas.setRange(xRange=(100, 200), yRange=(100, 200), padding=0)
    before = np.array(cells.canvas.viewRange())
    view.sort_order.setCurrentText("Plane number")
    assert view.table.item(view.table.currentRow(), 0).text() == "3"
    view.table.selectRow(view.rows[1])
    after = np.array(cells.canvas.viewRange())
    assert not np.allclose(after, before)
    pair = cells.b[cells.ib[0]]
    assert after[0, 0] <= pair[0] <= after[0, 1]
    assert after[1, 0] <= pair[1] <= after[1, 1]
    window.tabs.setCurrentWidget(window.image_splitter)
    assert view.results_widget.isVisible()
    view.table.selectRow(view.rows[3])
    assert window.panels["exvivo"].plane.value() == 3
    window.pixel_calibration.fields["invivo"].setValue(1.5)
    assert "changed" in cells.notice.text()
    window.tabs.setCurrentWidget(cells)
    window.tabs.setCurrentWidget(cells.statistics)
    cells.statistics_tabs.setCurrentIndex(1)
    window.resize(1000, 650)
    wait_until(lambda: cells.details.isVisible())
    match_toggle_top = cells.matched_on.mapTo(cells.plot_content, cells.matched_on.rect().topLeft())
    canvas_bottom = cells.canvas.mapTo(cells.plot_content, cells.canvas.rect().bottomLeft())
    assert match_toggle_top.y() > canvas_bottom.y()
    assert cells.details.verticalScrollBar().maximum() > 0
    assert ctrl.result_snapshot["config"]["somaprint"]["in_pixel_um"] == 1.31
    assert {key: id(value["masks"]) for key, value in window.segment_results.items()} == masks
    assert not any(name in sys.modules for name in ("torch", "somaprint", "trufact_alignment.pipeline"))


@pytest.mark.parametrize("outcome", ["exception", "statistics", "stopped"])
def test_incomplete_somaprint_is_not_zero_pairs_or_correct(window, wait_until, tmp_path, monkeypatch, outcome):
    prepare(window, wait_until, tmp_path)
    window.panels["exvivo"].range_enabled.setChecked(True)
    window.panels["exvivo"].range_end.setValue(1)
    root = Path(__file__).resolve().parents[2]
    wrapper = tmp_path / "incomplete_analysis.py"
    wrapper.write_text(
        "import sys, runpy\n"
        f"sys.path.insert(0, {str(root)!r})\n"
        "import somaprint\n"
        "original = somaprint.run_somaprint\n"
        "def incomplete(*args, **kwargs):\n"
        + ("    raise RuntimeError('Test statistics dependency failure')\n" if outcome == "exception" else
           "    result = original(*args, **kwargs)\n"
           + f"    result.aborted_reason = {('statistics failed: Test final fit' if outcome == 'statistics' else 'insufficient anchors')!r}\n"
           + ("    result.iterations[-1].statistics_ok = False\n"
              "    result.iterations[-1].n_matched = 0\n" if outcome == "statistics" else "")
           + "    return result\n")
        + "somaprint.run_somaprint = incomplete\n"
        + f"runpy.run_path({str(root / 'desktop/worker/entry.py')!r}, run_name='__main__')\n",
        encoding="utf-8")
    monkeypatch.setattr("trufact_desktop.align_process.worker_entry", lambda: wrapper)
    window.aligner.start(analysis=True)
    wait_until(lambda: not window.busy, timeout=90)
    ctrl = window.aligner
    assert not ctrl.last_run.get("error"), ctrl.last_run
    record = ctrl.records[1]
    assert record["ok"] and record["assessment"] == "uncertain"
    assert record["sp_status"] == ("stopped" if outcome == "stopped" else "failed")
    assert record["sp_n_final"] is None
    assert record["soma"]["id1"] == []
    assert ctrl.last_run["sp_no_completed"]
    assert window.run_status.heading.text() == "Completed"
    assert "1 SomaPrint incomplete" in window.run_status.detail.text()
    assert ctrl.export_payload["run_status"] == "completed_with_warnings"
    assert "No completed assessment" in ctrl.soma_panel.note.text()
    candidates = record["soma"]["candidate_id1"]
    if outcome == "exception":
        # No SomaPrint result at all: cell positions only.
        assert candidates == [] and not ctrl.cells.pair.isEnabled()
        assert len(ctrl.cells.matched_ex.points()) == 0
        # The window shows a plain sentence; the raw message stays in the record.
        assert "could not be processed" in ctrl.cells.pair_info.text()
    else:
        # The last valid iteration's pairs are drawn as candidates and named as such;
        # they stay out of the final-pair keys and counts checked above.
        assert candidates and len(ctrl.cells.matched_ex.points()) == len(candidates)
        assert ctrl.cells.caption_text.startswith(f"uncertain · {len(candidates)} candidate pairs")
        assert "Final pairs: not available" in ctrl.cells.result_header.plain_text
        assert "SomaPrint" in ctrl.cells.result_header.label.toolTip()
        assert record["sp_reason"] not in ctrl.cells.result_header.label.toolTip()
    if outcome == "statistics":
        assert record["soma"]["iterations"][-1]["count"] is None
        assert ctrl.cells.stats.item(ctrl.cells.stats.rowCount() - 1, 1).text() == "—"


def test_disabled_somaprint_and_invalid_iteration_range(window, wait_until, tmp_path):
    prepare(window, wait_until, tmp_path)
    panel = window.aligner.soma_panel
    panel.fields["nitermin"].setValue(12)
    window.aligner.start(analysis=True)
    assert not window.busy
    assert "must not exceed" in panel.note.text()
    panel.enabled.setChecked(False)
    window.aligner.start(analysis=True)
    wait_until(lambda: not window.busy, timeout=90)
    assert not window.aligner.last_run.get("error"), window.aligner.last_run
    assert not window.aligner.view.ranks
    for record in window.aligner.records.values():
        if record["ok"]:
            assert record["sp_status"] == "off"
            assert record["sp_n_final"] is None
    assert "SomaPrint off" in window.run_status.detail.text()


def test_cancel_analysis_retains_final_pairs_and_partial_ranking(window, wait_until, tmp_path, monkeypatch):
    prepare(window, wait_until, tmp_path)
    root = Path(__file__).resolve().parents[2]
    wrapper = tmp_path / "pause_analysis.py"
    wrapper.write_text(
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
    monkeypatch.setattr("trufact_desktop.align_process.worker_entry", lambda: wrapper)
    window.aligner.start(analysis=True)
    wait_until(lambda: 1 in window.aligner.view.ranks, timeout=90)
    window.pixel_calibration.fields["invivo"].setValue(1.7)
    assert "changed" in window.aligner.cells.notice.text()
    window.stop_action.trigger()
    wait_until(lambda: not window.busy)
    ctrl = window.aligner
    assert ctrl.last_run["cancelled"]
    assert ctrl.records[1]["sp_status"] == "done"
    ctrl.show_plane(1)
    assert len(ctrl.cells.matched_ex.points()) == 65
    assert ctrl.view.table.item(ctrl.view.rows[3], 1).text() == "Cancelled"
    state = ctrl.view.table.item(ctrl.view.rows[3], 11)
    assert state.text() == "Stopped"
    assert "Cancelled" in ctrl.view.table.item(ctrl.view.rows[3], 0).toolTip()
    assert "Not assessed" in state.toolTip()
    assert ctrl.view.table.horizontalHeaderItem(13).text() == "Rank\n(so far)"
    assert ctrl.soma_panel.run.isEnabled()


def test_pair_curve_shows_recorded_iterations_with_axes_starting_at_zero(app):
    from trufact_desktop.cell_view import CellMatchesView
    view = CellMatchesView()
    iterations = [dict(iter=n, count=count, cutoff=12. - n, mean_score=30., statistics_ok=True,
                       event="", reason=None) for n, count in ((1, 40), (2, 55), (3, 58))]
    record = dict(ok=True, plane=1, sp_status="done", assessment="correct", sp_n_final=58,
        soma=dict(id1=[0], id2=[0], xy_in=[[1, 2]], xy_ex=[[1, 2]], pairs=[dict(score=5.)],
                  iterations=iterations, converged=True, converged_at=3))
    view.show_record(record, (10, 10))
    x, y = view.count_plot.listDataItems()[0].getData()
    assert list(x) == [1, 2, 3] and list(y) == [40, 55, 58]
    # The pair curve is the only iteration plot; each iteration's cutoff stays in the table.
    assert not hasattr(view, "cutoff_plot")
    assert view.stats.rowCount() == 3 and view.stats.item(0, 0).text() == "1"
    assert view.stats.horizontalHeaderItem(2).text() == "Score cutoff" and view.stats.item(0, 2).text() == "11.000"
    assert len(record["soma"]["iterations"]) == 3
    # The axes start at (0, 0); the first measured sample is iteration 1.
    (x0, x1), (y0, y1) = view.count_plot.viewRange()
    assert x0 == 0 and y0 == 0 and x1 > 3 and y1 > 58
    view.close()


def test_worker_sends_cell_positions_for_planes_without_final_pairs():
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location(
        "desktop_alignment_worker", Path(__file__).parents[1] / "worker" / "alignment.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    sp = SimpleNamespace(converged=False, converged_at_iter=-1, iterations=[], last_iteration=lambda: None)
    rec = dict(evidence=SimpleNamespace(sp_result=sp, sp_status="failed"),
               invivo_used=np.array([[1., 2.], [3., 4.]]), exvivo=np.array([[5., 6.]]),
               s_final=2., R_final=np.eye(2), t_final=np.array([10., 20.]))
    soma = worker.soma_payload(rec)
    assert soma["xy_in"] == [[24., 12.], [28., 16.]] and soma["xy_ex"] == [[6., 5.]]
    assert soma["id1"] == [] and soma["id2"] == [] and soma["pairs"] == []
    rec["evidence"] = SimpleNamespace(sp_result=None, sp_status="off")
    assert worker.soma_payload(rec)["xy_in"] == soma["xy_in"]


def test_worker_sends_candidate_pairs_from_the_last_valid_iteration():
    import importlib.util
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location(
        "desktop_alignment_worker", Path(__file__).parents[1] / "worker" / "alignment.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)

    def iteration(number, ids, valid):
        rows = [dict(id1=a, id2=b, score=10. + a, posterior=.1, LR=2., pvalue=.01) for a, b in ids]
        return SimpleNamespace(iter=number, n_matched=len(ids), cutoff=5., mean_accepted_score=11.,
            null_mu=1., null_sigma=1., statistics_ok=valid, event="step", reason=None,
            id_accepted_1=np.array([a for a, _ in ids], dtype=np.int64),
            id_accepted_2=np.array([b for _, b in ids], dtype=np.int64),
            per_pair_table=SimpleNamespace(to_dict=lambda _orient: rows))

    # Iteration 2 is the last valid one; iteration 3 failed and accepted nothing.
    iterations = [iteration(1, [(0, 1)], True), iteration(2, [(0, 1), (1, 0)], True), iteration(3, [], False)]
    sp = SimpleNamespace(converged=False, converged_at_iter=-1, iterations=iterations,
                         last_iteration=lambda: None, final_id1=None, final_id2=None, final_stats_table=None)
    rec = dict(evidence=SimpleNamespace(sp_result=sp, sp_status="failed"),
               invivo_used=np.array([[1., 2.], [3., 4.]]), exvivo=np.array([[5., 6.], [7., 8.]]),
               s_final=1., R_final=np.eye(2), t_final=np.zeros(2))
    soma = worker.soma_payload(rec)
    assert soma["candidate_id1"] == [0, 1] and soma["candidate_id2"] == [1, 0]
    assert soma["candidate_iteration"] == 2
    assert [pair["score"] for pair in soma["candidate_pairs"]] == [10., 11.]
    # Candidate pairs never appear under the final-pair keys.
    assert soma["id1"] == [] and soma["id2"] == [] and soma["pairs"] == []
    # A run without any valid iteration has no candidates.
    sp.iterations = [iteration(1, [], False)]
    empty = worker.soma_payload(rec)
    assert empty["candidate_id1"] == [] and empty["candidate_iteration"] is None
