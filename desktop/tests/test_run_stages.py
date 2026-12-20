"""Live alignment preview, terminal summaries and retained-run attribution."""
from pathlib import Path
import numpy as np
import pytest
from test_alignment import prepare


@pytest.mark.parametrize("panel_width", [260, 390])
def test_plane_table_stays_put_as_status_changes(window, app, panel_width):
    from PyQt6.QtTest import QTest
    view, status = window.aligner.view, window.run_status
    window.results_action.setChecked(True)
    view.results_widget.setFixedWidth(panel_width)
    view.reset([1, 2, 3])
    positions = []
    for title, detail, ranks, final, warning in [
        ("Segmentation", "2/3 images ready.", [], False, False),
        ("Alignment · Processing plane 1", "Finding the transform. The overlay appears as soon as alignment is ready.", [], False, False),
        ("SomaPrint · Processing plane 1", "Processed 0 / 3 planes. Matching cells. Alignment is available; cell matches and assessment appear when this plane finishes.", [1], False, False),
        ("Stopped", "Completed results retained. " * 16, [1], False, True),
        ("Finished", "Alignment 3/3 · SomaPrint 3/3", [2, 1, 3], True, False)
    ]:
        status.update_status(title, detail, warning=warning)
        view.set_ranking(ranks, complete=final)
        QTest.qWait(30)
        positions.append((view.plane_details_button.y(), view.table.mapTo(view.results_widget, view.table.rect().topLeft()).y()))
        assert not status.detail_area.horizontalScrollBar().isVisible()
        if title == "Stopped":
            assert status.detail_area.verticalScrollBar().maximum() > 0
            assert status.detail.toolTip() == detail
    assert len(set(positions)) == 1, positions


@pytest.mark.parametrize("title, expected, warning", [
    ("Preparing run · environment check", "Checking environment…", False),
    ("Segmentation", "Segmenting images", False),
    ("SomaPrint · Processing plane 17/33", "SomaPrint · Processing plane 17/33", False),
    ("Finished", "Completed", False),
    ("Run failed", "Run failed · See Plane results", True),
    ("Stopped", "Run stopped", True),
])
def test_bottom_status_is_persistent_noninteractive_text(window, app, title, expected, warning):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QAbstractButton, QToolBar
    window.resize(920, 600)
    window.run_hint.hide()
    window.pipeline_progress.setRange(0, 0)
    window.pipeline_progress.show()
    window.run_status.update_status(title, "8/33 images ready · Next: alignment preview.", warning=warning)
    label = window.run_status.status_label
    window.results_action.setChecked(False)
    window.statusBar().showMessage("Saved PNG: example.png")
    app.processEvents()
    assert label.text() == expected and label.isVisible()
    assert window.statusBar().isAncestorOf(label)
    assert not isinstance(label, QAbstractButton)
    assert not any(bar.isAncestorOf(label) for bar in window.findChildren(QToolBar))
    assert label.visibleRegion().boundingRect().width() == label.width()
    assert not label.geometry().intersects(window.pipeline_progress.geometry())
    QTest.mouseClick(label, Qt.MouseButton.LeftButton)
    assert not window.results_action.isChecked()
    window.results_action.setChecked(True)
    assert window.run_status.isVisible()


@pytest.mark.parametrize("stop", [False, True])
def test_overlay_arrives_before_somaprint_and_is_not_a_final_record(window, wait_until, tmp_path, monkeypatch, stop):
    prepare(window, wait_until, tmp_path)
    window.panels["exvivo"].range_enabled.setChecked(True)
    window.panels["exvivo"].range_end.setValue(1)
    gate = tmp_path / "continue"
    root = Path(__file__).resolve().parents[2]
    wrapper = tmp_path / "delayed_soma.py"
    wrapper.write_text(
        "import sys, runpy, time\nfrom pathlib import Path\n"
        f"sys.path.insert(0, {str(root)!r})\n"
        "import somaprint\noriginal = somaprint.run_somaprint\n"
        "def delayed(*args, **kwargs):\n"
        "    deadline = time.monotonic() + 60\n"
        f"    while not Path({str(gate)!r}).exists():\n"
        "        if time.monotonic() > deadline: raise RuntimeError('test gate timed out')\n"
        "        time.sleep(.02)\n"
        "    return original(*args, **kwargs)\n"
        "somaprint.run_somaprint = delayed\n"
        f"runpy.run_path({str(root / 'desktop/worker/entry.py')!r}, run_name='__main__')\n", encoding="utf-8")
    monkeypatch.setattr("trufact_desktop.align_process.worker_entry", lambda: wrapper)
    window.pipeline_flow.start(standin=1000)
    wait_until(lambda: "SomaPrint · Processing plane" in window.run_status.heading.text(), timeout=90)
    ctrl = window.aligner
    assert window.busy and window.tabs.currentWidget() is ctrl.view
    assert ctrl.view.in_item.image is not None and ctrl.view.ex_item.image is not None
    preview = dict(ctrl.view.record)
    assert preview["preview"] and preview["sp_status"] == "running"
    assert ctrl.records == {} and ctrl.view.ranks == {}
    assert ctrl.export_payload is None and not window.export_action.isEnabled()
    assert ctrl.cells.record is None and not ctrl.cells.pair.isEnabled()
    assert "Running" in ctrl.view.summary.text()
    assert window.pipeline_progress.format() == "Processed %v / %m planes"
    assert "Viewing plane 1" in ctrl.view.result_header.plain_text
    if stop:
        window.stop_action.trigger()
    else:
        gate.touch()
    wait_until(lambda: not window.busy, timeout=90)
    if stop:
        assert ctrl.records == {}
        assert ctrl.view.record["preview"] and ctrl.view.record["sp_status"] == "stopped"
        row = ctrl.export_payload["planes"][0]
        assert row["execution_status"] == "cancelled" and "scale" not in row
        assert window.run_status.heading.text() == "Stopped"
    else:
        final = ctrl.records[1]
        for field in ("scale", "R", "t"):
            np.testing.assert_allclose(final[field], preview[field], rtol=0, atol=0)
        assert final["sp_n_final"] == 65 and final["assessment"] == "correct"
        assert not ctrl.view.record.get("preview")
        assert ctrl.cells.record is final
        assert window.run_status.heading.text() == "Completed"
        assert window.run_status.detail.text() == "Alignment 1/1 · SomaPrint 1/1"
        window.results_action.setChecked(False)
        assert not window.run_status.isVisible() and window.run_status.status_label.isVisible()
        assert window.run_status.status_label.text() == "Completed"
        window.results_action.setChecked(True)
        assert window.results_action.isChecked() and window.run_status.isVisible()
        assert window.run_status.parentWidget() is ctrl.view.results_widget
        old_export = ctrl.export_payload
        old_tol = ctrl.panel.scale_tol.value()
        ctrl.panel.scale_tol.setValue(old_tol + .01)
        assert window.run_status.status_label.text() == "Settings or inputs changed · not yet run"
        assert "Export use the saved run" in window.run_status.status_label.toolTip()
        assert "showing the previous run" in ctrl.view.notice.text()
        assert ctrl.export_payload is old_export
        ctrl.panel.scale_tol.setValue(old_tol)
        assert window.run_status.status_label.text() == "Completed"
        ctrl.inputs_changed()
        assert window.run_status.status_label.text() == "Not run"


def test_failed_new_attempt_identifies_previous_results_and_keeps_snapshot(window, wait_until, tmp_path, monkeypatch):
    prepare(window, wait_until, tmp_path)
    window.pipeline_flow.start(standin=1000)
    wait_until(lambda: not window.busy, timeout=90)
    ctrl = window.aligner
    old_export, old_records = ctrl.export_payload, dict(ctrl.records)
    monkeypatch.setattr(ctrl.model_check, "start", lambda snap, callback: callback(snap, "Test model check failure", False))
    window.pipeline_flow.start()
    assert not window.busy
    assert ctrl.export_payload is old_export and ctrl.records == old_records
    assert window.export_action.isEnabled()
    assert window.run_status.heading.text() == "Run failed"
    assert window.run_status.status_label.text() == "Run failed · See Plane results"
    assert "previous run" in ctrl.view.notice.text() and not ctrl.view.notice.isHidden()
    window.statusBar().showMessage("Environment check completed.")
    assert "Test model check failure" in window.run_status.detail.text()
    assert "previous run" in window.run_status.detail.text()


def test_outcome_words_follow_what_happened():
    from trufact_desktop.run_status import outcome
    aligned = {plane: dict(ok=True) for plane in range(1, 5)}
    partial = dict(sp_enabled=True, sp_completed=2, sp_status_counts=dict(failed=1, stopped=1))
    # A run that reaches its end is Completed, whatever the planes' outcomes; the detail counts them.
    title, detail = outcome(partial, aligned)
    assert title == "Finished" and detail == "4 aligned, 0 not aligned · SomaPrint completed on 2/4"
    title, detail = outcome(dict(partial, sp_completed=0), aligned)
    assert title == "Finished" and "No completed assessment" in detail
    title, detail = outcome(partial, {**aligned, 5: dict(ok=False)})
    assert title == "Finished" and detail.startswith("4 aligned, 1 not aligned")
    # Stopped and failed runs keep their own titles.
    assert outcome(dict(partial, cancelled=True), aligned)[0] == "Stopped"
    assert outcome(dict(partial, error="worker crashed"), aligned)[0] == "Run failed"


def test_heading_and_bottom_status_share_words(window):
    status = window.run_status
    from trufact_desktop.palette import STATUS
    status.update_status("Finished", "detail", warning=False)
    assert status.heading.text() == status.status_label.text() == "Completed"
    assert status.details_button.isHidden()
    # Planes without a result: same word and colour, a pointer to Plane results, and Details.
    status.update_status("Finished", "detail", warning=False, details=True)
    assert status.heading.text() == "Completed" and STATUS in status.heading.styleSheet()
    assert status.status_label.text() == "Completed · See Plane results"
    assert not status.details_button.isHidden()
    status.set_stale(True)
    from trufact_desktop.palette import STATUS_IDLE
    assert status.status_label.text() == "Settings or inputs changed · not yet run"
    assert STATUS_IDLE in status.status_label.styleSheet()
    status.set_stale(False)
    assert status.status_label.text() == "Completed · See Plane results"
