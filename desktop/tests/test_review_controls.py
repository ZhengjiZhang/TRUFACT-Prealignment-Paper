"""User-facing scale, pair-plot lifecycle and synchronized plane browsing."""
from copy import deepcopy
import numpy as np
import pytest
from PyQt6.QtGui import QImage
from test_alignment import prepare


def record(status="done"):
    return dict(plane=1, ok=True, sp_status=status, assessment="correct",
                sp_n_final=2 if status == "done" else None, sp_reason="Test incomplete statistics",
                soma=dict(xy_in=[[10, 15], [30, 25], [900, 800]],
                          xy_ex=[[12, 15], [32, 28], [950, 850]],
                          id1=[0, 1], id2=[0, 1], iterations=[],
                          pairs=[{"score": 15}, {"score": 18}]))


def yellow_pixels(canvas):
    image = canvas.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    ptr = image.constBits()
    ptr.setsize(image.sizeInBytes())
    rgba = np.frombuffer(ptr, np.uint8).reshape(image.height(), image.bytesPerLine())[:, :image.width()*4]
    rgb = rgba.reshape(image.height(), image.width(), 4)[:, :, :3]
    # Pair yellow only: the orange 'uncertain' caption on the canvas has a lower green value.
    return np.count_nonzero((rgb[:,:,0] > 180) & (rgb[:,:,1] > 190) & (rgb[:,:,2] < 120))


def test_scale_modes_keep_separate_values(window):
    p = window.aligner.panel
    assert p.config()["scale_tol"] == .2
    p.scale_tol.setValue(.18)
    p.auto_scale.setChecked(False)
    assert p.config()["scale_tol"] == .05 and p.lock_scale.isEnabled()
    p.scale_tol.setValue(.07)
    p.auto_scale.setChecked(True)
    assert p.config()["scale_tol"] == .18 and not p.lock_scale.isEnabled()
    p.auto_scale.setChecked(False)
    assert p.config()["scale_tol"] == .07


@pytest.mark.parametrize("status", ["failed", "stopped", "off"])
def test_success_to_incomplete_clears_rendered_pairs(window, app, status):
    cells = window.aligner.cells
    window.tabs.setCurrentWidget(cells)
    cells.show_record(record(), (1000,1000))
    app.processEvents()
    assert len(cells.matched_ex.points()) == 2
    np.testing.assert_array_equal(cells.matched_ex.getData(), [[12,32],[15,28]])
    assert len(cells.unmatched_in.points()) == len(cells.unmatched_ex.points()) == 1
    assert cells.lines_on.isChecked()
    assert len(cells.selected_marker.points()) == 1
    assert yellow_pixels(cells.canvas) > 0
    cells.show_record(record(status), (1000,1000))
    app.processEvents()
    assert not cells.matched_ex.isVisible() and not cells.lines.isVisible()
    assert len(cells.matched_ex.points()) == 0
    assert not cells.pair.isEnabled() and not cells.fit_pairs.isEnabled()
    assert yellow_pixels(cells.canvas) == 0
    cells.lines_on.setChecked(False)
    cells.lines_on.setChecked(True)
    assert not cells.lines.isVisible()
    cells.show_record(record(), (1000,1000))
    app.processEvents()
    assert yellow_pixels(cells.canvas) > 0


def test_fit_pairs_preserves_geometry_and_view_across_planes(window, app):
    cells = window.aligner.cells
    window.tabs.setCurrentWidget(cells)
    cells.show_record(record(), (1000,1000))
    app.processEvents()
    cells.fit()
    full = np.array(cells.canvas.viewRange())
    cells.fit_matched()
    focused = np.array(cells.canvas.viewRange())
    assert np.ptp(focused[0]) < np.ptp(full[0]) / 4
    assert cells.canvas.getViewBox().state["aspectLocked"] == 1
    next_record = record()
    next_record["plane"] = 3
    cells.show_record(next_record, (1000,1000))
    np.testing.assert_allclose(cells.canvas.viewRange(), focused)
    cells.matched_on.setChecked(False)
    assert cells.selected_marker.isVisible() and not cells.highlight.isVisible()
    assert not cells.lines.isVisible()


@pytest.mark.parametrize("make_record", [record, lambda: candidate_record()])
def test_highlight_off_shows_both_source_positions(window, app, make_record):
    cells = window.aligner.cells
    window.tabs.setCurrentWidget(cells)
    cells.show_record(make_record(), (1000, 1000))
    app.processEvents()
    assert not cells.paired_ex.isVisible() and not cells.paired_in.isVisible()
    original = np.array(cells.canvas.viewRange())
    cells.matched_on.click()
    cells.unmatched_on.click()
    assert not cells.matched_ex.isVisible() and not cells.unmatched_ex.isVisible()
    for item, coords in ((cells.paired_in, cells.a[cells.ia]), (cells.paired_ex, cells.b[cells.ib])):
        assert item.isVisible()
        np.testing.assert_array_equal(np.array(item.getData()).T, coords)
    assert not cells.lines_on.isEnabled()
    cells.matched_on.click()
    assert cells.matched_ex.isVisible() and cells.lines.isVisible()
    assert not cells.paired_ex.isVisible() and not cells.paired_in.isVisible()
    np.testing.assert_allclose(cells.canvas.viewRange(), original)
    cells.clear()
    assert not len(cells.paired_ex.points()) and not len(cells.paired_in.points())


def test_distant_same_size_plane_repositions_empty_pair_view(window, app):
    cells = window.aligner.cells
    window.tabs.setCurrentWidget(cells)
    cells.show_record(record(), (1000, 1000))
    cells.fit_matched()
    old_view = np.array(cells.canvas.viewRange())
    distant = record()
    distant["plane"] = 2
    for field in ("xy_in", "xy_ex"):
        distant["soma"][field] = (np.asarray(distant["soma"][field]) + 5000).tolist()
    cells.show_record(distant, (1000, 1000))
    new_view = np.array(cells.canvas.viewRange())
    assert new_view[0, 0] > old_view[0, 1]
    assert new_view[0, 0] <= distant["soma"]["xy_ex"][0][0] <= new_view[0, 1]
    assert new_view[1, 0] <= distant["soma"]["xy_ex"][0][1] <= new_view[1, 1]


def test_plane_bar_syncs_sparse_run_ranking_images_and_tabs(window, wait_until, tmp_path):
    prepare(window, wait_until, tmp_path)
    bar = window.plane_navigation
    assert bar.planes == [1,2,3]
    window.panels["exvivo"].range_enabled.setChecked(True)
    window.panels["exvivo"].range_step.setValue(2)
    window.aligner.start(analysis=True)
    wait_until(lambda: not window.busy, timeout=90)
    ctrl = window.aligner
    assert bar.planes == [1,3]
    export = deepcopy(ctrl.export_payload)
    bar.slider.setValue(1)
    assert bar.number.value() == window.panels["exvivo"].plane.value() == 3
    assert ctrl.cells.record is ctrl.records[3]
    assert ctrl.view.table.item(ctrl.view.table.currentRow(),0).text() == "3"
    assert bar.note.text() == f"Rank {ctrl.view.ranks[3]}"
    bar.previous.click()
    assert ctrl.cells.record is ctrl.records[1]
    bar.number.stepUp()
    assert bar.number.value() == 3 and bar.slider.value() == 1
    ctrl.view.sort_order.setCurrentText("Plane number")
    ctrl.view.table.selectRow(ctrl.view.rows[1])
    assert bar.number.value() == 1 and bar.slider.value() == 0
    for tab in (ctrl.cells, ctrl.view, window.image_splitter, ctrl.across):
        window.tabs.setCurrentWidget(tab)
        assert bar.number.value() == 1
    assert ctrl.export_payload == export and not window.busy


@pytest.mark.parametrize("plane,previous,next_plane", [(1, None, 3), (2, None, 3),
    (3, None, 7), (4, 3, 7), (6, 3, 7), (7, 3, None), (9, 7, None)])
def test_navigation_from_outside_sparse_selection(app, plane, previous, next_plane):
    from trufact_desktop.plane_navigation import PlaneNavigation
    bar = PlaneNavigation()
    bar.set_planes([3, 7])
    requested = []
    bar.plane_requested.connect(requested.append)
    bar.select_plane(plane)
    assert bar.previous.isEnabled() == (previous is not None)
    assert bar.next.isEnabled() == (next_plane is not None)
    for button, expected in ((bar.previous, previous), (bar.next, next_plane)):
        bar.select_plane(plane)
        requested.clear()
        button.click()
        assert requested == ([] if expected is None else [expected])
    bar.close()


@pytest.mark.parametrize("status", ["failed", "stopped", "off", "alignment_failed"])
def test_clear_repaints_old_scatter_extent_without_forced_grab(app, status):
    from PyQt6.QtCore import QObject, QEvent, QPointF
    from PyQt6.QtTest import QTest
    from trufact_desktop.cell_view import CellMatchesView

    class PaintRegions(QObject):
        def __init__(self):
            super().__init__()
            self.regions = []

        def eventFilter(self, obj, event):
            if event.type() == QEvent.Type.Paint:
                self.regions.append(event.region())
            return False

    view = CellMatchesView()
    view.resize(1500, 850)
    view.show()
    try:
        b = np.array([(x, y) for x in range(0, 1001, 25) for y in range(0, 1001, 25)], float)
        ib = np.flatnonzero((b[:, 0] > 350) & (b[:, 0] < 650) &
                            (b[:, 1] > 250) & (b[:, 1] < 550))
        a = b[ib] + [1, 2]
        good = record()
        good["soma"].update(xy_in=a.tolist(), xy_ex=b.tolist(),
                            id1=list(range(len(a))), id2=ib.tolist(), pairs=[{} for _ in a])
        good["sp_n_final"] = len(a)
        view.show_record(good, (1000, 1000))
        QTest.qWait(100)
        # Prime the old frame only. A grab AFTER clear forces a full render and
        # would hide this partial-invalidation bug from a screenshot assertion.
        view.canvas.grab()
        positions = [view.canvas.mapFromScene(view.canvas.getViewBox().mapViewToScene(QPointF(*p)))
                     for p in b]
        watcher = PaintRegions()
        viewport = view.canvas.viewport()
        viewport.installEventFilter(watcher)
        bad = record(status)
        bad.update(plane=2, soma={})
        if status == "alignment_failed":
            bad.update(ok=False, error="Test alignment failed")
        view.show_record(bad, (1000, 1000))
        QTest.qWait(100)
        assert watcher.regions
        assert all(any(region.contains(pos) for region in watcher.regions) for pos in positions)
        for item in (view.unmatched_in, view.unmatched_ex, view.matched_ex):
            assert not item.isVisible() and len(item.points()) == 0
        assert not view.pair.isEnabled()
        assert not view.save_png.isEnabled()
        view.show_record(good, (1000, 1000))
        QTest.qWait(30)
        assert len(view.matched_ex.points()) == len(a)
    finally:
        view.close()
        view.deleteLater()
        app.processEvents()


@pytest.mark.parametrize("status", ["failed", "stopped", "off"])
def test_aligned_plane_without_pairs_still_shows_cell_positions(window, app, status):
    cells = window.aligner.cells
    window.tabs.setCurrentWidget(cells)
    cells.show_record(record(status), (1000, 1000))
    app.processEvents()
    assert len(cells.unmatched_in.points()) == len(cells.unmatched_ex.points()) == 3
    assert cells.unmatched_in.isVisible() and cells.unmatched_ex.isVisible()
    assert len(cells.matched_ex.points()) == 0 and not cells.matched_ex.isVisible()
    assert not cells.pair.isEnabled() and not cells.fit_pairs.isEnabled() and not cells.save_png.isEnabled()
    assert ("could not be processed" in cells.pair_info.text()) == (status != "off")
    assert "without pairs" in cells.pair_info.text()
    # Without pairs the cells are drawn clearly, not as a dim background.
    assert cells.unmatched_in.opts["brush"].color().alpha() >= 170
    assert cells.pair_details.table.rowCount() == 0
    x_range, y_range = cells.canvas.viewRange()
    assert x_range[0] <= 10 and x_range[1] >= 950 and y_range[0] <= 15 and y_range[1] >= 850
    cells.unmatched_on.setChecked(False)
    assert not cells.unmatched_in.isVisible()
    cells.unmatched_on.setChecked(True)
    assert cells.unmatched_in.isVisible()


def candidate_record():
    data = record("failed")
    data["soma"].update(id1=[], id2=[], pairs=[], candidate_id1=[0, 1], candidate_id2=[0, 1],
                        candidate_pairs=[{"score": 15}, {"score": 18}], candidate_iteration=2)
    return data


def test_unfinished_plane_draws_candidate_pairs_and_states_that_it_is_uncertain(window, app):
    cells = window.aligner.cells
    window.tabs.setCurrentWidget(cells)
    cells.show_record(candidate_record(), (1000, 1000))
    app.processEvents()
    # Candidate pairs use the same yellow points and lines as final pairs.
    assert len(cells.matched_ex.points()) == 2 and cells.matched_ex.isVisible() and cells.lines.isVisible()
    np.testing.assert_array_equal(cells.matched_ex.getData(), [[12, 32], [15, 28]])
    assert len(cells.unmatched_in.points()) == len(cells.unmatched_ex.points()) == 1
    assert cells.pair.isEnabled() and cells.fit_pairs.isEnabled() and cells.save_png.isEnabled()
    # The plane's state is stated on the map, in the header and in the pair texts.
    assert cells.caption_text == "uncertain · 2 candidate pairs from iteration 2"
    assert "UNCERTAIN" in cells.caption.text and cells.caption.isVisible()
    # The line has its own row above the data area, so it cannot cover a cell.
    box = cells.canvas.getViewBox()
    assert (cells.caption.mapRectToScene(cells.caption.boundingRect()).bottom()
            <= box.mapRectToScene(box.boundingRect()).top() + 1)
    assert "Final pairs: not available · Candidate pairs: 2 (iteration 2" in cells.result_header.plain_text
    assert cells.pair_info.text().startswith("Candidate: In-vivo #1")
    assert cells.pair_details.table.rowCount() == 2
    assert "2 candidate pairs from iteration 2" in cells.pair_details.note.text()
    cells.pair.setValue(0)
    assert cells.pair_info.text() == "No candidate pair selected."
    # A supported plane and a plane without pairs get their own statements.
    cells.show_record(record(), (1000, 1000))
    assert cells.caption_text == "supported · 2 final pairs"
    assert "final pairs" in cells.pair_details.note.text()
    cells.show_record(record("failed"), (1000, 1000))
    assert cells.caption_text == "uncertain · no pairs"
    assert len(cells.matched_ex.points()) == 0
    # A plane without a result has no line above the map.
    cells.clear()
    assert cells.caption_text == "" and "UNCERTAIN" not in cells.caption.text


def test_cell_matches_heading_has_one_line_and_the_selected_pair_stands_out(window, app):
    cells = window.aligner.cells
    window.tabs.setCurrentWidget(cells)
    cells.show_record(record(), (1000, 1000))
    app.processEvents()
    # The pair count is on the line above the map; the heading does not repeat it, captions keep it.
    assert "SomaPrint pairs" not in cells.result_header.label.text()
    assert "<br" not in cells.result_header.label.text()
    assert "SomaPrint pairs: 2" in cells.result_header.plain_text
    assert cells.caption_text == "supported · 2 final pairs"
    cells.show_record(candidate_record(), (1000, 1000))
    assert "Candidate pairs" not in cells.result_header.label.text()
    assert "Candidate pairs: 2 (iteration 2)" in cells.result_header.plain_text
    # The selection ring is heavier and at least 10 px wider than the pair markers at any zoom.
    for span in (40000, 600, 30):
        cells.canvas.setRange(xRange=(0, span), yRange=(0, span), padding=0)
        app.processEvents()
        marker, ring = cells.matched_ex.opts["size"], cells.selected_marker.opts["size"]
        assert ring >= marker + 10 and ring >= 16
    assert cells.selected_marker.opts["pen"].widthF() >= 3
