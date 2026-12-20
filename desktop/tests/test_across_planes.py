"""Cross-plane values and interaction: gaps, identities, status and table linkage."""
import numpy as np
import pytest
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtTest import QTest
from trufact_desktop.across_view import AcrossPlanesView
from test_alignment import prepare


def record(plane, **updates):
    value = dict(plane=plane, ok=True, scale=1.7, theta=-29.5,
        tx=123.4, ty=-52.6, flip=True, final_verify=30, sp_n_final=47,
        sp_status="done", assessment="correct")
    value.update(updates)
    return value


def test_nonconsecutive_planes_missing_values_and_real_zero(app):
    view = AcrossPlanesView()
    view.reset([17, 3, 9, 21, 25])
    view.put(record(17, sp_status="failed", sp_n_final=0, assessment="uncertain"))
    view.put(record(3, sp_n_final=0, final_verify=0))
    view.put(dict(plane=9, ok=False, error="No transform"))
    view.put(record(21, sp_status="off", sp_n_final=99, flip=False))
    assert view.planes == [3, 9, 17, 21, 25]
    np.testing.assert_allclose(view.values("sp_n_final"), [0, np.nan, np.nan, np.nan, np.nan], equal_nan=True)
    np.testing.assert_allclose(view.values("final_verify"), [0, np.nan, 30, 30, np.nan], equal_nan=True)
    np.testing.assert_allclose(view.values("flip"), [1, np.nan, 1, 0, np.nan], equal_nan=True)
    assert [p.data()["plane"] for p in view.points["tx"].points()] == [3, 17, 21]
    assert view.values("tx")[0] == 123.4 and view.values("ty")[0] == -52.6
    assert view.pages.tabText(view.pages.currentIndex()) == "Transform consistency"
    view.select_plane(9)
    assert "not aligned" in view.summary.text()
    assert "could not be processed" in view.summary.toolTip()
    assert view.markers["theta"].value() == 9
    view.select_plane(25)
    assert "No completed result" in view.summary.text()
    view.reset([7])
    assert not view.records and len(view.points["theta"].points()) == 0
    assert not view.markers["theta"].isVisible()
    view.close()


def test_plot_click_selects_plane_and_keeps_view(app):
    view = AcrossPlanesView()
    view.resize(950, 620)
    view.show()
    view.reset([5, 17])
    view.put(record(5))
    view.put(record(17, final_verify=60, sp_n_final=90))
    view.pages.setCurrentIndex(1)
    app.processEvents()
    view.count_plot.setXRange(9, 19, padding=0)
    app.processEvents()
    for plot in (*view.plots.values(), view.count_plot):
        np.testing.assert_allclose(plot.getViewBox().viewRange()[0], [9, 19])
    chosen = []
    view.plane_requested.connect(chosen.append)
    point = view.count_points.points()[1]
    scene = view.count_points.mapToScene(point.pos())
    QTest.mouseClick(view.count_plot.viewport(), Qt.MouseButton.LeftButton,
                    pos=view.count_plot.mapFromScene(scene))
    assert chosen == [17]
    view.select_plane(17)
    assert view.pages.currentIndex() == 1
    assert all(marker.value() == 17 for marker in view.markers.values())
    view.close()


def test_dense_points_tie_and_empty_space(app):
    view = AcrossPlanesView()
    view.resize(700, 560)
    view.show()
    view.reset([15, 16])
    view.put_many([record(15), record(16)])
    for tab, plot, scatter, y in (
        (0, view.plots["theta"], view.points["theta"], -29.5),
        (1, view.count_plot, view.count_points, 47),
    ):
        view.pages.setCurrentIndex(tab)
        plot.setXRange(-30, 60, padding=0)
        plot.setYRange(y - 2, y + 2, padding=0)
        app.processEvents()
        for x, expected in ((15.4, [15]), (15.5, [15]), (15.6, [16]), (20, [])):
            assert [p.data()["plane"] for p in scatter.pointsAt(QPointF(x, y))] == expected
    view.close()


def test_controller_selection_stale_results_and_cancelled_planes(window, wait_until, tmp_path):
    prepare(window, wait_until, tmp_path)
    ctrl = window.aligner
    snapshot = ctrl.capture(analysis=False)
    ctrl.snapshot = ctrl.result_snapshot = snapshot
    ctrl.view.reset([1, 2, 3])
    ctrl.across.reset([1, 2, 3])
    for plane in (1, 3):
        ctrl._item(record(plane, sp_status="off", sp_n_final=None,
            R=[[1, 0], [0, 1]], t=[-52.6, 123.4], label=f"plane {plane}",
            final_inliers=45, coarse_verify=20, coarse_inliers=40, backend="numba"))
    window.tabs.setCurrentWidget(ctrl.across)
    ctrl.across.plane_requested.emit(3)
    assert window.panels["exvivo"].plane.value() == 3
    assert ctrl.view.table.currentRow() == ctrl.view.rows[3]
    assert window.tabs.currentWidget() is ctrl.across
    ctrl.view.table.selectRow(ctrl.view.rows[1])
    assert ctrl.across.selected_plane == 1
    ctrl.view.set_ranking([3, 1])
    assert ctrl.across.planes == [1, 2, 3]
    assert ctrl.across.selected_plane == 1
    ctrl.panel.scale_tol.setValue(.18)
    assert "previous run" in ctrl.across.notice.text()
    ctrl._done(dict(cancelled=True))
    assert ctrl.across.records[2]["execution_status"] == "Cancelled"
    assert np.isnan(ctrl.across.values("tx")[1])
    assert ctrl.across.records[1]["tx"] == 123.4
    ctrl.inputs_changed()
    assert not ctrl.across.records and not ctrl.across.planes


def test_all_failed_and_single_plane_plots(app):
    view = AcrossPlanesView()
    view.reset([11])
    view.put(dict(plane=11, ok=False, error="Insufficient points"))
    assert len(view.points["scale"].points()) == 0
    assert "0/1" in view.coverage.text()
    view.put(record(11, theta=179.5))
    view.select_plane(11)
    view.fit()
    assert len(view.points["theta"].points()) == 1
    assert view.values("theta")[0] == 179.5
    assert "47" in view.summary.text()
    view.close()


def test_whole_number_quantities_have_whole_number_ticks(app):
    from trufact_desktop.cell_view import CellMatchesView
    from trufact_desktop.plotting import IntegerAxis
    view, cells = AcrossPlanesView(), CellMatchesView()
    axes = [view.count_plot.getAxis("left"), view.count_plot.getAxis("bottom"),
            *(plot.getAxis("bottom") for plot in view.plots.values()),
            cells.count_plot.getAxis("left"), cells.count_plot.getAxis("bottom")]
    assert all(isinstance(axis, IntegerAxis) for axis in axes)
    axis = view.count_plot.getAxis("left")
    # Equal counts auto-range to a one-unit span; ticks must not fall between counts.
    assert axis.tickSpacing(64.5, 65.5, 400) == [(1, 0)]
    assert all(spacing >= 1 and spacing == round(spacing)
               for spacing, _ in axis.tickSpacing(0, 730, 400))
    assert axis.tickStrings([65.0, 66.0], 1, 1) == ["65", "66"]
    view.close()
    cells.close()


def test_legends_sit_outside_data_and_equal_counts_stay_visible(app):
    from trufact_desktop.score_view import ScoreDistribution
    view = AcrossPlanesView()
    view.resize(900, 600)
    view.show()
    view.reset([1, 2])
    view.put(record(1, final_verify=65, sp_n_final=65))
    view.put(record(2))
    view.pages.setCurrentIndex(1)
    for _ in range(5):
        app.processEvents()
    item = view.count_plot.getPlotItem()
    assert len(item.legend.items) == 2
    assert not item.legend.sceneBoundingRect().intersects(item.vb.sceneBoundingRect())
    verify, pairs = [p for p in view.count_points.points() if p.data()["plane"] == 1]
    assert verify.pos() == pairs.pos()
    # SomaPrint final pairs: solid square inside the open Final verify ring.
    assert pairs.brush().style() == Qt.BrushStyle.SolidPattern and pairs.symbol() == "s"
    assert verify.brush().style() == Qt.BrushStyle.NoBrush and verify.size() > pairs.size()
    scores = ScoreDistribution()
    scores.resize(700, 500)
    scores.show()
    scores.show_data(dict(iteration=2, n_matched=8, bins=[0, 1, 2], density=[.25, .75],
        x=[0, 1, 2], h0=[.1, .2, .1], gmm=[.2, .5, .2], cutoff=1.2, statistics_ok=True,
        null_mu=1, null_sigma=.5, gmm_fit=dict(mu1=.5, p1=.4, mu2=1.5, p2=.6), reason=None))
    for _ in range(5):
        app.processEvents()
    item = scores.plot.getPlotItem()
    assert not item.legend.sceneBoundingRect().intersects(item.vb.sceneBoundingRect())
    view.close()
    scores.close()


def test_plot_markers_are_antialiased(app):
    import pyqtgraph as pg
    view = AcrossPlanesView()
    assert pg.getConfigOption("antialias") is True
    assert all(item.opts["antialias"] for item in (view.points["theta"], view.count_points))
    view.close()
