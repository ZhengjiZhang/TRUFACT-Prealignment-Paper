"""Pointer geometry, local navigation, and the compact review layout."""
from copy import deepcopy
import pytest
import numpy as np
from PyQt6.QtCore import Qt, QPoint, QSettings
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QStyle, QStyleOptionSlider
from trufact_desktop.widgets import PositionSlider
from trufact_desktop.plane_navigation import PlaneNavigation
from trufact_desktop.window import MainWindow
from test_alignment import prepare


@pytest.mark.parametrize("width", [137, 500, 901])
@pytest.mark.parametrize("reverse", [False, True])
def test_pointer_jumps_to_position_then_drags_without_page_steps(app, width, reverse):
    slider = PositionSlider(Qt.Orientation.Horizontal)
    slider.setRange(1, 95)
    slider.setPageStep(13)  # Clicking must not use this relative increment.
    slider.setLayoutDirection(Qt.LayoutDirection.RightToLeft if reverse else Qt.LayoutDirection.LeftToRight)
    slider.resize(width, 32)
    slider.show()
    app.processEvents()
    opt = QStyleOptionSlider()
    slider.initStyleOption(opt)
    ends = []
    for value in (1, 95):
        opt.sliderPosition = opt.sliderValue = value
        ends.append(slider.style().subControlRect(QStyle.ComplexControl.CC_Slider,
                    opt, QStyle.SubControl.SC_SliderHandle, slider).center().x())
    # Click from both sides and from arbitrary starting values.
    for fraction in (0., 1., .25, .75, .5, .1, .9):
        x = round(ends[0] + fraction * (ends[1] - ends[0]))
        QTest.mouseClick(slider, Qt.MouseButton.LeftButton, pos=QPoint(x, 16))
        assert abs(slider.value() - (1 + round(fraction * 94))) <= 1
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=QPoint(ends[0], 16))
    QTest.mouseMove(slider, QPoint(ends[1], 16))
    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=QPoint(ends[1], 16))
    assert slider.value() == 95
    assert not slider.isSliderDown()
    slider.close()


def test_sparse_slider_clicks_select_real_plane_numbers(app):
    bar = PlaneNavigation()
    bar.set_planes([1, 3, 9, 17, 95])
    bar.resize(700, 60)
    bar.show()
    app.processEvents()
    selected = []
    bar.plane_requested.connect(selected.append)
    QTest.mouseClick(bar.slider, Qt.MouseButton.LeftButton,
                     pos=QPoint(bar.slider.width() // 2, bar.slider.height() // 2))
    assert selected[-1] == 9
    bar.select_plane(9)
    bar.next.click()
    assert selected[-1] == 17
    bar.close()


def test_local_controls_synchronize_all_views_and_preserve_export(window, wait_until, tmp_path):
    prepare(window, wait_until, tmp_path)
    window.run_action.trigger()
    wait_until(lambda: not window.busy, timeout=90)
    ctrl = window.aligner
    export = deepcopy(ctrl.export_payload)
    for bar in window.result_navigations:
        for index, plane in ((2, 3), (0, 1), (1, 2)):
            bar.slider.setValue(index)
            assert all(b.number.value() == plane for b in window.result_navigations)
            assert window.viewers['exvivo'].plane.value() == plane
            assert ctrl.view.table.currentRow() == ctrl.view.rows[plane]
            assert window.panels['invivo'].plane.value() == 1
            assert str(plane) in ctrl.cells.statistics_summary.text()
            if plane == 2:
                assert ctrl.cells.distribution.data is None
    assert ctrl.export_payload == export
    ctrl.show_plane(1)
    ctrl.view.plane_details_button.click()
    fields = {ctrl.view.plane_details.item(i, 0).text(): ctrl.view.plane_details.item(i, 1).text()
              for i in range(ctrl.view.plane_details.rowCount())}
    assert not {'Final verify', 'Final inliers', 'Coarse verify', 'Coarse inliers'} & fields.keys()
    assert fields['Alignment state'] == 'Transform found'
    assert ctrl.export_payload == export
    assert fields['SomaPrint pairs'] == str(ctrl.records[1]['sp_n_final'])
    ctrl.panel.scale_tol.setValue(ctrl.panel.scale_tol.value() + .01)
    assert 'previous run' in ctrl.cells.statistics_notice.text()


def test_panels_and_statistics_are_accessible_and_restore_layout(window, app):
    assert [window.tabs.tabText(i) for i in range(window.tabs.count())] == [
        'Images', 'Alignment', 'Cell matches', 'Statistics', 'Across planes']
    view = window.aligner.view
    assert [view.table.horizontalHeaderItem(view.table.horizontalHeader().logicalIndex(i)).text().replace('\n', ' ')
            for i in range(16) if not view.table.isColumnHidden(view.table.horizontalHeader().logicalIndex(i))] == [
        'Rank', 'Plane', 'Assessment', 'SomaPrint pairs']
    window.settings_action.setChecked(False)
    window.results_action.setChecked(False)
    assert not window.sidebar.isVisible() and not view.results_widget.isVisible()
    assert window.tabs.isVisible()
    window.close()
    restored = MainWindow(settings=window.seg_panel.settings)
    restored.show()
    app.processEvents()
    assert restored.settings_action.isChecked()
    assert restored.sidebar.isVisible()
    assert not restored.results_action.isChecked()
    restored.settings_action.setChecked(True)
    restored.results_action.setChecked(True)
    assert restored.sidebar.isVisible() and restored.aligner.view.results_widget.isVisible()
    restored.close()


@pytest.mark.parametrize("saved_visibility", [None, False, True])
def test_results_start_collapsed_regardless_of_previous_session(app, tmp_path, saved_visibility):
    settings = QSettings(str(tmp_path / "startup.ini"), QSettings.Format.IniFormat)
    if saved_visibility is not None:
        settings.setValue("layout/results_visible", saved_visibility)
    widget = MainWindow(settings=settings)
    try:
        widget.show()
        app.processEvents()
        assert widget.settings_action.isChecked() and widget.sidebar.isVisible()
        assert not widget.results_action.isChecked()
        assert not widget.aligner.view.results_widget.isVisible()
        widget.results_action.trigger()
        assert widget.aligner.view.results_widget.isVisible()
    finally:
        widget.close()
        widget.deleteLater()
        app.processEvents()


def test_statistics_reset_restores_full_range_and_iteration_plots_are_locked(window, app):
    cells = window.aligner.cells
    window.tabs.setCurrentWidget(cells.statistics)
    data = dict(iteration=2, n_matched=8, bins=[0, 1, 2], density=[.25, .75],
                x=[0, 1, 2], h0=[], gmm=[], cutoff=None, statistics_ok=False, reason='Test')
    cells.distribution.show_data(data)
    app.processEvents()
    original = np.array(cells.distribution.plot.viewRange())
    cells.distribution.plot.setRange(xRange=(50, 60), yRange=(20, 30), padding=0)
    cells.distribution.reset_button.click()
    np.testing.assert_allclose(cells.distribution.plot.viewRange(), original)
    assert cells.count_plot.getViewBox().state['mouseEnabled'] == [False, False]


@pytest.mark.parametrize("size", [(920, 600), (1280, 720)])
def test_narrow_window_leaves_usable_slider_travel(window, app, size):
    window.resize(*size)
    window.settings_action.setChecked(True)
    window.results_action.setChecked(True)
    for index, bar in enumerate(window.result_navigations, 1):
        bar.set_planes(range(1, 96))
        bar.select_plane(40, rank=3)
        window.tabs.setCurrentIndex(index)
        for _ in range(5):
            app.processEvents()
        assert bar.slider.width() >= 150
        assert bar.slider.visibleRegion().boundingRect().width() == bar.slider.width()
        # One row when there is room, two rows in a narrow window; the number never covers the slider.
        assert bar.one_row == (bar.width() >= bar.ONE_ROW_WIDTH)
        assert not bar.number.geometry().intersects(bar.slider.geometry())
        if not bar.one_row:
            assert bar.number.mapToGlobal(QPoint()).y() + bar.number.height() <= bar.slider.mapToGlobal(QPoint()).y()
        for fraction, expected in ((0, 0), (.5, 47), (1, 94)):
            QTest.mouseClick(bar.slider, Qt.MouseButton.LeftButton,
                            pos=QPoint(round(fraction * (bar.slider.width() - 1)), bar.slider.height() // 2))
            assert abs(bar.slider.value() - expected) <= 1
    window.tabs.setCurrentIndex(0)
    app.processEvents()
    for viewer in window.viewers.values():
        assert viewer.plane.mapToGlobal(QPoint()).y() + viewer.plane.height() <= viewer.plane_slider.mapToGlobal(QPoint()).y()


def test_compact_list_distinguishes_execution_states_and_retry(window):
    view = window.aligner.view
    view.reset([1, 2, 3, 4])
    for plane, state in ((2, 'Failed'), (3, 'Cancelled'), (4, 'Not completed')):
        view.put(dict(plane=plane, ok=False, execution_status=state, error='Test reason'))
    view.set_ranking([], complete=True)  # Rebuilding must retain the visible states.
    for plane, state in enumerate(('Queued', 'Failed', 'Cancelled', 'Not completed'), 1):
        item = view.table.item(view.rows[plane], 11)
        assert item.text() == ('Not run', 'not aligned', 'Stopped', 'Incomplete')[plane - 1]
        plane_item = view.table.item(view.rows[plane], 0)
        assert not plane_item.icon().isNull()
        assert state in plane_item.toolTip()
        assert 'Not assessed' in item.toolTip()
        view.show_details(plane)
        fields = {view.plane_details.item(i, 0).text(): view.plane_details.item(i, 1).text()
                  for i in range(view.plane_details.rowCount())}
        assert fields['Assessment'] == item.text() and fields['Alignment state'] == state
    success = dict(plane=2, ok=True, scale=1., theta=0., flip=False, tx=0., ty=0.,
                   final_verify=20, final_inliers=30, coarse_verify=19, coarse_inliers=31,
                   backend='cpu', sp_status='done', assessment='correct', sp_n_final=21)
    original = deepcopy(success)
    view.put(success)
    item = view.table.item(view.rows[2], 11)
    assert item.text() == 'supported' and not item.font().italic()
    assert 'Test reason' not in item.toolTip()
    assert view.table.item(view.rows[2], 0).icon().isNull()
    assert success == original
