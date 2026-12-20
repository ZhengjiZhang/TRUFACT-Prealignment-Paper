"""Usability regressions: fixed navigation, discoverable setup and clipped panes."""
import sys
import pytest
from PyQt6.QtCore import QPoint, QRect
from PyQt6.QtWidgets import QPushButton
from test_review_controls import record


def settle(app):
    for _ in range(5):
        app.processEvents()


def visible_rect(widget):
    rect = widget.rect()
    return QRect(widget.mapToGlobal(rect.topLeft()), rect.size())


def test_settings_navigation_stays_visible_after_scroll(window, app):
    window.resize(960, 640)
    window.show_settings_page(window.seg_panel)
    settle(app)
    page = window.settings_tabs.currentWidget()
    page.verticalScrollBar().setValue(page.verticalScrollBar().maximum())
    settle(app)
    assert page.verticalScrollBar().value() > 0
    tabs = window.settings_tabs.tabBar()
    assert tabs.visibleRegion().boundingRect().height() == tabs.height()
    window.settings_tabs.setCurrentIndex(0)
    assert window.input_settings.isVisible()


def test_inputs_scale_and_masks_are_accessible_together(window, app):
    window.resize(1280, 720)
    window.seg_panel.python.setText("")
    settle(app)
    page = window.settings_pages[window.input_settings]
    viewport = page.viewport()
    for control in (window.panels["invivo"].open_button,
                    window.panels["exvivo"].open_button,
                    window.mask_inputs.panels["invivo"].choose,
                    window.mask_inputs.panels["exvivo"].choose,
                    window.aligner.panel.auto_scale, window.aligner.panel.scale_tol):
        rect = QRect(control.mapTo(viewport, QPoint()), control.size())
        assert viewport.rect().contains(rect), (control, rect, viewport.rect())
    panel = window.aligner.panel
    panel.auto_scale.setChecked(False)
    assert panel.config()["scale_tol"] == .05
    panel.scale_tol.setValue(.07)
    assert panel.config()["scale_tol"] == .07
    ex = window.panels["exvivo"]
    assert not ex.range_details.isVisible()


def test_missing_environment_opens_visible_setup(window, app):
    window.seg_panel.python.setText("")
    window.settings_action.setChecked(False)
    with pytest.raises(ValueError, match="Python executable"):
        window._python_path()
    settle(app)
    assert window.sidebar.isVisible()
    assert window.settings_tabs.currentWidget() is window.settings_pages[window.seg_panel]
    assert window.seg_panel.python.visibleRegion().boundingRect().height() > 0
    assert window.environment_banner.isVisible()
    window.seg_panel.python.setText(sys.executable)
    settle(app)
    assert not window.environment_banner.isVisible()


@pytest.mark.parametrize("size", [(920, 600), (960, 640), (1280, 720)])
def test_pair_details_do_not_overlap_plot(window, app, size):
    window.resize(*size)
    cells = window.aligner.cells
    window.tabs.setCurrentWidget(cells)
    cells.show_record(record(), (1000, 1000))
    cells.detail_tabs.setCurrentWidget(cells.pair_details)
    window.aligner.view.results_widget.show()
    settle(app)
    plot = visible_rect(cells.plot_scroll.viewport())
    detail = visible_rect(cells.detail_tabs)
    assert not detail.isEmpty()
    assert cells.pair_details.isVisible()
    assert not cells.plot_scroll.isVisible()
    assert cells.plot_scroll.viewport().isAncestorOf(cells.canvas)
    assert cells.pair_details.table.rowCount() == 2
    cells.pair.setValue(2)
    assert cells.pair_details.table.currentRow() == 1
    cells.detail_tabs.setCurrentWidget(cells.plot_scroll)
    settle(app)
    assert cells.plot_scroll.isVisible()
    assert not cells.pair_details.isVisible()


@pytest.mark.parametrize("size", [(920, 600), (960, 640), (1280, 720)])
@pytest.mark.parametrize("tab", ["across", "view"])
def test_result_plots_and_controls_are_reachable(window, app, size, tab):
    window.resize(*size)
    view = getattr(window.aligner, tab)
    window.tabs.setCurrentWidget(view)
    window.aligner.view.results_widget.show()
    settle(app)
    scroll = view.transform_scroll if tab == "across" else view.plot_scroll
    canvas = view.transform_canvas if tab == "across" else view.canvas
    assert scroll.viewport().isAncestorOf(canvas)
    assert not visible_rect(scroll.viewport()).intersects(
        visible_rect(window.aligner.view.results_widget))
    scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
    settle(app)
    target = canvas if tab == "across" else view.opacity
    bottom = target.mapTo(scroll.viewport(), target.rect().bottomLeft())
    assert 0 <= bottom.y() < scroll.viewport().height()
    if tab == "view":
        assert not visible_rect(canvas).intersects(visible_rect(view.opacity))
        assert not visible_rect(canvas).intersects(visible_rect(view.in_on))
    else:
        flip = view.plots["flip"]
        assert canvas.sceneRect().contains(flip.sceneBoundingRect())


def test_primary_run_button_uses_existing_action(window, app, monkeypatch):
    calls = []
    monkeypatch.setattr(window.pipeline_flow, "start", lambda: calls.append(True))
    assert window.run_action.text() == "Run"
    assert window.run_button.defaultAction() is window.run_action
    assert window.run_button.minimumHeight() >= 40
    window.run_action.setEnabled(True)
    window.run_button.click()
    assert calls == [True]
    window.run_action.setEnabled(False)
    assert not window.run_button.isEnabled()
    window.run_button.click()
    assert calls == [True]


def test_compact_view_menu_reaches_every_page(window, app):
    window.resize(920, 600)
    window.splitter.setSizes([400, 520])
    window.right_splitter.setSizes([290, 230])
    settle(app)
    for index, action in enumerate(window.view_menu.actions()):
        action.trigger()
        settle(app)
        assert window.tabs.currentIndex() == index
        assert window.tabs.currentWidget().isVisible()
        assert window.view_menu_button.visibleRegion().boundingRect().width() > 0


def test_environment_details_collapse_but_remain_accessible(window, app):
    window.show_settings_page(window.seg_panel)
    window.update_environment_summary(dict(analysis_available=True, cellpose_available=False))
    settle(app)
    panel = window.seg_panel
    assert panel.environment_controls.isHidden()
    assert panel.gpu.isVisible()
    assert 'complete masks required' in panel.environment_summary.text()
    panel.environment_toggle.click()
    settle(app)
    assert panel.python.isVisible()
    window.update_environment_summary(dict(analysis_available=False))
    assert panel.environment_controls.isVisible()
    assert 'attention' in panel.environment_summary.text()


def test_run_hint_explains_missing_inputs(window, app):
    assert not window.run_action.isEnabled()
    assert 'in-vivo and ex-vivo' in window.run_action.toolTip()
    assert window.run_hint.isVisible()


def test_loaded_inputs_and_scale_remain_visible_with_setup(window, app, wait_until):
    from trufact_desktop.resources import example_directory
    for role, filename in (("invivo", "in_vivo_M1_2P.tif"), ("exvivo", "ex_vivo_M1_2P.tif")):
        window.load_path(role, example_directory() / filename)
    wait_until(lambda: not window.busy)
    assert set(window.loaded) == {"invivo", "exvivo"}
    test_inputs_scale_and_masks_are_accessible_together(window, app)
    assert window.environment_banner.isVisible()


def test_somaprint_settings_are_a_group_on_the_alignment_page(window, app):
    tabs = window.settings_tabs
    assert [tabs.tabText(i) for i in range(tabs.count())] == ["Inputs", "Segmentation", "Alignment"]
    panel, soma = window.aligner.panel, window.aligner.soma_panel
    assert panel.isAncestorOf(soma)
    window.show_settings_page(soma)
    settle(app)
    assert tabs.currentWidget() is window.settings_pages[panel]
    assert soma.enabled.isVisible()
    pixel_size = window.pixel_calibration.fields["invivo"]
    assert window.input_settings.isAncestorOf(pixel_size)
    assert not soma.isAncestorOf(pixel_size)
    assert not pixel_size.isVisible()
    window.settings_tabs.setCurrentWidget(window.settings_pages[window.input_settings])
    settle(app)
    assert pixel_size.isVisible() and pixel_size.isEnabled()
    assert window.pixel_calibration.confirm["invivo"].isChecked()
    changes = []
    panel.changed.connect(lambda: changes.append("alignment"))
    soma.changed.connect(lambda: changes.append("somaprint"))
    pixel_size.setValue(1.7)
    assert changes == ["somaprint"]
    assert window.aligner.settings(True)["somaprint"]["in_pixel_um"] == 1.7
    soma.enabled.setChecked(False)
    assert window.aligner.settings(True)["somaprint"] is None



def test_view_buttons_sit_under_the_canvas_at_the_right_end(window, app):
    from PyQt6.QtCore import QPoint
    ctrl = window.aligner
    window.resize(1500, 950)

    def top(widget):
        return widget.mapToGlobal(QPoint()).y()

    def right(widget):
        return widget.mapToGlobal(QPoint()).x() + widget.width()

    pages = ((ctrl.view, ctrl.view.canvas, ctrl.view.save_png),
             (ctrl.cells, ctrl.cells.canvas, ctrl.cells.save_png),
             (ctrl.cells.statistics, ctrl.cells.statistics_tabs, ctrl.cells.save_statistics),
             (ctrl.across, ctrl.across.pages, ctrl.across.save_png))
    for page, canvas, save in pages:
        window.tabs.setCurrentWidget(page)
        for _ in range(5):
            app.processEvents()
        assert top(save) >= top(canvas) + canvas.height(), page
        assert abs(right(save) - right(canvas)) <= 30, page
    window.tabs.setCurrentWidget(ctrl.view)
    app.processEvents()
    assert abs(top(ctrl.view.display.toggle) - top(ctrl.view.save_png)) <= 4
    cells = ctrl.cells
    window.tabs.setCurrentWidget(cells)
    app.processEvents()
    assert top(window.result_navigations[1]) < top(cells.pair) < top(cells.matched_on)
    assert abs(top(cells.matched_on) - top(cells.display.toggle)) <= 4
    assert top(cells.display.toggle) < top(cells.fit_pairs)
    assert abs(top(cells.fit_pairs) - top(cells.save_png)) <= 4
    assert right(cells.fit_pairs) < cells.save_png.mapToGlobal(QPoint()).x()
    # Statistics: plots, then plane navigation, then the view row.
    window.tabs.setCurrentWidget(ctrl.cells.statistics)
    app.processEvents()
    navigation, plots = window.result_navigations[2], ctrl.cells.statistics_tabs
    assert top(plots) + plots.height() <= top(navigation)
    assert top(navigation) + navigation.height() <= top(ctrl.cells.save_statistics)


def test_toolbar_groups_and_one_accent_blue(window, app):
    import re
    from pathlib import Path
    from PyQt6.QtWidgets import QToolBar
    import trufact_desktop
    from trufact_desktop.palette import STATUS
    toolbar = window.findChild(QToolBar)
    actions = toolbar.actions()
    names = [window.allow_gpu.text() if toolbar.widgetForAction(action) is window.allow_gpu
             else "|" if action.isSeparator() else action.text() for action in actions]
    assert [name for name in names if name] == ["Settings", "|", "Run", "Stop", "|", "Export", "Save all images…", "|", "Allow GPU", "Plane results"]
    window.resize(window.minimumWidth(), 600)
    window.settings_action.setChecked(False)
    settle(app)
    assert window.allow_gpu.isVisible()
    assert toolbar.actionGeometry(window.export_action).right() < window.allow_gpu.geometry().left()
    assert toolbar.rect().contains(window.allow_gpu.geometry())
    # Settings is the first item: the product name is in the window title bar, not here.
    assert actions[0] is window.settings_action
    qss = (Path(trufact_desktop.__file__).parent / "styles" / "classic.qss").read_text(encoding="utf-8")
    assert set(re.findall(r"background: (#[0-9a-f]{6}); color: white", qss)) == {STATUS}


def test_run_hint_is_fully_inside_the_status_bar(window, app):
    window.resize(1280, 720)
    for _ in range(5):
        app.processEvents()
    hint = window.run_hint
    assert hint.isVisible() and hint.text()
    assert hint.width() >= hint.fontMetrics().horizontalAdvance(hint.text())
    assert hint.geometry().right() <= window.statusBar().width()

def test_empty_result_pages_show_one_centred_sentence(window, app):
    ctrl = window.aligner
    ctrl.refresh()
    hints = ((ctrl.view.empty, "Load both images, then select Run."),
             (ctrl.cells.empty, "Select Run to see matched cells."),
             (ctrl.cells.distribution.empty, "Select Run to see SomaPrint statistics."),
             (ctrl.across.empty, "Select Run to compare planes."),
             (ctrl.across.count_empty, "Select Run to compare planes."))
    notices = (ctrl.view.notice, ctrl.cells.notice, ctrl.cells.statistics_notice, ctrl.across.notice)
    headers = (ctrl.view.result_header, ctrl.cells.result_header, ctrl.cells.statistics_header,
               ctrl.across.result_header)
    for hint, text in hints:
        assert hint.text() == text and not hint.isHidden()
    assert all(notice.isHidden() for notice in notices)
    assert all(header.label.isHidden() for header in headers)
    assert ctrl.cells.distribution.note.isHidden() and ctrl.across.coverage.text() == ""
    # Replaced inputs after a run: the same place says so.
    ctrl.inputs_changed_after_run = True
    ctrl.show_empty_state()
    assert all(hint.text() == "Inputs changed; select Run again." for hint, _ in hints)
    ctrl.inputs_changed_after_run = False
    # With a run to show, the sentences are gone and the headings are back.
    ctrl.result_snapshot = object()
    try:
        ctrl.show_empty_state()
        assert all(hint.isHidden() for hint, _ in hints if hint is not ctrl.cells.distribution.empty)
        headers[0].clear("Plane 3 · No completed result.")
        assert not headers[0].label.isHidden()
    finally:
        ctrl.result_snapshot = None
        ctrl.show_empty_state()


def test_layer_switches_have_short_names_and_colour_dots(window):
    from PyQt6.QtWidgets import QLabel
    view, cells = window.aligner.view, window.aligner.cells
    assert [view.in_on.text(), view.ex_on.text()] == ["In-vivo", "Ex-vivo"]
    assert not any(box.icon().isNull() for box in (view.in_on, view.ex_on, cells.matched_on, cells.unmatched_on))
    assert cells.lines_on.icon().isNull()
    # Unmatched shows both colours in one dot, so the row is no wider than it has to be.
    assert cells.unmatched_on.iconSize() == cells.matched_on.iconSize()
    image = cells.unmatched_on.icon().pixmap(cells.unmatched_on.iconSize()).toImage()
    middle = image.height() // 2
    left, right = image.pixelColor(2, middle), image.pixelColor(image.width() - 3, middle)
    assert left.green() > left.blue() and right.blue() > right.green()  # green half, magenta half
    assert cells.fit_pairs.text() == "Fit pairs" and "white" in cells.pair.toolTip()
    assert not any("yellow at ex-vivo" in label.text() for label in cells.findChildren(QLabel))


def test_plane_navigation_uses_one_row_only_when_there_is_room(app):
    from trufact_desktop.plane_navigation import PlaneNavigation
    bar = PlaneNavigation()
    bar.set_planes(range(1, 30))
    bar.show()
    for width, one_row in ((900, True), (300, False), (900, True)):
        bar.resize(width, bar.sizeHint().height() if one_row else 80)
        settle(app)
        assert bar.one_row is one_row
        same_row = abs(bar.number.geometry().center().y() - bar.slider.geometry().center().y()) <= 6
        assert same_row is one_row and not bar.number.geometry().intersects(bar.slider.geometry())
        assert bar.slider.width() >= 150
    bar.close()


def test_cell_matches_rows_fit_the_smallest_window_without_sideways_scrolling(window, app):
    cells = window.aligner.cells
    window.resize(920, 600)
    window.settings_action.setChecked(True)
    window.results_action.setChecked(True)
    window.tabs.setCurrentWidget(cells)
    settle(app)
    assert cells.plot_content.minimumSizeHint().width() <= cells.plot_scroll.viewport().width()
    assert not cells.plot_scroll.horizontalScrollBar().isVisible()
