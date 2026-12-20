"""One refined appearance preserves legacy preferences and desktop interactions."""
from copy import deepcopy
import sys

import numpy as np
import pytest
from PyQt6.QtCore import QSettings, Qt
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QAbstractButton

from trufact_desktop.window import MainWindow
from test_alignment import prepare
from test_review_controls import record


def assert_no_appearance_picker(window):
    assert not any(button.text().replace("&", "") == "Appearance"
                   for button in window.findChildren(QAbstractButton))
    assert not {"Appearance", "Workbench", "Classic"}.intersection(
        action.text().replace("&", "") for action in window.findChildren(QAction))


@pytest.mark.parametrize("legacy_theme", [None, "classic", "workbench", "retired-theme"])
def test_legacy_preference_uses_same_style_without_losing_settings(
        window, app, tmp_path, legacy_theme):
    path = str(tmp_path / "legacy.ini")
    settings = QSettings(path, QSettings.Format.IniFormat)
    saved = {"cellpose_python": sys.executable,
             "export/last_folder": str(tmp_path / "exports"),
             "figures/last_folder": str(tmp_path / "figures"),
             "layout/window_maximized": False}
    for key, value in saved.items():
        settings.setValue(key, value)
    if legacy_theme is not None:
        settings.setValue("appearance/theme", legacy_theme)
    settings.sync()
    restored = MainWindow(settings=settings, cache_root=tmp_path / "legacy-cache")
    try:
        restored.show()
        app.processEvents()
        assert restored.styleSheet() and restored.styleSheet() == window.styleSheet()
        assert_no_appearance_picker(restored)
        assert all(viewer.empty_hint.isVisible() for viewer in restored.viewers.values())
        assert restored.seg_panel.python.text() == saved["cellpose_python"]
        assert restored.settings_action.isChecked()
        assert not restored.results_action.isChecked()
        for key, value in saved.items():
            assert settings.value(key) == value
    finally:
        restored.close()
        restored.deleteLater()
        app.processEvents()
    settings.sync()
    reopened = QSettings(path, QSettings.Format.IniFormat)
    for key, value in saved.items():
        assert reopened.value(key, type=type(value)) == value


def test_view_navigation_preserves_inputs_masks_config_and_results(window, app, wait_until, tmp_path):
    prepare(window, wait_until, tmp_path)
    assert all(viewer.empty_hint.isHidden() for viewer in window.viewers.values())
    result = record()
    window.aligner.records = {1: result}
    window.aligner.export_payload = {"marker": "unchanged results"}
    cells = window.aligner.cells
    cells.show_record(result, (1000, 1000))
    window.tabs.setCurrentWidget(cells)
    cells.pair.setValue(2)
    inputs = dict(window.loaded)
    masks = {key: value["masks"] for key, value in window.segment_results.items()}
    config = deepcopy(window.aligner.settings(True))
    payload = window.aligner.export_payload
    points = np.array(cells.matched_ex.getData())
    style = window.styleSheet()

    window.settings_action.setChecked(False)
    window.settings_action.setChecked(True)
    window.results_action.setChecked(True)
    window.results_action.setChecked(False)
    window.tabs.setCurrentIndex(0)
    window.tabs.setCurrentWidget(cells)
    cells.detail_tabs.setCurrentWidget(cells.pair_details)
    table = cells.pair_details.table
    table.sortItems(3, Qt.SortOrder.DescendingOrder)
    app.processEvents()
    assert table.item(0, 0).text() == "2"
    assert cells.pair.value() == 2
    cells.detail_tabs.setCurrentWidget(cells.plot_scroll)
    app.processEvents()

    assert window.styleSheet() == style
    assert_no_appearance_picker(window)
    assert window.aligner.settings(True) == config
    assert all(window.loaded[key] is value for key, value in inputs.items())
    assert all(window.segment_results[key]["masks"] is value for key, value in masks.items())
    assert window.aligner.records[1] is result
    assert window.aligner.export_payload is payload
    assert window.tabs.currentWidget() is cells
    np.testing.assert_array_equal(cells.matched_ex.getData(), points)
    # The controls keep their existing connections and separate scale settings.
    window.aligner.panel.auto_scale.setChecked(True)
    assert window.aligner.panel.config()["scale_tol"] == .2
    window.aligner.panel.auto_scale.setChecked(False)
    assert window.aligner.settings(True) == config


def test_result_table_keeps_text_selection_and_plane_sorting(window, app):
    view = window.aligner.view
    view.reset([1, 3])
    for plane in (1, 3):
        view.put(dict(plane=plane, ok=True, scale=1.3, theta=27, flip=False,
                      tx=70, ty=220, R=np.eye(2), t=[220, 70],
                      final_verify=60, final_inliers=70,
                      coarse_verify=55, coarse_inliers=75, backend="numba",
                      sp_status="done", assessment="correct", sp_n_final=60 + plane))
    view.set_ranking([3, 1], complete=True)
    window.results_action.setChecked(True)
    app.processEvents()
    assert view.table.item(0, 0).text() == "3"
    assert view.table.item(0, 11).text() == "supported"
    assert view.table.item(0, 12).text() == "63"
    selected = []
    view.plane_requested.connect(selected.append)
    view.table.selectRow(view.rows[3])
    assert selected[-1] == 3
    assert all(view.table.columnWidth(column) > 0 and not view.table.isColumnHidden(column)
               for column in (13, 0, 11, 12))
    view.sort_order.setCurrentText("Plane number")
    assert view.table.item(0, 0).text() == "1"
    assert view.table.item(view.table.currentRow(), 0).text() == "3"
    image = np.zeros((8, 8))
    view.show_record(view.display_records[3], image, image)
    assert view.summary.textFormat() == Qt.TextFormat.RichText
    view.show_record(dict(plane=1, ok=False, error="<plane unavailable>"), image, image)
    assert view.summary.textFormat() == Qt.TextFormat.RichText
    assert "Viewing plane 1 · not aligned" in view.result_header.plain_text
    # The window shows a plain sentence; the unrecognized raw message is left to Plane details.
    assert view.summary.toolTip() == "This plane could not be processed. See Plane details for the raw message."


def test_inputs_masks_and_scale_remain_accessible(window, app):
    from test_usability_layout import test_inputs_scale_and_masks_are_accessible_together
    test_inputs_scale_and_masks_are_accessible_together(window, app)


def test_live_ranking_reuses_cells_and_preserves_the_selected_sparse_plane(window, app):
    view = window.aligner.view
    planes = [2, 12, 32, 120]
    view.reset(planes)
    view.table.selectRow(view.rows[32])
    original = [view.table.item(view.rows[32], i) for i in range(view.table.columnCount())]
    for ranking in ([12], [32, 120], [2, 12, 120, 32], [120, 32, 2, 12]):
        view.set_ranking(ranking)
        app.processEvents()
        order = list(ranking) + [z for z in planes if z not in ranking]
        assert [int(view.table.item(i, 0).text()) for i in range(len(planes))] == order
        assert view.table.currentRow() == order.index(32)
        assert all(view.table.item(view.rows[32], i) is cell for i, cell in enumerate(original))
    view.sort_order.setCurrentText("Plane number")
    assert [int(view.table.item(i, 0).text()) for i in range(len(planes))] == planes
    assert view.table.currentRow() == 2
