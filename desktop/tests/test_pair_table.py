"""Numeric sorting, stable pair identity and view lifecycle."""
from copy import deepcopy
import numpy as np
import pytest
from PyQt6.QtCore import Qt
from trufact_desktop.pair_table import PairDetails
from trufact_desktop.cell_view import CellMatchesView


def soma():
    return dict(id1=[9, 1, 4], id2=[3, 7, 2],
        xy_in=[[i, i*2] for i in range(10)], xy_ex=[[i+1, i*3] for i in range(10)],
        pairs=[dict(score=2., posterior=1e-20, LR=1e-15, pvalue=1e-100),
               dict(score=100., posterior=None, LR=.001, pvalue=0.),
               dict(score=10., posterior=.2, LR=.05, pvalue=.01)],
        iterations=[], converged=False)


def record():
    return dict(ok=True, plane=1, sp_status="done", assessment="correct", sp_n_final=3, soma=soma())


@pytest.mark.parametrize("order", [Qt.SortOrder.AscendingOrder, Qt.SortOrder.DescendingOrder])
def test_numeric_order_missing_and_raw_precision(app, order):
    panel = PairDetails()
    data = soma()
    previous = deepcopy(data)
    panel.show_pairs(data)
    table = panel.table
    table.sortItems(3, order)
    expected = [2.,10.,100.] if order == Qt.SortOrder.AscendingOrder else [100.,10.,2.]
    assert [table.item(i,3).value for i in range(3)] == expected
    table.sortItems(4, order)
    assert table.item(2,4).text() == "—"
    assert table.item(2,4).value is None
    item = panel.items[1]
    assert table.item(item.row(),6).value == 1e-100
    assert table.item(item.row(),6).text() == "1.00e-100"
    assert table.item(item.row(),6).toolTip() == "1e-100"
    assert [table.item(panel.items[n].row(),3).text() for n in (1, 2, 3)] == ["2.000", "100.000", "10.000"]
    assert [table.item(panel.items[n].row(),5).text() for n in (1, 2, 3)] == ["1.00e-15", "0.0010", "0.0500"]
    # An exact zero from the shared statistics is a value below float64 range.
    assert table.item(panel.items[2].row(),6).text() == "< 1e-300"
    assert table.item(panel.items[2].row(),6).value == 0
    table.sortItems(1, order)
    assert [int(table.item(i,1).text()) for i in range(3)] == (
        [2,5,10] if order == Qt.SortOrder.AscendingOrder else [10,5,2])
    assert data == previous
    panel.deleteLater()


def test_bidirectional_selection_survives_sorting(app):
    view = CellMatchesView()
    view.show_record(record(), (100,100))
    table = view.pair_details.table
    view.pair.setValue(3)
    table.sortItems(3, Qt.SortOrder.DescendingOrder)
    assert table.currentItem().data(Qt.ItemDataRole.UserRole) == 2
    table.setCurrentCell(0,3)  # highest score belongs to original pair 2
    assert view.pair.value() == 2
    np.testing.assert_allclose(view.highlight.getData()[0], [view.a[1,0], view.b[7,0]])
    view.matched_ex.sigClicked.emit(view.matched_ex, [view.matched_ex.points()[0]], None)
    assert view.pair.value() == 1
    assert table.currentItem().data(Qt.ItemDataRole.UserRole) == 0
    # The selected-pair line uses the table's formats for the same values.
    assert view.pair_info.text().endswith("Score 2.000")
    assert [table.isColumnHidden(col) for col in range(7)] == [False] * 4 + [True] * 3
    view.resize(900, 500)
    view.show()
    view.detail_tabs.setCurrentWidget(view.pair_details)
    widths = [table.columnWidth(col) for col in range(4)]
    assert sum(widths) >= table.viewport().width() - 4 and max(widths) - min(widths) <= 2
    assert table.currentRow() == 2
    view.pair.setValue(0)
    assert not table.selectedItems() and table.currentItem() is None
    assert view.highlight.getData()[0] is None
    assert view.pair_info.text() == "No final pair selected."
    view.deleteLater()


def test_table_selection_follows_offscreen_pair_without_zooming_visible_pair(app):
    view = CellMatchesView()
    view.resize(1000, 600)
    view.show()
    data = record()
    data["soma"]["xy_in"][9] = [10, 10]
    data["soma"]["xy_ex"][3] = [11, 11]
    data["soma"]["xy_in"][1] = [1000, 1000]
    data["soma"]["xy_ex"][7] = [1001, 1001]
    view.show_record(data, (1200, 1200))
    view.canvas.setRange(xRange=(0, 40), yRange=(0, 40), padding=0)
    app.processEvents()
    table = view.pair_details.table
    view.pair.setValue(0)
    initial_view = np.asarray(view.canvas.viewRange())
    table.setCurrentCell(view.pair_details.items[1].row(), 3)
    near_view = np.asarray(view.canvas.viewRange())
    np.testing.assert_allclose(near_view, initial_view)
    table.setCurrentCell(view.pair_details.items[2].row(), 3)
    far_view = np.asarray(view.canvas.viewRange())
    assert view.pair.value() == 2
    assert np.all(far_view[:, 0] <= [1000, 1000])
    assert np.all(far_view[:, 1] >= [1001, 1001])
    np.testing.assert_allclose(np.diff(far_view), np.diff(near_view))
    table.setCurrentCell(view.pair_details.items[2].row(), 4)
    np.testing.assert_allclose(view.canvas.viewRange(), far_view)
    view.close()
    view.deleteLater()


@pytest.mark.parametrize("status", ["failed","stopped","off","alignment_failed","empty"])
def test_switching_to_unfinished_or_empty_clears_previous_pairs(app, status):
    view = CellMatchesView()
    view.show_record(record(), (100,100))
    assert view.pair_details.table.rowCount() == 3
    other = record()
    other["plane"] = 2
    if status == "alignment_failed":
        other.update(ok=False,error="Too few cells")
    elif status == "empty":
        other["soma"].update(id1=[],id2=[],pairs=[])
        other["sp_n_final"] = 0
    else:
        other["sp_status"] = status
        other["sp_n_final"] = None
    view.show_record(other,(100,100))
    assert view.pair_details.table.rowCount() == 0
    assert not view.pair_details.items
    assert not view.pair_details.table.selectedItems()
    view.show_record(record(), (100,100))
    assert view.pair_details.table.rowCount() == 3
    assert view.pair_details.table.currentItem().data(Qt.ItemDataRole.UserRole) == 0
    view.deleteLater()


def test_switching_planes_keeps_sort_but_uses_new_pair_ids(app):
    view = CellMatchesView()
    view.show_record(record(), (100,100))
    table = view.pair_details.table
    table.sortItems(3,Qt.SortOrder.DescendingOrder)
    other = record()
    other["plane"] = 3
    other["soma"]["pairs"][0]["score"] = 200
    view.show_record(other,(100,100))
    assert table.horizontalHeader().sortIndicatorSection() == 3
    assert table.item(0,3).value == 200
    assert table.currentItem().data(Qt.ItemDataRole.UserRole) == 0
    view.deleteLater()
