"""Sortable pair inspection (final or candidate pairs) using stable original pair indices."""
import math
from pathlib import Path
from .export_data import cell_pair_rows, write_export
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QLabel, QTableWidget,
    QTableWidgetItem, QAbstractItemView, QHeaderView, QPushButton, QFileDialog, QMessageBox, QHBoxLayout)


def number_text(value, style):
    """One format per column: whole IDs, scores to 3 decimals, small quantities in e-notation."""
    if style == "integer":
        return str(int(value))
    if style == "score":
        return f"{value:.3f}"
    if value == 0:
        return "< 1e-300"  # below float64 range in the shared statistics, not an exact zero
    return f"{value:.4f}" if 1e-3 <= abs(value) < 1e4 else f"{value:.2e}"


class NumberItem(QTableWidgetItem):
    def __init__(self, value, pair_index, style="small"):
        self.value = value if value is not None and math.isfinite(value) else None
        super().__init__("—" if self.value is None else number_text(value, style))
        self.setData(Qt.ItemDataRole.UserRole, pair_index)
        self.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setToolTip("Not available" if self.value is None else str(value))

    def __lt__(self, other):
        if self.value is None or other.value is None:
            if self.value is None and other.value is None:
                return False
            descending = self.tableWidget().horizontalHeader().sortIndicatorOrder() == Qt.SortOrder.DescendingOrder
            return descending if self.value is None else not descending
        return self.value < other.value


class PairDetails(QWidget):
    pair_selected = pyqtSignal(int)

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        self.note = QLabel("No final pairs available.")
        self.note.setWordWrap(True)
        header = QHBoxLayout()
        header.addWidget(self.note, 1)
        self.save_csv = QPushButton("Save table…")
        self.save_csv.setEnabled(False)
        self.save_csv.clicked.connect(self.save_table)
        header.addWidget(self.save_csv)
        layout.addLayout(header)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Pair", "In-vivo ID", "Ex-vivo ID", "Score", "Posterior", "LR", "p-value"])
        for col, tip in enumerate([
            "Original pair number; sorting does not change pair identity.",
            "1-based position in the filtered in-vivo cell list, not a mask label.",
            "1-based position in the filtered ex-vivo cell list, not a mask label.",
            "SomaPrint score.", "Probability of the low-score component.",
            "Likelihood ratio used by SomaPrint.", "Right-tail probability under H0."]):
            self.table.horizontalHeaderItem(col).setToolTip(tip)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        # The visible columns share the full width, so the table is not bunched on the left.
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        # Posterior, LR and p-value stay in the model and the JSON export; the table
        # shows the columns a reviewer acts on.
        for col in (4, 5, 6):
            self.table.setColumnHidden(col, True)
        self.table.setSortingEnabled(True)
        self.table.sortItems(0, Qt.SortOrder.AscendingOrder)
        self.table.currentItemChanged.connect(self._selected)
        layout.addWidget(self.table, 1)
        note = QLabel("Cell IDs are 1-based analysis-list positions, not original mask labels.")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.items = {}

    def save_table(self):
        rows = list(cell_pair_rows(self.record, candidate=self.candidate))
        ordered = [rows[self.table.item(i, 0).data(Qt.ItemDataRole.UserRole)]
                   for i in range(self.table.rowCount())]
        kind = "candidate" if self.candidate else "final"
        name = f"plane_{self.record['plane']:03d}_{kind}_cell_pairs.csv"
        dest, _ = QFileDialog.getSaveFileName(self, "Save cell pairs", name, "CSV (*.csv)")
        if dest:
            path = Path(dest)
            try:
                write_export(None, {path: "pairs"}, overwrite=True, pair_rows=ordered)
            except OSError as exc:
                QMessageBox.warning(self, "Could not save pair table", str(exc))

    def clear(self):
        self.record = None
        self.save_csv.setEnabled(False)
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        self.items.clear()
        self.table.blockSignals(False)
        self.note.setText("No final pairs available.")

    def show_pairs(self, soma, candidate=False, record=None):
        """Final pairs of a completed run, or the candidate pairs of an unfinished one."""
        self.clear()
        id1, id2, pairs = (soma[("candidate_" if candidate else "") + key] for key in ("id1", "id2", "pairs"))
        self.table.blockSignals(True)
        self.table.setSortingEnabled(False)
        self.record, self.candidate = record, candidate
        self.save_csv.setEnabled(record is not None and bool(len(id1)))
        self.table.setRowCount(len(id1))
        for index, (a, b, stat) in enumerate(zip(id1, id2, pairs, strict=True)):
            values = [index + 1, a + 1, b + 1, *(stat.get(k) for k in ("score", "posterior", "LR", "pvalue"))]
            for col, value in enumerate(values):
                item = NumberItem(value, index, "integer" if col < 3 else "score" if col == 3 else "small")
                self.table.setItem(index, col, item)
                if col == 0:
                    self.items[index + 1] = item
        self.table.setSortingEnabled(True)
        self.table.blockSignals(False)
        kind = f"candidate pairs from iteration {soma.get('candidate_iteration')}" if candidate else "final pairs"
        self.note.setText(f"{len(self.items)} {kind} · Select a row to highlight its cells.")

    def _selected(self, current, previous):
        self.pair_selected.emit(0 if current is None else current.data(Qt.ItemDataRole.UserRole) + 1)

    def select_pair(self, number):
        self.table.blockSignals(True)
        item = self.items.get(number)
        if item is None:
            self.table.clearSelection()
            self.table.setCurrentItem(None)
        else:
            self.table.setCurrentItem(item)
            self.table.selectRow(item.row())
            self.table.scrollToItem(item, QAbstractItemView.ScrollHint.EnsureVisible)
        self.table.blockSignals(False)
