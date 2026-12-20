"""Cellpose models available in the selected external Python environment."""
from pathlib import Path

from PyQt6.QtCore import QSignalBlocker, Qt, pyqtSignal
from PyQt6.QtWidgets import QComboBox, QFileDialog


class SegModelPicker(QComboBox):
    textChanged = pyqtSignal(str)
    opened = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(8)
        self.setAccessibleName("Cellpose model")
        self._selected = "cpsam"
        self.set_models([])
        self.currentIndexChanged.connect(self._select)
        self.activated.connect(self._browse)

    def text(self):
        return self._selected

    def setText(self, reference):
        index = self.findData(reference)
        if index < 0:
            index = self.count() - 1
            self._insert_model(index, reference)
        self.setCurrentIndex(index)

    def _insert_model(self, index, reference):
        label = "Cellpose-SAM (cpsam)" if reference == "cpsam" else Path(reference).name
        self.insertItem(index, label, reference)
        self.setItemData(index, reference, Qt.ItemDataRole.ToolTipRole)

    def set_models(self, references):
        # Preserve the selected recipe while a background check updates the menu.
        was_open = self.view().isVisible()
        with QSignalBlocker(self):
            self.clear()
            for reference in dict.fromkeys(["cpsam", *references, self._selected]):
                self._insert_model(self.count(), reference)
            self.addItem("Browse for model weights…")
            self.setCurrentIndex(self.findData(self._selected))
        self.setToolTip(self._selected)
        if was_open:
            super().showPopup()

    def set_finding(self):
        index = self.count() - 1
        self.insertItem(index, "Finding installed models…")
        self.model().item(index).setEnabled(False)

    def showPopup(self):
        self.opened.emit()
        super().showPopup()

    def _select(self, index):
        reference = self.itemData(index)
        if reference is not None and reference != self._selected:
            self._selected = reference
            self.setToolTip(reference)
            self.textChanged.emit(reference)

    def _browse(self, index):
        if self.itemData(index) is None:
            self.setCurrentIndex(self.findData(self._selected))
            path, _ = QFileDialog.getOpenFileName(self, "Choose Cellpose model weights")
            if path:
                self.setText(path)
