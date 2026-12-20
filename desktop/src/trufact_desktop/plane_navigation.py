"""One ex-vivo selection shared by the result tabs and ranking table."""
from bisect import bisect_left, bisect_right
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QWidget, QGridLayout, QHBoxLayout, QLabel, QSpinBox, QPushButton


from .widgets import PositionSlider


class PlaneNumber(QSpinBox):
    def stepBy(self, steps):
        planes = self.parent().planes
        if planes:
            index = (bisect_right(planes, self.value()) + steps - 1 if steps > 0
                     else bisect_left(planes, self.value()) + steps)
            if steps:
                self.setValue(planes[max(0, min(len(planes) - 1, index))])


class PlaneNavigation(QWidget):
    plane_requested = pyqtSignal(int)

    def __init__(self):
        super().__init__()
        self.planes = []
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(8, 2, 8, 2)
        self.caption = QLabel("Viewing plane")
        self.previous = QPushButton("◀")
        self.next = QPushButton("▶")
        self.previous.setToolTip("Previous plane")
        self.next.setToolTip("Next plane")
        for button in (self.previous, self.next):
            button.setFixedWidth(32)
        self.number = PlaneNumber(self)
        self.number.setKeyboardTracking(False)
        self.number.setRange(1, 1)
        self.slider = PositionSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.note = QLabel("No images loaded")
        self.second = QHBoxLayout()  # arrows and slider, when they need a row of their own
        self.grid.addLayout(self.second, 1, 0, 1, 6)
        self.one_row = None
        self._arrange(False)
        self.slider.valueChanged.connect(self._index_changed)
        self.number.valueChanged.connect(self._number_changed)
        self.previous.clicked.connect(self.number.stepDown)
        self.next.clicked.connect(self.number.stepUp)
        self.setEnabled(False)

    # Below this width the slider would be too short beside the other controls.
    ONE_ROW_WIDTH = 520

    def _arrange(self, one_row):
        if one_row == self.one_row:
            return
        self.one_row = one_row
        widgets = (self.caption, self.number, self.previous, self.slider, self.next, self.note)
        for widget in widgets:
            self.grid.removeWidget(widget)
            self.second.removeWidget(widget)
        for column in range(6):
            self.grid.setColumnStretch(column, 0)
        if one_row:  # caption, number, arrow, slider, arrow, rank
            for column, widget in enumerate(widgets):
                self.grid.addWidget(widget, 0, column)
            self.grid.setColumnStretch(3, 1)
        else:        # caption, number ... rank / arrow, slider, arrow
            self.grid.addWidget(self.caption, 0, 0)
            self.grid.addWidget(self.number, 0, 1)
            self.grid.addWidget(self.note, 0, 5, Qt.AlignmentFlag.AlignRight)
            self.grid.setColumnStretch(2, 1)
            self.second.addWidget(self.previous)
            self.second.addWidget(self.slider, 1)
            self.second.addWidget(self.next)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._arrange(event.size().width() >= self.ONE_ROW_WIDTH)

    def set_planes(self, planes):
        planes = sorted(set(planes))
        if planes == self.planes:
            return
        self.planes = planes
        for control in (self.number, self.slider):
            control.blockSignals(True)
        self.number.setRange(min(planes) if planes else 1, max(planes) if planes else 1)
        self.slider.setRange(0, max(0, len(planes) - 1))
        for control in (self.number, self.slider):
            control.blockSignals(False)
        self.setEnabled(bool(planes))
        if not planes:
            self.note.setText("No images loaded")

    def select_plane(self, plane, rank=None):
        if not self.planes:
            return
        inside = plane in self.planes
        index = self.planes.index(plane) if inside else min(
            range(len(self.planes)), key=lambda i: abs(self.planes[i] - plane))
        for control in (self.number, self.slider):
            control.blockSignals(True)
        self.slider.setValue(index)
        self.number.setRange(min(1, plane), max(self.planes[-1], plane))
        self.number.setValue(plane)
        for control in (self.number, self.slider):
            control.blockSignals(False)
        self.previous.setEnabled(plane > self.planes[0])
        self.next.setEnabled(plane < self.planes[-1])
        self.note.setText((f"Rank {rank}" if rank is not None else f"{len(self.planes)} planes")
                          if inside else "Outside run selection")

    def _index_changed(self, index):
        if self.planes:
            self.plane_requested.emit(self.planes[index])

    def _number_changed(self, plane):
        if self.planes:
            # Typed values between analyzed slices select the nearest available slice.
            target = min(self.planes, key=lambda p: abs(p - plane))
            self.plane_requested.emit(target)
