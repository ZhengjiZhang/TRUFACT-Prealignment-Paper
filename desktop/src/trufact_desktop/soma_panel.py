"""SomaPrint settings mirroring the shared SomaPrintParams contract.

Shown as one group at the end of the Alignment settings page.
"""
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QFormLayout, QCheckBox, QGroupBox, QPushButton, QComboBox, QLabel
from .align_panel import AlignPanel


class SomaPanel(QWidget):
    changed = pyqtSignal()
    run_requested = pyqtSignal()

    def __init__(self, invivo_pixel_size):
        super().__init__()
        self._invivo_pixel_size = invivo_pixel_size
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        group = QGroupBox("SomaPrint")
        outer.addWidget(group)
        layout = QVBoxLayout(group)
        self.enabled = QCheckBox("Enable SomaPrint")
        self.enabled.setChecked(True)
        layout.addWidget(self.enabled)
        pixel_hint = QLabel("SomaPrint uses the in-vivo pixel size from Inputs.")
        pixel_hint.setWordWrap(True)
        layout.addWidget(pixel_hint)
        self.advanced_button = QPushButton("Advanced settings")
        self.advanced_button.setCheckable(True)
        layout.addWidget(self.advanced_button)
        self.advanced = QGroupBox("Advanced SomaPrint")
        form = QFormLayout(self.advanced)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.fields = {}
        for key, label, low, high, default, integer in (
            ("n_vec1", "Initial neighbors", 2, 100, 15, True),
            ("n_vec2", "Anchor neighbors", 2, 100, 10, True),
            ("sigma_um", "Distance scale (µm)", 1, 2000, 100., False),
            ("anchor_sigma_um", "Anchor distance scale (µm)", 1, 5000, 250., False),
            ("lr_first", "Initial LR threshold", .001, .999, .05, False),
            ("lr_rest", "Later LR threshold", .001, .999, .05, False),
            ("nitermin", "Minimum iterations", 1, 100, 3, True),
            ("nitermax", "Maximum iterations", 1, 100, 10, True),
        ):
            field = AlignPanel.number(low, high, default, integer=integer)
            self.fields[key] = field
            form.addRow(label, field)
            field.valueChanged.connect(self.changed)
        self.method = QComboBox()
        self.method.addItem("Second-best reference", 1)
        self.method.addItem("Low-score reference", 2)
        form.addRow("Statistical reference", self.method)
        self.method.currentIndexChanged.connect(self.changed)
        layout.addWidget(self.advanced)
        self.advanced.hide()
        self.advanced_button.toggled.connect(self.advanced.setVisible)
        self.enabled.toggled.connect(self._enabled)
        invivo_pixel_size.valueChanged.connect(self.changed)
        self.run = QPushButton("Analyze existing masks")
        self.run.clicked.connect(self.run_requested)
        self.advanced.layout().addRow(self.run)
        self.note = QLabel("Run includes SomaPrint when enabled.")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)

    def _enabled(self, enabled):
        self.advanced.setEnabled(enabled)
        self.note.setText("Run includes SomaPrint when enabled." if enabled else
                          "Alignment only; no SomaPrint assessment.")
        self.changed.emit()

    def config(self):
        if not self.enabled.isChecked():
            return None
        return dict(in_pixel_um=self._invivo_pixel_size.value(), method=self.method.currentData(),
                    **{key: control.value() for key, control in self.fields.items()})

    def validate(self):
        if self.enabled.isChecked() and self.fields["nitermin"].value() > self.fields["nitermax"].value():
            raise ValueError("Minimum SomaPrint iterations must not exceed maximum iterations.")
