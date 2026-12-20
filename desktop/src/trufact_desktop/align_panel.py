"""Registration settings; plain values are converted by the external shared core."""
from PyQt6.QtCore import pyqtSignal
from .widgets import CompactDoubleSpinBox
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QFormLayout, QGroupBox, QCheckBox,
    QDoubleSpinBox, QSpinBox, QPushButton, QLabel, QSizePolicy)


class AlignPanel(QWidget):
    changed = pyqtSignal()
    run_requested = pyqtSignal()

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        title = QLabel("Alignment settings")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)
        self.scale_group = scale = QGroupBox("Scale")
        form = QFormLayout(scale)
        form.setVerticalSpacing(3)
        self.auto_scale = QCheckBox("Auto-detect scale")
        self.auto_scale.setChecked(True)
        form.addRow(self.auto_scale)
        self.lock_scale = self.number(0.01, 100, 1.8, compact=True)
        self.lock_scale.setDecimals(6)
        self.scale_tol = self.number(0.01, 0.99, 0.2, compact=True)
        self._scale_mode = True
        self._scale_tolerances = {True: 0.20, False: 0.05}
        form.addRow("Scale", self.lock_scale)
        form.addRow("Search tolerance (±)", self.scale_tol)
        self.pixel_scale_hint = QLabel("Scale from pixel sizes: —")
        self.pixel_scale_hint.setWordWrap(True)
        self.use_pixel_scale = QCheckBox("Use as starting scale")
        self.use_pixel_scale.setEnabled(False)
        self.use_pixel_scale.setToolTip("Use in-vivo µm/px ÷ ex-vivo µm/px as the center of the scale search.")
        form.addRow(self.pixel_scale_hint, self.use_pixel_scale)
        self._pixel_scale = None
        self.use_pixel_scale.toggled.connect(self._use_pixel_scale)
        self.scale_tol.setToolTip("Fraction of the scale estimate; 0.20 means ±20%.")
        self.auto_scale.toggled.connect(self._switch_scale_mode)
        self.lock_scale.setEnabled(False)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        layout.addWidget(scale)
        self.search_group = common = QGroupBox("Search")
        form = QFormLayout(common)
        self.flip = QCheckBox("Also search mirrored orientation")
        self.flip.setChecked(True)
        form.addRow(self.flip)
        self.gpu = QCheckBox("Use GPU for alignment")
        self.gpu.setChecked(True)
        form.addRow(self.gpu)
        self.k = self.number(3, 40, 15, integer=True)
        self.k_b = self.number(3, 50, 20, integer=True)
        self.candidates = self.number(1, 200, 30, integer=True)
        form.addRow("In-vivo triangle neighbors", self.k)
        form.addRow("Ex-vivo triangle neighbors", self.k_b)
        form.addRow("Nearest triangle shapes", self.candidates)
        self.restore = QPushButton("Restore paper search settings")
        self.restore.setToolTip("Restore both orientations, automatic scale (±20%), "
                                "15 / 20 neighbors, 30 shapes, 12 px radius and 0.10 tolerance.")
        self.restore.clicked.connect(self.restore_search)
        form.addRow(self.restore)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        layout.addWidget(common)
        self.advanced_button = QPushButton("Advanced settings")
        self.advanced_button.setCheckable(True)
        layout.addWidget(self.advanced_button)
        self.advanced = QGroupBox("Advanced alignment")
        advanced = QFormLayout(self.advanced)
        self.radius = self.number(1, 200, 12)
        self.tolerance = self.number(0.001, 1, 0.1)
        advanced.addRow("Inlier radius (ex-vivo px)", self.radius)
        advanced.addRow("Descriptor tolerance", self.tolerance)
        protocol = QLabel(
            "All accepted transforms are scored. Up to 20 groups per orientation are "
            "checked using the best 4 of 10 neighbor vectors. Up to 5 refits follow.")
        protocol.setWordWrap(True)
        protocol.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        advanced.addRow(protocol)
        advanced.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        layout.addWidget(self.advanced)
        self.advanced.hide()
        self.advanced_button.toggled.connect(self.advanced.setVisible)
        self.run = QPushButton("Align selected planes")
        self.run.clicked.connect(self.run_requested)
        advanced.addRow(self.run)
        self.message = QLabel("Use Run for all stages. Alignment-only is available under Advanced settings.")
        self.message.setWordWrap(True)
        self.message.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.message)
        layout.addStretch()
        for control in self.findChildren(QCheckBox):
            control.toggled.connect(self.changed)
        for control in self.findChildren(QSpinBox) + self.findChildren(QDoubleSpinBox):
            control.valueChanged.connect(self.changed)
        self.changed.connect(self._describe_search)
        self._describe_search()

    def _describe_search(self):
        default = (self.auto_scale.isChecked() and self.flip.isChecked()
                   and self.scale_tol.value() == 0.20 and self.k.value() == 15
                   and self.k_b.value() == 20 and self.candidates.value() == 30
                   and self.radius.value() == 12 and self.tolerance.value() == 0.10)
        self.search_group.setTitle("Search · Paper defaults" if default else "Search · Custom")
        self.restore.setEnabled(not default)

    def restore_search(self):
        """Restore the paper's search settings without touching GPU or segmentation."""
        self.auto_scale.setChecked(True)
        self.flip.setChecked(True)
        for box, value in ((self.scale_tol, 0.20), (self.k, 15), (self.k_b, 20),
                           (self.candidates, 30), (self.radius, 12), (self.tolerance, 0.10)):
            box.setValue(value)

    def _switch_scale_mode(self, automatic):
        self._scale_tolerances[self._scale_mode] = self.scale_tol.value()
        self._scale_mode = automatic
        self.scale_tol.blockSignals(True)
        self.scale_tol.setValue(self._scale_tolerances[automatic])
        self.scale_tol.blockSignals(False)
        if automatic:
            self.use_pixel_scale.setChecked(False)
        self.lock_scale.setEnabled(not automatic and not self.use_pixel_scale.isChecked())

    def set_calibrated_scale(self, ratio, message):
        if ratio is not None and not self.lock_scale.minimum() <= ratio <= self.lock_scale.maximum():
            message = f"Scale {ratio:.6g} is outside the supported range (0.01–100)."
            ratio = None
        self._pixel_scale = ratio
        self.pixel_scale_hint.setText(message if ratio is None else f"Scale from pixel sizes: {ratio:.6g}")
        self.use_pixel_scale.setEnabled(ratio is not None)
        if self.use_pixel_scale.isChecked():
            if ratio is None:
                self.auto_scale.setChecked(True)
            else:
                self.lock_scale.setValue(ratio)

    def _use_pixel_scale(self, enabled):
        if enabled:
            self.auto_scale.setChecked(False)
            self.lock_scale.setValue(self._pixel_scale)
        self.lock_scale.setEnabled(not enabled and not self.auto_scale.isChecked())

    @staticmethod
    def number(low, high, value, integer=False, *, compact=False):
        decimal_box = CompactDoubleSpinBox if compact else QDoubleSpinBox
        control = QSpinBox() if integer else decimal_box()
        if not integer:
            control.setDecimals(3)
            control.setSingleStep(0.01)
        control.setRange(low, high)
        control.setValue(value)
        control.setKeyboardTracking(False)
        return control

    def config(self):
        return dict(auto_scale=self.auto_scale.isChecked(), lock_scale=self.lock_scale.value(),
            scale_tol=self.scale_tol.value(), backend="auto" if self.gpu.isChecked() and self.gpu.isEnabled() else "numba",
            check_flip=self.flip.isChecked(), k=self.k.value(), k_b=self.k_b.value(),
            n_neighbors=self.candidates.value(), max_hyp=None, cluster_top=None,
            inlier_radius=self.radius.value(), code_tol=self.tolerance.value(),
            select="verify", refine="verify", refine_max_iters=5, seed=42,
            workers=1, somaprint=None, n_null=0, use_cache=False)
