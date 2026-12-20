"""Single-plane segmentation settings, separate from image navigation."""
import sys
from pathlib import Path
from PyQt6.QtCore import QSettings, Qt, pyqtSignal
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QGridLayout, QGroupBox,
                            QLineEdit, QPushButton, QLabel, QCheckBox, QSpinBox,
                            QDoubleSpinBox, QToolButton, QFrame, QFileDialog, QSizePolicy, QProgressBar,
                            QTableWidget, QAbstractItemView, QHeaderView)
from trufact_alignment.segmentation import DEFAULT_NORMALIZE, SegParams
from trufact_alignment.model_identity import model_identity
from .seg_model_picker import SegModelPicker


def status_label(text):
    label = QLabel(text)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    return label


class SegPanel(QWidget):
    run_requested = pyqtSignal(str)
    check_requested = pyqtSignal()
    clear_requested = pyqtSignal()
    changed = pyqtSignal()
    batch_requested = pyqtSignal()
    plane_requested = pyqtSignal(int)
    setup_requested = pyqtSignal()

    def __init__(self, settings=None):
        super().__init__()
        self.settings = settings if settings is not None else QSettings("TRU-FACT", "DesktopPreview")
        layout = QVBoxLayout(self)
        batch = QGroupBox("Segmentation only")
        batch_layout = QVBoxLayout(batch)
        self.selection = status_label("Load both inputs to select a batch.")
        batch_layout.addWidget(self.selection)
        self.batch_button = QPushButton("Segment selected images")
        self.batch_button.clicked.connect(self.batch_requested)
        batch_layout.addWidget(self.batch_button)
        self.batch_progress = QProgressBar()
        self.batch_progress.setRange(0, 1)
        self.batch_progress.setValue(0)
        batch_layout.addWidget(self.batch_progress)
        self.batch_message = status_label("No batch started.")
        batch_layout.addWidget(self.batch_message)
        batch_layout.addWidget(status_label("Last submitted batch · Click a row to inspect"))
        self.batch_table = QTableWidget(0, 3)
        self.batch_table.setHorizontalHeaderLabels(["Image", "Status", "Cells"])
        self.batch_table.verticalHeader().hide()
        self.batch_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.batch_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.batch_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.batch_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in (1, 2):
            self.batch_table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.batch_table.setMinimumHeight(130)
        self.batch_table.setMaximumHeight(200)
        self.batch_table.cellClicked.connect(lambda row, column: self.plane_requested.emit(row))
        batch_layout.addWidget(self.batch_table)
        self.batch_group = batch
        self.environment_group = environment = QGroupBox("Compute environment")
        environment_layout = QVBoxLayout(environment)
        header = QHBoxLayout()
        self.environment_summary = status_label("Environment not selected")
        header.addWidget(self.environment_summary, 1)
        self.environment_toggle = QPushButton("Change…")
        self.environment_toggle.setCheckable(True)
        header.addWidget(self.environment_toggle)
        environment_layout.addLayout(header)
        self.environment_controls = QWidget()
        controls = QVBoxLayout(self.environment_controls)
        controls.setContentsMargins(0, 0, 0, 0)
        environment_layout.addWidget(self.environment_controls)
        self.environment_toggle.toggled.connect(self.environment_controls.setVisible)
        self.setup = QPushButton("Set Up Compute Environment...")
        self.setup.clicked.connect(self.setup_requested)
        controls.addWidget(self.setup)
        controls.addWidget(QLabel("Python executable"))
        self.python = QLineEdit(str(self.settings.value("cellpose_python", "")) or
                                (sys.executable if not getattr(sys, "frozen", False) else ""))
        self.python.setPlaceholderText("Choose the environment's python.exe")
        controls.addWidget(self.python)
        buttons = QHBoxLayout()
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse_python)
        self.check = QPushButton("Check environment")
        self.check.clicked.connect(self.check_requested)
        buttons.addWidget(browse)
        buttons.addWidget(self.check)
        controls.addLayout(buttons)
        self.environment_info = status_label("Select Python for segmentation and analysis.")
        controls.addWidget(self.environment_info)
        self.gpu = QCheckBox("Use GPU for Cellpose")
        self.gpu.setChecked(True)
        layout.addWidget(environment)
        layout.addWidget(self.gpu)
        self.environment_toggle.setChecked(not Path(self.python.text().strip()).is_file())
        self.environment_controls.setVisible(self.environment_toggle.isChecked())
        self.environment_summary.setText("Environment selected · checked at Run" if
            Path(self.python.text().strip()).is_file() else "Environment not selected")
        self.recipes, self.buttons, self.messages = {}, {}, {}
        self.diameter_checks, self.area_controls = {}, {}
        self.advanced_toggles, self.normalize_controls = {}, {}
        for role, title in (("invivo", "In-vivo"), ("exvivo", "Ex-vivo")):
            layout.addWidget(self._recipe_group(role, title))
        cache = QGroupBox("Segmentation cache")
        cache_layout = QVBoxLayout(cache)
        self.use_cache = QCheckBox("Reuse saved masks")
        self.use_cache.setChecked(True)
        cache_layout.addWidget(self.use_cache)
        self.cache_info = status_label("")
        cache_layout.addWidget(self.cache_info)
        self.clear = QPushButton("Clear segmentation cache")
        self.clear.clicked.connect(self.clear_requested)
        cache_layout.addWidget(self.clear)
        layout.addWidget(cache)
        layout.addWidget(batch)
        layout.addStretch()
        self.gpu.toggled.connect(self.changed)
        self.python.textChanged.connect(self.changed)

    def _recipe_group(self, role, title):
        group = QGroupBox(title)
        group.setProperty("modality", role)
        box = QVBoxLayout(group)
        box.setSpacing(7)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        model = SegModelPicker()
        form.addRow("Model", model)
        specify = QCheckBox("Specify cell diameter")
        specify.setChecked(False)
        diameter = QSpinBox()
        diameter.setRange(1, 10000)
        diameter.setSuffix(" px")
        diameter.setAccessibleName("Cell diameter in pixels")
        diameter.setValue(19)
        form.addRow(specify, diameter)
        native = QLabel("Use original pixel scale")
        native.setObjectName("secondaryText")
        form.addRow(native)
        diameter.setEnabled(specify.isChecked())
        specify.toggled.connect(diameter.setEnabled)
        specify.toggled.connect(native.setHidden)
        specify.toggled.connect(self.changed)
        self.diameter_checks[role] = specify
        flow = QDoubleSpinBox()
        flow.setRange(0, 10)
        flow.setSingleStep(0.1)
        flow.setValue(0.8)
        probability = QDoubleSpinBox()
        probability.setRange(-20, 20)
        probability.setSingleStep(0.1)
        probability.setValue(-1.0)
        form.addRow("Flow threshold", flow)
        form.addRow("Cell probability threshold", probability)
        box.addLayout(form)
        model.textChanged.connect(self.changed)
        for control in (diameter, flow, probability):
            control.valueChanged.connect(self.changed)
        self.recipes[role] = (model, diameter, flow, probability)
        self._add_area_filter(box, role)
        self._add_normalization(box, role)
        button = QPushButton("Segment current plane")
        button.setEnabled(False)
        button.clicked.connect(lambda: self.run_requested.emit(role))
        box.addWidget(button)
        message = status_label("Load an image first.")
        box.addWidget(message)
        self.buttons[role], self.messages[role] = button, message
        return group

    def _add_area_filter(self, box, role):
        heading = QLabel("Filter detected cells by area")
        heading.setObjectName("areaFilterTitle")
        box.addWidget(heading)
        area = QGridLayout()
        minimum, maximum = QSpinBox(), QSpinBox()
        minimum.setRange(0, 2147483646)
        minimum.setValue(15)
        maximum.setRange(minimum.value() + 1, 2147483647)
        maximum.setValue(800)
        minimum.valueChanged.connect(lambda value: maximum.setMinimum(value + 1))
        for column, (name, field) in enumerate((("Min", minimum), ("Max", maximum))):
            field.setKeyboardTracking(False)
            field.setSuffix(" px²")
            field.setAccessibleName(f"{name} cell area in square pixels")
            field.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            field.setMinimumWidth(65)
            label = QLabel(name)
            label.setBuddy(field)
            area.addWidget(label, 0, 2 * column)
            area.addWidget(field, 0, 2 * column + 1)
            area.setColumnStretch(2 * column + 1, 1)
            field.valueChanged.connect(self.changed)
        unlimited = QCheckBox("No upper limit")
        unlimited.toggled.connect(maximum.setDisabled)
        unlimited.toggled.connect(self.changed)
        area.addWidget(unlimited, 1, 2, 1, 2, Qt.AlignmentFlag.AlignRight)
        box.addLayout(area)
        self.area_controls[role] = (minimum, maximum, unlimited)

    def _add_normalization(self, box, role):
        toggle = QToolButton()
        toggle.setObjectName("segAdvancedToggle")
        toggle.setText("Advanced segmentation settings")
        toggle.setCheckable(True)
        toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toggle.setArrowType(Qt.ArrowType.RightArrow)
        box.addWidget(toggle, 0, Qt.AlignmentFlag.AlignLeft)
        detail = QFrame()
        detail.setObjectName("segNormalization")
        layout = QVBoxLayout(detail)
        layout.setContentsMargins(10, 6, 7, 7)
        layout.setSpacing(5)
        layout.addWidget(QLabel("Normalization percentiles"))
        row = QHBoxLayout()
        low, high = QDoubleSpinBox(), QDoubleSpinBox()
        for label, control, default in zip(("Low", "High"), (low, high), DEFAULT_NORMALIZE["percentile"]):
            control.setDecimals(1)
            control.setRange(0, 100)
            control.setSingleStep(0.1)
            control.setKeyboardTracking(False)
            control.setMinimumWidth(56)
            control.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            control.setValue(default)
            control.setAccessibleName(f"{label} normalization percentile")
            row.addWidget(QLabel(label))
            row.addWidget(control, 1)
        low.setMaximum(high.value() - 0.1)
        high.setMinimum(low.value() + 0.1)
        low.valueChanged.connect(lambda value: high.setMinimum(value + 0.1))
        high.valueChanged.connect(lambda value: low.setMaximum(value - 0.1))
        layout.addLayout(row)
        layout.addSpacing(12)
        local = QCheckBox("Local normalization")
        local_row = QFormLayout()
        local_row.setContentsMargins(0, 0, 0, 0)
        local_row.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        local_row.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        window_field = QHBoxLayout()
        window_field.addStretch()
        window_label = QLabel("Window")
        window = QSpinBox()
        window.setRange(1, 10000)
        window.setValue(100)
        window.setSuffix(" px")
        window.setMinimumWidth(68)
        window.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        window.setMaximumWidth(84)
        window.setKeyboardTracking(False)
        window.setAccessibleName("Local normalization window size")
        window_label.setBuddy(window)
        for widget in (window_label, window):
            window_field.addWidget(widget)
            widget.setEnabled(False)
            local.toggled.connect(widget.setEnabled)
        local_row.addRow(local, window_field)
        layout.addLayout(local_row)
        box.addWidget(detail)
        detail.hide()
        toggle.toggled.connect(detail.setVisible)
        toggle.toggled.connect(lambda on: toggle.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow))
        self.advanced_toggles[role] = toggle
        self.normalize_controls[role] = (low, high, local, window)
        local.toggled.connect(self.changed)
        for control in (low, high, window):
            control.valueChanged.connect(self.changed)

    def _browse_python(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select compute environment", "", "Python (python.exe);;All files (*)")
        if path:
            self.python.setText(path)

    def remember_environment(self):
        self.settings.setValue("cellpose_python", self.python.text().strip())

    def params(self, role):
        model, diameter, flow, probability = self.recipes[role]
        low, high, local, window = self.normalize_controls[role]
        normalize = dict(DEFAULT_NORMALIZE, percentile=[low.value(), high.value()],
                         tile_norm_blocksize=window.value() if local.isChecked() else 0)
        minimum, maximum = self.area_range(role)
        return SegParams(model=model.text(), diameter=diameter.value() if self.diameter_checks[role].isChecked() else None,
                         min_area=minimum, max_area=maximum, normalize=normalize,
                         flow_threshold=flow.value(), cellprob_threshold=probability.value(),
                         gpu=self.gpu.isChecked() and self.gpu.isEnabled())

    def area_range(self, role):
        minimum, maximum, unlimited = self.area_controls[role]
        return minimum.value(), None if unlimited.isChecked() else maximum.value()

    def signature(self, role):
        params = self.params(role)
        return (self.python.text().strip(), params, model_identity(params.model, refresh=False))
