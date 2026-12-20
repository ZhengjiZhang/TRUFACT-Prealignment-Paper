"""User-confirmed, square XY pixel sizes for the loaded source files."""
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QCheckBox, QGridLayout, QGroupBox, QLabel, QPushButton
from .widgets import CompactDoubleSpinBox


class PixelCalibration(QGroupBox):
    calibration_changed = pyqtSignal()

    def __init__(self):
        super().__init__("Pixel calibration (µm/px)")
        self.setToolTip("SomaPrint uses the in-vivo pixel size. Confirm sizes to save them with the next run.")
        self.fields, self.confirm, self.hints = {}, {}, {}
        self._values = {"invivo": {}, "exvivo": {}}
        self._source = {"invivo": None, "exvivo": None}
        self._ex_files = ()
        layout = QGridLayout(self)
        soma_hint = QLabel("SomaPrint requires the in-vivo pixel size. Check it for your image.")
        soma_hint.setWordWrap(True)
        layout.addWidget(soma_hint, 0, 0, 1, 2)
        for index, (role, label) in enumerate((("invivo", "Use in-vivo size"), ("exvivo", "Use ex-vivo size"))):
            check = self.confirm[role] = QCheckBox(label)
            check.setToolTip("Confirm this file's X and Y pixel sizes for the next run. "
                             "For a completed run, use Save image…")
            field = self.fields[role] = CompactDoubleSpinBox()
            field.setDecimals(6)
            field.setRange(.001 if role == "invivo" else 0., 1000.)
            field.setSingleStep(.01)
            field.setKeyboardTracking(False)
            if role == "invivo":
                check.setChecked(True)
                field.setValue(1.31)
                field.setToolTip("Set the in-vivo pixel size after any image resampling.")
            else:
                field.setSpecialValueText("Unknown")
                field.setToolTip("Pixel size for the ex-vivo file shown in Inputs.")
            check.setEnabled(False)
            field.setEnabled(role == "invivo")
            layout.addWidget(check, 2 * index + 1, 0)
            layout.addWidget(field, 2 * index + 1, 1)
            hint = self.hints[role] = QLabel()
            hint.setWordWrap(True)
            hint.hide()
            layout.addWidget(hint, 2 * index + 2, 0, 1, 2)
            field.valueChanged.connect(lambda _, r=role: self._edit(r))
            check.toggled.connect(lambda _, r=role: self._edit(r))
        self.apply_all = QPushButton("Apply size to all ex-vivo files")
        self.apply_all.hide()
        self.apply_all.clicked.connect(self._apply_all)
        layout.addWidget(self.apply_all, 5, 0, 1, 2)

    def set_sources(self, role, paths):
        paths = tuple(map(str, paths))
        self._values[role] = {path: value for path, value in self._values[role].items() if path in paths}
        if role == "invivo" and paths and self._source[role] != paths[0]:
            self._values[role][paths[0]] = self.fields[role].value()
        if role == "exvivo":
            self._ex_files = paths
            self.apply_all.setVisible(len(paths) > 1)
        self._source[role] = None
        if not paths:
            self.show_source(role, None)

    def show_source(self, role, loaded, plane=1):
        source = loaded.plane_path(plane - 1) if loaded is not None else None
        path = str(source) if source is not None else None
        if path is not None and path == self._source[role]:
            return
        self._source[role] = path
        hint, suggested = [], None
        if loaded is not None:
            meta = loaded.stack.meta
            if meta.get("files"):
                meta = meta["files"][plane - 1]
            suggested = meta.get("square_pixel_size_um")
            if role == "exvivo" and len(self._ex_files) > 1:
                hint.append(f"Current file: {source.name}")
            if suggested is not None:
                hint.append(f"TIFF header: {suggested:.6g} µm/px")
        self.hints[role].setText("\n".join(hint))
        self.hints[role].setVisible(bool(hint))
        field, check = self.fields[role], self.confirm[role]
        confirmed = self._values[role].get(path)
        if role == "exvivo":
            # The header is a suggestion only. Confirmation is always explicit.
            value = confirmed or suggested or 0.
            field.blockSignals(True)
            field.setValue(value if field.minimum() <= value <= field.maximum() else 0.)
            field.blockSignals(False)
        check.blockSignals(True)
        check.setChecked(confirmed is not None)
        check.blockSignals(False)
        check.setEnabled(path is not None and field.value() > 0)
        field.setEnabled(role == "invivo" or path is not None)
        if role == "exvivo":
            self.apply_all.setEnabled(check.isChecked())

    def _edit(self, role):
        path = self._source[role]
        if path is None:
            return
        field, check = self.fields[role], self.confirm[role]
        check.setEnabled(field.value() > 0)
        if field.value() <= 0:
            check.setChecked(False)
        if check.isChecked():
            self._values[role][path] = field.value()
        else:
            self._values[role].pop(path, None)
        if role == "exvivo":
            self.apply_all.setEnabled(check.isChecked())
        self.calibration_changed.emit()

    def _apply_all(self):
        self._values["exvivo"] = dict.fromkeys(self._ex_files, self.fields["exvivo"].value())
        self.calibration_changed.emit()

    def update_scale(self, ex_paths, somaprint_enabled):
        sizes = {self._values["exvivo"].get(str(path)) for path in ex_paths}
        required = somaprint_enabled or not sizes or None in sizes
        source = self._source["invivo"]
        check = self.confirm["invivo"]
        if required:
            check.blockSignals(True)
            check.setChecked(True)
            check.blockSignals(False)
            if source is not None:
                self._values["invivo"][source] = self.fields["invivo"].value()
        check.setEnabled(source is not None and not required)
        check.setToolTip("SomaPrint requires the in-vivo pixel size." if somaprint_enabled else
                         "Keep at least one pixel size for each selected plane pair.")
        invivo = self._values["invivo"].get(source)
        if not invivo or not ex_paths:
            return None, "Confirm both pixel sizes below."
        if None in sizes:
            return None, "Confirm the ex-vivo size for each selected file."
        if len(sizes) != 1:
            return None, "Selected ex-vivo files have different pixel sizes."
        return invivo / sizes.pop(), ""

    def snapshot(self):
        return {role: values.copy() for role, values in self._values.items()}
