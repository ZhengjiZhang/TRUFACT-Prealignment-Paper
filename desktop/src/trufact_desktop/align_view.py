"""Interactive overlay in either image's coordinates, using the original arrays."""
import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, QSignalBlocker, Qt, pyqtSignal
from PyQt6.QtGui import QTransform, QPainter
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QCheckBox,
    QPushButton, QSlider, QSplitter, QTableWidget, QTableWidgetItem, QAbstractItemView, QProgressBar, QComboBox, QScrollArea, QLayout, QSizePolicy, QStyle, QHeaderView)
from PyQt6.QtGui import QIcon, QColor
from trufact_alignment.preview import display_lut
from .alignment_image import registration_matrix
from .widgets import CanvasHint, PositionSlider, DisplaySection, DisplaySlider, PanelCloseButton, set_dots
from .result_header import ResultHeader
from .result_labels import ASSESSMENT_HELP, COLORS, display_assessment, plain_reason, raw_reason
from .palette import ASSESSMENT_NEUTRAL_TEXT, CANVAS, CANVAS_LINE, EXVIVO, GROUP_ROW, INVIVO


def image_transform(record, width):
    """Map pixel CENTERS from row/col core coordinates to Qt's image-edge x/y."""
    matrix, offset = registration_matrix(record, width)
    xy = matrix[::-1, ::-1]
    shift = offset[::-1] + 0.5 - xy @ np.array([0.5, 0.5])
    return QTransform(xy[0, 0], xy[1, 0], xy[0, 1], xy[1, 1], *shift)


class InteractivePreview(pg.ViewBox):
    """Forward user navigation as a coordinate change, not a differently sized viewport."""
    navigated = pyqtSignal(object, object)

    def wheelEvent(self, event, axis=None):
        before = np.asarray(self.viewRange())
        super().wheelEvent(event, axis)
        self.navigated.emit(before, np.asarray(self.viewRange()))

    def mouseDragEvent(self, event, axis=None):
        before = np.asarray(self.viewRange())
        super().mouseDragEvent(event, axis)
        self.navigated.emit(before, np.asarray(self.viewRange()))


class _PlaneItem(QTableWidgetItem):
    """Numerical order with unranked planes last, independent of display text."""

    def __init__(self, plane):
        super().__init__(str(plane))
        self.plane = plane
        self.order = (float("inf"), plane)

    def __lt__(self, other):
        return self.order < other.order


class AlignmentView(QWidget):
    plane_requested = pyqtSignal(int)
    images_changed = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.record = None
        self._base_levels = [(0., 1.), (0., 1.)]
        layout = QVBoxLayout(self)
        self.notice = QLabel("Load inputs, then select Run.")
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.hide()
        layout.addWidget(self.progress)
        self.splitter = QSplitter(Qt.Orientation.Vertical)
        upper = QWidget()
        top = QVBoxLayout(upper)
        top.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        self.result_header = ResultHeader()
        self.summary = self.result_header.label
        self.summary.setObjectName("alignmentSummary")
        self.reference_frame = QComboBox()
        self.reference_frame.addItem("Ex-vivo", "exvivo")
        self.reference_frame.addItem("In-vivo", "invivo")
        self.reference_frame.setAccessibleName("Reference frame")
        self.reference_frame.setToolTip("Choose the image whose original pixel coordinates are used in all three panels.")
        self.reference_frame.setEnabled(False)
        self.reference_frame.currentIndexChanged.connect(lambda: self._place_images(switching=True))
        frame_row = QHBoxLayout()
        frame_label = QLabel("Reference frame")
        frame_label.setBuddy(self.reference_frame)
        frame_row.addWidget(frame_label)
        frame_row.addWidget(self.reference_frame)
        frame_row.addSpacing(8)
        self.pair_readout = QLabel()
        frame_row.addWidget(self.pair_readout)
        frame_row.addStretch()
        self.clear_selection = QPushButton("Clear selection")
        frame_row.addWidget(self.clear_selection)
        self.result_header.layout().addLayout(frame_row)
        top.addWidget(self.result_header)
        self.canvas = pg.GraphicsLayoutWidget()
        self.canvas.setMinimumSize(260, 220)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.canvas.setBackground(CANVAS)
        self.canvas.addLabel("Overlay", row=0, col=0, color=CANVAS_LINE)
        self.in_title = self.canvas.addLabel("Transformed in-vivo", row=0, col=1, color=INVIVO)
        self.ex_title = self.canvas.addLabel("Ex-vivo", row=2, col=1, color=EXVIVO)
        self.view = self.canvas.addViewBox(row=1, col=0, rowspan=3, enableMenu=False)
        self.view.setAspectLocked()
        self.view.invertY(True)
        self.view.setMouseMode(pg.ViewBox.PanMode)
        self.ex_item = pg.ImageItem(axisOrder="row-major")
        self.in_item = pg.ImageItem(axisOrder="row-major")
        for item, color in ((self.ex_item, "Magenta"), (self.in_item, "Green")):
            item.setAutoDownsample(True)
            item.setLookupTable(display_lut(color))
            self.view.addItem(item)
        self.in_item.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        self.single_views = []
        self.single_items = []
        for row in (1, 3):
            preview = InteractivePreview(enableMenu=False)
            self.canvas.addItem(preview, row=row, col=1)
            preview.setAspectLocked()
            preview.invertY(True)
            preview.setMouseMode(pg.ViewBox.PanMode)
            preview.navigated.connect(self._navigate_from_preview)
            preview.disableAutoRange()
            item = pg.ImageItem(axisOrder="row-major")
            item.setAutoDownsample(True)
            item.setLookupTable(display_lut("Grayscale"))
            preview.addItem(item)
            self.single_views.append(preview)
            self.single_items.append(item)
        # Titles must not consume vertical stretch between the two previews.
        self.canvas.ci.layout.setRowFixedHeight(0, 26)
        self.canvas.ci.layout.setRowFixedHeight(2, 26)
        self.canvas.ci.layout.setColumnStretchFactor(0, 2)
        self.canvas.ci.layout.setColumnStretchFactor(1, 1)
        self.canvas.ci.layout.setRowStretchFactor(1, 1)
        self.canvas.ci.layout.setRowStretchFactor(3, 1)
        self.view.sigRangeChanged.connect(self._sync_previews)
        top.addWidget(self.canvas, 1)
        controls = QHBoxLayout()
        self.empty = CanvasHint(self.canvas.viewport())
        # The dot before each name is the colour of that image in the overlay.
        self.in_on, self.ex_on = QCheckBox("In-vivo"), QCheckBox("Ex-vivo")
        for box, color, tip in ((self.in_on, INVIVO, "Show the in-vivo image in the overlay (green)"),
                                (self.ex_on, EXVIVO, "Show the ex-vivo image in the overlay (magenta)")):
            box.setChecked(True)
            set_dots(box, color)
            box.setToolTip(tip)
            controls.addWidget(box)
        self.in_on.toggled.connect(self.in_item.setVisible)
        self.ex_on.toggled.connect(self.ex_item.setVisible)
        controls.addWidget(QLabel("In-vivo opacity"))
        self.opacity = PositionSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(80)
        self.opacity.valueChanged.connect(lambda value: self.in_item.setOpacity(value / 100))
        self.in_item.setOpacity(0.8)
        controls.addWidget(self.opacity, 1)
        top.addLayout(controls)
        # The view row is the same on every result page: Display on the left,
        # Reset view and Save image at the right end, under the canvas and its navigation.
        self.display = DisplaySection("Alignment display")
        controls = QHBoxLayout()
        controls.addWidget(self.display.toggle)
        controls.addStretch()
        fit = QPushButton("Reset view")
        fit.clicked.connect(self.fit)
        controls.addWidget(fit)
        self.save_png = QPushButton("Save image…")
        self.save_png.setEnabled(False)
        controls.addWidget(self.save_png)
        top.addLayout(controls)
        self.contrasts = []
        contrast_row = QHBoxLayout()
        for title in ("In-vivo contrast", "Ex-vivo contrast"):
            control = DisplaySlider(title, 25, 400, 100, auto=True)
            self.contrasts.append(control.slider)
            control.slider.valueChanged.connect(self._update_levels)
            contrast_row.addWidget(control, 1)
        self.display.body.addLayout(contrast_row)
        self.full_roi = QCheckBox("Enclose full ROI")
        self.full_roi.setChecked(True)
        self.full_roi.setToolTip("Keep selection rings outside the measured cell masks at every zoom level.")
        self.display.body.addWidget(self.full_roi)
        top.addWidget(self.display)
        self.plot_scroll = QScrollArea()
        self.plot_scroll.setWidgetResizable(True)
        self.plot_scroll.setMinimumSize(0, 100)
        self.plot_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.plot_scroll.setWidget(upper)
        self.splitter.addWidget(self.plot_scroll)
        self.results_widget = QWidget()
        self.results_widget.setObjectName("planeResults")
        self.results_widget.setMinimumWidth(220)
        results_layout = QVBoxLayout(self.results_widget)
        results_layout.setContentsMargins(8, 8, 8, 8)
        results_layout.setSpacing(8)
        result_controls = QHBoxLayout()
        self.ranking_note = QLabel("Plane results")
        self.ranking_note.setObjectName("sectionTitle")
        self.ranking_note.setWordWrap(True)
        result_controls.addWidget(self.ranking_note, 1)
        self.sort_order = QComboBox()
        self.sort_order.addItems(["Ranking", "Plane number"])
        result_controls.addWidget(self.sort_order)
        self.hide_results = PanelCloseButton("plane results")
        result_controls.addWidget(self.hide_results)
        results_layout.addLayout(result_controls)
        self.table = QTableWidget(0, 16)
        self.table.setHorizontalHeaderLabels(["Plane", "Status", "Scale", "Angle (°)", "Flip",
            "Final verify", "Final inliers", "Coarse verify", "Coarse inliers", "Device",
            "SomaPrint status", "Assessment", "SomaPrint\npairs", "Rank", "Tx (px)", "Ty (px)"])
        self.table.horizontalHeaderItem(11).setToolTip(
            "Display label; supported is evidence of matching, not a guarantee. Raw assessment is in Plane details.\n"
            + "\n".join(ASSESSMENT_HELP.values()))
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(32)
        self.table.setShowGrid(True)
        self.table.setAlternatingRowColors(False)
        self.table.setWordWrap(False)
        header = self.table.horizontalHeader()
        header.setMinimumSectionSize(30)
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(12, QHeaderView.ResizeMode.Stretch)
        for visual, logical in enumerate((13, 0, 11, 12, 5, 10, 1, 2, 3, 14, 15, 4, 6, 7, 8, 9)):
            header.moveSection(header.visualIndex(logical), visual)
        self.table.itemSelectionChanged.connect(self._selected)
        self.table.setMinimumHeight(120)
        # Keep the complete row model for details/export; show only four columns.
        for column in range(self.table.columnCount()):
            self.table.setColumnHidden(column, column not in (13, 0, 11, 12))
        self.plane_details_button = QPushButton("Plane details")
        self.plane_details_button.setCheckable(True)
        self.plane_details = QTableWidget(0, 2)
        self.plane_details.setHorizontalHeaderLabels(["Field", "Value"])
        self.plane_details.verticalHeader().hide()
        self.plane_details.setShowGrid(True)
        self.plane_details.setAlternatingRowColors(False)
        self.plane_details.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.plane_details.setColumnWidth(0, 145)
        self.plane_details.horizontalHeader().sectionResized.connect(self.plane_details.resizeRowsToContents)
        self.plane_details.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.plane_details.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.plane_details.setWordWrap(True)
        self.plane_details.hide()
        self.plane_details_button.toggled.connect(self.plane_details.setVisible)
        self.plane_details_button.toggled.connect(self.plane_details.resizeRowsToContents)
        results_layout.addWidget(self.plane_details_button)
        self.result_splitter = QSplitter(Qt.Orientation.Vertical)
        self.result_splitter.addWidget(self.table)
        self.result_splitter.addWidget(self.plane_details)
        self.result_splitter.setChildrenCollapsible(False)
        results_layout.addWidget(self.result_splitter, 1)
        self.sort_order.currentIndexChanged.connect(self._sort_rows)
        self.splitter.setSizes([470, 200])
        layout.addWidget(self.splitter, 1)
        self._shape = None
        self.rows = {}
        self.display_records = {}
        self.ranks = {}
        self.set_scale_context({}, {}, None, {})

    def set_scale_context(self, run, config, in_path, ex_sources):
        sizes = run.get("pixel_size_um") or {}
        def pitch(value):
            return value if type(value) in (float, int) and np.isfinite(value) and value > 0 else None
        self.in_pitch = pitch(sizes.get("invivo", {}).get(str(in_path)))
        self.ex_pitches = {p: pitch(sizes.get("exvivo", {}).get(str(path))) for p, path in ex_sources.items()}
        self.soma_pitch = pitch((config.get("somaprint") or {}).get("in_pixel_um"))
        self.scale_source = {"pixel_sizes": "pixel sizes", "manual": "manual entry",
                             "cell_areas": "cell areas"}.get(run.get("starting_scale_source"))
        if self.scale_source is None:
            self.scale_source = "cell areas" if config.get("auto_scale") else "source not recorded"

    def _scale_details(self, plane, record):
        ex_pitch = self.ex_pitches.get(plane)
        ratio = "—"
        if self.in_pitch and ex_pitch:
            ratio = f"{self.in_pitch / ex_pitch:.6g} ({self.in_pitch:g} ÷ {ex_pitch:g})"
        prior, fitted = record.get("scale_prior"), record.get("scale")
        start = f"{prior:.6g} · {self.scale_source}" if prior else "—"
        distance = "—"
        if record.get("sp_status") == "off":
            distance = "SomaPrint off"
        elif fitted and self.soma_pitch:
            pitch = record.get("target_pixel_um") or self.soma_pitch / fitted
            distance = f"In-vivo · {self.soma_pitch:g} ÷ {fitted:.6g} = {pitch:.6g} µm per ex-vivo pixel"
        return [("Pixel-size ratio", ratio), ("Search starting scale", start),
                ("Final fitted scale", f"{fitted:.6g}" if fitted else "—"),
                ("SomaPrint distance reference", distance)]

    def reset(self, planes):
        self.set_scale_context({}, {}, None, {})
        self.plane_details.setRowCount(0)
        self.plane_details_button.setText("Plane details")
        self.plane_order = list(planes)
        self.display_records, self.ranks = {}, {}
        self._set_rank_header(complete=False)
        self.table.clearSelection()
        self.table.setCurrentCell(-1, -1)
        self._rebuild()
        self.progress.setRange(0, max(1, len(planes)))
        self.progress.setValue(0)
        self.clear_image("Waiting for an aligned plane.")

    def set_ranking(self, planes, complete=False):
        self.ranks = {plane: i + 1 for i, plane in enumerate(planes)}
        self._set_rank_header(complete)
        self._sort_rows()

    def _set_rank_header(self, complete):
        header = self.table.horizontalHeaderItem(13)
        partial = self.ranks and not complete
        header.setText("Rank\n(so far)" if partial else "Rank")
        header.setToolTip("Ranking among the planes with results so far." if partial else
                          "Plane rank in this run. A dash means no rank is available.")

    def _sort_rows(self):
        """Reorder the existing rows. Keep the selected plane and its tooltips."""
        if not self.rows:
            return
        by_rank = self.sort_order.currentIndex() == 0
        with QSignalBlocker(self.table):
            moved = False
            previous = None
            for row in range(self.table.rowCount()):
                item = self.table.item(row, 0)
                plane = item.plane
                rank = self.ranks.get(plane)
                self.table.item(row, 13).setText(str(rank) if rank is not None else "—")
                item.order = (rank if by_rank and rank is not None else float("inf"), plane)
                if previous is not None and item.order < previous:
                    moved = True
                previous = item.order
            if moved:
                self.table.sortItems(0, Qt.SortOrder.AscendingOrder)
                self.rows = {self.table.item(row, 0).plane: row for row in range(self.table.rowCount())}

    def _rebuild(self):
        planes = sorted(self.plane_order)
        self._state_icons = {}
        with QSignalBlocker(self.table):
            self.table.setRowCount(0)
            self.table.setRowCount(len(planes))
            self.rows = {plane: row for row, plane in enumerate(planes)}
            for row, plane in enumerate(planes):
                self.table.setItem(row, 0, _PlaneItem(plane))
                for col in range(1, self.table.columnCount()):
                    self.table.setItem(row, col, QTableWidgetItem("Queued" if col == 1 else "—"))
                for col in (0, 2, 3, 5, 6, 7, 8, 12, 13, 14, 15):
                    self.table.item(row, col).setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self._execution_state(row, "Queued")

    def put(self, record):
        self.display_records[record["plane"]] = record
        self._fill(record)

    def _fill(self, record):
        row = self.rows[record["plane"]]
        if record["ok"]:
            values = ("Alignment preview" if record.get("preview") else "Aligned", f'{record["scale"]:.4f}', f'{record["theta"]:.2f}',
                "Yes" if record["flip"] else "No", record["final_verify"], record["final_inliers"],
                record["coarse_verify"], record["coarse_inliers"],
                "GPU" if record["backend"] == "cuda" else "CPU",
                record.get("sp_status", "off"), display_assessment(record),
                record["sp_n_final"] if record.get("sp_status") == "done" else "—",
                self.ranks.get(record["plane"], "—"), f'{record["tx"]:.1f}', f'{record["ty"]:.1f}')
        else:
            status = record.get("execution_status", "Failed")
            values = (status, *["—"] * 8, "Not run", "—", "—", "—", "—", "—")
        for col, value in enumerate(values, 1):
            self.table.item(row, col).setText(str(value))
            self.table.item(row, col).setToolTip(plain_reason(record) or record.get("backend_note") or "")
        # A plane without a transform gets the plain sentence; Stopped and Incomplete keep their text.
        if record["ok"]:
            self._execution_state(row, None)
        else:
            self._execution_state(row, status, plain_reason(record) if status == "Failed" else record.get("error"))
        label = display_assessment(record)
        self.table.item(row, 11).setText(label)
        self.table.item(row, 11).setForeground(QColor(COLORS.get(label, ASSESSMENT_NEUTRAL_TEXT)))

    def _execution_state(self, row, status, reason=None):
        item = self.table.item(row, 11)
        plane = self.table.item(row, 0)
        plane.setIcon(QIcon())
        plane.setToolTip("")
        if status is not None:
            text = f"Not assessed. Execution state: {status}." + (f"\n{reason}" if reason else "")
            item.setText(display_assessment(dict(execution_status=status, ok=False if status.lower() == "failed" else None)))
            item.setToolTip(text)
            plane.setToolTip(text)
            icon = (QStyle.StandardPixmap.SP_MessageBoxCritical if status == "Failed"
                    else QStyle.StandardPixmap.SP_MessageBoxInformation)
            if icon not in self._state_icons:
                self._state_icons[icon] = self.style().standardIcon(icon)
            plane.setIcon(self._state_icons[icon])

    def show_details(self, plane):
        row = self.rows.get(plane)
        self.plane_details.clearSpans()
        self.plane_details.setRowCount(0)
        if row is None:
            self.plane_details_button.setText(f"Plane {plane} · No result")
            return
        self.plane_details_button.setText(f"Plane {plane} details")
        record = self.display_records.get(plane, {})
        fields = []
        reason = plain_reason(record)
        if reason:
            fields.append(("Reason", reason))
        for group, columns in (("Result", (13, 0, 11, 12)),
                               ("Transform", (3, 14, 15, 4)),
                               ("Execution and technical details", (10, 9))):
            fields.append((group, ""))
            if group == "Transform":
                fields.extend(self._scale_details(plane, record))
            if group == "Execution and technical details":
                state = ("Transform found (preview)" if record.get("preview") else "Transform found") \
                    if record.get("ok") else self.table.item(row, 1).text()
                fields.append(("Alignment state", state))
            fields.extend((self.table.horizontalHeaderItem(c).text().replace("\n", " "),
                           self.table.item(row, c).text()) for c in columns)
        search = record.get("search") or {}
        coarse = record.get("coarse_transform")
        if search and coarse:
            # The ordinary alignment canvas and pair overlays always use the
            # refined pose. Older review archives have only that pose.
            fields.append(("Before refinement", ""))
            fields.append(("Selected scale", f"{coarse['s']:.6g}"))
            fields.append(("Selected angle", f"{np.degrees(np.arctan2(coarse['R'][1][0], coarse['R'][0][0])):.3f}°"))
            fields.append(("Selected Tx, Ty", f"{coarse['t'][1]:.3f}, {coarse['t'][0]:.3f} px"))
            fields.append(("Refits applied", str(search["refits"])))
        if raw_reason(record):
            fields.append(("Raw message", raw_reason(record)))
        fields.append(("Raw assessment", record.get("assessment") or "—"))
        if record.get("backend_note"):
            fields.append(("Device note", record["backend_note"]))
        for i, (name, value) in enumerate(fields):
            self.plane_details.insertRow(i)
            for j, text in enumerate((name, str(value))):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                if name == "Pixel-size ratio":
                    item.setToolTip("In-vivo µm/px divided by ex-vivo µm/px for this plane pair. "
                                    "Both pixel sizes must be present in the saved run.")
                if name == "SomaPrint distance reference":
                    item.setToolTip("SomaPrint expresses distances in in-vivo micrometers. "
                                    "A calibrated TIFF uses the pixel size of its output frame.")
                if name == "Alignment state":
                    item.setToolTip("Transform found means a geometric transform is available; "
                                    "it does not confirm the match. Review Assessment and the images.")
                self.plane_details.setItem(i, j, item)
            if name in ("Result", "Transform", "Execution and technical details", "Before refinement"):
                self.plane_details.setSpan(i, 0, 1, 2)
                item = self.plane_details.item(i, 0)
                font = item.font()
                font.setBold(True)
                item.setFont(font)
                item.setBackground(QColor(GROUP_ROW))
        self.plane_details.resizeRowsToContents()

    def _selected(self):
        row = self.table.currentRow()
        if row >= 0 and self.table.item(row, 0):
            self.plane_requested.emit(int(self.table.item(row, 0).text()))

    def clear_image(self, text):
        self.record = None
        self.images_changed.emit()
        self.reference_frame.setEnabled(False)
        self.save_png.setEnabled(False)
        self.in_item.clear()
        self.ex_item.clear()
        for item in self.single_items:
            item.clear()
        self.canvas.viewport().update()
        self.result_header.clear(text)

    def show_record(self, record, invivo, exvivo):
        if not record["ok"]:
            self.clear_image(f'Plane {record["plane"]}: {record["error"]}')
            self.result_header.show_record(record)
            return
        self.record = record
        self.save_png.setEnabled(True)
        for index, (item, single, image) in enumerate(((self.in_item, self.single_items[0], invivo),
                                    (self.ex_item, self.single_items[1], exvivo))):
            sample = image.ravel()[::max(1, image.size // 65536)]
            sample = sample[np.isfinite(sample)]
            lo, hi = np.percentile(sample, [0.5, 99.5]) if sample.size else (0., 1.)
            levels = (lo, max(hi, lo + 1))
            self._base_levels[index] = levels
            item.setImage(image, autoLevels=False, levels=levels)
            single.setImage(image, autoLevels=False, levels=levels)
        self._update_levels()
        self._forward = image_transform(record, invivo.shape[1])
        self._inverse, invertible = self._forward.inverted()
        self.reference_frame.setEnabled(invertible)
        if not invertible and self.reference_frame.currentData() == "invivo":
            with QSignalBlocker(self.reference_frame):
                self.reference_frame.setCurrentIndex(0)
            self._shape = None
        transform_text = (
            f'In-vivo → ex-vivo: Scale {record["scale"]:.4f} | Angle {record["theta"]:.2f}° | '
            f'Tx {record["tx"]:.1f} px | Ty {record["ty"]:.1f} px | '
            f'Flip: {"Yes" if record["flip"] else "No"}')
        self.result_header.show_record(record, transform_text)
        self._place_images()

    def _place_images(self, *, switching=False):
        if self.record is None:
            return
        in_frame = self.reference_frame.currentData() == "invivo"
        moving = self._inverse if in_frame else self._forward
        previous_shape = self._shape
        visible, target = self.view.viewRect(), self.view.targetRect()
        self._shape = (self.in_item if in_frame else self.ex_item).image.shape
        for item, preview, transform in (
                (self.in_item, self.single_items[0], QTransform() if in_frame else moving),
                (self.ex_item, self.single_items[1], moving if in_frame else QTransform())):
            item.setTransform(transform)
            preview.setTransform(transform)
        self.in_title.setText("In-vivo" if in_frame else "Transformed in-vivo", color=INVIVO)
        self.ex_title.setText("Transformed ex-vivo" if in_frame else "Ex-vivo", color=EXVIVO)
        if switching and previous_shape is not None:
            old_height, old_width = previous_shape
            if visible.contains(QRectF(0, 0, old_width, old_height)):
                self.fit()
            else:
                # Keep the same tissue location and magnification, including on mirrored images.
                scale = np.hypot(moving.m11(), moving.m12())
                region = QRectF(0, 0, target.width() * scale, target.height() * scale)
                region.moveCenter(moving.map(target.center()))
                self.view.setRange(rect=region, padding=0)
        elif self._shape != previous_shape:
            self.fit()
        self._sync_previews()

        self.images_changed.emit()

    def _update_levels(self):
        for index, item in enumerate((self.in_item, self.ex_item)):
            lo, hi = self._base_levels[index]
            center = (lo + hi) / 2
            half = (hi - lo) / 2 * 100 / self.contrasts[index].value()
            for target in (item, self.single_items[index]):
                target.setLevels((center - half, center + half))

    def _navigate_from_preview(self, before, after):
        if np.array_equal(before, after):
            self._sync_previews()
            return
        # All views use the same reference coordinates, but their aspect ratios differ.
        # Apply only the user's pan/zoom delta to the overlay's existing range.
        # Copying the preview range would include its extra margins and cause a jump.
        factor = (after[:, 1] - after[:, 0]) / (before[:, 1] - before[:, 0])
        bounds = after[:, :1] + (np.asarray(self.view.viewRange()) - before[:, :1]) * factor[:, None]
        self.view.setRange(xRange=bounds[0], yRange=bounds[1], padding=0)
        self._sync_previews()

    def _sync_previews(self, *args):
        # Use the overlay's coordinates, never independently fit the source image.
        # Aspect locking adds letterboxing when panel shapes differ.
        rect = self.view.viewRect()
        for preview in self.single_views:
            preview.setRange(rect=rect, padding=0)

    def fit(self):
        if self._shape is not None:
            h, w = self._shape
            self.view.setRange(xRange=(0, w), yRange=(0, h), padding=0.02)
