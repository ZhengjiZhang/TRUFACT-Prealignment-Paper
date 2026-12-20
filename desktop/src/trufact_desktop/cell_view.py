"""Inspect SomaPrint pairs (final, or candidate for an unfinished run) in ex-vivo coordinates."""
import numpy as np
import pyqtgraph as pg
from .score_view import ScoreDistribution
from .pair_table import PairDetails
from .result_header import ResultHeader
from .widgets import CanvasHint, DisplaySection, DisplaySlider, set_dots
from .plotting import IntegerAxis
from .palette import (ASSESSMENT_ON_CANVAS, CANVAS, EXVIVO, EXVIVO_RGB, INVIVO, INVIVO_RGB, MATCHED,
    PAIRED_INVIVO, PAIRED_EXVIVO, MATCHED_RGB, NOT_ASSESSED_ON_CANVAS, SELECTED, ITERATION_PAIRS)
from .result_labels import display_assessment, plain_reason
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QPainter
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QCheckBox,
    QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QAbstractItemView, QSplitter, QScrollArea, QLayout, QTabWidget, QSizePolicy, QToolButton, QMenu, QGraphicsItem)


def typical_spacing(points):
    """Median distance from a cell to its nearest neighbour, in data units (None if unknown)."""
    points = np.asarray(points, float).reshape(-1, 2)
    if len(points) < 2:
        return None
    sample = points[::max(1, len(points) // 400)]
    distance = np.hypot(sample[:, None, 0] - points[None, :, 0], sample[:, None, 1] - points[None, :, 1])
    distance[distance == 0] = np.inf  # the cell itself
    nearest = distance.min(axis=1)
    nearest = nearest[np.isfinite(nearest)]
    return float(np.median(nearest)) if len(nearest) else None


class MapLayers(QWidget):
    def __init__(self, controls):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.controls = controls
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.wide = None
        self.arrange(False)

    def arrange(self, wide):
        if self.wide == wide:
            return
        self.wide = wide
        for i, widget in enumerate(self.controls):
            self.grid.removeWidget(widget)
            row, col = (0, (0, 1, 2, 4)[i]) if wide else divmod(i, 2)
            self.grid.addWidget(widget, row, col, Qt.AlignmentFlag.AlignLeft)
        self.grid.setColumnStretch(3, 1 if wide else 0)
        self.grid.setColumnStretch(2, 0 if wide else 1)

    def resizeEvent(self, event):
        required = sum(w.sizeHint().width() for w in self.controls) + 4 * self.grid.horizontalSpacing()
        self.arrange(event.size().width() >= required)
        super().resizeEvent(event)


class CellMatchesView(QWidget):
    selection_changed = pyqtSignal()
    def __init__(self):
        super().__init__()
        self.record = None
        self._shape_key = None
        self._iteration_extent = None
        self._has_cells = False
        self._pair_kind = None  # "final", "candidate" or None (no pairs to draw)
        self._pair_stats = []
        layout = QVBoxLayout(self)
        self.notice = QLabel("Run analysis to inspect SomaPrint cell pairs.")
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)
        self.result_header = ResultHeader()
        self.summary = self.result_header.label
        layout.addWidget(self.result_header)
        self.plot_content = main = QWidget()
        body = QVBoxLayout(main)
        body.setContentsMargins(4, 4, 4, 4)
        body.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        self.canvas = pg.PlotWidget(background=CANVAS)
        self.canvas.setMinimumSize(100, 100)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.axes_on = QCheckBox("Show axis titles (ex-vivo pixels)")
        for name in ("bottom", "left"):
            self.canvas.getAxis(name).enableAutoSIPrefix(False)
            self.canvas.getAxis(name).setStyle(maxTickLevel=0, tickLength=-3)
        self.axes_on.toggled.connect(self._show_axes)
        self.canvas.setAspectLocked(True)
        self.canvas.invertY(True)
        self.canvas.setMenuEnabled(False)
        self.canvas.getViewBox().setMouseMode(pg.ViewBox.PanMode)
        body.addWidget(self.canvas, 1)
        self.unmatched_in = pg.ScatterPlotItem(size=4, pen=None, brush=(*INVIVO_RGB, 75))
        self.unmatched_ex = pg.ScatterPlotItem(size=4, pen=None, brush=(*EXVIVO_RGB, 75))
        self.paired_ex = pg.ScatterPlotItem(pen=None, brush=PAIRED_EXVIVO)
        self.paired_in = pg.ScatterPlotItem(pen=None, brush=PAIRED_INVIVO)
        # Green is painted over magenta. Lighten takes the maximum per channel,
        # so intersecting disks turn white and repeated green stays green.
        self.paired_in.opts["compositionMode"] = QPainter.CompositionMode.CompositionMode_Lighten
        self.matched_ex = pg.ScatterPlotItem(pen=None, brush=MATCHED)
        self.lines = pg.PlotDataItem(pen=pg.mkPen((*MATCHED_RGB, 100), width=0.7))
        self.highlight = pg.PlotDataItem(pen=pg.mkPen(SELECTED, width=3))
        # A ring clearly larger and heavier than any pair marker, so one pair among hundreds is easy to find.
        self.selected_marker = pg.ScatterPlotItem(size=18, pen=pg.mkPen(SELECTED, width=3),
                                                   brush=None, symbol="o")
        for item in (self.unmatched_ex, self.unmatched_in, self.paired_ex, self.paired_in, self.lines,
                     self.matched_ex, self.highlight, self.selected_marker):
            self.canvas.addItem(item)
        self.matched_ex.sigClicked.connect(self._clicked)
        self.paired_in.sigClicked.connect(self._clicked)
        self.paired_ex.sigClicked.connect(self._clicked)
        # Final and candidate pairs are drawn alike, so the map itself states the plane's
        # assessment and the kind of pairs, in the assessment colour. The line sits in its
        # own row above the data area. Export stores this context in file metadata.
        self.caption = self.canvas.getPlotItem().titleLabel
        self.caption.setAttr("justify", "left")
        self.caption_text = ""
        self.empty = CanvasHint(self.canvas.viewport())
        # The dots are the colours of the points each switch shows.
        self.matched_on = QCheckBox("Highlight pairs")
        set_dots(self.matched_on, MATCHED)
        self.matched_on.setToolTip("Show one yellow marker per pair. Turn off to see both centroids; green and magenta overlap in white.")
        self.unmatched_on = QCheckBox("Unmatched cells")
        set_dots(self.unmatched_on, INVIVO, EXVIVO)
        self.unmatched_on.setToolTip("Cells without a pair: green in-vivo, magenta ex-vivo")
        self.lines_on = QCheckBox("Pair lines")
        self.matched_on.setChecked(True)
        self.unmatched_on.setChecked(True)
        self.lines_on.setChecked(True)
        pair_row = QHBoxLayout()
        pair_row.addWidget(QLabel("Pair"))
        self.pair = QSpinBox()
        self.pair.setRange(0, 0)
        self.pair.setSpecialValueText("None")
        self.pair.setKeyboardTracking(False)
        self.pair.valueChanged.connect(self._select_pair)
        self.pair.setToolTip("The selected pair is marked in white on the map.")
        pair_row.addWidget(self.pair)
        self.pair_total = QLabel()
        pair_row.addWidget(self.pair_total)
        self.pair_info = QLabel("Select a matched cell or a pair number.")
        self.pair_info.setWordWrap(True)
        self.pair_info.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        pair_row.addWidget(self.pair_info, 1)
        self.clear_selection = QPushButton("Clear selection")
        pair_row.addWidget(self.clear_selection)
        body.addLayout(pair_row)
        for control in (self.matched_on, self.unmatched_on, self.lines_on):
            control.toggled.connect(self._visibility)
        self.display = DisplaySection("Cell matches display")
        body.addWidget(MapLayers((self.matched_on, self.unmatched_on, self.lines_on, self.display.toggle)))
        controls = QHBoxLayout()
        fit = QPushButton("Reset view")
        fit.setToolTip("Show all cells")
        fit.clicked.connect(self.fit)
        controls.addWidget(fit)
        self.fit_pairs = QPushButton("Fit pairs")
        self.fit_pairs.setToolTip("Zoom to the cells that belong to pairs")
        self.fit_pairs.clicked.connect(self.fit_matched)
        self.fit_pairs.setEnabled(False)
        controls.addWidget(self.fit_pairs)
        self.image_mode = QCheckBox("Image overlay")
        self.image_mode.setToolTip("Inspect the registered images at this map location in ex-vivo coordinates.")
        self.image_mode.setEnabled(False)
        controls.addStretch()
        self.save_png = QPushButton("Save image…")
        self.save_png.setEnabled(False)
        controls.addWidget(self.save_png)
        body.addLayout(controls)
        size = DisplaySlider("Point size", 3, 13, 7, " px")
        intensity = DisplaySlider("Unmatched visibility", 0, 100, 29)
        self.point_size, self.unmatched_intensity = size.slider, intensity.slider
        for control in (size, intensity):
            self.display.body.addWidget(control)
            control.slider.valueChanged.connect(self._update_display)
        # Markers follow the zoom part of the way (square root): smaller where cells are close
        # together on screen, larger when zoomed in, always within the slider's range.
        self.adapt_size = QCheckBox("Adapt point size to zoom")
        self.adapt_size.setChecked(True)
        self.adapt_size.setToolTip("Points shrink when cells are close together on screen and grow when you "
                                   "zoom in, more slowly than the view itself.\n"
                                   "Point size then sets the size at a comfortable spacing.\n"
                                   "Turn this off to use exactly the chosen size.")
        self.display.body.addWidget(self.adapt_size)
        self.display.body.addWidget(self.axes_on)
        self.adapt_size.toggled.connect(self._update_display)
        self._spacing = self._shown_size = None
        # The view box reports a new range while it is updating itself. Marker sizes are
        # applied afterwards, from the event loop, by a timer this view owns.
        self._size_timer = QTimer(self)
        self._size_timer.setSingleShot(True)
        self._size_timer.setInterval(0)
        self._size_timer.timeout.connect(self._zoom_changed)
        for signal in (self.canvas.getViewBox().sigRangeChanged, self.canvas.getViewBox().sigResized):
            signal.connect(lambda *_: self._size_timer.start())
        self.display.setParent(main)
        self.display.hide()
        # Clip to a real viewport when a small window cannot fit the controls.
        self.plot_scroll = QScrollArea()
        self.plot_scroll.setWidgetResizable(True)
        self.plot_scroll.setMinimumSize(0, 120)
        self.plot_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.plot_scroll.setWidget(main)
        self.details = QScrollArea()
        self.details.setWidgetResizable(True)
        self.details.setMinimumHeight(80)
        self.details.setMinimumWidth(260)
        detail_content = QWidget()
        details_layout = QVBoxLayout(detail_content)
        details_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        self.details.setWidget(detail_content)
        self.details_note = QLabel()
        self.details_note.setWordWrap(True)
        details_layout.addWidget(self.details_note)
        self.distribution = ScoreDistribution()
        self.distribution.findChild(QLabel, "sectionTitle").hide()
        self.distribution.reset_button.hide()  # Statistics has one shared Reset view.
        # One plot: how many pairs each iteration accepted. The per-iteration score cutoff is
        # in the iteration table; the last iteration's cutoff is the dotted line on Score distribution.
        self.count_plot = pg.PlotWidget(title="Iteration pairs", background=CANVAS,
            axisItems={"bottom": IntegerAxis(orientation="bottom"), "left": IntegerAxis(orientation="left")})
        self.count_plot.setMinimumHeight(210)
        self.count_plot.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.count_plot.setMouseEnabled(x=False, y=False)
        self.count_plot.setMenuEnabled(False)
        # Points on the axes, such as (0, 0), are drawn whole instead of being cut in half.
        self.count_plot.getViewBox().setFlag(QGraphicsItem.GraphicsItemFlag.ItemClipsChildrenToShape, False)
        self.count_plot.setLabel("bottom", "Iteration")
        self.count_plot.setLabel("left", "Pairs")
        details_layout.addWidget(self.count_plot, 1)
        self.stats = QTableWidget(0, 6)
        self.stats.setHorizontalHeaderLabels(["Iteration", "Accepted pairs", "Score cutoff",
                                             "Mean score", "Statistics", "Event"])
        self.stats.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.stats.verticalHeader().hide()
        self.stats.setMinimumHeight(100)
        self.iteration_details = QPushButton("Iteration table")
        self.iteration_details.setCheckable(True)
        self.iteration_details.toggled.connect(self.stats.setVisible)
        details_layout.addWidget(self.iteration_details)
        details_layout.addWidget(self.stats)
        self.stats.hide()
        self.pair_details = PairDetails()
        self.pair_details.pair_selected.connect(self.pair.setValue)
        self.detail_tabs = QTabWidget()
        self.detail_tabs.addTab(self.plot_scroll, "Matches")
        self.detail_tabs.addTab(self.pair_details, "Pair details")
        self.detail_tabs.setCornerWidget(self.image_mode)
        self.detail_tabs.currentChanged.connect(lambda index: self.image_mode.setVisible(index == 0))
        show_pair = QPushButton("Show in plot")
        show_pair.clicked.connect(lambda: self.detail_tabs.setCurrentWidget(self.plot_scroll))
        self.pair_details.layout().addWidget(show_pair)
        layout.addWidget(self.detail_tabs, 1)
        self.statistics = QWidget()
        stats_layout = QVBoxLayout(self.statistics)
        self.statistics_notice = QLabel("Run analysis to inspect SomaPrint statistics.")
        self.statistics_notice.setWordWrap(True)
        stats_layout.addWidget(self.statistics_notice)
        self.statistics_header = ResultHeader()
        self.statistics_summary = self.statistics_header.label
        stats_layout.addWidget(self.statistics_header)
        reset = QPushButton("Reset view")
        reset.clicked.connect(self.reset_statistics)
        stats_controls = QHBoxLayout()
        stats_controls.addStretch()
        stats_controls.addWidget(reset)
        self.save_statistics = QToolButton()
        self.save_statistics.setText("Save PNG...")
        self.save_statistics.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.save_statistics)
        self.save_score = menu.addAction("Score distribution...")
        self.save_iterations = menu.addAction("Iteration pairs...")
        self.save_statistics.setMenu(menu)
        self.save_statistics.setEnabled(False)
        self.save_score.setEnabled(False)
        self.save_iterations.setEnabled(False)
        stats_controls.addWidget(self.save_statistics)
        self.statistics_tabs = QTabWidget()
        self.score_scroll = QScrollArea()
        self.score_scroll.setWidgetResizable(True)
        self.score_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.score_scroll.setWidget(self.distribution)
        self.statistics_tabs.addTab(self.score_scroll, "Score distribution")
        self.statistics_tabs.addTab(self.details, "Iterations")
        stats_layout.addWidget(self.statistics_tabs, 1)
        # Plane navigation is inserted here, under the plots; the view row follows it.
        stats_layout.addLayout(stats_controls)

    def _show_axes(self, visible):
        for name, label in (("bottom", "X"), ("left", "Y")):
            axis = self.canvas.getAxis(name)
            axis.setLabel(label, units="px")
            axis.showLabel(visible)

    def reset_statistics(self):
        self.distribution.reset_view()
        if self._iteration_extent is None:
            return
        # The iteration plot has (0, 0) in the lower-left corner.
        last, pairs = self._iteration_extent
        self.count_plot.setXRange(0, last + .3, padding=0)
        self.count_plot.setYRange(0, pairs * 1.1, padding=0)

    def clear(self, message="No completed cell matching for this plane."):
        self.record = None
        self.selection_changed.emit()
        self._iteration_extent = None
        self._has_cells = False
        self._pair_kind = None
        self._pair_stats = []
        self._spacing = None
        self.caption_text = ""
        # The caption row stays in place when it is empty, so the map keeps its size
        # (and its view) while planes with and without a caption follow each other.
        self.canvas.setTitle("&nbsp;", size="11pt")
        self.save_png.setEnabled(False)
        self.save_statistics.setEnabled(False)
        self.save_score.setEnabled(False)
        self.save_iterations.setEnabled(False)
        self.result_header.clear(message)
        self.statistics_header.clear(message)
        for item in (self.unmatched_ex, self.unmatched_in, self.paired_ex, self.paired_in, self.lines,
                     self.matched_ex, self.highlight, self.selected_marker):
            item.clear()
            item.hide()
        self.fit_pairs.setEnabled(False)
        self.pair.blockSignals(True)
        self.pair.setRange(0, 0)
        self.pair.blockSignals(False)
        self.pair.setEnabled(False)
        self.pair_total.clear()
        self.pair_info.setText("No final pair selected.")
        self.count_plot.clear()
        self.stats.setRowCount(0)
        self.details_note.clear()
        self.distribution.clear()
        self.pair_details.clear()
        # ScatterPlotItem.clear() drops its bounds before Qt invalidates the old
        # pixels. With MinimalViewportUpdate, failed/off planes can leave the old
        # unmatched cloud outside a freshly erased rectangle. Repaint this viewport
        # once on reset; keep normal incremental painting during interaction.
        self.canvas.viewport().update()

    def show_record(self, record, shape_key):
        if self.record is record:
            return
        self.clear()
        self.record = record
        status = record.get("sp_status", "not run")
        if not record["ok"]:
            self.result_header.show_record(record)
            self.statistics_header.show_record(record)
            return
        count = record.get("sp_n_final")
        soma = record.get("soma", {})
        done = status == "done"
        candidates = 0 if done else len(soma.get("candidate_id1") or [])
        self._pair_kind = "final" if done else "candidate" if candidates else None
        if candidates:
            pairs_text = (f"Final pairs: not available · Candidate pairs: {candidates} "
                          f"(iteration {soma.get('candidate_iteration')})")
        else:
            pairs_text = f'SomaPrint pairs: {count if done else "not available"}'
        # The pair counts are on the line above the map; the heading keeps them for figure captions only.
        self.result_header.show_record(record, pairs_text, show_extra=False)
        iterations = soma.get("iterations", [])
        last = iterations[-1] if iterations else None
        last_count = last.get("count") if last and last.get("statistics_ok") else None
        iteration_text = (f"Last iteration ({last['iter']}): " if last else "Last iteration: ")
        iteration_text += f"{last_count} pairs" if last_count is not None else "not available"
        final_text = f"Final pairs: {count}" if status == "done" else "Final pairs: not available"
        self.statistics_header.show_record(record, iteration_text + " · " + final_text)
        self.distribution.show_data(soma.get("score_distribution"), record.get("sp_reason"))
        self.save_score.setEnabled(bool(self.distribution.data))
        self.save_iterations.setEnabled(bool(iterations))
        self.save_statistics.setEnabled(self.save_score.isEnabled() or self.save_iterations.isEnabled())
        ending = (f'Converged at iteration {soma.get("converged_at")}.'
                  if soma.get("converged") else "Iteration history.")
        self.details_note.setText((record.get("sp_reason") or ending) +
            "\nFinal filtering reuses the last iteration's scores; it is not another iteration. "
            "Final pairs may differ from the last plotted count.")
        self.stats.setRowCount(len(iterations))
        for row, iteration in enumerate(iterations):
            values = [iteration["iter"], iteration["count"], iteration["cutoff"],
                      iteration["mean_score"], "Valid" if iteration["statistics_ok"] else "Failed",
                      iteration["event"]]
            for col, value in enumerate(values):
                text = "—" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)
                item = QTableWidgetItem(text)
                item.setToolTip(iteration.get("reason") or "")
                self.stats.setItem(row, col, item)
        self.stats.resizeColumnsToContents()
        x = [it["iter"] for it in iterations]
        y = [it["count"] if it["count"] is not None else np.nan for it in iterations]
        # Plot recorded iterations only; reset_statistics keeps the axes starting at zero.
        self.count_plot.plot(x, y, pen=ITERATION_PAIRS, symbol="o",
                             symbolSize=6, symbolBrush=ITERATION_PAIRS, symbolPen=ITERATION_PAIRS, connect="finite")
        self._iteration_extent = (max(x, default=1),
            max((it["count"] for it in iterations if it["count"] is not None), default=0) or 1)
        self.reset_statistics()
        # Every aligned plane has cell positions. A completed SomaPrint run has final pairs;
        # an unfinished run can have candidate pairs from its last valid iteration.
        self.a = np.asarray(soma.get("xy_in", []), float).reshape(-1, 2)
        self.b = np.asarray(soma.get("xy_ex", []), float).reshape(-1, 2)
        self._has_cells = bool(len(self.a) or len(self.b))
        if self._has_cells:
            self.empty.set("")
        self._spacing = typical_spacing(self.b if len(self.b) > 1 else self.a)
        self._set_caption(record, soma, count)
        if self._pair_kind is None:
            self.pair_info.setText((plain_reason(record) if record.get("sp_reason")
                                    else "SomaPrint has not completed.")
                + (" Cell positions are shown without pairs." if self._has_cells else ""))
            if not self._has_cells:
                return
        prefix = "candidate_" if self._pair_kind == "candidate" else ""
        self._pair_stats = soma[prefix + "pairs"] if self._pair_kind else []
        empty = np.empty(0, int)
        self.ia, self.ib = ((np.asarray(soma[prefix + "id1"], int), np.asarray(soma[prefix + "id2"], int))
                            if self._pair_kind else (empty, empty))
        amask, bmask = np.ones(len(self.a), bool), np.ones(len(self.b), bool)
        amask[self.ia], bmask[self.ib] = False, False
        for item, points in ((self.unmatched_in, self.a[amask]), (self.unmatched_ex, self.b[bmask])):
            item.setData(pos=points)
        if self._pair_kind:
            self.save_png.setEnabled(True)
            self.pair_details.show_pairs(soma, candidate=self._pair_kind == "candidate", record=record)
            self.matched_ex.setData(pos=self.b[self.ib], data=np.arange(len(self.ia)))
            self.paired_in.setData(pos=self.a[self.ia], data=np.arange(len(self.ia)))
            self.paired_ex.setData(pos=self.b[self.ib], data=np.arange(len(self.ib)))
            self.fit_pairs.setEnabled(bool(len(self.ia)))
            ends = np.full((len(self.ia), 3, 2), np.nan)
            ends[:, 0], ends[:, 1] = self.a[self.ia], self.b[self.ib]
            self.lines.setData(ends[:, :, 0].ravel(), ends[:, :, 1].ravel(), connect="finite")
            self.pair.blockSignals(True)
            self.pair_total.setText(f"of {len(self.ia)}")
            self.pair.setRange(0, len(self.ia))
            self.pair.setValue(1 if len(self.ia) else 0)
            self.pair.blockSignals(False)
            self.pair.setEnabled(bool(len(self.ia)))
            self._select_pair(self.pair.value(), focus=False)
        self._update_display()
        self._visibility()
        if self._shape_key != shape_key:
            self._shape_key = shape_key
            self.fit()
        else:
            x_range, y_range = self.canvas.viewRange()
            points = np.concatenate((self.a, self.b))
            visible = ((x_range[0] <= points[:, 0]) & (points[:, 0] <= x_range[1]) &
                       (y_range[0] <= points[:, 1]) & (points[:, 1] <= y_range[1]))
            if len(points) and not visible.any():
                self.fit()

    def _set_caption(self, record, soma, count):
        label = display_assessment(record)
        if self._pair_kind == "final":
            detail = f"{count} final pairs"
        elif self._pair_kind == "candidate":
            # Short on purpose: the heading above already gives the SomaPrint status.
            detail = (f"{len(soma['candidate_id1'])} candidate pairs from iteration "
                      f"{soma.get('candidate_iteration')}")
        else:
            detail = "no pairs" if self._has_cells else ""
        self.caption_text = f"{label} · {detail}" if detail else ""
        color = ASSESSMENT_ON_CANVAS.get(label, NOT_ASSESSED_ON_CANVAS)
        self.canvas.setTitle(f'<span style="color:{color}"><b>{label.upper()}</b> · {detail}</span>'
                             if detail else "&nbsp;", size="11pt")

    # Marker size against the on-screen distance between neighbouring cells: the default
    # size (7 px) at ANCHOR_SPACING, changing with that distance to the power GROWTH in
    # both directions. 1 would follow the view exactly, 0 is a fixed size; 0.5 (square
    # root) makes markers grow and shrink more slowly than the view.
    ANCHOR_SPACING = 13.0
    GROWTH = .5

    def _point_size(self, pixel=None):
        """Marker diameter at the current zoom or a supplied data-units-per-pixel scale.

        A function of the current view only, so the same zoom always gives the same size.
        """
        chosen = self.point_size.value()
        if not self.adapt_size.isChecked() or not self._spacing:
            return chosen
        if pixel is None:
            pixel = self.canvas.getViewBox().viewPixelSize()[0]
        if not pixel or not np.isfinite(pixel):
            return chosen
        low, high = self.point_size.minimum(), self.point_size.maximum()
        on_screen = self._spacing / pixel
        adapted = float(np.clip(7 * (on_screen / self.ANCHOR_SPACING) ** self.GROWTH, low, high))
        return round(adapted * chosen / 7 * 2) / 2  # 7 px is the slider's default

    def _zoom_changed(self, *_):
        if self._point_size() != self._shown_size:
            self._update_display()

    def _update_display(self, *_):
        size = self._shown_size = self._point_size()
        for item in (self.matched_ex, self.paired_in, self.paired_ex):
            item.setSize(size)
        self.selected_marker.setSize(max(size + 10, 16))
        # Without pairs the cells are the content of the map, not a dim background.
        alone = self._has_cells and self._pair_kind is None
        for item in (self.unmatched_in, self.unmatched_ex):
            item.setSize(size * .8 if alone else 4 * size / 7)
            # Preserve the original 75/255 brush alpha at the rounded 29% default.
            alpha = 75 if self.unmatched_intensity.value() == 29 else round(255 * self.unmatched_intensity.value() / 100)
            alpha = max(alpha, 170) if alone else alpha
            rgb = INVIVO_RGB if item is self.unmatched_in else EXVIVO_RGB
            item.setBrush(pg.mkBrush(*rgb, alpha))

    def _visibility(self):
        ready = self.record is not None and self._pair_kind is not None
        self.matched_ex.setVisible(ready and self.matched_on.isChecked())
        for item in (self.paired_in, self.paired_ex):
            item.setVisible(ready and not self.matched_on.isChecked())
        self.lines_on.setEnabled(ready and self.matched_on.isChecked())
        for item in (self.unmatched_in, self.unmatched_ex):
            item.setVisible(self._has_cells and self.unmatched_on.isChecked())
        self.lines.setVisible(ready and self.matched_on.isChecked() and self.lines_on.isChecked())
        selected = ready and self.pair.value() > 0
        self.highlight.setVisible(selected and self.matched_on.isChecked())
        if selected:
            i = self.pair.value() - 1
            ends = [self.b[self.ib[i]]]
            if not self.matched_on.isChecked():
                ends.append(self.a[self.ia[i]])
            self.selected_marker.setData(pos=np.asarray(ends))
        self.selected_marker.setVisible(selected)

    def _clicked(self, _item, points, _event=None):
        if _event is not None and getattr(self, "linked_picker", False):
            return  # The scene handler resolves hits across both centroid layers.
        if points:
            self.pair.setValue(int(points[0].data()) + 1)

    def _select_pair(self, number, *, focus=True):
        self.pair_details.select_pair(number)
        if number < 1 or self.record is None or self._pair_kind is None:
            self.highlight.clear()
            self.selected_marker.clear()
            self.pair_info.setText("No candidate pair selected." if self._pair_kind == "candidate"
                                   else "No final pair selected.")
            self._visibility()
            self.selection_changed.emit()
            return
        index = number - 1
        points = np.array([self.a[self.ia[index]], self.b[self.ib[index]]])
        self.highlight.setData(points[:, 0], points[:, 1])
        self._visibility()
        if focus:
            self._focus_pair(points)
        stat = self._pair_stats[index]
        text = "Candidate: " if self._pair_kind == "candidate" else ""
        text += f'In-vivo #{self.ia[index] + 1} ↔ Ex-vivo #{self.ib[index] + 1}'
        if stat.get("score") is not None:
            text += f' | Score {stat["score"]:.3f}'
        self.pair_info.setText(text)
        self.pair_info.setToolTip("Cell IDs are 1-based positions in the filtered cell lists.")
        self.selection_changed.emit()

    def _focus_pair(self, points):
        ranges = np.asarray(self.canvas.viewRange(), dtype=float)
        if np.all((points >= ranges[:, 0]) & (points <= ranges[:, 1])):
            return
        spans = ranges[:, 1] - ranges[:, 0]
        if not np.all(np.isfinite(spans)) or np.any(np.ptp(points, axis=0) >= spans):
            self._fit_points(points)
            return
        center = points.mean(axis=0)
        self.canvas.setRange(xRange=(center[0] - spans[0] / 2, center[0] + spans[0] / 2),
                             yRange=(center[1] - spans[1] / 2, center[1] + spans[1] / 2),
                             padding=0)

    def fit(self):
        if self._has_cells:
            self._fit_points(np.concatenate((self.a, self.b)))

    def fit_matched(self):
        if self.record is not None and self._pair_kind is not None and len(self.ia):
            self._fit_points(np.concatenate((self.a[self.ia], self.b[self.ib])))

    def _fit_points(self, points):
        if len(points):
            self.canvas.setRange(xRange=(float(points[:, 0].min()), float(points[:, 0].max())),
                                 yRange=(float(points[:, 1].min()), float(points[:, 1].max())),
                                 padding=0.04)
