"""Cross-plane inspection of existing final results; no computation or re-ranking."""
import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPointF, pyqtSignal
from .result_header import ResultHeader
from .result_labels import display_assessment
from .plotting import IntegerAxis, legend_below
from .palette import ASSESSMENT_ON_CANVAS, NOT_ASSESSED_ON_CANVAS, CANVAS, CANVAS_LINE, SERIES_PRIMARY, SERIES_SECONDARY
from .widgets import CanvasHint
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QTabWidget, QPushButton, QScrollArea, QLayout, QSizePolicy

TRANSFORMS = (("theta", "Angle (°)"), ("scale", "Scale"),
              ("tx", "Tx (ex-vivo px)"), ("ty", "Ty (ex-vivo px)"), ("flip", "Flip"))
# One filled and one open marker: equal counts on the same plane stay distinguishable.
# Each style is (size, fill, edge, edge width).
# SomaPrint final pairs is the result the plane table and the ranking use: a solid square.
# Final verify is an open ring, so equal counts show the square inside the ring.
COUNTS = (("final_verify", "Final verify", "o", (13, None, SERIES_PRIMARY, 2)),
          ("sp_n_final", "SomaPrint final pairs", "s", (8, SERIES_SECONDARY, SERIES_SECONDARY, 1)))
# Hover values use the plane table's formats.
HOVER_FORMAT = {"scale": ".4f", "theta": ".2f", "tx": ".1f", "ty": ".1f"}


class PlaneScatter(pg.ScatterPlotItem):
    """Hover and click resolve the same single spot in viewport pixels."""

    def _maskAt(self, pos):
        # pyqtgraph also calls this with a rectangle to cull points for drawing.
        if not isinstance(pos, QPointF):
            return super()._maskAt(pos)
        hit = np.zeros(len(self.data), dtype=bool)
        transform = self.deviceTransform_()
        if transform is None:
            return hit
        dx = self.data["x"] - pos.x()
        dy = self.data["y"] - pos.y()
        dist2 = ((transform.m11() * dx + transform.m21() * dy) ** 2
                 + (transform.m12() * dx + transform.m22() * dy) ** 2)
        # Keep the pick radius independent of the enlarged hover symbol.
        candidates = np.flatnonzero(self.data["visible"] & (dist2 <= 8 ** 2))
        if candidates.size:
            nearest = min(candidates, key=lambda i: (dist2[i], self.data["x"][i]))
            hit[nearest] = True
        return hit


class AcrossPlanesView(QWidget):
    plane_requested = pyqtSignal(int)

    def __init__(self):
        super().__init__()
        self.planes, self.records = [], {}
        self.selected_plane = None
        layout = QVBoxLayout(self)
        self.notice = QLabel("Select Run to compare planes.")
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)
        self.result_header = ResultHeader()
        self.summary = self.result_header.label
        layout.addWidget(self.result_header)
        self.fit_button = QPushButton("Reset view")
        self.fit_button.clicked.connect(self.fit)
        self.save_png = QPushButton("Save PNG...")
        self.save_png.setEnabled(False)
        self.pages = QTabWidget()
        layout.addWidget(self.pages, 1)
        transforms = QWidget()
        body = QVBoxLayout(transforms)
        body.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        legend = QLabel(f'<span style="color:{ASSESSMENT_ON_CANVAS["supported"]}">● Supported</span> &nbsp; '
                        f'<span style="color:{ASSESSMENT_ON_CANVAS["uncertain"]}">● Uncertain</span> &nbsp; '
                        f'<span style="color:{NOT_ASSESSED_ON_CANVAS}">● Not assessed</span>')
        body.addWidget(legend)
        self.transform_canvas = pg.GraphicsLayoutWidget()
        self.transform_canvas.setBackground(CANVAS)
        self.transform_canvas.setMinimumSize(100, 330)
        self.transform_canvas.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        body.addWidget(self.transform_canvas, 1)
        self.transform_scroll = QScrollArea()
        self.transform_scroll.setWidgetResizable(True)
        self.transform_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.transform_scroll.setWidget(transforms)
        self.pages.addTab(self.transform_scroll, "Transform consistency")
        self.plots, self.points, self.markers = {}, {}, {}
        for i, (key, label) in enumerate(TRANSFORMS):
            plot = self.transform_canvas.addPlot(row=i // 2, col=i % 2,
                colspan=2 if key == "flip" else 1,
                axisItems={"bottom": IntegerAxis(orientation="bottom")})
            self._configure(plot, label)
            if key == "flip":
                plot.getAxis("left").setTicks([[(0, "No flip"), (1, "Flipped")]])
                plot.setYRange(-.4, 1.4, padding=0)
                plot.setMouseEnabled(x=True, y=False)
            self.plots[key] = plot
            scatter = PlaneScatter(size=10, pen=CANVAS, hoverable=True,
                hoverSize=14, tip=lambda x, y, data: data["tip"])
            scatter.sigClicked.connect(self._clicked)
            plot.addItem(scatter)
            self.points[key] = scatter
            self._marker(key, plot)
        self.transform_canvas.ci.layout.setRowStretchFactor(0, 2)
        self.transform_canvas.ci.layout.setRowStretchFactor(1, 2)
        self.transform_canvas.ci.layout.setRowStretchFactor(2, 1)

        self.count_plot = pg.PlotWidget(background=CANVAS,
            axisItems={"bottom": IntegerAxis(orientation="bottom"),
                       "left": IntegerAxis(orientation="left")})
        self._configure(self.count_plot, "Matched pair count")
        legend_below(self.count_plot.getPlotItem(), 2)
        self.pages.addTab(self.count_plot, "Matching counts")
        self.curves = {}
        for key, name, symbol, (size, fill, edge, width) in COUNTS:
            curve = self.count_plot.plot(name=name, pen=pg.mkPen(edge, width=2), connect="finite",
                symbol=symbol, symbolSize=size, symbolBrush=pg.mkBrush(fill),
                symbolPen=pg.mkPen(edge, width=width))
            self.curves[key] = curve
        # Both series compete for one hover/click target, even when counts coincide.
        self.count_points = PlaneScatter(hoverable=True, hoverSize=17,
                                        tip=lambda x, y, data: data["tip"])
        self.count_points.sigClicked.connect(self._clicked)
        self.count_plot.addItem(self.count_points)
        self._marker("counts", self.count_plot)
        # Equal plane ranges, independent of each plot's width or screen position.
        self._syncing_x = False
        for plot in (*self.plots.values(), self.count_plot):
            plot.getViewBox().sigXRangeChanged.connect(self._sync_x)
        self.coverage = QLabel("No results yet. Select a point or a row in the plane table.")
        self.coverage.setWordWrap(True)
        self.empty = CanvasHint(self.transform_canvas.viewport())
        self.count_empty = CanvasHint(self.count_plot.viewport())
        # The view row, as on every result page: view buttons at the right end, under the plots.
        controls = QHBoxLayout()
        controls.addWidget(self.coverage, 1)
        controls.addWidget(self.fit_button)
        controls.addWidget(self.save_png)
        layout.addLayout(controls)
        self.reset([])

    def _sync_x(self, _view, bounds):
        if self._syncing_x:
            return
        self._syncing_x = True
        try:
            for plot in (*self.plots.values(), self.count_plot):
                plot.setXRange(*bounds, padding=0)
        finally:
            self._syncing_x = False

    def _configure(self, plot, label):
        plot.setLabel("left", label)
        plot.setLabel("bottom", "Plane (1-based)")
        plot.setMenuEnabled(False)
        plot.showGrid(x=True, y=True, alpha=.2)
        for side in ("left", "bottom"):
            plot.getAxis(side).enableAutoSIPrefix(False)

    def _marker(self, key, plot):
        marker = pg.InfiniteLine(angle=90, movable=False,
                                 pen=pg.mkPen(CANVAS_LINE, width=1))
        plot.addItem(marker, ignoreBounds=True)
        self.markers[key] = marker

    def reset(self, planes):
        self.planes = sorted(planes)
        self.records = {}
        self.selected_plane = None
        self._redraw()
        lo, hi = (self.planes[0] - .5, self.planes[-1] + .5) if self.planes else (.5, 1.5)
        self.plots["theta"].setXRange(lo, hi, padding=.03)
        self.fit()

    def put(self, record):
        self.put_many((record,))

    def put_many(self, records):
        # Retain only display fields, not the per-cell arrays in analysis records.
        keys = ("plane", "ok", "scale", "theta", "tx", "ty", "flip",
                "final_verify", "sp_n_final", "sp_status", "assessment",
                "execution_status", "error", "sp_reason", "assessment_note")
        for record in records:
            self.records[record["plane"]] = {k: record[k] for k in keys if k in record}
        self._redraw()

    def values(self, field):
        values = []
        for plane in self.planes:
            record = self.records.get(plane, {})
            value = record.get(field) if record.get("ok") else None
            if field == "sp_n_final" and record.get("sp_status") != "done":
                value = None
            values.append(float(value) if value is not None else np.nan)
        return np.asarray(values, float)

    def _spots(self, field, label, style=None, symbol="o"):
        spots = []
        for plane, value in zip(self.planes, self.values(field)):
            if not np.isfinite(value):
                continue
            record = self.records[plane]
            assessment = display_assessment(record)
            formatted = (("Flipped" if value else "No flip") if field == "flip"
                         else format(value, HOVER_FORMAT.get(field, ".0f")))
            size, fill, edge, width = style or (
                9, ASSESSMENT_ON_CANVAS.get(assessment, NOT_ASSESSED_ON_CANVAS), CANVAS, 1)
            spots.append(dict(pos=(plane, value), size=size, symbol=symbol,
                brush=pg.mkBrush(fill), pen=pg.mkPen(edge, width=width),
                data=dict(plane=plane, tip=f"Plane {plane} · {label}: {formatted}\n"
                     f"Assessment: {assessment} · SomaPrint: {record.get('sp_status', 'off')}")))
        return spots

    def _redraw(self):
        for key, label in TRANSFORMS:
            self.points[key].setData(self._spots(key, label))
        counts = []
        for key, label, symbol, style in COUNTS:
            self.curves[key].setData(self.planes, self.values(key), connect="finite")
            counts.extend(self._spots(key, label, style, symbol))
        self.count_points.setData(counts)
        aligned = sum(bool(r.get("ok")) for r in self.records.values())
        self.save_png.setEnabled(bool(aligned))
        complete = sum(bool(r.get("ok")) and r.get("sp_status") == "done" for r in self.records.values())
        self.coverage.setText(
            f"{aligned}/{len(self.planes)} planes aligned · SomaPrint completed: {complete}. "
            "Missing results are gaps. Select a point or a table row."
            if self.planes else "")
        # Before a run there is nothing to scale: no empty axes under the page's hint.
        for plot in (*self.plots.values(), self.count_plot):
            for axis in ("left", "bottom"):
                plot.showAxis(axis, bool(self.planes))
        self.select_plane(self.selected_plane)

    def select_plane(self, plane):
        self.selected_plane = plane
        for marker in self.markers.values():
            marker.setVisible(plane is not None and plane in self.planes)
            if plane is not None:
                marker.setValue(plane)
        record = self.records.get(plane)
        if record is None:
            self.result_header.clear("No plane selected." if plane is None else f"Plane {plane} · No completed result.")
        else:
            pairs = record.get("sp_n_final") if record.get("sp_status") == "done" else None
            extra = f"SomaPrint pairs: {pairs if pairs is not None else '—'} · Final verify: {record.get('final_verify', '—')}"
            self.result_header.show_record(record, extra if record.get("ok") else "")

    def _clicked(self, _item, points, _event=None):
        if len(points):
            self.plane_requested.emit(int(points[0].data()["plane"]))

    def fit(self):
        lo, hi = (self.planes[0] - .5, self.planes[-1] + .5) if self.planes else (.5, 1.5)
        self.plots["theta"].setXRange(lo, hi, padding=.03)
        for key, plot in self.plots.items():
            if key != "flip":
                plot.enableAutoRange(axis="y", enable=True)
        self.count_plot.enableAutoRange(axis="y", enable=True)
