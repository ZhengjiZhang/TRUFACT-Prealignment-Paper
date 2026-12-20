"""Lightweight native rendering of the Streamlit SomaPrint score distribution."""
import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QLabel, QPushButton, QSizePolicy, QLayout
from .plotting import EdgeLabelAxis, legend_below
from .palette import CANVAS, CANVAS_LINE, SCORE_NULL, SCORE_SIGNAL, SCORE_SIGNAL_RGB

# The H0 fit is drawn only where it exceeds this fraction of its peak; beyond that
# it is a flat line on the axis that hides the histogram baseline.
H0_DRAW_FRACTION = 1e-3


class ScoreDistribution(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        heading = QLabel("Score distribution")
        heading.setObjectName("sectionTitle")
        layout.addWidget(heading)
        self.plot = pg.PlotWidget(background=CANVAS,
                                  axisItems={"left": EdgeLabelAxis(orientation="left"),
                                             "bottom": EdgeLabelAxis(orientation="bottom")})
        self.plot.setMinimumSize(240, 240)
        self.plot.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.plot.setLabel("bottom", "SomaPrint score")
        self.plot.setLabel("left", "Density")
        for axis in ("bottom", "left"):
            self.plot.getAxis(axis).enableAutoSIPrefix(False)
        self.plot.showGrid(x=False, y=False)
        self.plot.setMenuEnabled(False)
        self.legend = legend_below(self.plot.getPlotItem(), 3)
        layout.addWidget(self.plot, 1)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.note)
        self.fit_button = QPushButton("Fit details")
        self.fit_button.setCheckable(True)
        layout.addWidget(self.fit_button, alignment=Qt.AlignmentFlag.AlignLeft)
        self.fit_note = QLabel()
        self.fit_note.setWordWrap(True)
        self.fit_note.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.fit_note)
        self.fit_button.toggled.connect(self.fit_note.setVisible)
        self.reset_button = QPushButton("Reset view")
        self.reset_button.clicked.connect(self.reset_view)
        layout.addWidget(self.reset_button, alignment=Qt.AlignmentFlag.AlignRight)
        # Without a distribution, an empty canvas with the reason in its middle takes the plot's place.
        self.empty = QLabel()
        self.empty.setObjectName("emptyImageHint")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setWordWrap(True)
        self.empty.setMinimumHeight(180)
        self.empty.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self.empty.setStyleSheet(f"background: {CANVAS};")
        layout.insertWidget(layout.indexOf(self.plot), self.empty, 1)
        self.clear()

    def clear(self, reason="No score distribution available."):
        self.data = None
        self.plot.clear()
        self.legend.clear()
        self.histogram = self.h0 = self.gmm = self.cutoff = None
        self.plot.setTitle("")
        self.note.setText(reason)
        self.note.hide()
        self.empty.setText(reason)
        self.empty.show()
        self.fit_note.clear()
        self.fit_note.hide()
        self.fit_button.setChecked(False)
        self.fit_button.hide()
        self.plot.hide()

    def show_data(self, data, reason=None):
        self.clear(reason or "No candidate scores available for this plane.")
        if not data:
            return
        self.data = data
        self.empty.hide()
        self.note.show()
        self.plot.show()
        self.plot.setTitle(f"Last iteration ({data['iteration']})")
        self.histogram = self.plot.plot(data["bins"], data["density"], stepMode="center",
            pen=pg.mkPen(SCORE_SIGNAL, width=1), fillLevel=0,
            brush=pg.mkBrush(*SCORE_SIGNAL_RGB, 140), name="Best scores")
        x = data["x"]
        if data["h0"]:
            h0 = np.asarray(data["h0"], float)
            shown = np.flatnonzero(h0 >= h0.max() * H0_DRAW_FRACTION)
            part = slice(shown[0], shown[-1] + 1) if len(shown) else slice(None)
            self.h0 = self.plot.plot(np.asarray(x, float)[part], h0[part],
                pen=pg.mkPen(SCORE_NULL, width=2), name="H0 · second-best fit")
        if data["gmm"]:
            self.gmm = self.plot.plot(x, data["gmm"],
                pen=pg.mkPen(SCORE_SIGNAL, width=2, style=Qt.PenStyle.DashLine), name="H + S · mixture fit")
        if data["cutoff"] is not None:
            self.cutoff = pg.InfiniteLine(data["cutoff"], angle=90, movable=False,
                pen=pg.mkPen(CANVAS_LINE, width=2, style=Qt.PenStyle.DotLine))
            self.plot.addItem(self.cutoff)
        if data["statistics_ok"]:
            labels = [f"Iteration pairs: {data['n_matched']}"]
            if data["cutoff"] is not None:
                labels.append(f"Iteration cutoff (dotted line): {data['cutoff']:.2f}")
            self.note.setText(" · ".join(labels) + "\nThis is not the final-pair cutoff.")
            labels = []
            if data["h0"]:
                labels.append(f"H0: mean {data['null_mu']:.1f}, SD {data['null_sigma']:.1f}")
            g = data["gmm_fit"]
            if g:
                labels.append(f"GMM low: mean {g['mu1']:.1f}, weight {g['p1']:.2f}; "
                              f"high: mean {g['mu2']:.1f}, weight {g['p2']:.2f}")
            self.fit_note.setText(" · ".join(labels))
            self.fit_button.setVisible(bool(labels))
        else:
            self.note.setText(data.get("reason") or "Statistics unavailable; candidate scores only.")
        self.reset_view()

    def reset_view(self):
        data = self.data
        if not data:
            return
        peaks = [max(data["density"], default=0), max(data["h0"], default=0),
                 max(data["gmm"], default=0)]
        xmax = max(data["bins"][-1], data["cutoff"] or 0)
        # Score and density both start at zero, in the lower-left corner of the plot.
        self.plot.setXRange(0, xmax * 1.04, padding=0)
        self.plot.setYRange(0, (max(peaks) or 1) * 1.04, padding=0)
