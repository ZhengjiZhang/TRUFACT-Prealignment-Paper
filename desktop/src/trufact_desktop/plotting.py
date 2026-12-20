"""Shared plot parts for the result views."""
import pyqtgraph as pg
from PyQt6.QtCore import Qt

# Round markers and smooth curves. Plot items read this option when they are created,
# and every result view imports this module first.
pg.setConfigOptions(antialias=True)


class EdgeLabelAxis(pg.AxisItem):
    """Draws a tick label that sits exactly at the end of the axis.

    With the grid on, pyqtgraph drops a label that extends past the axis ends, so a
    range starting at zero loses its zero label.
    """

    def boundingRect(self):
        rect = super().boundingRect()
        if self.orientation in ("left", "right"):
            return rect.adjusted(0, -15, 0, 15)
        return rect.adjusted(-15, 0, 15, 0)


class IntegerAxis(EdgeLabelAxis):
    """Ticks and grid lines at whole numbers: plane numbers, iterations and counts."""

    def tickSpacing(self, minVal, maxVal, size):
        levels = [(spacing, offset) for spacing, offset in super().tickSpacing(minVal, maxVal, size)
                  if spacing >= 1]
        return levels or [(1, 0)]

    def tickStrings(self, values, scale, spacing):
        return [str(round(value)) for value in values]


class OutsideLegend(pg.LegendItem):
    """A legend in its own row under the plot, so it never covers data or markers."""

    def updateSize(self):
        self.updateGeometry()  # the plot layout places it; the base class pins it to (0, 0)

    def mouseDragEvent(self, event):
        event.ignore()


def legend_below(plot_item, columns):
    """Attach a legend under the bottom axis; named curves register with it as usual."""
    legend = OutsideLegend(colCount=columns, labelTextSize="9pt")
    plot_item.layout.addItem(legend, 4, 1)
    plot_item.layout.setAlignment(legend, Qt.AlignmentFlag.AlignHCenter)
    plot_item.legend = legend
    return legend
