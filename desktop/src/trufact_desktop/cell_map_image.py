"""Export SomaPrint cell positions in the native ex-vivo pixel grid."""
from dataclasses import dataclass
import json
from math import ceil

import numpy as np
from PIL import Image, PngImagePlugin
from PyQt6.QtCore import QLineF, QPointF, Qt
from PyQt6.QtGui import QColor, QImage, QPainter, QPen
import tifffile

from .alignment_image import image_output, tiff_resolution
from .palette import CANVAS, EXVIVO_RGB, INVIVO_RGB, MATCHED, MATCHED_RGB, PAIRED_EXVIVO, PAIRED_INVIVO


@dataclass(frozen=True)
class CellMapImage:
    plane: int
    pair_kind: str
    candidate_iteration: int | None
    context: str
    shape: tuple
    view_range: tuple
    paired_in: np.ndarray
    paired_ex: np.ndarray
    unmatched_in: np.ndarray
    unmatched_ex: np.ndarray
    highlight: bool
    show_unmatched: bool
    lines_shown: bool
    diameter: float
    unmatched_alpha: int

    @classmethod
    def from_view(cls, cells):
        if cells._pair_kind is None or not cells.record or cells._shape_key is None:
            raise ValueError("No SomaPrint match map is available for this plane.")
        a, b = cells.a, cells.b
        unpaired_a, unpaired_b = np.ones(len(a), bool), np.ones(len(b), bool)
        unpaired_a[cells.ia] = unpaired_b[cells.ib] = False
        return cls(cells.record["plane"], cells._pair_kind,
                   cells.record["soma"].get("candidate_iteration") if cells._pair_kind == "candidate" else None,
                   cells.result_header.plain_text, tuple(cells._shape_key),
                   tuple(tuple(axis) for axis in cells.canvas.viewRange()),
                   a[cells.ia], b[cells.ib], a[unpaired_a], b[unpaired_b],
                   cells.matched_on.isChecked(), cells.unmatched_on.isChecked(), cells.lines.isVisible(),
                   cells._point_size(pixel=1.), cells.unmatched_in.opts["brush"].color().alpha())

    @property
    def pair_count(self):
        return len(self.paired_ex)

    def bounds(self, area):
        h, w = self.shape
        if area == "frame":
            return 0, 0, h, w
        if area != "crop":
            raise ValueError("Choose the full cell map or the current view.")
        (x0, x1), (y0, y1) = self.view_range
        # Plot coordinates denote pixel centers: cell (x,y) occupies array entry [y,x].
        top, left = max(0, ceil(y0)), max(0, ceil(x0))
        bottom, right = min(h, ceil(y1)), min(w, ceil(x1))
        if bottom <= top or right <= left:
            raise ValueError("The current cell map view is outside the ex-vivo image. Choose the full map.")
        return top, left, bottom, right

    def dimensions(self, area="frame"):
        top, left, bottom, right = self.bounds(area)
        return right - left, bottom - top

    def filename(self, area="frame", fmt="png"):
        scope = "full" if area == "frame" else "current"
        return f"cell_matches_plane_{self.plane:03d}_{scope}.{fmt}"

    def render(self, area="frame", lines=None, preview_limit=None):
        top, left, bottom, right = self.bounds(area)
        show_lines = self.lines_shown if lines is None else lines
        width, height = right - left, bottom - top
        scale = min(1., preview_limit / max(width, height)) if preview_limit else 1.
        image = QImage(max(1, round(width * scale)), max(1, round(height * scale)), QImage.Format.Format_RGB32)
        if image.isNull():
            raise ValueError("Insufficient memory for this cell map. Choose a smaller current view.")
        image.fill(QColor(CANVAS))
        painter = QPainter(image)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.scale(image.width() / width, image.height() / height)
            painter.translate(.5 - left, .5 - top)
            painter.setPen(Qt.PenStyle.NoPen)

            def mark(points, color, diameter):
                painter.setBrush(color)
                for x, y in points:
                    painter.drawEllipse(QPointF(x, y), diameter / 2, diameter / 2)

            if self.show_unmatched and self.unmatched_alpha:
                for points, rgb in ((self.unmatched_ex, EXVIVO_RGB), (self.unmatched_in, INVIVO_RGB)):
                    mark(points, QColor(*rgb, self.unmatched_alpha), self.diameter * 4 / 7)
            if not self.highlight:
                mark(self.paired_ex, QColor(PAIRED_EXVIVO), self.diameter)
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Lighten)
                mark(self.paired_in, QColor(PAIRED_INVIVO), self.diameter)
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            if show_lines:
                painter.setPen(QPen(QColor(*MATCHED_RGB, 100), .7))
                for start, end in zip(self.paired_in, self.paired_ex):
                    painter.drawLine(QLineF(QPointF(*start), QPointF(*end)))
                painter.setPen(Qt.PenStyle.NoPen)
            if self.highlight:
                mark(self.paired_ex, QColor(MATCHED), self.diameter)
        finally:
            painter.end()
        image.setText("Title", f"Cell matches · Plane {self.plane}")
        summary = f"{self.pair_kind.capitalize()} pairs: {self.pair_count}"
        if self.candidate_iteration is not None:
            summary += f" (iteration {self.candidate_iteration})"
        image.setText("Description", f"{self.context}\n{summary}")
        return image

    def write(self, area, lines, fmt, path, *, calibration=None, overwrite=False):
        rgb = self.render(area, lines).convertToFormat(QImage.Format.Format_RGB888)
        buffer = rgb.constBits()
        buffer.setsize(rgb.sizeInBytes())
        # Qt pads RGB888 scanlines to a multiple of four bytes.
        pixels = np.frombuffer(buffer, np.uint8).reshape(rgb.height(), rgb.bytesPerLine())
        pixels = pixels[:, :rgb.width()*3].reshape(rgb.height(), rgb.width(), 3)
        description = json.dumps(dict(
            image="Cell matches", grid="ex-vivo", ex_vivo_plane=self.plane, area=area,
            origin_row_col=self.bounds(area)[:2], pixel_coordinates="zero-based pixel centers",
            physical_calibration=calibration, pair_kind=self.pair_kind, pair_count=self.pair_count,
            candidate_iteration=self.candidate_iteration, highlight_pairs=self.highlight,
            unmatched_cells=self.show_unmatched, pair_lines=self.lines_shown if lines is None else lines,
            marker_diameter_px=self.diameter, assessment_context=self.context), ensure_ascii=True)
        with image_output(path, overwrite) as stream:
            if fmt == "tif":
                tifffile.imwrite(stream, pixels, photometric="rgb", metadata=None, description=description,
                                 **tiff_resolution(calibration))
            elif fmt == "png":
                tags = PngImagePlugin.PngInfo()
                for key in rgb.textKeys():
                    tags.add_itxt(key, rgb.text(key))
                tags.add_itxt("Registration", description)
                Image.fromarray(pixels).save(stream, "PNG", pnginfo=tags)
            elif fmt == "jpg":
                Image.fromarray(pixels).save(stream, "JPEG", quality=95, subsampling=0,
                                            comment=description.encode("ascii"))
            else:
                raise ValueError(f"Unknown cell map format: {fmt}")
