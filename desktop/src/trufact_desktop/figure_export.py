"""Image and plot export from the displayed run."""
from pathlib import Path

from PyQt6.QtCore import QIODevice, QRect, QSaveFile, QStandardPaths, Qt
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter
from PyQt6.QtWidgets import QFileDialog, QMessageBox
from pyqtgraph.exporters.ImageExporter import ImageExporter
from .cell_map_image import CellMapImage
from .result_labels import plain_reason, short_reason
from .palette import CANVAS, CANVAS_TEXT
from .alignment_image import AlignmentImage, ImageOptions
from .alignment_image_dialog import AlignmentImageDialog, display_image
from .plane_image_set import PlaneImageSet


def render_figure(title, context, sections):
    """Render current plot ranges/layers and add labels outside the plot area."""
    width, margin = 1600, 24
    font = QFont("Segoe UI")
    font.setPixelSize(22)
    title_font = QFont(font)
    title_font.setPixelSize(30)
    title_font.setBold(True)
    blocks = []

    def text_block(text, style=font):
        if not text:
            return
        rect = QFontMetrics(style).boundingRect(
            QRect(0, 0, width - 2 * margin, 100000), Qt.TextFlag.TextWordWrap, text)
        blocks.append((text, style, rect.height() + margin))

    text_block(title, title_font)
    text_block(context)
    for label, widget, note in sections:
        text_block(label, title_font)
        item = getattr(widget, "plotItem", getattr(widget, "ci", widget))
        exporter = ImageExporter(item)
        exporter.parameters()["width"] = width
        plot = exporter.export(toBytes=True)
        if plot.isNull():
            raise ValueError("The plot could not be rendered.")
        blocks.append((plot, None, plot.height() + margin))
        text_block(note)
    image = QImage(width, sum(b[2] for b in blocks) + margin, QImage.Format.Format_ARGB32)
    if image.isNull():
        raise ValueError("The figure could not be allocated.")
    image.fill(QColor(CANVAS))
    painter = QPainter(image)
    try:
        painter.setPen(QColor(CANVAS_TEXT))
        y = margin
        for content, style, height in blocks:
            if style is None:
                painter.drawImage(0, y, content)
            else:
                painter.setFont(style)
                painter.drawText(QRect(margin, y, width - 2 * margin, height),
                                 Qt.TextFlag.TextWordWrap, content)
            y += height
    finally:
        painter.end()
    image.setText("Title", title)
    image.setText("Description", context)
    return image


def write_png(image, path):
    """Publish a complete PNG, preserving an existing file if encoding fails."""
    output = QSaveFile(str(path))
    if not output.open(QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(output.errorString())
    if not image.save(output, "PNG"):
        output.cancelWriting()
        raise OSError("Could not encode the PNG image.")
    if not output.commit():
        raise OSError(output.errorString())


class FigureExports:
    def __init__(self, window):
        self.window = window
        ctrl = window.aligner
        for role, viewer in window.viewers.items():
            viewer.save_png.clicked.connect(lambda checked=False, r=role: self.save(r))
        ctrl.view.save_png.clicked.connect(lambda: self.save("alignment"))
        ctrl.cells.save_png.clicked.connect(lambda: self.save("cells"))
        for button, kind in ((ctrl.cells.save_score, "scores"),
                             (ctrl.cells.save_iterations, "iterations"),
                             (ctrl.across.save_png, "across")):
            signal = button.triggered if hasattr(button, "triggered") else button.clicked
            signal.connect(lambda checked=False, k=kind: self.save(k))

    def capture(self, kind, *, area="Full map", line_mode="As displayed", whole_run=False):
        ctrl = self.window.aligner
        cells, across = ctrl.cells, ctrl.across
        if kind in ("invivo", "exvivo"):
            viewer = self.window.viewers[kind]
            plane = viewer.plane.value()
            if hasattr(self.window, "manifest"):
                plane = self.window.in_plane if kind == "invivo" else self.window.current_plane
            prefix = Path(viewer.filename.toolTip()).stem
            return display_image(viewer.display_pixels()), f"{prefix}_{kind}_z{plane:03d}_preview.png"
        if kind == "alignment":
            data = AlignmentImage.from_window(self.window)
            opt = ImageOptions(data.overlay_key)
            image = display_image(data.pixels(opt))
            image.setText("Title", f'Alignment · Plane {data.record["plane"]}')
            image.setText("Description", data.context)
            return image, data.filename(opt)
        if kind == "cells":
            if not cells.record or not cells.record.get("ok"):
                raise ValueError("No result is displayed for this plane.")
            cell_map = CellMapImage.from_view(cells)
            scope = "frame" if area == "Full map" else "crop"
            lines = {"As displayed": None, "Include lines": True, "Omit lines": False}[line_mode]
            return cell_map.render(scope, lines), cell_map.filename(scope, "png")
        if kind == "across":
            if not any(r.get("ok") for r in across.records.values()):
                raise ValueError("No completed alignment is available to export.")
            transforms = across.pages.currentIndex() == 0
            title = "Across planes · " + ("Transform consistency" if transforms else "Matching counts")
            context = "\n".join((across.notice.text(), across.coverage.text(), across.result_header.plain_text))
            if whole_run:
                context = across.coverage.text().removesuffix(" Select a point or a table row.")
            legend = "Green: supported · Orange: uncertain · Gray: not assessed; missing transforms are gaps" if transforms else ""
            sections = [("", across.transform_canvas if transforms else across.count_plot, legend)]
            name = "transforms" if transforms else "counts"
            filename = f"across_planes_{across.planes[0]:03d}-{across.planes[-1]:03d}_{name}.png"
        else:
            record = cells.record
            if not record or not record.get("ok"):
                raise ValueError("No result is displayed for this plane.")
            plane = record["plane"]
            if kind == "scores":
                if not cells.distribution.data:
                    raise ValueError("No score distribution is available for this plane.")
                title = f"Score distribution · Plane {plane}"
                context = cells.statistics_notice.text() + "\n" + cells.statistics_header.plain_text
                note = cells.distribution.note.text()
                if cells.distribution.fit_button.isChecked():
                    note += "\n" + cells.distribution.fit_note.text()
                sections = [("", cells.distribution.plot, note)]
            elif kind == "iterations":
                if not record.get("soma", {}).get("iterations"):
                    raise ValueError("No iteration curve is available for this plane.")
                title = f"Iteration pairs · Plane {plane}"
                context = "\n".join((cells.statistics_notice.text(), cells.statistics_header.plain_text, cells.details_note.text()))
                sections = [("", cells.count_plot, "")]
            else:
                raise ValueError("Unknown figure type.")
            filename = f"{kind}_plane_{plane:03d}.png"
            # Captions use the window's plain sentences; CSV keeps the raw text.
            short, reason = short_reason(record), plain_reason(record)
            if short:
                context += "\n" + short
            if reason and reason != short:
                context += "\nReason: " + reason
        return render_figure(title, context, sections), filename

    def save(self, kind):
        w = self.window
        try:
            if kind in ("alignment", "cells"):
                dialog = self.alignment_dialog() if kind == "alignment" else self.cell_dialog()
                try:
                    dialog.exec()
                    if dialog.saved_path:
                        label = "Saved image set" if dialog.saved_path.is_dir() else "Saved image"
                        w.statusBar().showMessage(f"{label}: {dialog.saved_path}", 15000)
                    return dialog.saved_path
                finally:
                    dialog.deleteLater()
            # Freeze pixels and labels before the file dialog processes further GUI events.
            image, filename = self.capture(kind)
            sources = self.source_paths()
            settings = w.seg_panel.settings
            documents = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
            folder = settings.value("figures/last_folder", settings.value("export/last_folder", documents))
            chosen, _ = QFileDialog.getSaveFileName(w, "Save figure as PNG", str(Path(folder) / filename),
                "PNG image (*.png)", options=QFileDialog.Option.DontConfirmOverwrite)
            if not chosen:
                return None
            path = Path(chosen)
            if path.suffix.lower() != ".png":
                path = Path(str(path) + ".png")
            if path.resolve() in sources:
                raise ValueError("Choose a different filename; this is an input image.")
            if path.exists() and QMessageBox.question(w, "Replace existing image?", str(path),
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return None
            write_png(image, path)
            settings.setValue("figures/last_folder", str(path.parent))
            settings.sync()
            w.statusBar().showMessage(f"Saved PNG: {path}", 15000)
            return path
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(w, "Could not save image", str(exc))
            return None

    def save_run(self):
        from .run_figures import save_run_dialog
        return save_run_dialog(self.window)

    def alignment_dialog(self, *, initial=None):
        w = self.window
        data = AlignmentImage.from_window(w)
        cells = w.aligner.cells
        cell_map = None
        if cells.record and cells.record["plane"] == data.record["plane"] and cells._pair_kind:
            cell_map = CellMapImage.from_view(cells)
        return AlignmentImageDialog(data, w.seg_panel.settings, self.source_paths(), w,
                                    batch=PlaneImageSet(data, cell_map), initial=initial)

    def cell_dialog(self):
        w = self.window
        cells, view = w.aligner.cells, w.aligner.view
        if view.record and view.record.get("ok") and (
                cells.record is None or cells.record["plane"] == view.record["plane"]):
            return self.alignment_dialog(initial="cells")
        cell_map = CellMapImage.from_view(cells)
        return AlignmentImageDialog(None, w.seg_panel.settings, self.source_paths(), w,
                                    initial="cells", cell_map=cell_map)

    def source_paths(self):
        w = self.window
        sources = {Path(p).resolve() for loaded in w.loaded.values() for p in loaded.sources}
        snapshot = getattr(w.aligner, "result_snapshot", None)
        masks = list(getattr(w, "segment_results", {}).values())
        if snapshot:
            for role in ("invivo", "exvivo"):
                sources.update(Path(p).resolve() for p in snapshot[role].sources)
            masks.extend(snapshot["mask_records"].values())
        elif hasattr(w, "payload"):
            masks.extend(w.payload.get("masks", []))
        sources.update(Path(rec["mask_file"]).resolve() for rec in masks if rec and rec.get("mask_file"))
        return sources
