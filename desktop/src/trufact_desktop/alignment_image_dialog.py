"""One save dialog for native-resolution images of the displayed alignment."""
from dataclasses import replace
from math import isfinite
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QStandardPaths, Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout,
    QHeaderView, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QRadioButton,
    QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from .alignment_image import COLOR_IMAGES, COMPARISONS, EXTENSION, IMAGES, OVERLAYS, ImageOptions, image_frame
from .export_data import export_path
from .plane_image_set import ALIGNMENT_TYPES


def display_image(pixels):
    pixels = np.ascontiguousarray(pixels)
    h, w = pixels.shape[:2]
    fmt = QImage.Format.Format_RGB888 if pixels.ndim == 3 else QImage.Format.Format_Grayscale8
    return QImage(pixels.data, w, h, pixels.strides[0], fmt).copy()


class TiffPixelSizes(QWidget):
    """Edit the physical spacing of the active output grids for this save."""
    def __init__(self, data):
        super().__init__()
        self.data = data
        self.edits = {}
        self.labels = {}
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("TIFF pixel size (µm/px)"))
        for role, label in (("invivo", "In-vivo"), ("exvivo", "Ex-vivo")):
            self.labels[role] = QLabel(label)
            edit = self.edits[role] = QLineEdit()
            edit.setMaximumWidth(96)
            edit.setAccessibleName(f"{label} TIFF pixel size in micrometers per pixel")
            edit.setPlaceholderText("Unknown")
            edit.setToolTip(f"Verified size of a square pixel in the {label} image. Leave blank if unknown. "
                            "Changes here apply only to this export.")
            known = data.calibrations.get(role)
            if known:
                if known["x_um"] == known["y_um"]:
                    edit.setText(str(known["x_um"]))
                else:
                    edit.setPlaceholderText(f'{known["x_um"]:g} × {known["y_um"]:g}')
            self.labels[role].setBuddy(edit)
            row.addWidget(self.labels[role])
            row.addWidget(edit)
        row.addStretch()
        self.initial = {role: edit.text() for role, edit in self.edits.items()}
        self.show_roles(())

    def show_roles(self, roles):
        self.roles = roles
        self.setVisible(bool(roles))
        for role, edit in self.edits.items():
            self.labels[role].setVisible(role in roles)
            edit.setVisible(role in roles)

    def export_data(self):
        calibrations = self.data.calibrations.copy()
        for role in self.roles:
            edit = self.edits[role]
            value = edit.text().strip()
            if value == self.initial[role]:
                continue
            if not value:
                calibrations.pop(role, None)
                continue
            try:
                pitch = float(value)
                if not isfinite(pitch) or pitch <= 0:
                    raise ValueError
            except ValueError:
                edit.setFocus()
                raise ValueError(f"Enter a positive {self.labels[role].text()} pixel size in µm/px, "
                                 "or leave it blank if unknown.") from None
            calibrations[role] = dict(x_um=pitch, y_um=pitch, source="export_override")
        return replace(self.data, calibrations=calibrations)


class ImageSaveDialog(QDialog):
    def __init__(self, settings, sources, title, heading, parent=None, *, batch=None, data=None):
        super().__init__(parent)
        self.settings, self.sources, self.batch = settings, sources, batch
        self.saved_path = self.writer = None
        self.suggested = ""
        self.single_title = title
        self.setWindowTitle(title)
        self.resize(640, 390)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 6, 16, 6)
        layout.setSpacing(4)
        header = QLabel(heading)
        header.setObjectName("sectionTitle")
        layout.addWidget(header)
        if batch is not None:
            self.single_mode = QRadioButton("Single image")
            self.batch_mode = QRadioButton("All image types")
            modes = QHBoxLayout()
            modes.addWidget(self.single_mode)
            modes.addWidget(self.batch_mode)
            modes.addStretch()
            layout.addLayout(modes)
            self.batch_panel = QWidget()
            files_layout = QVBoxLayout(self.batch_panel)
            files_layout.setContentsMargins(0, 0, 0, 0)
            files_layout.addWidget(QLabel("Current plane pair only · Full images · PNG and TIFF"))
            tiff_row = QHBoxLayout()
            tiff_label = QLabel("Registered TIFFs")
            self.registered_tiffs = QComboBox()
            tiff_label.setBuddy(self.registered_tiffs)
            self.registered_tiffs.addItem("Display contrast (8-bit)", "tif_display")
            self.registered_tiffs.addItem("Analysis intensities (float32)", "tif")
            self.registered_tiffs.setToolTip("Applies to 03 and 04, the two registered grayscale TIFFs.")
            self.registered_tiffs.setAccessibleName("Registered TIFFs")
            tiff_row.addWidget(tiff_label)
            tiff_row.addWidget(self.registered_tiffs)
            tiff_row.addStretch()
            files_layout.addLayout(tiff_row)
            self.batch_files = QTreeWidget()
            self.batch_files.setAccessibleName("Files to save")
            self.batch_files.setHeaderLabels(["PNG files", "TIFF files"])
            self.batch_files.setRootIsDecorated(False)
            self.batch_files.setAlternatingRowColors(True)
            self.batch_files.setUniformRowHeights(True)
            self.batch_files.header().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
            self.batch_files.setTextElideMode(Qt.TextElideMode.ElideMiddle)
            files_layout.addWidget(self.batch_files)
            for png, tiff in zip(batch.filenames[::2], batch.filenames[1::2], strict=True):
                item = QTreeWidgetItem(self.batch_files, [png, tiff])
                item.setToolTip(0, png)
                item.setToolTip(1, tiff)
            if batch.cell_map is None:
                files_layout.addWidget(QLabel("Cell match map unavailable for this plane pair."))
            layout.addWidget(self.batch_panel)
        self.fields = QWidget()
        body = QHBoxLayout(self.fields)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(18)
        self.option_layout = QVBoxLayout()
        self.option_layout.setSpacing(5)
        body.addLayout(self.option_layout, 3)
        preview = QVBoxLayout()
        self.thumbnail = QLabel()
        self.thumbnail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.thumbnail.setFixedSize(194, 172)
        self.caption = QLabel()
        self.caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.caption.setWordWrap(True)
        preview.addWidget(self.thumbnail, alignment=Qt.AlignmentFlag.AlignHCenter)
        preview.addWidget(self.caption)
        preview.addStretch()
        body.addLayout(preview, 2)
        layout.addWidget(self.fields)
        calibration_data = batch.data if batch is not None else data
        self.pixel_sizes = TiffPixelSizes(calibration_data) if calibration_data is not None else None
        if self.pixel_sizes is not None:
            layout.addWidget(self.pixel_sizes)

        self.paths = paths = QFormLayout()
        docs = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
        default = str(Path(docs or str(Path.home())) / "TRU-FACT" / "Exports")
        self.folder = QLineEdit(str(settings.value("figures/last_folder", settings.value("export/last_folder", default))))
        self.folder.setCursorPosition(0)
        self.folder.setToolTip(self.folder.text())
        self.folder.textChanged.connect(self.folder.setToolTip)
        self.browse = QPushButton("Browse…")
        self.browse.clicked.connect(self.choose_folder)
        folder_row = QHBoxLayout()
        folder_row.addWidget(self.folder, 1)
        folder_row.addWidget(self.browse)
        paths.addRow("Folder", folder_row)
        self.name = QLineEdit()
        paths.addRow("File &name", self.name)
        if batch is not None:
            self.batch_name = QLineEdit(batch.folder_name)
            paths.addRow("New &subfolder", self.batch_name)
        layout.addLayout(paths)
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.hide()
        layout.addWidget(self.message)
        actions = QHBoxLayout()
        actions.addStretch()
        self.save_button = QPushButton("Save")
        self.save_button.setObjectName("primaryAction")
        self.save_button.setDefault(True)
        self.save_button.setMinimumWidth(84)
        self.cancel = QPushButton("Cancel")
        self.cancel.setMinimumWidth(78)
        self.save_button.clicked.connect(self.save)
        self.cancel.clicked.connect(self.reject)
        actions.addWidget(self.save_button)
        actions.addWidget(self.cancel)
        layout.addLayout(actions)
        if batch is not None:
            self.batch_mode.toggled.connect(self.change_mode)
            self.single_mode.setChecked(True)
            self.batch_panel.hide()
            self.paths.setRowVisible(self.batch_name, False)
            # Show the full numbered list when space permits; keep it scrollable on laptops.
            available = self.screen().availableGeometry().size()
            if parent is not None:
                available = available.boundedTo(parent.window().size())
            self.resize(min(780, available.width() - 24), min(610, available.height() - 40))

    def saving_set(self):
        return self.batch is not None and self.batch_mode.isChecked()

    def change_mode(self, all_images):
        self.setWindowTitle("Save images for current plane pair" if all_images else self.single_title)
        # Hide the outgoing controls first so Qt never sizes the dialog for both modes.
        outgoing, incoming = (self.fields, self.batch_panel) if all_images else (self.batch_panel, self.fields)
        outgoing_name, incoming_name = (self.name, self.batch_name) if all_images else (self.batch_name, self.name)
        outgoing.hide()
        self.paths.setRowVisible(outgoing_name, False)
        self.paths.setRowVisible(incoming_name, True)
        incoming.show()
        self.message.hide()
        self.pixel_sizes.show_roles(("invivo", "exvivo") if all_images else ())
        if all_images:
            self.save_button.setText(f"Save {len(self.batch.filenames)} files")
            self.save_button.setEnabled(True)
        else:
            self.save_button.setText("Save")
            self.update_preview()

    def suggest_name(self, new):
        old = self.name.text()
        if not old or old == self.suggested:
            self.name.setText(new)
        elif Path(old).suffix.lower() in (".png", ".tif", ".tiff", ".jpg", ".jpeg"):
            self.name.setText(str(Path(old).with_suffix(EXTENSION[self.format.currentData()])))
        self.suggested = new

    def notify(self, text):
        self.message.setText(text)
        self.message.show()

    def choose_folder(self):
        selected = QFileDialog.getExistingDirectory(self, "Choose image folder", self.folder.text())
        if selected:
            self.folder.setText(selected)

    def save(self):
        if self.writer:
            return
        if self.saving_set():
            try:
                folder = export_path(self.folder.text(), self.batch_name.text())
                if folder.exists():
                    raise ValueError("That subfolder already exists. Choose a new subfolder name.")
                batch = replace(self.batch, data=self.pixel_sizes.export_data(),
                                registered_tiff_format=self.registered_tiffs.currentData())
            except (OSError, ValueError) as exc:
                self.notify(str(exc))
                return
            self.start_writing(folder, lambda: batch.write(folder), "Saving image set…")
            return
        try:
            path = export_path(self.folder.text(), self.name.text())
            expected = EXTENSION[self.format.currentData()]
            aliases = {".jpg": (".jpg", ".jpeg"), ".tif": (".tif", ".tiff")}.get(expected, (expected,))
            if not path.suffix:
                path = path.with_suffix(expected)
                self.name.setText(path.name)
            if path.suffix.lower() not in aliases:
                raise ValueError(f"Use {expected} for the selected format.")
            if path.resolve() in self.sources:
                raise ValueError("Choose a different filename. This file is a run input.")
            existing = path.exists()
            job = self.write_job(path, existing)
            path.parent.mkdir(parents=True, exist_ok=True)
            if existing and QMessageBox.question(self, "Replace existing image?", str(path),
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return
        except (OSError, ValueError) as exc:
            self.notify(str(exc))
            return
        self.start_writing(path, job, "Saving image…")

    def start_writing(self, path, job, message):
        from .result_files import FileTask
        self.notify(message)
        self.set_controls(False)
        self.writer = FileTask(job, self)
        self.writer.finished.connect(lambda: self.finished_writing(path))
        self.writer.start()

    def set_controls(self, enabled):
        for widget in (self.fields, self.folder, self.name, self.browse, self.save_button, self.cancel):
            widget.setEnabled(enabled)
        if self.pixel_sizes is not None:
            self.pixel_sizes.setEnabled(enabled)
        if self.batch is not None:
            for widget in (self.batch_mode, self.single_mode, self.batch_panel, self.batch_name):
                widget.setEnabled(enabled)

    def finished_writing(self, path):
        task, self.writer = self.writer, None
        task.wait()
        task.deleteLater()
        self.set_controls(True)
        if task.error:
            self.notify(("Could not save image set. " if self.saving_set() else "Could not save image. ") + task.error)
            return
        self.saved_path = path
        self.settings.setValue("figures/last_folder", str(path.parent))
        self.settings.sync()
        self.accept()

    def reject(self):
        if not self.writer:
            super().reject()

    def closeEvent(self, event):
        if self.writer:
            event.ignore()
        else:
            super().closeEvent(event)


class AlignmentImageDialog(ImageSaveDialog):
    def __init__(self, data, settings, sources, parent=None, *, batch=None, initial=None, cell_map=None):
        self.cell_map = batch.cell_map if batch is not None else cell_map
        plane = data.record["plane"] if data is not None else self.cell_map.plane
        heading = f"Ex-vivo plane {plane}"
        if data is not None:
            heading = f"In-vivo plane {data.in_plane}   ·   " + heading
        if self.cell_map is not None:
            heading += f"   ·   {self.cell_map.pair_count} {self.cell_map.pair_kind} pairs"
            if self.cell_map.candidate_iteration is not None:
                heading += f" (iteration {self.cell_map.candidate_iteration})"
        super().__init__(settings, sources, "Save image for current plane", heading, parent, batch=batch, data=data)
        self.data = data
        self.chosen_format = None
        options = self.option_layout
        self.image = QComboBox()
        if data is not None:
            for key, _ in ALIGNMENT_TYPES:
                self.image.addItem(IMAGES[key][0], key)
        self.image.addItem("Cell matches (ex-vivo frame)", "cells")
        if self.cell_map is None:
            self.image.model().item(self.image.findData("cells")).setEnabled(False)
            self.image.setItemData(self.image.findData("cells"), "No cell match map is available for this plane.",
                                   Qt.ItemDataRole.ToolTipRole)
        if data is None or (initial == "cells" and self.cell_map is not None):
            selected = "cells"
        else:
            selected = data.overlay_key
        self.image.setCurrentIndex(self.image.findData(selected))
        self.image.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.image.setMinimumContentsLength(29)
        self.image.setAccessibleName("Image to save")
        options.addWidget(QLabel("Image"))
        options.addWidget(self.image)
        self.explanation = QLabel()
        self.explanation.setWordWrap(True)
        options.addWidget(self.explanation)
        self.form = QFormLayout()
        self.format, self.area, self.lines = QComboBox(), QComboBox(), QComboBox()
        self.lines.addItem("As displayed", None)
        self.lines.addItem("Include lines", True)
        self.lines.addItem("Omit lines", False)
        self.form.addRow("&Format", self.format)
        self.form.addRow("&Area", self.area)
        self.form.addRow("Pair &lines", self.lines)
        options.addLayout(self.form)
        self.parameters = QCheckBox("Add transform parameters above image")
        options.addWidget(self.parameters)
        options.addStretch()
        self.image.currentIndexChanged.connect(self.change_image)
        self.format.currentIndexChanged.connect(self.change_format)
        self.area.currentIndexChanged.connect(self.update_preview)
        self.lines.currentIndexChanged.connect(self.update_preview)
        self.parameters.toggled.connect(self.update_preview)
        self.change_image()

    def change_image(self):
        key = self.image.currentData()
        data = self.data
        cell = key == "cells"
        original = key in ("inv", "ex")
        registered = key in ("forward", "reverse")
        color = key in COLOR_IMAGES or cell
        frame = "in-vivo" if image_frame(key) == "invivo" else "ex-vivo"
        explanations = {
            "overlay": "Green in-vivo and magenta ex-vivo, aligned in ex-vivo coordinates.",
            "overlay_in": "Original in-vivo in green and aligned ex-vivo in magenta, on the in-vivo grid.",
            "forward": "Move the in-vivo image onto the ex-vivo pixel grid. Save one grayscale plane.",
            "reverse": "Move the ex-vivo image onto the in-vivo pixel grid. Save one grayscale plane.",
            "inv": "The selected in-vivo intensity plane in its original coordinates.",
            "ex": "The selected ex-vivo intensity plane in its original coordinates.",
            "comparison": "Left to right: overlay, aligned in-vivo, and original ex-vivo. All share the ex-vivo grid.",
            "comparison_in": "Left to right: overlay, original in-vivo, and aligned ex-vivo. All share the in-vivo grid.",
            "cells": "Cell markers on the ex-vivo pixel grid.",
        }
        self.explanation.setText(explanations[key])
        self.image.setToolTip(self.image.currentText())
        self.form.setRowVisible(self.lines, cell)
        self.parameters.setVisible(key in OVERLAYS)
        self.format.blockSignals(True)
        self.area.blockSignals(True)
        self.format.clear()
        self.area.clear()
        self.format.addItem("PNG · lossless color" if color else "PNG · display contrast", "png")
        self.format.addItem("JPG · compressed color (lossy)" if color else "JPG · display contrast (lossy)", "jpg")
        if registered:
            self.format.addItem("TIFF · display contrast (8-bit)", "tif_display")
            self.format.addItem("TIFF · analysis intensities (float32)", "tif")
        else:
            self.format.addItem("TIFF · RGB color" if color else "TIFF · intensity values", "tif")
        default_format = "png"
        if original:
            index = 0 if key == "inv" else 1
            source = (data.inv, data.ex)[index]
            if source.dtype.kind == "u" and source.dtype.itemsize == 2:
                self.format.addItem("PNG · original 16-bit values", "png16")
            suffix = Path(data.names[index]).suffix.lower()
            default_format = {".jpg": "jpg", ".jpeg": "jpg", ".png": "png"}.get(suffix, "tif")
            if suffix == ".png" and self.format.findData("png16") >= 0:
                default_format = "png16"
        if self.chosen_format and self.format.findData(self.chosen_format) >= 0:
            default_format = self.chosen_format
        elif self.chosen_format == "tif_display":
            default_format = "tif"
        self.format.setCurrentIndex(self.format.findData(default_format))
        default_area = "Full map" if cell else "Full original plane" if original else f"{frame.capitalize()} frame"
        self.area.addItem(default_area, "frame")
        if key in COLOR_IMAGES:
            self.area.addItem("Both images (uncropped)", "union")
        if cell or image_frame(key) == data.reference_frame:
            self.area.addItem("Current view", "crop")
        self.area.setEnabled(self.area.count() > 1)
        self.format.blockSignals(False)
        self.area.blockSignals(False)
        self.update_preview()

    def change_format(self):
        self.chosen_format = self.format.currentData()
        if self.chosen_format == "tif" and self.image.currentData() not in ("forward", "reverse"):
            self.chosen_format = "tif_display"
        self.update_preview()

    def options(self):
        return ImageOptions(self.image.currentData(), self.format.currentData(), self.area.currentData(),
                            self.parameters.isEnabled() and self.parameters.isChecked())

    def update_preview(self):
        allow_header = self.image.currentData() in OVERLAYS and self.format.currentData() in ("png", "jpg")
        self.parameters.setEnabled(allow_header)
        if not allow_header:
            self.parameters.blockSignals(True)
            self.parameters.setChecked(False)
            self.parameters.blockSignals(False)
        opt = self.options()
        cell = opt.image == "cells"
        new = self.cell_map.filename(opt.area, opt.format) if cell else self.data.filename(opt)
        self.suggest_name(new)
        if self.saving_set():
            return
        roles = (image_frame(opt.image),) if opt.format in ("tif", "tif_display") and opt.image not in COMPARISONS else ()
        if self.pixel_sizes is not None:
            self.pixel_sizes.show_roles(roles)
        self.message.hide()
        try:
            if cell:
                w, h = self.cell_map.dimensions(opt.area)
                preview = self.cell_map.render(opt.area, self.lines.currentData(), preview_limit=360)
            else:
                w, h = self.data.dimensions(opt)
                preview = display_image(self.data.pixels(opt, preview_limit=360))
            pixmap = QPixmap.fromImage(preview).scaled(self.thumbnail.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                                       Qt.TransformationMode.SmoothTransformation)
            self.thumbnail.setPixmap(pixmap)
            depth = "8-bit grayscale"
            if cell or opt.image in COLOR_IMAGES:
                depth = "RGB color"
            elif opt.format == "png16":
                depth = "16-bit grayscale"
            elif opt.format == "tif":
                depth = {"inv": self.data.inv.dtype.name, "ex": self.data.ex.dtype.name}.get(opt.image, "float32")
            self.caption.setText(f"{w} × {h} px\n{depth}")
            self.save_button.setEnabled(True)
        except (ValueError, OverflowError, MemoryError, OSError) as exc:
            self.thumbnail.clear()
            self.caption.clear()
            self.notify(str(exc))
            self.save_button.setEnabled(False)

    def write_job(self, path, overwrite):
        opt = self.options()
        data = self.pixel_sizes.export_data() if self.pixel_sizes is not None else None
        if opt.image == "cells":
            lines = self.lines.currentData()
            calibration = data.calibrations.get("exvivo") if data is not None else None
            return lambda: self.cell_map.write(opt.area, lines, opt.format, path,
                                               calibration=calibration, overwrite=overwrite)
        return lambda: data.write(opt, path, overwrite=overwrite)
