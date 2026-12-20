"""Image display only: row-major pixels, y down, independent view controls."""
import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, QEvent, QSize, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QHBoxLayout, QLabel, QPushButton, QSlider, QSpinBox,
    QVBoxLayout, QWidget, QSizePolicy, QLayout,
)

from trufact_alignment.preview import COLORS, display_lut, mask_boundaries, outline_color
from .widgets import FilenameLabel, PositionSlider, DisplaySection, DisplaySlider
from .palette import CANVAS


class ImageCanvas(pg.GraphicsLayoutWidget):
    def sizeHint(self):
        return QSize(300, 240)


class ImageViewer(QWidget):
    plane_requested = pyqtSignal(int)
    open_requested = pyqtSignal()

    def __init__(self, title, parent=None, *, openable=False):
        super().__init__(parent)
        self._shape = None
        self._display = {}
        self._base_levels = (0., 1.)
        self._mask = None
        self._raw_mask = None
        self._area_range = None
        self.mask_counts = (0, 0)
        layout = QVBoxLayout(self)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        heading = QLabel(title)
        heading.setObjectName("sectionTitle")
        modality = {"In-vivo": "invivo", "Ex-vivo": "exvivo"}.get(title, "")
        heading.setProperty("modality", modality)
        layout.addWidget(heading)
        self.filename = FilenameLabel("No image loaded")
        self.filename.setObjectName("secondaryText")
        layout.addWidget(self.filename)
        self.info = QLabel("")
        self.info.hide()
        self.info.setObjectName("secondaryText")
        layout.addWidget(self.info)

        self.canvas = ImageCanvas()
        self.canvas.setMinimumSize(180, 180)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.canvas.setBackground(CANVAS)
        hint = (f"Open an {title.lower()} image to begin" if title in ("In-vivo", "Ex-vivo")
                else "Select an image to preview")
        if openable:
            # Cover the whole empty viewport; hide this button once pixels are loaded.
            self.empty_hint = QPushButton(hint, self.canvas.viewport())
            self.empty_hint.setCursor(Qt.CursorShape.PointingHandCursor)
            self.empty_hint.setAccessibleName(f"Open {title.lower()} image")
            self.empty_hint.clicked.connect(self.open_requested)
        else:
            self.empty_hint = QLabel(hint, self.canvas.viewport())
            self.empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.empty_hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.empty_hint.setObjectName("emptyImageHint")
        self.empty_hint.setProperty("modality", modality)
        self.empty_hint.setGeometry(self.canvas.viewport().rect())
        self.canvas.viewport().installEventFilter(self)
        self.view = self.canvas.addViewBox(enableMenu=False)
        self.view.setAspectLocked(True)
        self.view.invertY(True)
        self.view.setMouseMode(pg.ViewBox.PanMode)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.image.setAutoDownsample(True)
        self.view.addItem(self.image)
        self.mask_item = pg.ImageItem(axisOrder="row-major")
        self.mask_item.setZValue(1)
        self.view.addItem(self.mask_item)
        layout.addWidget(self.canvas, 1)

        information = self.plane_information = QHBoxLayout()
        information.addWidget(QLabel("Plane"))
        self.plane = QSpinBox()
        self.plane.setRange(1, 1)
        self.plane.setKeyboardTracking(False)
        self.plane.valueChanged.connect(self.plane_requested)
        information.addWidget(self.plane)
        self.plane_total = QLabel("of 0")
        information.addWidget(self.plane_total)
        information.addStretch()
        self.plane_slider = PositionSlider(Qt.Orientation.Horizontal)
        self.plane_slider.setRange(1, 1)
        self.plane_slider.valueChanged.connect(self.plane.setValue)
        self.plane.valueChanged.connect(self.plane_slider.setValue)
        self.previous_plane = QPushButton("◀")
        self.next_plane = QPushButton("▶")
        for button in (self.previous_plane, self.next_plane):
            button.setFixedWidth(32)
        self.previous_plane.setToolTip("Previous plane")
        self.next_plane.setToolTip("Next plane")
        self.previous_plane.clicked.connect(self.plane.stepDown)
        self.next_plane.clicked.connect(self.plane.stepUp)
        self.plane.valueChanged.connect(self._plane_buttons)
        navigation = self.plane_navigation_layout = QHBoxLayout()
        navigation.addWidget(self.previous_plane)
        navigation.addWidget(self.plane_slider, 1)
        navigation.addWidget(self.next_plane)
        self.fit_button = QPushButton("Reset view")
        self.fit_button.clicked.connect(self.fit)
        layout.addLayout(information)
        layout.addLayout(navigation)

        overlays = QHBoxLayout()
        self.image_on = QCheckBox("Image")
        self.image_on.setChecked(True)
        self.image_on.toggled.connect(self.image.setVisible)
        self.masks_on = QCheckBox("Masks")
        self.outlines_on = QCheckBox("Outlines")
        self.outlines_on.setChecked(True)
        self.masks_on.toggled.connect(self._update_mask)
        self.outlines_on.toggled.connect(self._update_mask)
        for box in (self.image_on, self.masks_on, self.outlines_on):
            overlays.addWidget(box)
        overlays.addStretch()
        layout.addLayout(overlays)
        actions = QHBoxLayout()
        self.display = DisplaySection(f"{title} display")
        actions.addWidget(self.display.toggle)
        actions.addStretch()
        actions.addWidget(self.fit_button)
        self.save_png = QPushButton("Save image…")
        self.save_png.setVisible(bool(modality))
        self.save_png.setToolTip("Save the full plane as PNG with the visible layers and contrast.")
        actions.addWidget(self.save_png)
        layout.addLayout(actions)
        layout.addWidget(self.display)
        colors = QHBoxLayout()
        colors.addWidget(QLabel("Image color"))
        self.color = QComboBox()
        self.color.addItems(["Auto", *COLORS])
        self.color.currentTextChanged.connect(self._update_color)
        colors.addWidget(self.color, 1)
        self.display.body.addLayout(colors)
        contrast = DisplaySlider("Contrast", 25, 400, 100, auto=True)
        self.contrast, self.auto_button = contrast.slider, contrast.auto_button
        self.contrast.valueChanged.connect(self._update_levels)
        self.display.body.addWidget(contrast)
        opacity = DisplaySlider("Mask opacity", 0, 100, 26, auto=True)
        self.mask_opacity = opacity.slider
        self.mask_opacity_auto = opacity.auto_button
        self.mask_opacity_auto.setToolTip("Restore the default mask opacity (26%).")
        self.mask_opacity_auto.setAccessibleName("Auto mask opacity")
        self.mask_opacity.valueChanged.connect(self._update_mask)
        self.display.body.addWidget(opacity)
        self.mask_info = QLabel("No segmentation")
        self.mask_info.setWordWrap(True)
        layout.addWidget(self.mask_info)
        self.set_masks(None)
        self.set_ready(False)

    def clear_image(self):
        self._shape = None
        self._display = {}
        self.image.clear()
        self.set_masks(None)
        self.filename.setText("No image loaded")
        self.filename.setToolTip("")
        self.info.hide()
        for control in (self.plane, self.plane_slider):
            control.blockSignals(True)
            control.setRange(1, 1)
            control.setValue(1)
            control.blockSignals(False)
        self.plane_total.setText("of 0")
        self.empty_hint.show()
        self.empty_hint.raise_()
        self.empty_hint.setEnabled(True)
        self.set_ready(False)
        self.display.toggle.setChecked(False)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Resize:
            self.empty_hint.setGeometry(watched.rect())
        return super().eventFilter(watched, event)

    def _plane_buttons(self):
        self.previous_plane.setEnabled(self.plane.isEnabled() and self.plane.value() > self.plane.minimum())
        self.next_plane.setEnabled(self.plane.isEnabled() and self.plane.value() < self.plane.maximum())

    def set_ready(self, ready):
        for control in (self.plane, self.plane_slider, self.fit_button, self.save_png, self.image_on, self.color, self.contrast, self.auto_button):
            control.setEnabled(ready)
        self._plane_buttons()

    def show_plane(self, loaded, plane_number, *, reset_view=False):
        plane = loaded.stack[plane_number - 1]
        arr = plane.arr
        shape_changed = self._shape != arr.shape
        self._shape = arr.shape
        self._display = plane.display
        source = loaded.plane_path(plane_number - 1)
        self.filename.setText(source.name)
        self.filename.setToolTip(str(source))
        height, width = arr.shape
        channel = loaded.plane_channel(plane_number - 1)
        channel_text = str(channel) if channel is not None else "unknown"
        interpretation = f"Channel {channel_text}" if source.suffix.lower() in (".tif", ".tiff") else "Grayscale"
        self.info.setText(f"{width} × {height} px  |  {interpretation}")
        self.info.setToolTip(plane.label)
        self.info.show()
        self.empty_hint.hide()
        self.plane.blockSignals(True)
        self.plane.setRange(1, len(loaded.stack))
        self.plane.setValue(plane_number)
        self.plane.blockSignals(False)
        self.plane_slider.blockSignals(True)
        self.plane_slider.setRange(1, len(loaded.stack))
        self.plane_slider.setValue(plane_number)
        self.plane_slider.blockSignals(False)
        self._plane_buttons()
        self.plane_total.setText(f"of {len(loaded.stack)}")

        # Bound display-statistic work for large images; never change loaded pixels.
        sample = arr.ravel()[::max(1, arr.size // 65536)]
        sample = sample[np.isfinite(sample)]
        low, high = np.percentile(sample, [0.5, 99.5]) if sample.size else (0., 1.)
        self._base_levels = (float(low), float(high if high > low else low + 1))
        self.image.setImage(arr, autoLevels=False)
        self._update_color()
        self._update_levels()
        self.set_ready(True)
        if reset_view or shape_changed:
            self.fit()

    def _update_color(self):
        self.image.setLookupTable(display_lut(self.color.currentText(), self._display))
        self._update_mask()

    def set_masks(self, masks, text="No segmentation", *, area_range=(15, 800)):
        # Status-only updates (other planes finishing) reuse the painted overlay.
        previous = self._mask
        if masks is None:
            self._mask = self._raw_mask = None
            self.mask_counts = (0, 0)
        elif masks is not self._raw_mask or area_range != self._area_range:
            labels, areas = np.unique(masks, return_counts=True)
            present = labels > 0
            kept = present & (areas >= area_range[0])
            if area_range[1] is not None:
                kept &= areas <= area_range[1]
            self.mask_counts = (int(present.sum()), int(kept.sum()))
            self._mask = np.where(np.isin(masks, labels[kept]), masks, 0)
            self._raw_mask, self._area_range = masks, area_range
        if masks is not None:
            detected, retained = self.mask_counts
            if text.startswith("Cells:"):
                text = text.partition("|")[2].strip()
            text = (f"Retained: {retained} · Detected: {detected} · Excluded: {detected - retained}"
                    f" | Current area filter | {text}")
        self.mask_info.setText(text)
        self.masks_on.setEnabled(masks is not None)
        self.outlines_on.setEnabled(masks is not None)
        self.mask_opacity.setEnabled(masks is not None)
        self.mask_opacity_auto.setEnabled(masks is not None)
        if self._mask is not previous:
            self._update_mask()

    def _update_mask(self):
        if self._mask is None or not (self.masks_on.isChecked() or self.outlines_on.isChecked()):
            self.mask_item.clear()
            return
        rgba = np.zeros((*self._mask.shape, 4), dtype=np.uint8)
        rgb = outline_color(display_lut(self.color.currentText(), self._display))
        rgba[..., :3] = rgb
        if self.masks_on.isChecked():
            rgba[..., 3][self._mask > 0] = round(255 * self.mask_opacity.value() / 100)
        if self.outlines_on.isChecked():
            rgba[..., 3][mask_boundaries(self._mask)] = 255
        self.mask_item.setImage(rgba, autoLevels=False)

    def _update_levels(self):
        low, high = self._base_levels
        center = (low + high) / 2
        half_range = (high - low) / 2 * 100 / self.contrast.value()
        self.image.setLevels((center - half_range, center + half_range))

    def display_pixels(self):
        """Compose the full native grid at the current levels, LUT and overlay opacity."""
        from PIL import Image
        if self.image.image is None:
            raise ValueError("Open an image first.")
        if self.image_on.isChecked():
            rgba, _ = pg.makeARGB(self.image.image, lut=self.image.lut,
                                  levels=self.image.getLevels(), useRGBA=True)
            base = Image.fromarray(rgba)
        else:
            base = Image.new("RGBA", self._shape[::-1], "black")
        if self.mask_item.image is not None:
            base = Image.alpha_composite(base, Image.fromarray(self.mask_item.image))
        return np.asarray(base.convert("RGB"))

    def fit(self):
        if self._shape is not None:
            height, width = self._shape
            self.view.setRange(xRange=(0, width), yRange=(0, height), padding=0.02)
