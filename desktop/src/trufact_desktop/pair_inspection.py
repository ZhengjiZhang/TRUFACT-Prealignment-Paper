"""Linked inspection of a run's existing cell pairs on the registered image views."""
import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import QKeySequence, QPainter, QShortcut, QTransform
from PyQt6.QtWidgets import QGraphicsEllipseItem


class RingEllipse(QGraphicsEllipseItem):
    def paint(self, painter, option, widget=None):
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        super().paint(painter, option, widget)
        painter.restore()


class SelectionRing:
    def __init__(self, view):
        self.view = view
        self.items = []
        for z, color, width in ((61, "#15242b", 3), (62, "#46dffe", 1.5)):
            item = RingEllipse()
            item.setPen(pg.mkPen(color, width=width, cosmetic=True))
            item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            item.setZValue(z)
            item.hide()
            view.addItem(item, ignoreBounds=True)
            self.items.append(item)

    def draw(self, center=None, radius=0, screen_radius=0):
        for i, item in enumerate(self.items):
            if center is not None:
                # Qt cosmetic pens use device pixels; measure the design width in logical pixels.
                stroke = float(np.clip(.55 + .23 * np.sqrt(screen_radius), .8, 3.2))
                width = (stroke * 1.65 if i == 0 else stroke) * self.view.getViewWidget().devicePixelRatioF()
                pen = item.pen()
                if abs(pen.widthF() - width) > .01:
                    pen.setWidthF(width)
                    item.setPen(pen)
                item.setRect(QRectF(center.x()-radius, center.y()-radius, 2*radius, 2*radius))
            item.setVisible(center is not None)


class MaskGeometry:
    """Measure the actual selected label, including its most distant pixel."""
    def __init__(self, mask):
        self.mask = mask
        self.measured = {}
        self.centroids = None

    def label_at(self, point):
        x, y = int(np.floor(point.x())), int(np.floor(point.y()))
        if self.mask is not None and 0 <= y < self.mask.shape[0] and 0 <= x < self.mask.shape[1]:
            return int(self.mask[y, x])
        return 0

    def geometry(self, label):
        if not label or self.mask is None:
            return None
        if label not in self.measured:
            y, x = np.nonzero(self.mask == label)
            result = None
            if len(x):
                cx, cy = x.mean(), y.mean()
                radius = np.hypot(abs(x-cx)+.5, abs(y-cy)+.5).max()
                result = QPointF(cx+.5, cy+.5), float(radius)
            self.measured[label] = result
        return self.measured[label]

    def legacy_label(self, raw):
        label = self.label_at(raw)
        shape = self.geometry(label)
        if shape and (shape[0] - raw).manhattanLength() < .05:
            return label
        if self.mask is None:
            return 0
        # A concave ROI's centroid can fall outside its own pixels. Older archives
        # have no pair-to-label table; match their measured centroid, not the filtered ID.
        if self.centroids is None:
            y, x = np.nonzero(self.mask)
            labels, group, count = np.unique(self.mask[y, x], return_inverse=True, return_counts=True)
            self.centroids = (labels, np.bincount(group, weights=x)/count + .5,
                              np.bincount(group, weights=y)/count + .5)
        labels, x, y = self.centroids
        matches = np.flatnonzero(np.hypot(x-raw.x(), y-raw.y()) < .05)
        return int(labels[matches[0]]) if len(matches) == 1 else 0


class PairInspection:
    def __init__(self, align, cells, tabs):
        self.align, self.cells, self.tabs = align, cells, tabs
        self.record = None
        self.sources = ()
        self.last_tab = tabs.currentWidget()
        self.camera = None
        self.boxes = (align.view, *align.single_views, cells.canvas.getViewBox())
        self.rings = [SelectionRing(box) for box in self.boxes]
        self.second_rings = {i: SelectionRing(self.boxes[i]) for i in (0, 3)}
        self.last_pick = None
        self.background = []
        self.map_items = (cells.unmatched_ex, cells.unmatched_in, cells.paired_ex, cells.paired_in,
                          cells.lines, cells.matched_ex, cells.selected_marker, cells.highlight)
        for layer in range(2):
            item = pg.ImageItem(axisOrder="row-major")
            item.setZValue(50 + layer)
            item.setAutoDownsample(True)
            item.hide()
            self.boxes[-1].addItem(item, ignoreBounds=True)
            self.background.append(item)
        self.background[1].setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        align.canvas.scene().sigMouseClicked.connect(self.image_clicked)
        cells.canvas.scene().sigMouseClicked.connect(self.map_clicked)
        cells.selection_changed.connect(self.selection_changed)
        for page in (align, cells):
            page.clear_selection.setEnabled(False)
            page.clear_selection.setToolTip("Clear the selected pair (Esc)")
            page.clear_selection.clicked.connect(self.clear_selection)
            shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), page)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(self.clear_selection)
        align.full_roi.toggled.connect(self.draw)
        align.images_changed.connect(self.refresh_images)
        cells.image_mode.toggled.connect(self.refresh_images)
        for control in (align.opacity, *align.contrasts):
            control.valueChanged.connect(self.refresh_images)
        for box in (align.in_on, align.ex_on):
            box.toggled.connect(self.refresh_images)
        for box in self.boxes:
            box.sigRangeChanged.connect(self.draw)
        tabs.currentChanged.connect(self.tab_changed)

    def bind(self, record, in_mask, ex_mask):
        if record is not self.record:
            self.camera = None
            self.record = record
            self.sources = tuple(MaskGeometry(mask) for mask in (in_mask, ex_mask))
            self.pair_labels = [{p[role+"_mask_label"]: n for n, p in enumerate(self.cells._pair_stats, 1)
                                 if p.get(role+"_mask_label") is not None} for role in ("invivo","exvivo")]
        self.refresh_images()

    def ready(self):
        return (self.record is not None and self.align.record is self.record and
                self.cells.record is self.record and self.cells._pair_kind is not None)

    def clear_selection(self):
        self.last_pick = None
        self.cells.pair.setValue(0)

    def selection_changed(self):
        self.last_pick = None
        self.refresh()
        # ScatterPlotItem.clear drops its previous bounds. Repaint both viewports
        # on selection changes so Qt also erases pixels outside the new bounds.
        for page in (self.align, self.cells):
            page.canvas.viewport().update()

    def refresh(self):
        self.cells.linked_picker = self.ready()
        self.cells.image_mode.setEnabled(self.ready())
        if not self.ready():
            for item in self.map_items:
                item.setOpacity(1)
            for item in self.background:
                item.hide()
                item.clear()
            if self.cells.record is None:
                self.sources = ()
                self.record = self.camera = None
        self.draw()

    def refresh_images(self, *_):
        self.refresh()
        if not self.ready():
            return
        active = self.cells.image_mode.isChecked()
        # The map uses zero-based ex-vivo pixel centers; ImageItem uses pixel edges.
        shift = QTransform.fromTranslate(-.5, -.5)
        for item, source, transform in zip(self.background, (self.align.ex_item, self.align.in_item),
                                           (shift, self.align._forward * shift)):
            if active:
                if item.image is not source.image:
                    item.setImage(source.image, autoLevels=False)
                item.setLookupTable(source.lut)
                item.setLevels(source.getLevels())
                item.setOpacity(source.opacity())
                item.setTransform(transform)
            item.setVisible(active and source.isVisible())
        # Keep an opaque base even if a layer is hidden or the camera sees beyond the image.
        for item in self.map_items:
            item.setOpacity(0 if active else 1)

    def ex_point(self, point, index):
        if index == 3:
            return point + QPointF(.5, .5)
        return self.align._forward.map(point) if self.align.reference_frame.currentData() == "invivo" else point

    def display_point(self, point, index):
        if index == 3:
            return point - QPointF(.5, .5)
        return self.align._inverse.map(point) if self.align.reference_frame.currentData() == "invivo" else point

    def frame_scale(self, index):
        return (self.record["scale"] if index != 3 and self.align.reference_frame.currentData() == "invivo" else 1.)

    def draw(self, *_):
        n = self.cells.pair.value() if self.ready() else 0
        self.align.clear_selection.setEnabled(bool(n))
        self.cells.clear_selection.setEnabled(self.cells.pair.value() > 0 and self.cells.record is not None)
        for ring in self.second_rings.values():
            ring.draw()
        if n < 1:
            for ring in self.rings:
                ring.draw()
            self.align.pair_readout.clear()
            return
        j = n-1
        c = self.cells
        ends = [QPointF(*points[ids[j]]) + QPointF(.5,.5)
                for points, ids in ((c.a, c.ia), (c.b, c.ib))]
        radii = []
        for side, role in enumerate(("invivo", "exvivo")):
            raw = ends[side] if side else self.align._inverse.map(ends[side])
            geo = self.sources[side]
            label = c._pair_stats[j].get(role+"_mask_label") or geo.legacy_label(raw)
            shape = geo.geometry(label)
            radius = shape[1] + (shape[0]-raw).manhattanLength() if shape else 0.
            radii.append(radius if side else radius*self.record["scale"])
        prefix = "Candidate " if c._pair_kind == "candidate" else "Pair "
        self.align.pair_readout.setText(prefix+str(n))
        self.align.pair_readout.setToolTip(c.pair_info.text())
        for i, (view, ring) in enumerate(zip(self.boxes, self.rings)):
            if i == 3 and not c.image_mode.isChecked():
                ring.draw()
                continue
            sides = (0,1) if i in (0,3) else (i-1,)
            if i == 0 or i == 3:
                sides = tuple(k for k in sides if (self.align.in_on,self.align.ex_on)[k].isChecked())
            if not sides:
                ring.draw()
                continue
            center = sum((ends[k] for k in sides), QPointF()) / len(sides)
            pixel = max(abs(view.viewPixelSize()[0]), 1e-9)
            units = pixel * self.frame_scale(i)
            screen = [radii[k] / units for k in sides]
            if self.align.full_roi.isChecked():
                # A margin in image space keeps the ring just outside the mask across zooms.
                # Only archives without a known ROI need a screen-sized centroid locator.
                sizes = [1.06 * r if r > 0 else 3 for r in screen]
            else:
                sizes = [np.clip(np.sqrt(12 * r) + 2, 8, 30) for r in screen]
            half_gap = np.hypot(ends[sides[0]].x()-center.x(), ends[sides[0]].y()-center.y()) / units
            if len(sides) == 2 and half_gap > min(sizes):
                for marker, k, size in zip((ring, self.second_rings[i]), sides, sizes):
                    marker.draw(self.display_point(ends[k], i), size * pixel, size)
            else:
                size = max(sizes) + half_gap
                ring.draw(self.display_point(center, i), size * pixel, size)

    def image_clicked(self, event):
        for index, view in enumerate(self.boxes[:3]):
            if view.sceneBoundingRect().contains(event.scenePos()):
                self.pick(index, event)
                break

    def map_clicked(self, event):
        if self.boxes[3].sceneBoundingRect().contains(event.scenePos()):
            self.pick(3, event)

    def pick(self, index, event):
        if not self.ready() or event.button() != Qt.MouseButton.LeftButton:
            return
        box = self.boxes[index]
        ex = self.ex_point(box.mapSceneToView(event.scenePos()), index)
        pos = np.array([ex.x()-.5, ex.y()-.5])
        pixel = max(abs(box.viewPixelSize()[0])*self.frame_scale(index), 1e-9)
        c = self.cells
        image = index != 3 or c.image_mode.isChecked()
        hits = []
        for side, (points, ids) in enumerate(((c.a, c.ia), (c.b, c.ib))):
            if index in (1,2) and side != index-1:
                continue
            if image and index in (0,3) and not (self.align.in_on,self.align.ex_on)[side].isChecked():
                continue
            if not len(points):
                continue
            geo = self.sources[side]
            raw = ex if side else self.align._inverse.map(ex)
            label = geo.label_at(raw) if image else 0
            if label:
                # An actual ROI hit takes priority over a nearby centroid.
                pair = self.pair_labels[side].get(label, 0)
                center = geo.geometry(label)[0]
                center = center if side else self.align._forward.map(center)
                if not pair and not self.pair_labels[side]:
                    distance = np.hypot(points[ids,0]+.5-center.x(), points[ids,1]+.5-center.y())
                    if len(distance) and distance.min()<.05:
                        pair = int(distance.argmin())+1
                dist = np.hypot(center.x()-ex.x(),center.y()-ex.y())
                hits.append((0,dist,pair,side))
            else:
                visible = np.arange(len(points))
                if not image:
                    if side == 0 and c.matched_on.isChecked():
                        visible = np.setdiff1d(visible,ids)
                    if not c.unmatched_on.isChecked():
                        visible = np.intersect1d(visible,ids)
                if not len(visible):
                    continue
                distances = np.linalg.norm(points[visible]-pos,axis=1)
                for k in np.flatnonzero(distances <= 8*pixel):
                    pairs = np.flatnonzero(ids==visible[k])
                    hits.append((1,float(distances[k]), int(pairs[0])+1 if len(pairs) else 0,side))
        hits.sort()
        n = hits[0][2] if hits else 0
        ambiguous = any(kind == hits[0][0] and pair != n and dist-hits[0][1] < pixel
                        for kind, dist, pair, _side in hits[1:])
        if ambiguous:
            n = 0
        target = (index, image, hits[0][3], n) if n else None
        if target and self.last_pick == target and c.pair.value() == n:
            self.clear_selection()
            event.accept()
            return
        c.pair.setValue(n)
        self.last_pick = target
        if not n:
            message = "Zoom in to distinguish cells" if ambiguous else "Unmatched cell" if hits else "No pair here"
            self.align.pair_readout.setText(message)
            c.pair_info.setText(message)
        event.accept()

    def tab_changed(self, index):
        current = self.tabs.widget(index)
        previous, self.last_tab = self.last_tab, current
        if not self.ready():
            return
        if previous in (self.align, self.cells):
            i = 0 if previous is self.align else 3
            box = self.boxes[i]
            self.camera = (self.ex_point(box.viewRect().center(),i), abs(box.viewPixelSize()[0])*self.frame_scale(i))
        if current in (self.align,self.cells) and self.camera is not None:
            QTimer.singleShot(0, lambda: self.restore_camera(current))

    def restore_camera(self, current):
        if not self.ready() or self.camera is None or self.tabs.currentWidget() is not current:
            return
        i = 0 if current is self.align else 3
        box = self.boxes[i]
        center, scale = self.camera
        pixel = scale/self.frame_scale(i)
        rect = QRectF(0,0,box.width()*pixel,box.height()*pixel)
        rect.moveCenter(self.display_point(center,i))
        box.setRange(rect=rect,padding=0)
