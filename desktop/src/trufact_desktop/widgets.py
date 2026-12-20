"""Small presentation widgets shared by the input panel and image viewer."""
from PyQt6.QtCore import Qt, QPoint, QEvent
from PyQt6.QtGui import QPainter, QPalette, QColor, QIcon, QPixmap
from PyQt6.QtWidgets import (QLabel, QSizePolicy, QSlider, QStyle, QStyleOptionSlider,
    QWidget, QVBoxLayout, QHBoxLayout, QToolButton, QPushButton, QDialog, QFrame, QDoubleSpinBox)


class CompactDoubleSpinBox(QDoubleSpinBox):
    """Show significant fractional digits while keeping the configured input precision."""

    def textFromValue(self, value):
        text = super().textFromValue(value)
        separator = self.locale().decimalPoint()
        if separator in text:
            return text.rstrip(self.locale().zeroDigit()).removesuffix(separator)
        return text


class PanelCloseButton(QToolButton):
    """A local hide control; the toolbar action reopens the panel."""

    def __init__(self, panel_name):
        super().__init__()
        self.setText("×")
        self.setObjectName("panelClose")
        self.setFixedSize(24, 24)
        self.setAccessibleName(f"Hide {panel_name}")
        self.setToolTip(f"Hide {panel_name}")


class PositionSlider(QSlider):
    """Absolute pointer positioning, using the style's actual handle travel."""

    def value_at(self, point):
        option = QStyleOptionSlider()
        self.initStyleOption(option)
        positions = []
        for value in (self.minimum(), self.maximum()):
            option.sliderPosition = option.sliderValue = value
            rect = self.style().subControlRect(QStyle.ComplexControl.CC_Slider, option,
                                               QStyle.SubControl.SC_SliderHandle, self)
            positions.append(rect.center().x() if self.orientation() == Qt.Orientation.Horizontal
                             else rect.center().y())
        start, end = positions
        coordinate = point.x() if self.orientation() == Qt.Orientation.Horizontal else point.y()
        fraction = max(0., min(1., (coordinate - start) / (end - start))) if end != start else 0.
        return self.minimum() + int(fraction * (self.maximum() - self.minimum()) + .5)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self.setSliderDown(True)
            self.setSliderPosition(self.value_at(event.position()))
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.isSliderDown():
            self.setSliderPosition(self.value_at(event.position()))
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.isSliderDown():
            self.setSliderPosition(self.value_at(event.position()))
            self.setSliderDown(False)
            event.accept()
        else:
            super().mouseReleaseEvent(event)


class CanvasHint(QLabel):
    """One light-grey sentence in the middle of an empty canvas; not clickable."""
    def __init__(self, host):
        super().__init__(host)
        self.setObjectName("emptyImageHint")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setWordWrap(True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        host.installEventFilter(self)
        self.setGeometry(host.rect())
        self.hide()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Resize:
            self.setGeometry(watched.rect())
        return False

    def set(self, text):
        self.setText(text)
        self.setVisible(bool(text))
        if text:
            self.raise_()


def set_dots(box, *colors):
    """A small colour dot before a checkbox label: the colour of the layer it switches.

    Two colours share one dot, half each, so the row stays narrow enough for a small window.
    """
    size = 10
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    span = 360 * 16 // len(colors)
    for index, color in enumerate(colors):
        painter.setBrush(QColor(color))
        painter.drawPie(1, 1, size - 2, size - 2, 90 * 16 + index * span, span)
    painter.end()
    box.setIcon(QIcon(pixmap))
    box.setIconSize(pixmap.size())


class FilenameLabel(QLabel):
    """Keep long filenames on one line without forcing a wider panel."""
    def __init__(self, text):
        super().__init__(text)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(0)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setPen(self.palette().color(QPalette.ColorRole.WindowText))
        text = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideMiddle, self.width())
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)


class DisplayDialog(QDialog):
    """One modeless, movable display inspector per main window."""
    def __init__(self, parent):
        super().__init__(parent, Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen,
                          parent.testAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen))
        self.owner = None
        self.body = QVBoxLayout(self)
        self.setMinimumWidth(340)
        self.finished.connect(self._closed)

    def _closed(self, _result):
        if self.owner is not None:
            self.owner.toggle.blockSignals(True)
            self.owner.toggle.setChecked(False)
            self.owner.toggle.blockSignals(False)

    def inspect(self, section):
        if self.owner is not section:
            if self.owner is not None:
                self._closed(0)
                self.body.removeWidget(self.owner.content)
                self.owner.content.setParent(self.owner)
                self.owner.content.hide()
            self.owner = section
            self.body.addWidget(section.content)
        self.setWindowTitle(section.title)
        section.content.show()
        section.toggle.blockSignals(True)
        section.toggle.setChecked(True)
        section.toggle.blockSignals(False)
        self.adjustSize()
        if not self.isVisible():
            anchor = section.toggle.mapToGlobal(QPoint(0, 0))
            bounds = section.toggle.screen().availableGeometry()
            self.move(max(bounds.left(), min(anchor.x(), bounds.right() - self.width() - 20)),
                      max(bounds.top(), min(anchor.y() - self.height() - 40,
                                           bounds.bottom() - self.height() - 40)))
        self.show()
        self.raise_()


class DisplaySection(QWidget):
    """Local button with controls hosted outside the image layout."""
    def __init__(self, title="Display"):
        super().__init__()
        self.title = title
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.toggle = QToolButton()
        self.toggle.setText("Display...")
        self.toggle.setCheckable(True)
        self.toggle.setToolTip("Open display settings without resizing the image.")
        layout.addWidget(self.toggle)
        self.content = QWidget(self)
        self.body = QVBoxLayout(self.content)
        self.body.setContentsMargins(8, 8, 8, 8)
        self.content.hide()
        self.toggle.toggled.connect(self._toggle)

    def _toggle(self, expanded):
        window = self.window()
        dialog = getattr(window, "_display_dialog", None)
        if expanded:
            if dialog is None:
                dialog = window._display_dialog = DisplayDialog(window)
            dialog.inspect(self)
        elif dialog is not None and dialog.owner is self:
            dialog.close()


class FileCard(QFrame):
    """Clearly visible source identity, with a separate remove/manage action."""
    def __init__(self, modality):
        super().__init__()
        self.setObjectName("fileCard")
        self.setProperty("modality", modality)
        self.setMinimumHeight(46)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 6, 6, 6)
        self.filename = FilenameLabel("No image selected")
        self.filename.setObjectName("fileName")
        layout.addWidget(self.filename, 1)
        self.manage = QPushButton("Manage...")
        self.manage.setToolTip("View and remove individual image files.")
        layout.addWidget(self.manage)
        self.remove = QToolButton()
        self.remove.setText("×")
        self.remove.setFixedSize(30, 30)
        self.remove.setAccessibleName("Remove image")
        self.remove.setToolTip("Remove image from this task; keep the file on disk.")
        layout.addWidget(self.remove)
        self.update_sources(())

    def update_sources(self, sources):
        self.filename.setText(sources[0].name if len(sources) == 1 else
                              f"{len(sources)} files loaded" if sources else "No image selected")
        self.filename.setToolTip("\n".join(str(p) for p in sources))
        self.filename.setProperty("loaded", bool(sources))
        self.filename.style().unpolish(self.filename)
        self.filename.style().polish(self.filename)
        self.manage.setVisible(len(sources) > 1)
        self.remove.setVisible(len(sources) == 1)


class DisplaySlider(QWidget):
    """A labeled absolute-position slider with its current value and optional Auto."""
    def __init__(self, title, minimum, maximum, value, suffix="%", *, auto=False):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        caption = QHBoxLayout()
        label = QLabel(title)
        caption.addWidget(label)
        caption.addStretch()
        self.value_label = QLabel()
        caption.addWidget(self.value_label)
        layout.addLayout(caption)
        row = QHBoxLayout()
        self.slider = PositionSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(minimum, maximum)
        self.slider.setValue(value)
        self.slider.setAccessibleName(title)
        label.setBuddy(self.slider)
        self.slider.valueChanged.connect(lambda v: self.value_label.setText(f"{v}{suffix}"))
        self.value_label.setText(f"{value}{suffix}")
        row.addWidget(self.slider, 1)
        self.auto_button = None
        if auto:
            self.auto_button = QPushButton("Auto")
            self.auto_button.clicked.connect(lambda: self.slider.setValue(value))
            row.addWidget(self.auto_button)
        layout.addLayout(row)
