"""Consistent plane summary and a direct, non-modal reason entry."""
from html import escape
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout, QFrame
from .result_labels import ASSESSMENT_HELP, COLORS, display_assessment, plain_reason, short_reason, summary_text
from .palette import (ALERT_BACKGROUND, ALERT_TEXT, ASSESSMENT_NEUTRAL_TEXT, ASSESSMENT_TAG_TEXT,
    TEXT, TEXT_SECONDARY)


class ResultHeader(QWidget):
    reason_requested = pyqtSignal(int)

    def __init__(self):
        super().__init__()
        self.plane = None
        self.quiet = False
        self.plain_text = "No plane selected."
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        self.label = QLabel("No plane selected.")
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        self.label.setWordWrap(True)
        layout.addWidget(self.label)
        # A rule in the assessment colour under the summary: the plane's state is visible
        # at a glance on every result page, for supported and uncertain planes alike.
        self.rule = QFrame()
        self.rule.setFixedHeight(3)
        layout.addWidget(self.rule)
        self.rule.hide()
        self.alert = QWidget()
        row = QHBoxLayout(self.alert)
        row.setContentsMargins(8, 5, 8, 5)
        self.reason = QLabel()
        self.reason.setTextFormat(Qt.TextFormat.PlainText)
        self.reason.setWordWrap(True)
        row.addWidget(self.reason, 1)
        self.reason_button = QPushButton("Details")
        self.reason_button.setToolTip("Open this plane's details, including the raw message.")
        self.reason_button.clicked.connect(lambda: self.reason_requested.emit(self.plane))
        row.addWidget(self.reason_button)
        layout.addWidget(self.alert)
        self.alert.hide()

    def clear(self, message):
        self.plane = None
        self.plain_text = message
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        self.label.setText(message)
        self.label.setStyleSheet("")
        self.label.setToolTip("")
        self.label.setVisible(not self.quiet)
        self.rule.hide()
        self.alert.hide()

    def set_quiet(self, quiet):
        """Hide the placeholder line while the canvas shows the page's empty-state sentence."""
        self.quiet = quiet
        if self.plane is None:
            self.label.setVisible(not quiet)

    def show_record(self, record, extra="", *, show_extra=True):
        """`extra` is always kept in plain_text (figure captions); `show_extra=False` leaves it
        out of the heading when the page already shows the same facts next to its canvas."""
        self.plane = record["plane"]
        self.label.show()
        text = summary_text(record)
        self.plain_text = text + ("\n" + extra if extra else "")
        label = display_assessment(record)
        color = COLORS.get(label, ASSESSMENT_NEUTRAL_TEXT)
        plane, assessment, stage = text.split(" · ", 2)
        self.label.setTextFormat(Qt.TextFormat.RichText)
        # The assessment word is a solid tag: white text on the assessment colour.
        tag = (f'<span style="background-color:{color}; color:{ASSESSMENT_TAG_TEXT}; font-weight:600">'
               f'&nbsp;&nbsp;{escape(assessment)}&nbsp;&nbsp;</span>')
        self.label.setText(f'<b>{escape(plane)}</b> &nbsp;{tag}&nbsp; '
                           f'<span style="color:{TEXT_SECONDARY}">{escape(stage)}</span>'
                           + ("<br/>" + escape(extra) if extra and show_extra else ""))
        self.rule.setStyleSheet(f"background: {color}; border: none;")
        self.rule.setVisible(label in COLORS)
        self.label.setStyleSheet(f"color: {TEXT};")
        detail = plain_reason(record)
        # An uncertain plane is a normal outcome: explain it on hover, without a notice.
        self.label.setToolTip(ASSESSMENT_HELP["uncertain"] + ("\n" + detail if detail else "")
                              if label == "uncertain" else detail)
        reason = short_reason(record)
        self.reason.setText(reason)
        self.alert.setStyleSheet(f"background: {ALERT_BACKGROUND}; color: {ALERT_TEXT};")
        self.alert.setVisible(bool(reason) and label != "uncertain")
