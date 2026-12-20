"""Persistent run feedback, separate from scientific assessment and hover/status text."""
from PyQt6.QtCore import QSize, Qt
from PyQt6.QtWidgets import QFrame, QVBoxLayout, QHBoxLayout, QLabel, QToolButton, QMessageBox, QSizePolicy, QScrollArea
from .widgets import FilenameLabel
from .palette import RULE, STATUS, STATUS_IDLE, WARNING


def outcome(result, records):
    aligned = sum(bool(r.get("ok")) for r in records.values())
    failed = result.get("failed", sum(r.get("ok") is False for r in records.values()))
    if result.get("cancelled"):
        title = "Stopped"
    elif result.get("error"):
        title = "Run failed"
    else:
        # A run that reached its end is Completed. In a z-stack most planes are expected
        # not to match; planes without a transform or without a finished SomaPrint run are
        # counted in the summary, and the warning colour is kept for Stopped and Run failed.
        title = "Finished"
    detail = f"{aligned} aligned, {failed} not aligned"
    if result.get("sp_enabled"):
        detail += f" · SomaPrint completed on {result.get('sp_completed', 0)}/{aligned}"
        if not result.get("sp_completed"):
            detail += ". No completed assessment."
    else:
        detail += " · SomaPrint not run"
    if result.get("error"):
        detail += ". " + result["error"]
    if result.get("cancelled"):
        detail += ". Completed results retained; remaining planes are unfinished."
    return title, detail


class ProgressDetailArea(QScrollArea):
    """Leave three lines below the heading. Longer messages remain scrollable."""
    def __init__(self, label):
        super().__init__()
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setWidget(label)
        label.setAutoFillBackground(False)

    def sizeHint(self):
        fm = self.widget().fontMetrics()
        return QSize(0, fm.height() + 2 * max(fm.height(), fm.lineSpacing()))

    def minimumSizeHint(self):
        return self.sizeHint()


class RunStatus(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("runStatus")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(2)
        self.status_label = FilenameLabel("")
        self.status_label.setAccessibleName("Run status")
        self.status_label.setMinimumWidth(200)
        self.status_label.hide()
        self.full_detail = ""
        self.last_title = None
        self.base_status = ""
        self.base_tooltip = ""
        self.base_color = STATUS
        self.heading, self.detail = FilenameLabel(""), QLabel()
        self.detail.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        self.detail.setWordWrap(True)
        row = QHBoxLayout()
        row.addWidget(self.heading, 1)
        self.details_button = QToolButton()
        self.details_button.setText("Details…")
        policy = self.details_button.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.details_button.setSizePolicy(policy)
        self.details_button.clicked.connect(lambda: QMessageBox.information(self, self.heading.text(), self.full_detail))
        row.addWidget(self.details_button)
        layout.addLayout(row)
        self.detail_area = ProgressDetailArea(self.detail)
        layout.addWidget(self.detail_area)
        self.hide()

    def update_status(self, title, detail="", warning=False, summary=None, details=None):
        color = WARNING if warning else STATUS
        self.setStyleSheet(f"QFrame#runStatus {{border-bottom: 1px solid {RULE};}}")
        self.full_detail = detail
        # The heading and the bottom status use the same word; the status points to
        # Plane results when the summary lists planes without a result.
        display_title = "Completed" if title == "Finished" else title
        status = {"Finished": "Completed · See Plane results" if details else "Completed",
                  "Stopped": "Run stopped", "Run failed": "Run failed · See Plane results",
                  "Preparing run · environment check": "Checking environment…"}.get(title, title)
        if title == "Segmentation":
            status = "Segmenting images"
        self.last_title = title
        self.base_status, self.base_tooltip, self.base_color = status, f"{display_title}\n{detail}", color
        self.status_label.setText(status)
        self.status_label.setToolTip(f"{display_title}\n{detail}")
        self.status_label.setStyleSheet(f"color: {color}; padding: 0 6px;")
        self.status_label.show()
        self.heading.setStyleSheet(f"font-weight: 600; color: {color};")
        self.heading.setText(display_title)
        self.heading.setToolTip(title)
        self.details_button.setVisible(warning if details is None else details)
        self.detail.setText(summary if summary is not None else detail)
        self.detail.setToolTip(detail)
        self.detail_area.verticalScrollBar().setValue(0)
        self.show()

    def set_stale(self, changed):
        """Reflect edited settings without changing the saved run or its outcome."""
        if self.last_title not in ("Finished", "Stopped", "Run failed"):
            return
        # One short neutral statement. The saved run's outcome stays in Plane results and
        # in this label's tooltip; the notice above each result plot names the previous run.
        self.status_label.setText("Settings or inputs changed · not yet run" if changed else self.base_status)
        self.status_label.setToolTip(("Current settings have not been run. The results shown and Export "
                                      "use the saved run.\n" if changed else "") + self.base_tooltip)
        color = STATUS_IDLE if changed else self.base_color
        self.status_label.setStyleSheet(f"color: {color}; padding: 0 6px;")

    def reset(self):
        self.last_title = None
        self.full_detail = ""
        self.heading.clear()
        self.detail.clear()
        self.hide()
        self.status_label.setText("Not run")
        self.status_label.setToolTip("Load inputs and select Run to start a new analysis.")
        self.status_label.setStyleSheet(f"color: {STATUS_IDLE}; padding: 0 6px;")
        self.status_label.show()
