"""Native inputs, segmentation and shared-core alignment client."""
from pathlib import Path
import logging
import numpy as np

from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSlot
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QMainWindow,
    QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter, QTabWidget,
    QToolBar, QVBoxLayout, QWidget, QCheckBox, QTableWidgetItem, QToolButton, QMenu, QDialog,
)

from .version import DISPLAY_NAME
from .loading import IMAGE_EXTENSIONS, read_image
from .viewer import ImageViewer
from .palette import ERROR, NOTICE
from .widgets import FilenameLabel, FileCard, PanelCloseButton
from .seg_panel import SegPanel
from .seg_process import SegProcess
from .alignment import AlignmentController
from .pipeline_flow import PipelineFlow
from .export_dialog import ExportDialog
from .figure_export import FigureExports
from .mask_inputs import MaskInputs
from .mask_state import is_imported, same_segmentation
from .plane_navigation import PlaneNavigation
from .pixel_calibration import PixelCalibration
from .compute_environment import summary
from .environment_dialog import EnvironmentDialog
from .resources import example_directory
from .window_placement import show_saved_window, save_window
from .theme import apply_theme


class LoadThread(QThread):
    def __init__(self, role, path, channel, reader, parent):
        super().__init__(parent)
        self.role, self.path, self.channel = role, path, channel
        self.reader = reader
        self.result = None
        self.error = None

    def run(self):
        try:
            self.result = self.reader(self.path, self.channel)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"


class InputPanel(QGroupBox):
    def __init__(self, title):
        super().__init__(title)
        self.setProperty("modality", "invivo" if title == "In-vivo" else "exvivo")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 6)
        layout.setSpacing(2)
        self.open_button = QPushButton("Open image...")
        self.open_button.setObjectName("openInput")
        self.open_button.setProperty("modality", "invivo" if title == "In-vivo" else "exvivo")
        self.open_button.setToolTip("Open a local image; image files are not uploaded.")
        layout.addWidget(self.open_button)
        self.file_card = FileCard("invivo" if title == "In-vivo" else "exvivo")
        self.filename = self.file_card.filename
        layout.addWidget(self.file_card)
        form = QFormLayout()
        form.setVerticalSpacing(2)
        self.channel = QSpinBox()
        self.channel.setRange(0, 0)
        self.channel.setKeyboardTracking(False)
        self.plane = QSpinBox()
        self.plane.setRange(1, 1)
        self.plane.setKeyboardTracking(False)
        form.addRow("Channel (0-based)", self.channel)
        form.addRow("Plane (1-based)", self.plane)
        layout.addLayout(form)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedHeight(6)
        self.progress.setTextVisible(False)
        self.progress.hide()
        layout.addWidget(self.progress)
        self.message = QLabel("")
        self.message.hide()
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.setWordWrap(True)
        self.message.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.message.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.message)
        self.channel.setEnabled(False)
        self.plane.setEnabled(False)
        self.range_enabled = QCheckBox("Restrict ex-vivo planes")
        self.range_start, self.range_end, self.range_step = QSpinBox(), QSpinBox(), QSpinBox()
        for control in (self.range_start, self.range_end, self.range_step):
            control.setRange(1, 1)
            control.setKeyboardTracking(False)
            control.setEnabled(False)
        if title == "Ex-vivo":
            self.open_button.setText("Open image(s)...")
            layout.addWidget(self.range_enabled)
            self.range_details = QWidget()
            ranges = QFormLayout(self.range_details)
            ranges.setContentsMargins(0, 0, 0, 0)
            for label, control in (("Start plane", self.range_start), ("End plane", self.range_end),
                                   ("Plane step", self.range_step)):
                ranges.addRow(label, control)
            layout.addWidget(self.range_details)
            self.range_details.hide()
            self.range_enabled.toggled.connect(self.range_details.setVisible)

    def set_busy(self, busy):
        self.open_button.setEnabled(not busy)
        self.channel.setEnabled(not busy and self.channel.maximum() > 0)
        self.plane.setEnabled(not busy and self.plane.maximum() > 1)
        self.progress.setVisible(busy)


class MainWindow(QMainWindow):
    def __init__(self, *, reader=read_image, settings=None, cache_root=None):
        super().__init__()
        self.reader = reader
        self._settings_store = settings
        self.loaded = {}
        self._workers = {}
        self._close_pending = False
        self.segment_results = {}
        self._seg_job = None
        self._batch_jobs = None
        self.batch_rows = []
        self.segment_states = {}
        self.segmenter = SegProcess(self, cache_root)
        self.segmenter.status.connect(self._seg_status)
        self.segmenter.completed.connect(self._seg_done)
        self.segmenter.item_completed.connect(self._batch_item)
        self.segmenter.item_started.connect(self._batch_started)
        self.segmenter.progress.connect(self._batch_progress)
        self.setWindowTitle(DISPLAY_NAME)
        self.resize(1320, 840)
        self.setMinimumSize(760, 400)
        toolbar = QToolBar("Main controls")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        # No product name here: the window title bar carries it. Settings is the first
        # item, above the settings panel it shows and hides.
        self.settings_action = QAction("Settings", self)
        self.settings_action.setToolTip("Show or hide the left settings panel.")
        self.settings_action.setCheckable(True)
        self.settings_action.setChecked(True)
        self.settings_action.toggled.connect(self._show_settings)
        toolbar.addAction(self.settings_action)
        toolbar.addSeparator()
        for name in ("Run", "Stop", "Export"):
            if name == "Export":
                toolbar.addSeparator()  # run control | output
            action = toolbar.addAction(name)
            action.setEnabled(False)
            action.setToolTip("Available in a later desktop milestone.")
            if name == "Run":
                self.run_action = action
                self.run_button = toolbar.widgetForAction(action)
                self.run_button.setObjectName("primaryRun")
                self.run_button.setMinimumSize(100, 40)
                action.setToolTip("Segment selected images, then run alignment and SomaPrint.")
                action.triggered.connect(lambda: self.pipeline_flow.start())
            if name == "Export":
                self.export_action = action
                action.setToolTip("Export results with the original run settings.")
                action.triggered.connect(self.export_results)
            if name == "Stop":
                self.stop_action = action
                toolbar.widgetForAction(action).setObjectName("stopAction")
                action.setToolTip("Stop the current task.")
                action.triggered.connect(self.stop_tasks)

        self.all_figures_action = toolbar.addAction("Save all images…")
        self.all_figures_action.setToolTip("Save images and plots for all selected planes in this run.")
        self.all_figures_action.setEnabled(False)
        self.all_figures_action.triggered.connect(lambda: self.figures.save_run())
        toolbar.addSeparator()
        self.allow_gpu = QCheckBox("Allow GPU")
        self.allow_gpu.setObjectName("allowGpu")
        self.allow_gpu.setToolTip("Allow Cellpose and alignment to use GPU acceleration when available.")
        self.allow_gpu.setChecked(True)
        self.allow_gpu.toggled.connect(self._gpu_changed)
        toolbar.addWidget(self.allow_gpu)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(self.splitter)
        self.sidebar = QWidget()
        self.sidebar.setObjectName("settingsSidebar")
        self.sidebar.setMinimumWidth(260)
        sidebar_layout = QVBoxLayout(self.sidebar)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        self.settings_pages = {}
        self.settings_tabs = QTabWidget()
        self.settings_tabs.setObjectName("settingsTabs")
        settings_header = QHBoxLayout()
        settings_header.setContentsMargins(8, 0, 8, 0)
        settings_title = QLabel("Settings")
        settings_title.setObjectName("sectionTitle")
        settings_header.addWidget(settings_title, 1)
        self.hide_settings = PanelCloseButton("settings")
        self.hide_settings.clicked.connect(lambda: self.settings_action.setChecked(False))
        settings_header.addWidget(self.hide_settings)
        sidebar_layout.addLayout(settings_header)
        sidebar_layout.addWidget(self.settings_tabs)
        self.environment_banner = QWidget()
        banner = QVBoxLayout(self.environment_banner)
        banner.setContentsMargins(0, 0, 0, 0)
        banner.setSpacing(3)
        setup = QToolButton()
        setup.setText("Set up…")
        setup.setFixedHeight(24)
        setup.setAccessibleName("Set up compute environment")
        setup.setToolTip("Set up compute environment for segmentation and analysis.")
        setup.clicked.connect(self.setup_environment)
        banner.addWidget(setup)
        settings_header.insertWidget(1, self.environment_banner)
        self.input_settings = settings = QWidget()
        settings.setObjectName("inputSettings")
        layout = QVBoxLayout(settings)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)
        self.panels = {}
        self.mask_inputs = MaskInputs(self)
        for role, title in (("invivo", "In-vivo"), ("exvivo", "Ex-vivo")):
            panel = InputPanel(title)
            layout.addWidget(panel)
            panel.open_button.clicked.connect(lambda checked=False, r=role: self._choose_file(r))
            panel.file_card.remove.clicked.connect(lambda checked=False, r=role: self.remove_images(r))
            panel.file_card.manage.clicked.connect(lambda checked=False, r=role: self.manage_images(r))
            panel.channel.valueChanged.connect(lambda channel, r=role: self._change_channel(r, channel))
            panel.plane.valueChanged.connect(lambda plane, r=role: self.set_plane(r, plane))
            self.panels[role] = panel
            panel.layout().insertWidget(5, self.mask_inputs.panels[role])
        layout.addStretch()
        self._add_settings_page(settings, "Inputs")
        self.seg_panel = SegPanel(settings=self._settings_store)
        self._settings_store = self.seg_panel.settings
        self._add_settings_page(self.seg_panel, "Segmentation")
        self.seg_panel.run_requested.connect(self.start_segmentation)
        self.seg_panel.batch_requested.connect(self.start_batch)
        self.seg_panel.plane_requested.connect(self._show_batch_plane)
        self.seg_panel.check_requested.connect(self.check_environment)
        self.seg_panel.setup_requested.connect(self.setup_environment)
        self.seg_panel.clear_requested.connect(self.clear_segmentation_cache)
        self.seg_panel.changed.connect(self._refresh_segmentation)
        self.seg_panel.python.textChanged.connect(self._environment_changed)
        self._model_lookup = SegProcess(self, self.segmenter.cache.root)
        self._model_lookup.completed.connect(self._models_found)
        self._model_request = self._models_checked_python = None
        for model, *_ in self.seg_panel.recipes.values():
            model.opened.connect(self._find_models)
        self.splitter.addWidget(self.sidebar)

        self.plane_navigation = PlaneNavigation()
        self.plane_navigation.plane_requested.connect(lambda plane: self.aligner.show_plane(plane))
        self.tabs = QTabWidget()
        self.image_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.viewers = {}
        for role, title in (("invivo", "In-vivo"), ("exvivo", "Ex-vivo")):
            viewer = ImageViewer(title, openable=True)
            viewer.open_requested.connect(self.panels[role].open_button.click)
            viewer.plane_requested.connect(lambda plane, r=role: self.set_plane(r, plane))
            self.image_splitter.addWidget(viewer)
            self.viewers[role] = viewer
        self.image_splitter.setChildrenCollapsible(False)
        self.image_scroll = QScrollArea()
        self.image_scroll.setWidgetResizable(True)
        self.image_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.image_scroll.setWidget(self.image_splitter)
        self.tabs.addTab(self.image_scroll, "Images")
        for title in ("Alignment", "Cell matches", "Across planes"):
            index = self.tabs.addTab(QWidget(), title)
            self.tabs.setTabEnabled(index, False)
            self.tabs.setTabToolTip(index, "Available after analysis is connected.")
        self.pixel_calibration = PixelCalibration()
        self.aligner = AlignmentController(self)
        # Move the existing controls, retaining one source of configuration/signals.
        layout.insertWidget(layout.count() - 1, self.aligner.panel.scale_group)
        layout.insertWidget(layout.count() - 1, self.pixel_calibration)
        self.pixel_calibration.calibration_changed.connect(self._refresh_calibrated_scale)
        self.aligner.soma_panel.enabled.toggled.connect(self._refresh_calibrated_scale)
        ex_panel = self.panels["exvivo"]
        for control in (ex_panel.range_start, ex_panel.range_end, ex_panel.range_step):
            control.valueChanged.connect(self._ex_range_changed)
        ex_panel.range_enabled.toggled.connect(self._ex_range_changed)
        self._refresh_calibrated_scale()
        self._add_settings_page(self.aligner.panel, "Alignment")
        # SomaPrint follows alignment in the run; its few settings share that page.
        alignment_layout = self.aligner.panel.layout()
        alignment_layout.insertWidget(alignment_layout.count() - 1, self.aligner.soma_panel)
        self.settings_pages[self.aligner.soma_panel] = self.settings_pages[self.aligner.panel]
        self.settings_tabs.setUsesScrollButtons(True)
        self.tabs.removeTab(1)
        self.tabs.insertTab(1, self.aligner.view, "Alignment")
        self.tabs.removeTab(2)
        self.tabs.insertTab(2, self.aligner.cells, "Cell matches")
        self.tabs.removeTab(3)
        self.tabs.insertTab(3, self.aligner.cells.statistics, "Statistics")
        self.tabs.addTab(self.aligner.across, "Across planes")
        self.tabs.setUsesScrollButtons(True)
        self.view_menu_button = QToolButton()
        self.view_menu_button.setText("▾")
        self.view_menu_button.setToolTip("All result views")
        self.view_menu_button.setAccessibleName("All result views")
        self.view_menu_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.view_menu = QMenu(self.view_menu_button)
        for index in range(self.tabs.count()):
            action = self.view_menu.addAction(self.tabs.tabText(index))
            action.setCheckable(True)
            action.triggered.connect(lambda checked=False, i=index: self.tabs.setCurrentIndex(i))
        self.view_menu.aboutToShow.connect(lambda: [
            action.setChecked(i == self.tabs.currentIndex())
            for i, action in enumerate(self.view_menu.actions())])
        self.view_menu_button.setMenu(self.view_menu)
        self.tabs.setCornerWidget(self.view_menu_button)
        self.result_navigations = [self.plane_navigation, PlaneNavigation(), PlaneNavigation()]
        self.aligner.view.plot_scroll.widget().layout().insertWidget(2, self.result_navigations[0])
        self.aligner.cells.plot_content.layout().insertWidget(1, self.result_navigations[1])
        self.aligner.cells.statistics.layout().insertWidget(3, self.result_navigations[2])
        for navigation in self.result_navigations[1:]:
            navigation.plane_requested.connect(self.aligner.show_plane)
        self.right_splitter = QSplitter(Qt.Orientation.Horizontal)
        result_area = QWidget()
        result_layout = QVBoxLayout(result_area)
        result_layout.setContentsMargins(0, 0, 0, 0)
        from .run_status import RunStatus
        self.run_status = RunStatus()
        self.aligner.view.results_widget.layout().insertWidget(1, self.run_status)
        self.compute_notice = QLabel("")
        self.compute_notice.setWordWrap(True)
        self.compute_notice.setTextFormat(Qt.TextFormat.PlainText)
        self.compute_notice.setStyleSheet(f"color: {NOTICE}; padding: 4px")
        self.compute_notice.hide()
        result_layout.addWidget(self.compute_notice)
        result_layout.addWidget(self.tabs, 1)
        self.right_splitter.addWidget(result_area)
        self.right_splitter.addWidget(self.aligner.view.results_widget)
        self.right_splitter.setChildrenCollapsible(False)
        self.right_splitter.setSizes([740, 280])
        self.results_action = QAction("Plane results", self)
        self.results_action.setCheckable(True)
        self.results_action.setChecked(False)
        self.results_action.setToolTip("Show or hide the right plane results panel.")
        self.results_action.toggled.connect(self._show_results)
        self.aligner.view.hide_results.clicked.connect(lambda: self.results_action.setChecked(False))
        self.right_splitter.setStretchFactor(0, 1)
        self.right_splitter.setStretchFactor(1, 0)
        self.aligner.view.results_widget.hide()
        self.splitter.addWidget(self.right_splitter)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([330, 990])
        state = self._settings_store.value("layout/main_splitter")
        if state is not None:
            self.splitter.restoreState(state)
        state = self._settings_store.value("layout/results_splitter")
        if state is not None:
            self.right_splitter.restoreState(state)
        # Start with the input/settings controls accessible, even if a previous
        # session hid the sidebar. Panel widths still restore.
        self.settings_action.setChecked(True)
        self._show_settings(True)
        if self.splitter.sizes()[0] < self.sidebar.minimumWidth():
            self.splitter.setSizes([330, 990])
        # Results belong to the current session; no analysis is restored at startup.
        self.results_action.setChecked(False)
        self._show_results(False)
        self.statusBar().addPermanentWidget(self.run_status.status_label, 1)
        self.pipeline_progress = QProgressBar()
        self.pipeline_progress.setFixedWidth(320)
        self.pipeline_progress.hide()
        self.statusBar().addPermanentWidget(self.pipeline_progress)
        self.run_hint = FilenameLabel("")
        # Sized by its text. The Ignored policy of FilenameLabel let the status bar place
        # this label past the right edge of the window, where most of the hint was cut off.
        self.run_hint.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.statusBar().addPermanentWidget(self.run_hint)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        toolbar.addWidget(spacer)
        toolbar.addAction(self.results_action)
        # Old appearance/theme preferences are deliberately no longer read.
        from .result_files import ResultFiles
        self.result_files = ResultFiles(self)
        apply_theme(self)
        self.pipeline_flow = PipelineFlow(self)
        self.figures = FigureExports(self)
        self._refresh_segmentation()

    def show_saved_layout(self):
        show_saved_window(self, self._settings_store)

    def _add_settings_page(self, content, title):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(content)
        self.settings_pages[content] = scroll
        self.settings_tabs.addTab(scroll, title)

    def show_settings_page(self, content):
        self.settings_action.setChecked(True)
        self.settings_tabs.setCurrentWidget(self.settings_pages[content])

    def show_environment_settings(self):
        self.show_settings_page(self.seg_panel)
        self.seg_panel.environment_toggle.setChecked(True)
        self.settings_pages[self.seg_panel].verticalScrollBar().setValue(0)
        self.seg_panel.python.setFocus()

    def setup_environment(self):
        if self.busy or self._close_pending:
            return
        dialog = EnvironmentDialog(self.seg_panel.python.text().strip(), self)
        if dialog.exec() and dialog.selected:
            self.seg_panel.python.setText(dialog.selected["python"])
            self.seg_panel.remember_environment()
            self.cellpose_environment = dialog.selected["environment"]
            self.seg_panel.environment_info.setText(summary(self.cellpose_environment))
            self.update_environment_summary(self.cellpose_environment)
            if dialog.selected.get("device") == "cpu":
                self.allow_gpu.setChecked(False)
        dialog.deleteLater()

    def _refresh_environment_prompt(self):
        python = self.seg_panel.python.text().strip()
        self.environment_banner.setVisible(not python or not Path(python).is_file())

    def update_environment_summary(self, report):
        python = self.seg_panel.python.text().strip()
        if "models" in report and (not report.get("python") or Path(report["python"]) == Path(python)):
            self._update_model_choices(python, report["models"])
        available = report.get("analysis_available", False)
        text = ("Analysis + Cellpose ready" if report.get("cellpose_available") else
                "Analysis ready · complete masks required") if available else "Environment needs attention"
        if available and report.get("discovery_only"):
            text = ("Analysis + Cellpose packages found" if report.get("cellpose_available") else
                    "Analysis packages found · complete masks required")
            # A fast package check must not erase a device check the user
            # explicitly performed in this environment.
            previous = getattr(self, "cellpose_environment", None)
            if (previous and report.get("cellpose_available")
                    and previous.get("analysis_available") and previous.get("cellpose_available")
                    and previous.get("cellpose_version") == report.get("cellpose_version")
                    and previous.get("python") == report.get("python")):
                detail = summary(report) + "\nLast device check · " + summary(previous)
                self.seg_panel.environment_info.setText(detail)
                self.seg_panel.environment_summary.setToolTip(detail)
                self.seg_panel.environment_summary.setText(text)
                self.seg_panel.environment_toggle.setChecked(False)
                return
        self.seg_panel.environment_summary.setText(text)
        self.seg_panel.environment_summary.setToolTip(summary(report))
        self.seg_panel.environment_toggle.setChecked(not available)

    def _update_model_choices(self, python, models):
        self._models_checked_python = python
        for picker, *_ in self.seg_panel.recipes.values():
            picker.set_models(models)

    def _find_models(self):
        python = self.seg_panel.python.text().strip()
        if not Path(python).is_file() or python == self._models_checked_python:
            return
        if self._model_lookup.running:
            return
        self._model_request = python
        for model, *_ in self.seg_panel.recipes.values():
            model.set_finding()
        self._model_lookup.probe(python, models_only=True)

    def _models_found(self, result):
        if result.get("cancelled"):
            return
        python = self.seg_panel.python.text().strip()
        report = result.get("environment", {})
        if python == self._model_request and python != self._models_checked_python:
            self._update_model_choices(python if report else None, report.get("models", []))
        elif python != self._model_request and any(
                model.view().isVisible() for model, *_ in self.seg_panel.recipes.values()):
            self._find_models()

    def export_results(self):
        if not self.busy and self.aligner.export_payload is not None:
            dialog = ExportDialog(self.aligner.export_payload, self.seg_panel.settings, self)
            dialog.exec()
            dialog.deleteLater()

    @property
    def busy(self):
        return self.workers_busy or (hasattr(self, "pipeline_flow") and self.pipeline_flow.active)

    @property
    def workers_busy(self):
        return (bool(self._workers) or self.segmenter.running or self.mask_inputs.running
                or (hasattr(self, "aligner") and (self.aligner.process.running or self.aligner.model_check.running
                                                  or self.aligner.environment_check.running))
                or (hasattr(self, "pipeline_flow") and self.pipeline_flow.checker.running))

    def _show_settings(self, visible):
        self.sidebar.setVisible(visible)

    def _show_results(self, visible):
        self.aligner.view.results_widget.setVisible(visible)

    def manage_images(self, role):
        from .source_files import SourceFilesDialog
        if self.busy or self._close_pending or role not in self.loaded:
            return
        dialog = SourceFilesDialog(self.loaded[role].sources, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.remove_images(role, keep=dialog.kept_sources())
        dialog.deleteLater()

    def remove_images(self, role, *, keep=()):
        """Unload sources from the session; preserve remaining masks by plane identity."""
        from .source_files import retain_sources
        if self.busy or self._close_pending or role not in self.loaded:
            return
        old = self.loaded[role]
        keep = set(keep)
        if keep == set(old.sources):
            return
        if self.mask_inputs.editor is not None:
            self.mask_inputs.editor.reject()
        new, mapping = retain_sources(old, keep) if keep else (None, {})
        records, states = self.segment_results, self.segment_states
        self.segment_results = {k: v for k, v in records.items() if k[0] != role}
        self.segment_states = {k: v for k, v in states.items() if k[0] != role}
        for before, after in mapping.items():
            record = records.get((role, before))
            if record is not None:
                self.segment_results[role, after] = dict(record, loaded=new, plane=after)
            if (role, before) in states:
                self.segment_states[role, after] = states[role, before]
        self.mask_inputs.catalogs.pop(role, None)
        self.mask_inputs.panels[role].message.setText("")
        self.seg_panel.messages[role].setToolTip("")
        self.batch_rows = []
        self.seg_panel.batch_table.setRowCount(0)
        self.seg_panel.batch_message.setText("Inputs changed; start a new batch.")
        self.seg_panel.batch_progress.setValue(0)
        self.pipeline_progress.hide()
        panel = self.panels[role]
        selected = mapping.get(panel.plane.value(), 1)
        if new is None:
            del self.loaded[role]
            self.viewers[role].clear_image()
        else:
            self.loaded[role] = new
        panel.file_card.update_sources(new.sources if new else ())
        self.pixel_calibration.set_sources(role, new.sources if new else ())
        if new is not None:
            self.pixel_calibration.show_source(role, new, selected)
        panel.message.hide()
        panel.message.setText("")
        for control, maximum, value in (
            (panel.channel, max(0, (new.channel_count or 1) - 1) if new else 0,
             (new.channel_used or 0) if new and len(new.sources) == 1 else new.requested_channel if new else 0),
            (panel.plane, len(new.stack) if new else 1, selected),
            (panel.range_start, len(new.stack) if new else 1, 1),
            (panel.range_end, len(new.stack) if new else 1, len(new.stack) if new else 1),
            (panel.range_step, len(new.stack) if new else 1, 1)):
            control.blockSignals(True)
            control.setMaximum(maximum)
            control.setValue(value)
            control.blockSignals(False)
        panel.range_enabled.setChecked(False)
        panel.set_busy(False)
        if new is not None:
            self.viewers[role].show_plane(new, selected, reset_view=True)
        self._refresh_calibrated_scale()
        self._refresh_segmentation()
        self.statusBar().showMessage("Image removed from this task. Files on disk are unchanged.")

    def _choose_file(self, role):
        previous = self.loaded.get(role)
        chooser = QFileDialog.getOpenFileNames if role == "exvivo" else QFileDialog.getOpenFileName
        path, _ = chooser(
            self, f"Open {'in-vivo' if role == 'invivo' else 'ex-vivo'} image",
            str(previous.path.parent if previous else example_directory()),
            f"Supported images ({' '.join('*' + ext for ext in IMAGE_EXTENSIONS)});;All files (*)",
        )
        if path:
            self.load_path(role, path)

    def load_path(self, role, path, channel=0):
        """Start one load per side. Only a successful load replaces displayed data."""
        if role in self._workers or self._close_pending:
            return
        panel = self.panels[role]
        panel.set_busy(True)
        self.viewers[role].empty_hint.setEnabled(False)
        label = f"{len(path)} images" if isinstance(path, (list, tuple)) else Path(path).name
        panel.message.show()
        panel.message.setText(f"Loading {label}...")
        panel.message.setStyleSheet("")
        self.viewers[role].set_ready(False)
        worker = LoadThread(role, path, channel, self.reader, self)
        self._workers[role] = worker
        worker.finished.connect(self._finish_load)
        self.statusBar().showMessage("Loading image | You can continue inspecting the other image.")
        worker.start()
        self._refresh_segmentation()

    @pyqtSlot()
    def _finish_load(self):
        worker = self.sender()
        role = worker.role
        panel = self.panels[role]
        previous = self.loaded.get(role)
        if worker.error is None:
            loaded = worker.result
            same_file = previous is not None and previous.sources == loaded.sources
            plane = min(panel.plane.value(), len(loaded.stack)) if same_file else 1
            self.loaded[role] = loaded
            self.pipeline_flow.inputs_changed()
            self.aligner.inputs_changed()
            jobs = self._batch_jobs or ([self._seg_job] if self._seg_job else [])
            if any(job["role"] == role and job["loaded"] is not loaded for job in jobs):
                self.segmenter.stop()
            self.segment_results = {key: value for key, value in self.segment_results.items() if key[0] != role}
            self.segment_states = {key: value for key, value in self.segment_states.items() if key[0] != role}
            self.mask_inputs.panels[role].message.setText("")
            self.seg_panel.messages[role].setToolTip("")
            if self._batch_jobs is None:
                self.batch_rows = []
                self.seg_panel.batch_table.setRowCount(0)
                self.seg_panel.batch_message.setText("Inputs changed; start a new batch.")
                self.seg_panel.batch_progress.setValue(0)
            panel.file_card.update_sources(loaded.sources)
            self.pixel_calibration.set_sources(role, loaded.sources)
            panel.channel.blockSignals(True)
            panel.channel.setRange(0, max(0, (loaded.channel_count or 1) - 1))
            panel.channel.setValue(loaded.requested_channel if len(loaded.sources) > 1 else (loaded.channel_used or 0))
            panel.channel.blockSignals(False)
            panel.plane.blockSignals(True)
            panel.plane.setRange(1, len(loaded.stack))
            panel.plane.blockSignals(False)
            for control in (panel.range_start, panel.range_end, panel.range_step):
                control.blockSignals(True)
                control.setMaximum(len(loaded.stack))
            if not same_file:
                panel.range_start.setValue(1)
                panel.range_end.setValue(len(loaded.stack))
                panel.range_step.setValue(1)
            for control in (panel.range_start, panel.range_end, panel.range_step):
                control.blockSignals(False)
            self.set_plane(role, plane, reset_view=not same_file)
            self._refresh_calibrated_scale()
            warnings = loaded.stack.meta.get("warnings", [])
            panel.message.setVisible(bool(warnings) or loaded.channel_count is None)
            panel.message.setText("\n".join(warnings) if warnings else f"Loaded {len(loaded.stack)} plane(s).")
            if loaded.channel_count is None:
                panel.message.setText(panel.message.text() + "\nChannel layout is unknown; showing the loader's page order.")
        else:
            failed_name = f"{len(worker.path)} images" if isinstance(worker.path, (list, tuple)) else Path(worker.path).name
            panel.message.setText(f"Could not load {failed_name}.\n{worker.error}" +
                                  ("\nThe previous image is still displayed." if previous else ""))
            panel.message.setStyleSheet(f"color: {ERROR};")
            panel.channel.blockSignals(True)
            panel.channel.setValue((previous.requested_channel if len(previous.sources) > 1 else
                                    previous.channel_used or 0) if previous else 0)
            panel.channel.blockSignals(False)
        del self._workers[role]
        panel.set_busy(False)
        self.viewers[role].empty_hint.setEnabled(True)
        self.viewers[role].set_ready(role in self.loaded)
        worker.deleteLater()
        self._refresh_segmentation()
        self.statusBar().showMessage("Loading image..." if self.busy else
                                     "Ready | Wheel to zoom, drag to pan, Reset view to restore.")
        if self._close_pending and not self.busy:
            QTimer.singleShot(0, self.close)

    def _change_channel(self, role, channel):
        if role in self.loaded:
            self.load_path(role, self.loaded[role].sources, channel)

    def set_plane(self, role, plane, *, reset_view=False):
        if role not in self.loaded:
            return
        loaded = self.loaded[role]
        if not 1 <= plane <= len(loaded.stack):
            return
        panel = self.panels[role]
        panel.plane.blockSignals(True)
        panel.plane.setValue(plane)
        panel.plane.blockSignals(False)
        self.viewers[role].show_plane(loaded, plane, reset_view=reset_view)
        self.pixel_calibration.show_source(role, loaded, plane)
        self._refresh_segmentation()
        if role == "exvivo" and hasattr(self, "aligner") and (
                self.aligner.result_snapshot is None or self.aligner._inputs_current(self.aligner.result_snapshot)):
            self.aligner.show_plane(plane)

    def _refresh_segmentation(self):
        if not hasattr(self, "viewers"):
            return
        running = self.mask_inputs.running or self.segmenter.running or (hasattr(self, "aligner") and (self.aligner.process.running or self.aligner.model_check.running or self.aligner.environment_check.running)) or (hasattr(self, "pipeline_flow") and self.pipeline_flow.active)
        self.stop_action.setEnabled(running)
        self.seg_panel.check.setEnabled(not running)
        self.seg_panel.clear.setEnabled(not running)
        self.seg_panel.cache_info.setText(str(self.segmenter.cache.root))
        ex_panel = self.panels["exvivo"]
        for control in (ex_panel.range_start, ex_panel.range_end, ex_panel.range_step):
            control.setEnabled("exvivo" in self.loaded and ex_panel.range_enabled.isChecked() and not running)
        ex_panel.range_enabled.setEnabled(not running)
        selected = self._selected_exvivo()
        self.seg_panel.selection.setText(
            f"Next run: in-vivo plane {self.panels['invivo'].plane.value()} + {len(selected)} ex-vivo plane(s)"
            if len(self.loaded) == 2 else "Load both inputs to select a batch.")
        self.seg_panel.batch_button.setEnabled(len(self.loaded) == 2 and bool(selected)
            and not self.busy and not self._close_pending)
        for role, panel in self.panels.items():
            panel.file_card.setEnabled(not self.busy and not self._close_pending)
            self.seg_panel.buttons[role].setEnabled(role in self.loaded and role not in self._workers
                                                  and not running and not self._close_pending)
            record = self.segment_results.get((role, panel.plane.value()))
            if is_imported(record, self.loaded.get(role)):
                self.seg_panel.buttons[role].setEnabled(False)
            state = self.segment_states.get((role, panel.plane.value()), "")
            if record is None:
                self.viewers[role].set_masks(None, state or "No segmentation")
                if not running:
                    self.seg_panel.messages[role].setText(state or ("Ready to segment current plane." if role in self.loaded
                                                          else "Load an image first."))
                continue
            text = record["summary"]
            if state:
                text += f" | {state}; previous result"
            try:
                changed = not is_imported(record, self.loaded.get(role)) and not same_segmentation(record["signature"], self.seg_panel.signature(role))
            except (ValueError, OSError):
                changed = True
            if changed:
                text += " | Settings changed; previous result"
            self.viewers[role].set_masks(record["masks"], text, area_range=self.seg_panel.area_range(role))

        self.mask_inputs.refresh()
        self._refresh_environment_prompt()
        if hasattr(self, "aligner"):
            self.aligner.refresh()

    def _gpu_changed(self, enabled):
        self.seg_panel.gpu.setEnabled(enabled)
        self.aligner.panel.gpu.setEnabled(enabled)
        self._refresh_segmentation()

    def stop_tasks(self):
        self.mask_inputs.stop()
        if self.pipeline_flow.active:
            self.pipeline_flow.stop()
        self.aligner.model_check.stop()
        self.aligner.environment_check.stop()
        self.segmenter.stop()
        self.aligner.process.stop()

    def _python_path(self):
        python = self.seg_panel.python.text().strip()
        if not python or not Path(python).is_file():
            self.show_environment_settings()
            raise ValueError("Choose an existing Python executable in Segmentation settings.")
        self.seg_panel.remember_environment()
        return python

    def check_environment(self):
        if self.busy:
            return
        try:
            python = self._python_path()
            self.pipeline_progress.hide()
            self._probe_python = python
            self._seg_job = None
            self.segmenter.probe(python)
            self.seg_panel.environment_info.setText("Checking analysis dependencies, Cellpose and GPU support...")
            self._refresh_segmentation()
        except Exception as exc:
            self.seg_panel.environment_info.setText(str(exc))

    def _environment_changed(self):
        self._update_model_choices(None, [])
        self.set_environment_notice(None)
        self.seg_panel.environment_info.setText("Environment changed; use Check environment to verify it.")
        self.seg_panel.environment_summary.setText("Environment selected · checked at Run" if
            Path(self.seg_panel.python.text().strip()).is_file() else "Environment not selected")
        self.seg_panel.environment_summary.setToolTip("")
        if hasattr(self, "cellpose_environment"):
            del self.cellpose_environment
        if hasattr(self, "run_hint"):
            self.aligner.refresh()

    def set_environment_notice(self, message):
        if hasattr(self, "compute_notice"):
            self.compute_notice.setText((message or "")[:450])
            self.compute_notice.setToolTip(message or "")
            self.compute_notice.setVisible(bool(message))

    def start_segmentation(self, role, *, standin=None):
        if role not in self.loaded or self.busy or self._close_pending:
            return
        if is_imported(self.segment_results.get((role, self.panels[role].plane.value())), self.loaded[role]):
            self.seg_panel.messages[role].setText("Remove the imported mask before segmenting this plane.")
            return
        try:
            python = self._python_path()
            self.pipeline_progress.hide()
            params = self.seg_panel.params(role)
            loaded = self.loaded[role]
            plane = self.panels[role].plane.value()
            self._seg_job = dict(role=role, loaded=loaded, plane=plane,
                                 signature=(python, params))
            self.segmenter.segment(python, loaded.stack[plane - 1].arr, params,
                                   use_cache=self.seg_panel.use_cache.isChecked(),
                                   source_name=f"{loaded.path.name} | Plane {plane}", standin=standin)
            self._refresh_segmentation()
            self._seg_status(f"Starting segmentation: {role}, plane {plane}...")
        except Exception as exc:
            self.seg_panel.messages[role].setText(str(exc))

    def _selected_exvivo(self):
        if "exvivo" not in self.loaded:
            return []
        panel = self.panels["exvivo"]
        if not panel.range_enabled.isChecked():
            return list(range(1, len(self.loaded["exvivo"].stack) + 1))
        return list(range(panel.range_start.value(), panel.range_end.value() + 1, panel.range_step.value()))

    def _refresh_calibrated_scale(self):
        loaded = self.loaded.get("exvivo")
        selected = self._selected_exvivo()
        paths = ()
        if selected:
            if len(loaded.sources) == 1 or len(selected) == len(loaded.stack):
                paths = loaded.sources
            else:
                paths = [loaded.plane_path(plane - 1) for plane in selected]
        ratio, hint = self.pixel_calibration.update_scale(paths, self.aligner.soma_panel.enabled.isChecked())
        self.aligner.panel.set_calibrated_scale(ratio, hint)

    def _ex_range_changed(self):
        self._refresh_calibrated_scale()
        self._refresh_segmentation()

    def segmentation_jobs(self, snapshot):
        jobs = []
        for role, planes in (("invivo", [snapshot["in_plane"]]), ("exvivo", snapshot["planes"])):
            loaded = snapshot[role]
            for plane in planes:
                name = f"{'In-vivo' if role == 'invivo' else 'Ex-vivo'} {plane}"
                jobs.append(dict(role=role, plane=plane, loaded=loaded,
                    signature=snapshot["signatures"][role][:2], name=name))
        return jobs

    def start_batch(self, *, standin=None):
        if self.busy or self._close_pending or len(self.loaded) != 2:
            return
        try:
            snapshot = dict(python=self._python_path(), invivo=self.loaded["invivo"],
                exvivo=self.loaded["exvivo"], in_plane=self.panels["invivo"].plane.value(),
                planes=self._selected_exvivo(),
                signatures={role: (self.seg_panel.python.text().strip(), self.seg_panel.params(role), None)
                            for role in ("invivo", "exvivo")})
            if not snapshot["planes"]:
                raise ValueError("Start plane must not exceed end plane.")
            self.pipeline_progress.hide()
            jobs = [job for job in self.segmentation_jobs(snapshot)
                    if not is_imported(self.segment_results.get((job["role"], job["plane"])), job["loaded"])]
            if not jobs:
                self.seg_panel.batch_message.setText("All selected images have imported masks; no segmentation needed.")
                self.seg_panel.batch_progress.setRange(0, 1)
                self.seg_panel.batch_progress.setValue(1)
                return
            self._submit_batch(jobs, snapshot["python"], self.seg_panel.use_cache.isChecked(), standin=standin)
        except Exception as exc:
            self._batch_jobs = None
            self.seg_panel.batch_message.setText(str(exc))

    def _submit_batch(self, jobs, python, use_cache, *, standin=None, prechecked=False):
        """Shared submission path for the stage button and one-click pipeline."""
        items = [dict(image=job["loaded"].stack[job["plane"] - 1].arr,
                      params=job["signature"][1],
                      source_name=f'{job["name"]} | {job["loaded"].plane_path(job["plane"] - 1).name}')
                 for job in jobs]
        self._seg_job = None
        self._batch_jobs = self.batch_rows = jobs
        self.seg_panel.batch_table.setRowCount(len(jobs))
        for row, job in enumerate(jobs):
            for col, text in enumerate((job["name"], "Queued", "—")):
                cell = QTableWidgetItem(text)
                cell.setToolTip(str(job["loaded"].plane_path(job["plane"] - 1)))
                self.seg_panel.batch_table.setItem(row, col, cell)
            self.segment_states[job["role"], job["plane"]] = "Queued"
        self.segmenter.segment_many(python, items, use_cache=use_cache, standin=standin, prechecked=prechecked)
        self._refresh_segmentation()

    def _batch_progress(self, done, total):
        if self._batch_jobs is not None:
            self.seg_panel.batch_progress.setRange(0, total)
            self.seg_panel.batch_progress.setValue(done)
            self.seg_panel.batch_progress.setFormat(f"{done} / {total} processed")

    def _store_segmentation(self, job, result):
        if self.loaded.get(job["role"]) is not job["loaded"]:
            return False
        count = int(np.count_nonzero(np.unique(result["masks"]) > 0))
        device = str(result.get("device") or "unknown")
        processing = "Source: Cached" if result["source"] == "cache" else (
            f"Processed on: {'GPU' if device.startswith('cuda') else device.upper()}")
        result.update(summary=f"Cells: {count}  |  {processing}",
                      signature=(*job["signature"], result["model_identity"]), count=count)
        self.segment_results[job["role"], job["plane"]] = result
        self.segment_states.pop((job["role"], job["plane"]), None)
        if self.panels[job["role"]].plane.value() == job["plane"]:
            label = self.seg_panel.messages[job["role"]]
            label.setText(f"Plane {job['plane']} completed. {result['summary']}")
            label.setToolTip("")
        return True

    def _batch_item(self, index, result):
        if self._batch_jobs is None:
            return
        job = self._batch_jobs[index]
        current = self.loaded.get(job["role"]) is job["loaded"]
        if "error" in result:
            status, cells = "Failed", "—"
            if current:
                self.segment_states[job["role"], job["plane"]] = f"Failed: {result['error']}"
            logging.getLogger("trufact.desktop").error("%s: %s", job["name"], result["error"])
        else:
            self._store_segmentation(job, result)
            status = "Cached" if result["source"] == "cache" else "Completed"
            cells = str(result.get("count", "—"))
        if not current:
            status = "Input replaced"
        self.seg_panel.batch_table.item(index, 1).setText(status)
        self.seg_panel.batch_table.item(index, 1).setToolTip(result.get("error", status))
        self.seg_panel.batch_table.item(index, 2).setText(cells)
        self._refresh_segmentation()
        self._seg_status(f"{job['name']}: {status.lower()}.")

    def _batch_started(self, index):
        if self._batch_jobs is not None:
            self.seg_panel.batch_table.item(index, 1).setText("Running")
            job = self._batch_jobs[index]
            if self.loaded.get(job["role"]) is job["loaded"]:
                self.segment_states[job["role"], job["plane"]] = "Running"
                self._refresh_segmentation()

    def _show_batch_plane(self, row):
        if row < len(self.batch_rows):
            job = self.batch_rows[row]
            if self.loaded.get(job["role"]) is job["loaded"]:
                self.set_plane(job["role"], job["plane"])

    def _batch_done(self, result):
        jobs, self._batch_jobs = self._batch_jobs, None
        finished = self.segmenter.results
        for row, job in enumerate(jobs):
            if row not in finished:
                state = "Cancelled" if result.get("cancelled") else "Failed"
                reason = result.get("error", "No result returned.")
                self.seg_panel.batch_table.item(row, 1).setText(state)
                self.seg_panel.batch_table.item(row, 1).setToolTip(reason)
                if self.loaded.get(job["role"]) is job["loaded"]:
                    self.segment_states[job["role"], job["plane"]] = f"{state}: {reason}"
        success = sum("error" not in r for r in finished.values())
        failed = sum("error" in r for r in finished.values())
        ending = "Stopped" if result.get("cancelled") else ("Interrupted" if "error" in result else "Completed")
        message = f"{ending}: {success}/{len(jobs)} segmented, {failed} failed, {len(jobs) - len(finished)} unprocessed."
        if result.get("error") and not result.get("cancelled"):
            message += f" {result['error']}"
        self.seg_panel.batch_message.setText(message)
        self.last_batch = dict(result, completed=success, failed=failed, total=len(jobs))
        self._refresh_segmentation()
        self.statusBar().showMessage(message)
        if self._close_pending and not self.busy:
            QTimer.singleShot(0, self.close)

    def _seg_status(self, text):
        self.statusBar().showMessage(text)
        if self._batch_jobs is not None:
            self.seg_panel.batch_message.setText(text)
        if self._seg_job and self.loaded.get(self._seg_job["role"]) is self._seg_job["loaded"]:
            self.seg_panel.messages[self._seg_job["role"]].setText(text)

    def _seg_done(self, result):
        if result.get("batch") and self._batch_jobs is not None:
            self._batch_done(result)
            return
        job, self._seg_job = self._seg_job, None
        self._refresh_segmentation()
        if "error" in result:
            message = result["error"]
            if job is None:
                self.update_environment_summary({})
            logging.getLogger("trufact.desktop").error("Segmentation/environment task failed: %s", message)
            label = self.seg_panel.environment_info
            if job is not None:
                label = (self.seg_panel.messages[job["role"]]
                         if self.loaded.get(job["role"]) is job["loaded"] else None)
            if label is not None:
                label.setText(message[-800:])
                label.setToolTip(message)
                self.statusBar().showMessage("Task stopped or failed; previous images and results retained.")
            else:
                self.statusBar().showMessage("Segmentation stopped or failed for the previous image; current image is unchanged.")
        elif job is None:
            info = result["environment"]
            if self.seg_panel.python.text().strip() != self._probe_python:
                self._environment_changed()
            else:
                self.cellpose_environment = info
                self.seg_panel.environment_info.setText(summary(info))
                self.update_environment_summary(info)
            self.statusBar().showMessage("Environment check completed.")
        elif self.loaded.get(job["role"]) is job["loaded"]:
            self._store_segmentation(job, result)
            self._refresh_segmentation()
            self.seg_panel.messages[job["role"]].setText(f"Plane {job['plane']} completed. {result['summary']}")
            self.statusBar().showMessage("Segmentation completed.")
        else:
            self.statusBar().showMessage("Segmentation finished for the previous image; current image is unchanged.")
        if self._close_pending and not self.busy:
            QTimer.singleShot(0, self.close)

    def clear_segmentation_cache(self):
        if self.busy:
            return
        answer = QMessageBox.question(self, "Clear segmentation cache",
            "Remove saved masks shared with other TRU-FACT clients? Displayed results will remain.\n\n"
            + str(self.segmenter.cache.root))
        if answer == QMessageBox.StandardButton.Yes:
            removed = self.segmenter.cache.clear()
            self.statusBar().showMessage(f"Removed {removed} cached segmentation files.")

    def closeEvent(self, event):
        # TIFF decoding is not safely interruptible. Keep thread owners alive until done.
        if self.busy:
            self._close_pending = True
            self.setEnabled(False)
            self.stop_tasks()
            self.statusBar().showMessage("Stopping tasks before closing...")
            event.ignore()
        else:
            if self._model_lookup.running:
                self._model_lookup.stop()
                self._model_lookup.process.waitForFinished(1000)
            save_window(self, self._settings_store)
            self._settings_store.setValue("layout/main_splitter", self.splitter.saveState())
            self._settings_store.setValue("layout/results_splitter", self.right_splitter.saveState())
            event.accept()
