"""Read-only saved-run viewer using the same plots as the live desktop."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
    QTabWidget, QToolBar, QScrollArea, QDialog, QPlainTextEdit, QPushButton, QMenu, QToolButton, QSizePolicy)
from .version import DISPLAY_NAME
from .align_view import AlignmentView
from .cell_view import CellMatchesView
from .pair_inspection import PairInspection
from .across_view import AcrossPlanesView
from .viewer import ImageViewer
from .plane_navigation import PlaneNavigation
from .export_dialog import ExportDialog
from .figure_export import FigureExports
from .theme import apply_theme


class ReviewWindow(QMainWindow):
    def __init__(self, path, manifest, arrays, settings, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(f"Saved results · {Path(path).name} — {DISPLAY_NAME}")
        self.resize(1200, 800)
        self.setMinimumSize(640, 400)
        self.manifest, self.arrays = manifest, arrays
        self.payload = manifest["report"]
        self.seg_panel = SimpleNamespace(settings=settings)
        self.loaded = {}  # Figure exports must protect both source images and the archive.
        sources = [Path(path), *(Path(i["source"]) for i in manifest["images"])]
        self.loaded["saved"] = SimpleNamespace(sources=sources)
        self.items = {(i["role"], i["plane"]): i for i in manifest["images"]}
        self.records = {r["plane"]: r for r in self.payload["planes"]}
        invivo = self.payload["inputs"]["invivo"]["selected_planes"][0]
        for plane, record in self.records.items():
            if "pair_inputs" not in record:
                self.records[plane] = dict(record, pair_inputs=dict(invivo_plane=invivo["plane"],
                    invivo_source=self.items["invivo", invivo["plane"]]["source"], exvivo_plane=plane, exvivo_source=record.get("source")))
        self.planes = sorted(self.records)
        self.in_plane = next(p for role, p in self.items if role == "invivo")
        self.current_plane = None
        self._fitted_tabs = set()
        toolbar = QToolBar("Saved results")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        toolbar.addAction("Export reports…", self.export_reports)
        self.all_figures_action = toolbar.addAction("Save all images…")
        self.all_figures_action.setToolTip("Save images and plots for all selected planes in this run.")
        self.all_figures_action.triggered.connect(lambda: self.figure_exports.save_run())
        toolbar.addAction("Run settings…", self.show_settings)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        toolbar.addWidget(spacer)
        self.results_action = toolbar.addAction("Plane results")
        self.results_action.setToolTip("Show or hide the right plane results panel.")
        self.results_action.setCheckable(True)
        self.results_action.setChecked(True)
        self.tabs = QTabWidget()
        self.tabs.setUsesScrollButtons(True)
        self.tabs.currentChanged.connect(lambda: QTimer.singleShot(0, self.fit_first_view))
        menu_button = QToolButton()
        menu_button.setText("▾")
        menu_button.setToolTip("All result views")
        menu_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(menu_button)
        for index, title in enumerate(("Images", "Alignment", "Cell matches", "Statistics", "Across planes")):
            menu.addAction(title, lambda checked=False, i=index: self.tabs.setCurrentIndex(i))
        menu_button.setMenu(menu)
        self.tabs.setCornerWidget(menu_button)
        self.view, self.cells, self.across = AlignmentView(), CellMatchesView(), AcrossPlanesView()
        self.inspection = PairInspection(self.view, self.cells, self.tabs)
        self.aligner = SimpleNamespace(view=self.view, cells=self.cells, across=self.across)
        images = QWidget()
        images_layout = QHBoxLayout(images)
        self.viewers = {}
        self.navigations = []
        for role, title in (("invivo", "In-vivo"), ("exvivo", "Ex-vivo")):
            viewer = ImageViewer(title)
            # Replace the contiguous-input navigator with saved original plane numbers.
            for row in (viewer.plane_information, viewer.plane_navigation_layout):
                for n in range(row.count()):
                    if row.itemAt(n).widget():
                        row.itemAt(n).widget().hide()
            if role == "exvivo":
                nav = self.make_navigation()
                viewer.layout().insertWidget(4, nav)
            images_layout.addWidget(viewer)
            self.viewers[role] = viewer
        self.figure_exports = FigureExports(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(images)
        self.tabs.addTab(scroll, "Images")
        self.tabs.addTab(self.view, "Alignment")
        self.tabs.addTab(self.cells, "Cell matches")
        self.tabs.addTab(self.cells.statistics, "Statistics")
        self.tabs.addTab(self.across, "Across planes")
        for layout, index in ((self.view.plot_scroll.widget().layout(), 2),
                              (self.cells.plot_content.layout(), 1),
                              (self.cells.statistics.layout(), 3)):
            layout.insertWidget(index, self.make_navigation())
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.tabs)
        splitter.addWidget(self.view.results_widget)
        splitter.setChildrenCollapsible(False)
        splitter.setStretchFactor(0, 1)
        splitter.setSizes([880, 320])
        self.setCentralWidget(splitter)
        self.results_action.toggled.connect(self.view.results_widget.setVisible)
        self.view.hide_results.clicked.connect(lambda: self.results_action.setChecked(False))
        self.view.plane_requested.connect(self.show_plane)
        self.across.plane_requested.connect(self.show_plane)
        for header in (self.view.result_header, self.cells.result_header,
                       self.cells.statistics_header, self.across.result_header):
            header.reason_requested.connect(self.show_reason)
        self.view.reset(self.planes)
        self.view.set_scale_context(self.payload, self.payload.get("submitted_config") or {},
                                    self.items["invivo", self.in_plane]["source"],
                                    {p: self.items["exvivo", p]["source"] for p in self.planes})
        self.across.reset(self.planes)
        for record in self.records.values():
            self.view.put(record)
        self.across.put_many(self.records.values())
        ranking = sorted((r for r in self.records.values() if r.get("rank") is not None), key=lambda r: r["rank"])
        self.view.set_ranking([r["plane"] for r in ranking], complete=self.payload["ranking_complete"])
        self.view.progress.hide()
        for notice in (self.view.notice, self.cells.notice, self.cells.statistics_notice, self.across.notice):
            notice.setText("Saved run · Original settings and data")
            notice.hide()
        self.statusBar().showMessage("Saved run · Read-only · No computation required")
        self.show_plane(manifest.get("selected_plane") if manifest.get("selected_plane") in self.records else self.planes[0])
        self.tabs.setCurrentIndex(max(0, min(4, int(manifest.get("tab", 1)))))
        apply_theme(self)

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self.fit_first_view)

    def fit_first_view(self):
        index = self.tabs.currentIndex()
        if not self.isVisible() or index in self._fitted_tabs:
            return
        # Fit once after the real viewport has been laid out; later visits preserve zoom.
        self._fitted_tabs.add(index)
        if index == 0:
            for viewer in self.viewers.values():
                viewer.fit()
        elif index == 1 and self.inspection.camera is None:
            self.view.fit()
        elif index == 2 and self.inspection.camera is None:
            self.cells.fit()
        elif index == 4:
            self.across.fit()

    def make_navigation(self):
        nav = PlaneNavigation()
        nav.set_planes(self.planes)
        nav.plane_requested.connect(self.show_plane)
        self.navigations.append(nav)
        return nav

    def show_image(self, role, plane):
        item = self.items[role, plane]
        source = Path(item["source"])
        arr = self.arrays[item["array"]].astype(np.float32, copy=False)
        loaded = SimpleNamespace(stack=[SimpleNamespace(arr=arr, display=item["display"], label=item["label"])],
            plane_path=lambda index: source, plane_channel=lambda index: item["channel"])
        viewer = self.viewers[role]
        viewer.show_plane(loaded, 1)
        viewer.info.setText(viewer.info.text() + f" | Original plane {plane}")
        viewer.set_masks(self.arrays.get(item["mask"]), "Saved run area filter", area_range=tuple(item["area_range"]))
        return arr

    def show_plane(self, plane):
        if plane not in self.records:
            return
        self.current_plane = plane
        invivo = self.show_image("invivo", self.in_plane)
        exvivo = self.show_image("exvivo", plane)
        for nav in self.navigations:
            nav.select_plane(plane, self.view.ranks.get(plane))
        self.view.table.blockSignals(True)
        self.view.table.selectRow(self.view.rows[plane])
        self.view.table.blockSignals(False)
        self.view.show_details(plane)
        self.across.select_plane(plane)
        record = self.records[plane]
        if record.get("ok"):
            self.view.show_record(record, invivo, exvivo)
            self.cells.show_record(record, exvivo.shape)
            self.inspection.bind(record, self.arrays.get(self.items["invivo", self.in_plane].get("mask")),
                                 self.arrays.get(self.items["exvivo", plane].get("mask")))
            self.cells.save_png.setEnabled(self.view.save_png.isEnabled())
        else:
            message = f"Plane {plane}: " + (record.get("error") or "No completed analysis.")
            self.view.clear_image(message)
            self.cells.clear(message)
            for header in (self.view.result_header, self.cells.result_header, self.cells.statistics_header):
                header.show_record(record)

    def show_reason(self, plane):
        self.show_plane(plane)
        self.results_action.setChecked(True)
        self.view.plane_details_button.setChecked(True)

    def export_reports(self):
        ExportDialog(self.payload, self.seg_panel.settings, self).exec()

    def show_settings(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Saved run settings")
        dialog.resize(620, 500)
        layout = QVBoxLayout(dialog)
        text = QPlainTextEdit()
        text.setReadOnly(True)
        fields = ("started_at", "finished_at", "run_status", "inputs", "pixel_size_um",
                  "submitted_config", "pipeline_config", "coordinates")
        text.setPlainText(json.dumps({k: self.payload[k] for k in fields if k in self.payload},
                                     indent=2, ensure_ascii=False))
        layout.addWidget(text)
        close = QPushButton("Close")
        close.clicked.connect(dialog.accept)
        layout.addWidget(close)
        dialog.exec()
