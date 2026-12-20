"""Full-run figure export from the analyzed inputs, using the existing plot renderers."""
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import tifffile
from PyQt6.QtCore import QStandardPaths, Qt
from PyQt6.QtWidgets import (QApplication, QCheckBox, QDialog, QFileDialog, QFormLayout,
                             QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressDialog,
                             QPushButton, QVBoxLayout)

from .alignment_image import AlignmentImage, ImageOptions, tiff_resolution
from .export_data import export_path, write_export
from .figure_export import write_png
from .result_archive import capture_archive
from .result_review import ReviewWindow


def _input_tiffs(review, role, plane, folder):
    item = review.items[role, plane]
    prefix = "in_vivo" if role == "invivo" else "ex_vivo"
    pitch = review.payload.get("pixel_size_um", {}).get(role, {}).get(item["source"])
    resolution = tiff_resolution({"x_um": pitch, "y_um": pitch} if pitch else None)
    folder.mkdir(parents=True, exist_ok=True)
    for key, suffix in (("array", "original"), ("mask", "labels")):
        if item.get(key):
            tifffile.imwrite(folder / f"{prefix}_{suffix}.tif", review.arrays[item[key]],
                             photometric="minisblack", **resolution)


def write_run_figures(window, folder, *, analysis_tiffs=False, progress=None):
    """Publish a new folder only when all available figures are saved. Qt runs on the UI thread."""
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError(f"Choose a new subfolder name. Already exists: {folder}")
    if hasattr(window, "manifest"):
        manifest, arrays = window.manifest, window.arrays
    else:
        manifest, arrays = capture_archive(window.aligner)
    # A separate offscreen viewer preserves the user's selected plane, zoom and visible layers.
    review = ReviewWindow(folder, manifest, arrays, window.seg_panel.settings)
    review.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    def advance(index, label):
        if progress and not progress(index, label):
            raise InterruptedError("Image export cancelled.")
    try:
        review.show()
        QApplication.sendPostedEvents()
        folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".trufact-figures-", dir=folder.parent) as staging:
            root = Path(staging) / "run"
            root.mkdir()
            advance(0, "Saving run reports…")
            write_export(review.payload, {root / "plane_summary.csv": "csv", root / "cell_pairs.csv": "pairs",
                                          root / "results.json": "json"})
            if analysis_tiffs:
                _input_tiffs(review, "invivo", review.in_plane, root / "inputs")
            aligned = []
            for index, plane in enumerate(review.planes, 1):
                advance(index, f"Saving ex-vivo plane {plane}…")
                output = root / "planes" / f"plane_{plane:03d}"
                if analysis_tiffs:
                    _input_tiffs(review, "exvivo", plane, output)
                if not review.records[plane].get("ok"):
                    continue
                aligned.append(plane)
                output.mkdir(parents=True, exist_ok=True)
                review.show_plane(plane)
                data = AlignmentImage.from_window(review)
                for key, stem in (("overlay", "overlay_in_ex-vivo_frame"),
                                  ("overlay_in", "overlay_in_in-vivo_frame"),
                                  ("comparison", "alignment_comparison_in_ex-vivo_frame"),
                                  ("comparison_in", "alignment_comparison_in_in-vivo_frame")):
                    data.write(ImageOptions(key), output / (stem + ".png"))
                if analysis_tiffs:
                    for key, name in (("forward", "in-vivo_aligned-to_ex-vivo"),
                                      ("reverse", "ex-vivo_aligned-to_in-vivo")):
                        data.write(ImageOptions(key, "tif"), output / (name + ".tif"))
                if review.cells._pair_kind:
                    image, _ = review.figure_exports.capture("cells")
                    stem = "cell_matches" if review.cells._pair_kind == "final" else "cell_matches_candidates"
                    write_png(image, output / (stem + ".png"))
                review.tabs.setCurrentWidget(review.cells.statistics)
                for tab, kind, stem, available in (
                    (0, "scores", "score_distribution", review.cells.save_score.isEnabled()),
                    (1, "iterations", "iteration_pair_counts", review.cells.save_iterations.isEnabled()),
                ):
                    if available:
                        review.cells.statistics_tabs.setCurrentIndex(tab)
                        review.cells.reset_statistics()
                        image, _ = review.figure_exports.capture(kind)
                        stats = output / "statistics"
                        stats.mkdir(exist_ok=True)
                        write_png(image, stats / (stem + ".png"))
            advance(len(review.planes) + 1, "Saving across-plane figures…")
            if aligned:
                review.across.select_plane(None)
                review.tabs.setCurrentWidget(review.across)
                across = root / "across_planes"
                across.mkdir()
                for page, stem in enumerate(("transform_consistency", "matching_counts")):
                    review.across.pages.setCurrentIndex(page)
                    review.across.fit()
                    image, _ = review.figure_exports.capture("across", whole_run=True)
                    write_png(image, across / (stem + ".png"))
            advance(len(review.planes) + 2, "Finishing…")
            if folder.exists():
                raise FileExistsError(f"Folder already exists: {folder}")
            root.rename(folder)
        return folder
    finally:
        review.close()


def save_run_dialog(window):
    payload = window.payload if hasattr(window, "manifest") else window.aligner.export_payload
    if payload is None:
        return None
    settings = window.seg_panel.settings
    dialog = QDialog(window)
    dialog.setWindowTitle("Save all images")
    layout = QVBoxLayout(dialog)
    count = len(payload["planes"])
    units = "plane" if count == 1 else "planes"
    layout.addWidget(QLabel(f"Entire run · {count} selected ex-vivo {units}"))
    description = QLabel("Full-frame alignment and cell maps, available statistics, across-plane plots and reports.")
    description.setWordWrap(True)
    layout.addWidget(description)
    form = QFormLayout()
    default = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
    folder = QLineEdit(str(settings.value("figures/last_folder", settings.value("export/last_folder", default))))
    row = QHBoxLayout()
    row.addWidget(folder, 1)
    browse = QPushButton("Browse…")
    def choose_folder():
        chosen = QFileDialog.getExistingDirectory(dialog, "Choose destination", folder.text())
        if chosen:
            folder.setText(chosen)
    browse.clicked.connect(choose_folder)
    row.addWidget(browse)
    form.addRow("Destination", row)
    name = QLineEdit(datetime.now().strftime("TRUFACT_%Y-%m-%d_%H-%M-%S_figures"))
    form.addRow("New subfolder", name)
    layout.addLayout(form)
    tiffs = QCheckBox("Include original images, registered images and label masks (TIFF)")
    layout.addWidget(tiffs)
    controls = QHBoxLayout()
    controls.addStretch()
    save, cancel = QPushButton("Save all images"), QPushButton("Cancel")
    save.setDefault(True)
    save.setObjectName("primaryExport")
    for button in (save, cancel):
        controls.addWidget(button)
    layout.addLayout(controls)
    cancel.clicked.connect(dialog.reject)
    save.clicked.connect(dialog.accept)
    while dialog.exec() == QDialog.DialogCode.Accepted:
        try:
            out = export_path(folder.text(), name.text())
            bar = QProgressDialog("Preparing images…", "Cancel", 0, count + 3, window)
            bar.setWindowModality(Qt.WindowModality.ApplicationModal)
            bar.setWindowTitle("Save all images")
            bar.setMinimumDuration(0)
            def progress(i, message):
                bar.setLabelText(message)
                bar.setValue(i)
                QApplication.processEvents()
                return not bar.wasCanceled()
            try:
                bar.show()
                write_run_figures(window, out, analysis_tiffs=tiffs.isChecked(), progress=progress)
            finally:
                bar.close()
                bar.deleteLater()
            settings.setValue("figures/last_folder", str(out.parent))
            window.statusBar().showMessage(f"Saved all images to {out}", 20000)
            dialog.deleteLater()
            return out
        except InterruptedError:
            dialog.deleteLater()
            window.statusBar().showMessage("Image export cancelled.", 5000)
            return None
        except (OSError, ValueError, RuntimeError, MemoryError) as exc:
            QMessageBox.warning(window, "Could not save images", str(exc))
    dialog.deleteLater()
    return None
