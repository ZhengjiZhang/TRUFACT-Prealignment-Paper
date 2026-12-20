"""Native source/EXE review and scaled layout acceptance; no compute environment."""
import json
from pathlib import Path
import sys
import tempfile
import traceback
from PyQt6.QtCore import Qt, QTimer
from .result_archive import read_archive
from .result_review import ReviewWindow
from .export_dialog import ExportDialog
from .export_data import write_export


class ReviewCheck:
    def __init__(self, app, window, request_path):
        self.app, self.window, self.path = app, window, request_path

    def start(self):
        QTimer.singleShot(100, self.run)

    def check_dense_planes(self, report):
        from PyQt6.QtCore import QEvent, QPoint, QPointF
        from PyQt6.QtGui import QMouseEvent
        from PyQt6.QtTest import QTest
        from .across_view import AcrossPlanesView

        view = AcrossPlanesView()
        view.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        view.resize(700, 530)
        view.show()
        try:
            view.reset(range(1, 23))
            view.put_many(dict(plane=i, ok=True, theta=0 if i in (15, 16) else i,
                               tx=i, ty=i, scale=1, flip=False, sp_status="done",
                               assessment="correct", sp_n_final=50 if i == 15 else 60,
                               final_verify=50 if i == 16 else 80) for i in view.planes)
            view.plane_requested.connect(view.select_plane)
            view.select_plane(1)
            clicked = []
            view.plane_requested.connect(clicked.append)
            for tab, scatter, plot, canvas, y in (
                (0, view.points["theta"], view.plots["theta"], view.transform_canvas, 0),
                (1, view.count_points, view.count_plot, view.count_plot, 50),
            ):
                view.pages.setCurrentIndex(tab)
                self.app.processEvents()
                # Separate the centers by eight logical pixels. Either click is
                # inside both hit radii. In counts the neighbors are different series.
                span = plot.getViewBox().width() / 8
                plot.setXRange(15.5 - span/2, 15.5 + span/2, padding=0)
                plot.setYRange(y-20, y+20, padding=0)
                viewport = canvas.viewport()
                for plane, offset in ((15, -1), (16, 1)):
                    QTest.qWait(100)
                    mid = canvas.mapFromScene(scatter.mapToScene(QPointF(15.5, y)))
                    pos = mid + QPoint(offset, 0)
                    move = QMouseEvent(QEvent.Type.MouseMove, QPointF(pos),
                                       QPointF(viewport.mapToGlobal(pos)), Qt.MouseButton.NoButton,
                                       Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
                    self.app.sendEvent(viewport, move)
                    QTest.qWait(50)
                    hovered = scatter.data["data"][scatter.data["hovered"]]
                    assert [p["plane"] for p in hovered] == [plane], (tab, plane, hovered)
                    assert plot.getViewBox().toolTip() == hovered[0]["tip"]
                    QTest.mouseClick(viewport, Qt.MouseButton.LeftButton, pos=pos)
                    assert view.selected_plane == plane, (tab, plane, clicked)
                assert view.grab().save(str(self.path.with_suffix(f".dense-{tab}.png")))
            assert clicked == [15, 16, 15, 16], clicked
            report["checks"].append("dense adjacent planes 15 and 16 hover and select on both Across planes tabs")
        finally:
            view.close()

    def check_run_figures(self, review, report):
        from PyQt6.QtWidgets import QLineEdit
        parent = Path(tempfile.mkdtemp(prefix="figures-", dir=self.path.parent))
        def choose_destination():
            dialog = self.app.activeModalWidget()
            folder, name = dialog.findChildren(QLineEdit)
            folder.setText(str(parent))
            name.setText("run")
            shot = self.path.with_suffix(".all-figures.png")
            dialog.grab().save(str(shot))
            report["screenshots"].append(str(shot))
            dialog.accept()
        QTimer.singleShot(100, choose_destination)
        review.all_figures_action.trigger()
        output = parent / "run"
        assert (output / "cell_pairs.csv").exists() and (output / "across_planes/matching_counts.png").exists()
        for plane, record in review.records.items():
            assert (output / "planes" / f"plane_{plane:03d}" / "overlay_in_ex-vivo_frame.png").exists() == bool(record.get("ok"))
        report["whole_run_figures"] = str(output)
        report["checks"].append("toolbar saves full-plane figures and whole-run reports")

    def run(self):
        report = dict(ok=False, frozen=bool(getattr(sys, "frozen", False)), checks=[], screenshots=[])
        review = None
        try:
            request = json.loads(self.path.read_text(encoding="utf-8"))
            manifest, arrays = read_archive(request["review_archive"])
            size = request.get("size", [1000, 620])
            self.window.showNormal()
            self.window.resize(*size)
            self.app.processEvents()
            assert self.window.width() <= size[0] and self.window.height() <= size[1]
            report["checks"].append("main window fits logical desktop")
            report["device_pixel_ratio"] = self.window.devicePixelRatioF()
            for viewer in self.window.viewers.values():
                self.window.image_scroll.ensureWidgetVisible(viewer.outlines_on)
                self.app.processEvents()
                point = viewer.outlines_on.mapTo(self.window.image_scroll.viewport(), viewer.outlines_on.rect().center())
                assert self.window.image_scroll.viewport().rect().contains(point)
            report["checks"].append("main image controls reachable")
            review = ReviewWindow(request["review_archive"], manifest, arrays, self.window.seg_panel.settings, self.window)
            review.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
            review.show()
            review.resize(*size)
            self.app.processEvents()
            assert review.width() <= size[0] and review.height() <= size[1]
            report["checks"].append("review window fits logical desktop")
            for plane in review.planes:
                review.show_plane(plane)
                assert all(nav.number.value() == plane for nav in review.navigations)
            report["checks"].append("all saved planes and navigators synchronize")
            good = next(p for p, r in review.records.items() if r.get("sp_status") == "done")
            review.show_plane(good)
            review.tabs.setCurrentWidget(review.view)
            self.app.processEvents()
            view = review.view
            view.plane_details_button.setChecked(True)
            details = view.plane_details
            pane_sizes = view.result_splitter.sizes()
            view.result_splitter.setSizes([view.table.minimumHeight(), review.height()])
            rows = {details.item(i, 0).text(): details.item(i, 1) for i in range(details.rowCount())}
            assert rows["Final fitted scale"].text() == f"{review.records[good]['scale']:.6g}"
            assert "µm per ex-vivo pixel" in rows["SomaPrint distance reference"].text()
            self.app.processEvents()
            details.scrollToItem(rows["Pixel-size ratio"], details.ScrollHint.PositionAtTop)
            assert details.horizontalScrollBar().maximum() == 0
            self.app.processEvents()
            image = self.path.with_suffix(".scale-details.png")
            assert review.grab().save(str(image))
            report["screenshots"].append(str(image))
            report["checks"].append("saved plane reports fitted scale and SomaPrint distance reference")
            view.result_splitter.setSizes(pane_sizes)
            view.plane_details_button.setChecked(False)
            self.check_image_set(review, size, report, request.get("test_pixel_sizes"))
            if size[0] >= 1200:
                self.check_run_figures(review, report)
            # Let the user hide the result list to make room on a narrow laptop.
            review.results_action.setChecked(False)
            self.check_reference_frames(review, report)
            for index in range(5):
                review.tabs.setCurrentIndex(index)
                self.app.processEvents()
                image = self.path.with_suffix(f".view-{index}.png")
                assert review.grab().save(str(image))
                report["screenshots"].append(str(image))
                assert review.tabs.currentWidget().width() > 200
                if index == 0:
                    for viewer in review.viewers.values():
                        scroll = review.tabs.widget(0)
                        scroll.ensureWidgetVisible(viewer.outlines_on)
                        self.app.processEvents()
                        point = viewer.outlines_on.mapTo(scroll.viewport(), viewer.outlines_on.rect().center())
                        assert scroll.viewport().rect().contains(point)
                        assert viewer.canvas.height() >= 180
            for viewer in review.viewers.values():
                assert viewer.outlines_on.mapTo(viewer, viewer.outlines_on.rect().topLeft()).y() > viewer.canvas.geometry().bottom()
            assert review.navigations[0].geometry().top() > review.viewers["exvivo"].canvas.geometry().bottom(), (review.navigations[0].geometry().getRect(), review.viewers["exvivo"].canvas.geometry().getRect())
            report["checks"].append("five review tabs render with nonoverlapping image controls")
            for kind in ("alignment", "cells", "scores", "iterations", "across"):
                image, name = review.figure_exports.capture(kind)
                assert not image.isNull(), name
            report["checks"].append("five figure export types available after reopening")
            self.check_cell_dialog(review, size, report)
            self.check_image_dialog(review, size, report)
            self.check_dense_planes(report)
            assert review.payload == manifest["report"]
            path = self.path.with_suffix(".report.json")
            write_export(review.payload, [path], overwrite=True)
            assert json.loads(path.read_text()) == manifest["report"]
            report["checks"].append("reexport retains original parameters and measurements")
            dialog = ExportDialog(review.payload, self.window.seg_panel.settings, review)
            dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
            dialog.show()
            self.app.processEvents()
            assert dialog.width() <= size[0] and dialog.height() <= size[1]
            assert dialog.rect().contains(dialog.export.geometry())
            dialog.close()
            report["checks"].append("export dialog fits with action accessible")
            assert "torch" not in sys.modules and "trufact_alignment.pipeline" not in sys.modules
            report["checks"].append("review does not load computation or Cellpose")
            report["ok"] = True
        except Exception:
            report["error"] = traceback.format_exc()
        finally:
            self.path.with_suffix(".result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            if review:
                review.close()
            self.window.close()
            self.app.exit(0 if report["ok"] else 1)

    def check_reference_frames(self, review, report):
        from PIL import Image
        from PyQt6.QtGui import QImage
        import numpy as np
        view = review.view
        plane = review.current_plane
        assert view.reference_frame.currentData() == "exvivo"
        for frame, stem, item in (("exvivo", "05_overlay_in_ex-vivo_frame", view.ex_item),
                                  ("invivo", "06_overlay_in_in-vivo_frame", view.in_item)):
            view.reference_frame.setCurrentIndex(view.reference_frame.findData(frame))
            self.app.processEvents()
            view.fit()
            self.app.processEvents()
            assert item.transform().isIdentity() and review.current_plane == plane
            grab, _ = review.figure_exports.capture("alignment")
            rgb = grab.convertToFormat(QImage.Format.Format_RGBA8888)
            pixels = np.frombuffer(rgb.constBits().asstring(rgb.sizeInBytes()), np.uint8)
            actual = pixels.reshape(rgb.height(), rgb.width(), 4)[:, :, :3]
            with Image.open(Path(report["image_set"]) / (stem + ".png")) as saved:
                assert (rgb.height(), rgb.width()) == item.image.shape
                np.testing.assert_array_equal(actual, np.asarray(saved))
            out = self.path.with_suffix(f".alignment-{frame}.png")
            assert review.grab().save(str(out))
            report["screenshots"].append(str(out))
        view.reference_frame.setCurrentIndex(view.reference_frame.findData("exvivo"))
        report["checks"].append("both reference frames share the saved overlay pixels for the selected plane")

    def check_image_set(self, review, size, report, test_pixel_sizes):
        import numpy as np
        import tifffile
        from PIL import Image
        folder = Path(tempfile.mkdtemp(prefix=self.path.stem + "-set-", dir=self.path.parent))
        dialog = review.figure_exports.alignment_dialog()
        dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        dialog.folder.setText(str(folder))
        dialog.show()
        self.app.processEvents()
        assert dialog.single_mode.isChecked() and dialog.fields.isVisible()
        dialog.batch_mode.click()
        self.app.processEvents()
        assert dialog.batch_panel.isVisible()
        assert dialog.registered_tiffs.currentData() == "tif_display"
        assert dialog.width() <= size[0] and dialog.height() <= size[1]
        if size[1] >= 700:
            assert dialog.batch_files.verticalScrollBar().maximum() == 0
        if test_pixel_sizes:
            for role, pitch in test_pixel_sizes.items():
                edit = dialog.pixel_sizes.edits[role]
                assert edit.isVisible()
                edit.setText(str(pitch))
        screenshot = folder / "save-plane-image-set.png"
        assert dialog.grab().save(str(screenshot))
        report["screenshots"].append(str(screenshot))
        dialog.save_button.click()
        assert dialog.writer is not None and dialog.writer.wait(30000)
        self.app.processEvents()
        assert dialog.saved_path, dialog.message.text()
        pngs = sorted(dialog.saved_path.glob("*.png"))
        tiffs = sorted(dialog.saved_path.glob("*.tif"))
        assert len(pngs) == 9 and [p.stem for p in pngs] == [p.stem for p in tiffs]
        for png, tiff in zip(pngs, tiffs):
            with Image.open(png) as p, Image.open(tiff) as t:
                assert p.size == t.size
                if png.stem.startswith(("03_", "04_", "09_")):
                    np.testing.assert_array_equal(np.asarray(p), tifffile.imread(tiff))
        cell_path = dialog.saved_path / "09_cell_matches.tif"
        with tifffile.TiffFile(cell_path) as tf:
            assert tf.pages[0].shape == (*dialog.data.ex.shape, 3)
            assert json.loads(tf.pages[0].description)["pair_kind"] == "final"
        if test_pixel_sizes:
            import math
            for stem, role in (("03_in-vivo_aligned-to_ex-vivo", "exvivo"),
                               ("04_ex-vivo_aligned-to_in-vivo", "invivo"), ("09_cell_matches", "exvivo")):
                with tifffile.TiffFile(dialog.saved_path / (stem + ".tif")) as tf:
                    tags = tf.pages[0].tags
                    assert int(tags["ResolutionUnit"].value) == 3
                    for axis in ("XResolution", "YResolution"):
                        num, den = tags[axis].value
                        assert math.isclose(10000 * den / num, test_pixel_sizes[role], rel_tol=1e-7)
                    assert json.loads(tf.pages[0].description)["physical_calibration"]["source"] == "export_override"
            report["checks"].append("registered images and cell map use their target TIFF pixel sizes")
        report["image_set"] = str(dialog.saved_path)
        report["checks"].append("current plane pair saves nine full images in PNG and TIFF")
        # Exercise the second entry point and the quantitative option on the same pixels.
        analysis = review.figure_exports.cell_dialog()
        assert analysis.single_mode.isChecked() and analysis.image.currentData() == "cells"
        analysis.batch_mode.click()
        analysis.folder.setText(str(folder))
        analysis.batch_name.setText("analysis-intensities")
        analysis.registered_tiffs.setCurrentIndex(analysis.registered_tiffs.findData("tif"))
        analysis.save_button.click()
        assert analysis.writer is not None and analysis.writer.wait(30000)
        self.app.processEvents()
        assert analysis.saved_path and len(list(analysis.saved_path.iterdir())) == 18
        for stem in ("03_in-vivo_aligned-to_ex-vivo", "04_ex-vivo_aligned-to_in-vivo"):
            assert tifffile.imread(analysis.saved_path / (stem + ".tif")).dtype.name == "float32"
        report["quantitative_image_set"] = str(analysis.saved_path)
        report["checks"].append("Cell matches entry exports the same set with quantitative registered TIFFs")
        analysis.deleteLater()
        dialog.deleteLater()

    def check_cell_dialog(self, review, size, report):
        from PIL import Image
        cells = review.cells
        review.tabs.setCurrentWidget(cells)
        review.results_action.setChecked(True)
        self.app.processEvents()
        cells.fit()
        cells.pair.setValue(min(400, cells.pair.maximum()))
        self.app.processEvents()
        folder = Path(tempfile.mkdtemp(prefix=self.path.stem + "-cells-", dir=self.path.parent))
        assert review.grab().save(str(folder / "cell-matches.png"))
        if cells.pair.value():
            x, y = cells.b[cells.ib[cells.pair.value() - 1]]
        else:
            center = cells.canvas.viewRect().center()
            x, y = center.x(), center.y()
        span = max(1, min(cells.canvas.viewRect().width(), cells.canvas.viewRect().height()) / 8)
        cells.canvas.setRange(xRange=(x-span, x+span), yRange=(y-span, y+span), padding=0)
        self.app.processEvents()
        report["cell_images"] = []
        for area in ("Full map", "Current view"):
            dialog = review.figure_exports.cell_dialog()
            assert dialog.single_mode.isChecked()
            assert dialog.image.currentData() == "cells" and dialog.image.count() == 9
            dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
            dialog.folder.setText(str(folder))
            dialog.area.setCurrentText(area)
            dialog.show()
            self.app.processEvents()
            assert dialog.width() <= size[0] and dialog.height() <= size[1]
            assert not dialog.thumbnail.pixmap().isNull()
            if area == "Full map":
                assert dialog.grab().save(str(folder / "save-cell-map.png"))
            dialog.save_button.click()
            assert dialog.writer is not None and dialog.writer.wait(30000)
            self.app.processEvents()
            assert dialog.saved_path, dialog.message.text()
            with Image.open(dialog.saved_path) as image:
                assert image.size == dialog.cell_map.dimensions(dialog.area.currentData())
                if area == "Full map":
                    assert image.size == dialog.data.ex.shape[::-1]
            report["cell_images"].append(str(dialog.saved_path))
            dialog.deleteLater()
        review.results_action.setChecked(False)
        report["checks"].append("cell map save dialog exports full map and zoomed view")

    def check_image_dialog(self, review, size, report):
        from PIL import Image
        import tifffile
        review.tabs.setCurrentWidget(review.view)
        self.app.processEvents()
        folder = Path(tempfile.mkdtemp(prefix=self.path.stem + "-images-", dir=self.path.parent))
        report["alignment_images"] = []
        for key, fmt, area, header in (("overlay", "png", "frame", False), ("overlay", "png", "frame", True),
                ("overlay", "png", "union", False), ("forward", "png", "frame", False),
                ("reverse", "jpg", "frame", False), ("reverse", "tif", "frame", False)):
            dialog = review.figure_exports.alignment_dialog()
            assert dialog.single_mode.isChecked()
            dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
            dialog.image.setCurrentIndex(dialog.image.findData(key))
            dialog.format.setCurrentIndex(dialog.format.findData(fmt))
            dialog.area.setCurrentIndex(dialog.area.findData(area))
            dialog.parameters.setChecked(header)
            dialog.show()
            self.app.processEvents()
            assert dialog.width() <= size[0] and dialog.height() <= size[1], (key, dialog.size(), size)
            assert dialog.rect().contains(dialog.save_button.geometry()) and not dialog.thumbnail.pixmap().isNull()
            if not report["alignment_images"] or (key == "reverse" and fmt == "jpg"):
                screenshot = folder / ("dialog-" + key + ".png")
                assert dialog.grab().save(str(screenshot))
                report["screenshots"].append(str(screenshot))
            dialog.folder.setText(str(folder))
            width, height = dialog.data.dimensions(dialog.options())
            dialog.save_button.click()
            assert dialog.writer is not None and dialog.writer.wait(30000)
            self.app.processEvents()
            assert dialog.saved_path, dialog.message.text()
            if fmt == "tif":
                with tifffile.TiffFile(dialog.saved_path) as tf:
                    assert tf.pages[0].shape == (height, width) and tf.pages[0].dtype.name == "float32"
            else:
                with Image.open(dialog.saved_path) as image:
                    assert image.size == (width, height) and image.format == ("JPEG" if fmt == "jpg" else "PNG")
            report["alignment_images"].append(str(dialog.saved_path))
            dialog.deleteLater()
        report["checks"].append("single image dialog fits; native PNG, inverse JPG and float TIFF reopen")
