"""Opt-in desktop acceptance with supplied masks, cached masks or fresh Cellpose."""
import os
from copy import deepcopy
import csv
import json
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from PyQt6.QtCore import QSettings, Qt, QPoint, QPointF, QEvent
from PyQt6.QtGui import QWheelEvent, QMouseEvent
from PyQt6.QtWidgets import QApplication
from ._smoke import SmokeCheck
from .export_dialog import ExportDialog
from .seg_process import worker_entry
from trufact_alignment.seg_cache import SegCache
from trufact_alignment.model_identity import model_identity


class AlignmentCheck(SmokeCheck):
    def __init__(self, app, window, manifest):
        super().__init__(app, window, manifest)
        if self.request.get("relative_model"):
            self.local_weights = manifest.parent / "weights" / "custom.pt"
            self.local_weights.parent.mkdir(exist_ok=True)
            self.local_weights.write_bytes(b"caller weights for segmentation stand-in")
            assert Path.cwd() == manifest.parent
            for role in ("invivo", "exvivo"):
                window.seg_panel.recipes[role][0].setText("weights/custom.pt")
        self.preview_checked = False
        self.preview_error = None
        window.aligner.process.stage.connect(self.check_live_preview)
        self.stage = 0
        self.report["runs"] = []
        window.seg_panel.settings = QSettings(str(manifest.with_suffix(".ini")), QSettings.Format.IniFormat)
        window.seg_panel.python.setText(self.request["python"])
        if self.request.get("pipeline"):
            window.segmenter.cache = SegCache(self.request.get("seg_cache") or manifest.parent / "segmentation-cache")

    def check_live_preview(self, event):
        if event["stage"] != "somaprint" or self.preview_checked:
            return
        self.preview_checked = True
        try:
            w, ctrl = self.window, self.window.aligner
            assert w.busy and w.tabs.currentWidget() is ctrl.view
            assert event["plane"] not in ctrl.records
            assert ctrl.view.record["preview"] and ctrl.view.record["sp_status"] == "running"
            assert ctrl.view.in_item.image is not None and ctrl.view.ex_item.image is not None
            assert ctrl.cells.record is None and not ctrl.cells.pair.isEnabled()
            assert ctrl.export_payload is None and not w.export_action.isEnabled()
            assert "SomaPrint" in w.run_status.heading.text()
            assert w.run_status.status_label.isVisible()
            assert w.statusBar().isAncestorOf(w.run_status.status_label)
            assert f"Processing plane {event['plane']}" in w.run_status.status_label.text()
            assert f"Viewing plane {event['plane']}" in ctrl.view.result_header.plain_text
            if self.request.get("pipeline"):
                assert w.pipeline_progress.format() == "Processed %v / %m planes"
            assert w.run_status.parentWidget() is ctrl.view.results_widget
            shot = self.manifest.with_suffix(f".live-preview-{self.stage}.png")
            assert w.grab().save(str(shot))
            self.report["cases"].append(dict(name="Live alignment overlay before SomaPrint completion", ok=True))
            self.report["live_preview_screenshot"] = str(shot)
        except Exception:
            self.preview_error = traceback.format_exc()

    def run_analysis(self):
        self.preview_checked = False
        self.window.results_action.setChecked(False)
        self.run_started = time.monotonic()
        if self.request.get("pipeline"):
            self.window.pipeline_flow.start(standin=1000 if self.request.get("truth") else None)
        else:
            self.window.aligner.start(analysis=self.request.get("somaprint", False))

    def tick(self):
        try:
            if self.preview_error:
                raise AssertionError(self.preview_error)
            if time.monotonic() - self.started > self.request.get("timeout", 300):
                self.window.stop_tasks()
                raise TimeoutError("Alignment acceptance timed out.")
            if self.window.busy:
                return
            w, req = self.window, self.request
            if self.stage == 0:
                w.load_path("invivo", req["invivo"])
            elif self.stage == 1:
                assert "invivo" in w.loaded, w.panels["invivo"].message.text()
                w.load_path("exvivo", req["exvivo"])
            elif self.stage == 2:
                assert "exvivo" in w.loaded, w.panels["exvivo"].message.text()
                selected = req["planes"]
                panel = w.panels["exvivo"]
                panel.range_enabled.setChecked(True)
                panel.range_start.setValue(selected[0])
                panel.range_end.setValue(selected[-1])
                panel.range_step.setValue(selected[1] - selected[0] if len(selected) > 1 else 1)
                assert w._selected_exvivo() == selected
                if req.get("import_masks") and not self.check_imports():
                    return
                if not req.get("pipeline"):
                    mask_paths = [("invivo", 1, req["in_mask"])]
                    mask_paths += [("exvivo", p, path) for p, path in zip(selected, req["ex_masks"])]
                    for role, plane, path in mask_paths:
                        w.segment_results[role, plane] = dict(masks=np.load(path, allow_pickle=False),
                            signature=w.seg_panel.signature(role), summary="Acceptance supplied masks")
                w._refresh_segmentation()
                self.check_size_controls()
                if req.get("truth"):
                    w.aligner.panel.auto_scale.setChecked(False)
                    w.aligner.panel.lock_scale.setValue(req["truth"]["scale"])
                    w.aligner.panel.scale_tol.setValue(.20)
                    w.aligner.panel.k.setValue(8)
                    w.aligner.panel.k_b.setValue(10)
                w.show_settings_page(w.aligner.panel)
                w.aligner.panel.gpu.setChecked(False)
                self.run_analysis()
            elif self.stage in (3, 4):
                run_seconds = time.monotonic() - self.run_started
                if req.get("somaprint"):
                    assert self.preview_checked, "No live alignment preview received"
                assert w.results_action.isChecked() and w.aligner.view.results_widget.isVisible()
                w.results_action.setChecked(False)
                assert w.run_status.status_label.isVisible()
                assert w.statusBar().isAncestorOf(w.run_status.status_label)
                w.results_action.setChecked(True)
                assert w.results_action.isChecked() and w.run_status.isVisible()
                if req.get("pipeline"):
                    flow = w.pipeline_flow
                    assert flow.last_result and not flow.last_result.get("error"), flow.last_result
                    assert not flow.last_result["cancelled"]
                    assert w.pipeline_progress.value() == w.pipeline_progress.maximum()
                    if self.stage == 3 and req.get("import_masks"):
                        imported = 1 + len(req["import_files"])
                        assert flow.last_result["reused"] == imported
                        assert flow.last_result["segmentation"]["completed"] == len(req["planes"]) + 1 - imported
                    elif self.stage == 3:
                        assert flow.last_result["segmentation"]["completed"] == len(req["planes"]) + 1
                        if req.get("fresh_cellpose"):
                            assert flow.last_result["segmentation"]["model_loads"] > 0
                            assert all(r["source"] == "cellpose" for r in w.segment_results.values())
                            self.report["cases"].append(dict(name="Cellpose from empty segmentation cache", ok=True))
                        elif not req.get("truth"):
                            assert flow.last_result["segmentation"]["model_loads"] == 0
                            assert all(r["source"] == "cache" for r in w.segment_results.values())
                    else:
                        assert flow.last_result["reused"] == len(req["planes"]) + 1
                if req.get("relative_model"):
                    expected = str(self.local_weights.resolve())
                    identity = model_identity(expected)
                    for (role, _), record in w.segment_results.items():
                        assert record["signature"] == w.seg_panel.signature(role)
                        assert record["signature"][1].model == expected
                        assert record["model_identity"] == identity
                    payload = w.aligner.export_payload
                    for role in ("invivo", "exvivo"):
                        assert payload["submitted_config"][f"seg_{role}"]["model"] == expected
                    assert all(m["model_identity"] == identity for m in payload["masks"])
                    self.report["cases"].append(dict(name=f"relative model and mask identity run {self.stage - 2}", ok=True))
                assert w.aligner.last_run is not None, w.aligner.panel.message.text()
                assert not w.aligner.last_run.get("error"), w.aligner.last_run
                assert set(w.aligner.records) == set(req["planes"])
                assert w.aligner.process.process.state().name == "NotRunning"
                records = list(w.aligner.records.values())
                source = Path(w.aligner.process.worker_source).resolve()
                if getattr(sys, "frozen", False):
                    assert source.is_relative_to(worker_entry().parent.resolve()), source
                for record in records:
                    if req.get("truth"):
                        if record["plane"] == 2:
                            assert not record["ok"]
                        else:
                            assert record["ok"] and record["flip"]
                            assert abs(record["scale"] - req["truth"]["scale"]) < .015
                            assert abs(record["theta"] - req["truth"]["theta"]) < .5
                            assert record["final_verify"] >= 50
                    elif not record["ok"]:
                        raise AssertionError(record)
                # Full z-stacks often start outside the overlap. Still check
                # *all* records and navigate all planes, including missing
                # matches. Inspect a specified plane for the pair-table checks.
                shown = (w.aligner.records[req["review_plane"]] if "review_plane" in req
                         else next(r for r in records if r["ok"]))
                assert shown["ok"], shown
                w.aligner.view.table.selectRow(w.aligner.view.rows[shown["plane"]])
                w.aligner.show_plane(shown["plane"])
                assert w.aligner.view.in_item.image is not None
                table = w.aligner.view.table
                row = w.aligner.view.rows[shown["plane"]]
                assert abs(float(table.item(row, 14).text()) - shown["tx"]) <= .051
                assert abs(float(table.item(row, 15).text()) - shown["ty"]) <= .051
                if req.get("somaprint"):
                    assert all(r.get("assessment") in ("correct", "uncertain", "wrong") for r in records if r["ok"])
                    assert len(w.aligner.view.ranks) == sum(r["ok"] for r in records)
                    if not req.get("truth"):
                        assert shown["sp_status"] == "done", shown
                    if shown["sp_status"] == "done":
                        soma = shown["soma"]
                        assert len(soma["id1"]) == len(soma["id2"]) == shown["sp_n_final"]
                        assert len(w.aligner.cells.matched_ex.points()) == shown["sp_n_final"]
                        assert len(soma["pairs"]) == shown["sp_n_final"]
                        assert all(p["score"] is not None for p in soma["pairs"])
                    bar = w.plane_navigation
                    assert bar.planes == sorted(req["planes"])
                    for index, plane in enumerate(bar.planes):
                        bar.slider.setValue(index)
                        w.aligner.show_plane(plane)
                        assert w.panels["exvivo"].plane.value() == bar.number.value() == plane
                        rec = w.aligner.records[plane]
                        distribution = w.aligner.cells.distribution
                        expected_distribution = rec.get("soma", {}).get("score_distribution")
                        assert distribution.data == expected_distribution
                        if expected_distribution:
                            np.testing.assert_allclose(distribution.histogram.getData()[1],
                                                       expected_distribution["density"])
                            assert len(expected_distribution["bins"]) == 41
                        self.check_plane_pairs(w.aligner.cells, rec)
                    w.aligner.show_plane(shown["plane"])
                    self.report["cases"].append(dict(name="Plane navigation with final, candidate and empty pair views", ok=True))
                    w.tabs.setCurrentWidget(w.aligner.cells)
                    w.tabs.setCurrentWidget(w.aligner.cells.statistics)
                    cells = w.aligner.cells
                    pairs = cells.pair_details.table
                    assert pairs.rowCount() == shown["sp_n_final"]
                    if pairs.rowCount():
                        pairs.sortItems(3, Qt.SortOrder.DescendingOrder)
                        pairs.setCurrentCell(0, 3)
                        original = pairs.item(0, 3).data(Qt.ItemDataRole.UserRole)
                        assert cells.pair.value() == original + 1
                        cells.matched_ex.sigClicked.emit(cells.matched_ex, [cells.matched_ex.points()[-1]], None)
                        assert pairs.currentItem().data(Qt.ItemDataRole.UserRole) == pairs.rowCount() - 1
                        np.testing.assert_allclose(cells.selected_marker.points()[0].pos().x(),
                                                   cells.b[cells.ib[-1], 0])
                    self.report["cases"].append(dict(name="Final pair table sorting and bidirectional selection", ok=True))
                else:
                    assert "not run" in w.aligner.view.summary.text()
                assert w.panels["exvivo"].plane.value() == shown["plane"]
                across = w.aligner.across
                assert across.planes == sorted(req["planes"])
                for field in ("scale", "theta", "tx", "ty", "flip", "final_verify", "sp_n_final"):
                    expected = []
                    for plane in across.planes:
                        rec = w.aligner.records[plane]
                        value = rec.get(field) if rec["ok"] else None
                        if field == "sp_n_final" and rec.get("sp_status") != "done":
                            value = None
                        expected.append(float(value) if value is not None else np.nan)
                    np.testing.assert_allclose(across.values(field), expected, equal_nan=True)
                assert across.selected_plane == shown["plane"]
                assert across.pages.currentIndex() == 0
                self.report["runs"].append(dict(mode="cpu" if self.stage == 3 else "auto",
                    worker_source=str(source), records=records, summary=w.aligner.last_run,
                    run_seconds=run_seconds, reviewed_plane=shown["plane"],
                    pipeline=w.pipeline_flow.last_result if req.get("pipeline") else None))
                self.report["cases"].append(dict(name=f"alignment run {self.stage - 2}", ok=True))
                if self.stage == 3:
                    w.aligner.panel.gpu.setChecked(True)
                    self.run_analysis()
                else:
                    w.show_settings_page(w.aligner.soma_panel if req.get("somaprint") else w.aligner.panel)
                    # Allow deferred Qt plot/layout resizes before the screenshot.
            elif self.stage == 5:
                if req.get("somaprint"):
                    self.check_cell_clear()
                    self.check_display_tools()
                    w.tabs.setCurrentWidget(w.aligner.view)
                    for _ in range(5):
                        self.app.processEvents()
                    alignment_view = w.aligner.view
                    for item, source in zip(alignment_view.single_items,
                                            (alignment_view.in_item, alignment_view.ex_item)):
                        np.testing.assert_array_equal(item.image, source.image)
                        assert item.transform() == source.transform()
                    assert w.run_action.text() == "Run"
                    assert w.run_button.defaultAction() is w.run_action
                    comparison_path = self.manifest.with_suffix(".comparison.png")
                    assert w.grab().save(str(comparison_path))
                    self.report["comparison_screenshot"] = str(comparison_path)
                    self.report["cases"].append(dict(name="Run action and separate aligned image panels", ok=True))
                    w.tabs.setCurrentWidget(w.aligner.cells)
                    detail_path = self.manifest.with_suffix(".details.png")
                    assert w.grab().save(str(detail_path))
                    self.report["details_screenshot"] = str(detail_path)
                    w.tabs.setCurrentWidget(w.aligner.cells)
                    w.aligner.cells.detail_tabs.setCurrentWidget(w.aligner.cells.pair_details)
                    from PyQt6.QtTest import QTest
                    from PyQt6.QtCore import QPoint
                    bar = w.result_navigations[2]
                    w.tabs.setCurrentWidget(w.aligner.cells.statistics)
                    self.app.processEvents()
                    old_plane = bar.number.value()
                    # An even number of planes puts the exact halfway click on a rounding boundary.
                    mid = len(bar.planes) // 2
                    middle_x = round((bar.slider.width() - 1) * mid / max(1, len(bar.planes) - 1))
                    for x, expected in ((1, bar.planes[0]), (bar.slider.width() - 2, bar.planes[-1]),
                                        (middle_x, bar.planes[mid])):
                        QTest.mouseClick(bar.slider, Qt.MouseButton.LeftButton,
                                         pos=QPoint(x, bar.slider.height() // 2))
                        assert all(n.number.value() == expected for n in w.result_navigations)
                        assert w.viewers["exvivo"].plane.value() == expected
                    bar.number.setValue(old_plane)
                    w.tabs.setCurrentWidget(w.aligner.cells)
                    self.report["cases"].append(dict(name="Native pointer jumps and local plane synchronization", ok=True))
                    self.timer.start(30)
                else:
                    self.finish()
                    return
            elif self.stage == 6:
                pairs_path = self.manifest.with_suffix(".pairs.png")
                assert w.grab().save(str(pairs_path))
                self.report["pairs_screenshot"] = str(pairs_path)
                # Native small-window regression, also exercised in the frozen EXE.
                from PyQt6.QtCore import QRect
                original_size = w.size()
                w.resize(960, 640)
                for _ in range(5):
                    self.app.processEvents()
                cells = w.aligner.cells
                def visible_rect(widget):
                    rect = widget.rect()
                    return QRect(widget.mapToGlobal(rect.topLeft()), rect.size())
                plot, detail = visible_rect(cells.plot_scroll.viewport()), visible_rect(cells.detail_tabs)
                assert not detail.isEmpty()
                assert cells.pair_details.isVisible()
                assert not cells.plot_scroll.isVisible()
                assert cells.plot_scroll.viewport().isAncestorOf(cells.canvas)
                narrow_path = self.manifest.with_suffix(".narrow.png")
                assert w.grab().save(str(narrow_path))
                self.report["narrow_screenshot"] = str(narrow_path)
                self.report["cases"].append(dict(name="Narrow window pair details and plot switch without overlap", ok=True))
                for name, view, scroll, target in (
                        ("across", w.aligner.across, w.aligner.across.transform_scroll,
                         w.aligner.across.transform_canvas),
                        ("alignment", w.aligner.view, w.aligner.view.plot_scroll,
                         w.aligner.view.opacity)):
                    w.tabs.setCurrentWidget(view)
                    w.resize(920, 600)
                    for _ in range(5):
                        self.app.processEvents()
                    scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
                    self.app.processEvents()
                    bottom = target.mapTo(scroll.viewport(), target.rect().bottomLeft())
                    assert 0 <= bottom.y() < scroll.viewport().height()
                    assert not visible_rect(scroll.viewport()).intersects(visible_rect(w.aligner.view.results_widget))
                    if name == "alignment":
                        assert not visible_rect(view.canvas).intersects(visible_rect(view.opacity))
                    image = self.manifest.with_suffix(f".{name}-compact.png")
                    assert w.grab().save(str(image))
                    self.report[f"{name}_compact_screenshot"] = str(image)
                    scroll.verticalScrollBar().setValue(0)
                self.report["cases"].append(dict(name="Compact alignment controls and Flip plot remain reachable", ok=True))
                cells.detail_tabs.setCurrentWidget(cells.plot_scroll)
                for index, bar in enumerate(w.result_navigations, 1):
                    w.tabs.setCurrentIndex(index)
                    for _ in range(5):
                        self.app.processEvents()
                    assert bar.slider.width() >= 150, (index, bar.slider.width())
                    assert bar.slider.visibleRegion().boundingRect().width() == bar.slider.width()
                for plane, record in w.aligner.records.items():
                    if not record["ok"]:
                        item = w.aligner.view.table.item(w.aligner.view.rows[plane], 11)
                        assert item.text() == "not aligned" and "Not assessed" in item.toolTip()
                        plane_item = w.aligner.view.table.item(w.aligner.view.rows[plane], 0)
                        assert not plane_item.icon().isNull()
                        assert record.get("execution_status", "Failed") in plane_item.toolTip()
                self.report["cases"].append(dict(name="Compact sliders retain usable travel and failed rows show execution state", ok=True))
                w.tabs.setCurrentWidget(cells)
                w.resize(original_size)
                self.app.processEvents()
                cells.detail_tabs.setCurrentWidget(cells.plot_scroll)
                cells_path = self.manifest.with_suffix(".cells.png")
                assert w.grab().save(str(cells_path))
                self.report["cells_screenshot"] = str(cells_path)
                self.check_result_review()
                w.tabs.setCurrentWidget(w.aligner.across)
                w.aligner.across.fit()
            elif self.stage == 7:
                across_path = self.manifest.with_suffix(".across.png")
                assert w.grab().save(str(across_path))
                self.report["across_screenshot"] = str(across_path)
                w.aligner.across.pages.setCurrentIndex(1)
            elif self.stage == 8:
                count_path = self.manifest.with_suffix(".counts.png")
                assert w.grab().save(str(count_path))
                self.report["counts_screenshot"] = str(count_path)
                if req.get("export") and not self.check_export():
                    return
                if req.get("export"):
                    self.check_figures()
                if not req.get("audit_fixes"):
                    self.finish()
                    return
                panel = w.panels["exvivo"]
                panel.range_end.setValue(2)
                panel.range_start.setValue(2)
                self.run_analysis()
            elif self.stage == 9:
                result = w.pipeline_flow.last_result
                assert result["error"] and result["analysis"]["completed"] == 0
                assert result["analysis"]["failed"] == 1
                assert w.pipeline_progress.format().startswith("Failed")
                assert not w.aligner.records[2]["ok"] and w.aligner.records[2]["error"]
                self.report["cases"].append(dict(name="all failed is overall failure", ok=True))
                panel = w.panels["exvivo"]
                panel.range_start.setValue(1)
                panel.range_end.setValue(3)
                self.audit_weights = self.manifest.parent / "audit-model.pt"
                self.audit_weights.write_bytes(b"weights-A")
                w.seg_panel.recipes["invivo"][0].setText(str(self.audit_weights))
                rec = w.segment_results["invivo", 1]
                rec["signature"] = w.seg_panel.signature("invivo")
                self.audit_old_identity = rec["signature"][-1]
                before = self.audit_weights.stat()
                self.audit_weights.write_bytes(b"weights-B")
                os.utime(self.audit_weights, ns=(before.st_atime_ns, before.st_mtime_ns))
                after = self.audit_weights.stat()
                assert all(getattr(before, k) == getattr(after, k) for k in
                           ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns"))
                assert w.seg_panel.signature("invivo") == rec["signature"]
                w.aligner.start(analysis=True)
            elif self.stage == 10:
                assert "settings changed" in w.aligner.panel.message.text()
                assert w.segment_results["invivo", 1]["signature"][-1] == self.audit_old_identity
                self.report["cases"].append(dict(name="manual analysis rejects replaced model masks", ok=True))
                self.run_analysis()
            elif self.stage == 11:
                result = w.pipeline_flow.last_result
                assert not result["error"], result
                assert result["reused"] == 3
                assert result["segmentation"]["completed"] == 1
                rec = w.segment_results["invivo", 1]
                assert rec["signature"][-1] == rec["model_identity"] != self.audit_old_identity
                assert result["analysis"]["sp_completed"] == 2
                assert w.pipeline_progress.format().startswith("Completed ·")
                self.report["cases"].append(dict(name="pipeline resegments replaced model", ok=True))
                self.finish()
                return
            self.stage += 1
        except Exception:
            self.finish(traceback.format_exc())


    def check_result_review(self):
        if not self.request.get("truth"):
            return  # Fixed supported/failed expectations belong to the synthetic fixture only.
        from .result_labels import display_assessment
        w, ctrl = self.window, self.window.aligner
        cells = ctrl.cells
        original = deepcopy(ctrl.records)
        original_plane = w.viewers["exvivo"].plane.value()
        good = next(p for p, r in ctrl.records.items() if r.get("sp_status") == "done")
        ctrl.show_plane(good)
        label = display_assessment(ctrl.records[good])
        assert label == "supported"
        for header in (ctrl.view.result_header, cells.result_header,
                       cells.statistics_header, ctrl.across.result_header):
            assert f"Viewing plane {good} · {label} · SomaPrint completed" in header.plain_text
        assert ctrl.records[good]["assessment"] == "correct"
        ctrl.view.plane_details_button.setChecked(True)
        ctrl.view.show_details(good)
        for _ in range(5):
            self.app.processEvents()
        image = self.manifest.with_suffix(".plane-details.png")
        assert w.grab().save(str(image))
        self.report["plane_details_screenshot"] = str(image)
        ctrl.view.plane_details_button.setChecked(False)
        w.tabs.setCurrentWidget(cells.statistics)
        assert cells.statistics_tabs.currentIndex() == 0
        for _ in range(5):
            self.app.processEvents()
        image = self.manifest.with_suffix(".statistics.png")
        assert w.grab().save(str(image))
        self.report["statistics_screenshot"] = str(image)
        assert "Last iteration" in cells.statistics_header.plain_text
        assert "Final pairs:" in cells.statistics_header.plain_text
        assert "not the final-pair cutoff" in cells.distribution.note.text()
        old_size = w.size()
        w.resize(960, 640)
        for _ in range(5):
            self.app.processEvents()
        assert cells.distribution.plot.height() >= 240
        image = self.manifest.with_suffix(".statistics-compact.png")
        assert w.grab().save(str(image))
        self.report["statistics_compact_screenshot"] = str(image)
        w.resize(old_size)
        cells.statistics_tabs.setCurrentIndex(1)
        assert not cells.stats.isVisible()
        cells.iteration_details.click()
        assert cells.stats.isVisible()
        for _ in range(5):
            self.app.processEvents()
        image = self.manifest.with_suffix(".iterations.png")
        assert w.grab().save(str(image))
        self.report["iterations_screenshot"] = str(image)
        cells.iteration_details.click()
        cells.statistics_tabs.setCurrentIndex(0)
        failed = next(p for p, r in ctrl.records.items() if not r["ok"])
        ctrl.show_plane(failed)
        w.results_action.setChecked(False)
        cells.statistics_header.reason_button.click()
        assert w.results_action.isChecked() and ctrl.view.plane_details_button.isChecked()
        assert ctrl.view.plane_details.item(0, 0).text() == "Reason"
        for _ in range(5):
            self.app.processEvents()
        image = self.manifest.with_suffix(".reason.png")
        assert ctrl.view.plane_details.horizontalScrollBar().maximum() == 0
        assert ctrl.view.plane_details.rowHeight(0) > ctrl.view.plane_details.fontMetrics().height()
        assert w.grab().save(str(image))
        self.report["reason_screenshot"] = str(image)
        assert ctrl.records == original
        ctrl.view.plane_details_button.setChecked(False)
        ctrl.show_plane(original_plane)
        self.report["cases"].append(dict(name="Consistent display labels, raw records, reason entry and Statistics tabs", ok=True))

    def check_export(self):
        w = self.window
        if not hasattr(self, "export_dialog"):
            assert w.export_action.isEnabled()
            self.export_payload = w.aligner.export_payload
            assert self.export_payload["ranking_complete"]
            from .result_labels import RANKING_POLICY, display_rank_order
            assert self.export_payload["ranking_policy"] == RANKING_POLICY
            order = display_rank_order(w.aligner.records.values())
            assert self.export_payload["completion"]["ranking"] == order
            assert w.aligner.view.ranks == {p: i + 1 for i, p in enumerate(order)}
            # Export must retain the preceding run when current UI values differ.
            self.export_original_scale = self.export_payload["submitted_config"]["lock_scale"]
            w.aligner.panel.lock_scale.setValue(self.export_original_scale + .1)
            assert "Settings or inputs changed" in w.run_status.status_label.text()
            shot = self.manifest.with_suffix(".previous-run.png")
            assert w.grab().save(str(shot))
            self.report["previous_run_screenshot"] = str(shot)
            dialog = self.export_dialog = ExportDialog(self.export_payload, w.seg_panel.settings, w)
            dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
            dialog.folder.setText(str(self.manifest.parent / "导出 results"))
            dialog.name.setText("验收 export")
            dialog.show()
            return False
        dialog = self.export_dialog
        if not hasattr(self, "export_clicked"):
            image = self.manifest.with_suffix(".export.png")
            assert dialog.grab().save(str(image))
            self.report["export_screenshot"] = str(image)
            self.export_clicked = True
            dialog.export.click()
            return False
        if dialog.running:
            return False
        assert not dialog.writer and len(dialog.saved_paths) == 3, dialog.message.text()
        if not hasattr(self, "export_layout_ready"):
            self.export_layout_ready = True
            return False  # Let the saved-path layout resize before capturing it.
        assert dialog.message.height() >= dialog.message.heightForWidth(dialog.message.width())
        csv_path, pair_path, json_path = dialog.saved_paths
        with pair_path.open(encoding="utf-8-sig", newline="") as stream:
            final_pairs = list(csv.DictReader(stream))
        expected_pairs = (
            (r["plane"], i, a + 1, b + 1)
            for r in self.export_payload["planes"] if r.get("sp_status") == "done"
            for i, (a, b) in enumerate(zip(r["soma"]["id1"], r["soma"]["id2"], strict=True), 1)
        )
        for pair, expected in zip(final_pairs, expected_pairs, strict=True):
            assert pair["pair_type"] == "final" and pair["candidate_iteration"] == ""
            assert tuple(int(pair[key]) for key in
                         ("exvivo_plane", "pair", "invivo_cell_id", "exvivo_cell_id")) == expected
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        assert payload == self.export_payload
        assert payload["method"]["id"] == "trufact-automated-prealignment-1"
        if not self.request.get("truth"):
            assert payload["method"]["registration_defaults"]
        for plane in payload["planes"]:
            if plane["ok"]:
                assert plane["final_transform"]["t"] == plane["t"]
                assert plane["coarse_transform"]["s"] > 0
                search = plane["search"]
                assert search["clustered"] == search["scored"]
                assert all(n <= 20 for n in search["verified"].values())
        self.report["cases"].append(dict(name="Selected/refined pose and search coverage in JSON", ok=True))
        if self.request.get("import_masks"):
            provided = [m for m in payload["masks"] if m["source"] == "masks"]
            assert len(provided) == 1 + len(self.request["import_files"])
            assert all(m["mask_file"] and m["mask_sha256"] and m["model_identity"] is None for m in provided)
        assert payload["submitted_config"]["lock_scale"] == self.export_original_scale
        assert len(payload["planes"]) == len(self.request["planes"])
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row, record in zip(rows, payload["planes"], strict=True):
            assert int(row["plane"]) == record["plane"]
            if record["ok"]:
                for key in ("tx", "ty", "scale", "theta", "final_verify"):
                    assert float(row[key]) == record[key]
                if record.get("sp_status") == "done":
                    assert int(row["sp_n_final"]) == len(record["soma"]["id1"]) == record["sp_n_final"]
                else:
                    assert row["sp_n_final"] == "" and record.get("sp_n_final") is None
                    assert not record.get("soma", {}).get("id1")
            else:
                assert row["tx"] == row["sp_n_final"] == "" and row["error"]
        assert Path(w.seg_panel.settings.value("export/last_folder")) == json_path.parent
        saved_image = self.manifest.with_suffix(".export-saved.png")
        assert dialog.grab().save(str(saved_image))
        self.report["export_saved_screenshot"] = str(saved_image)
        self.report["exports"] = list(map(str, dialog.saved_paths))
        self.report["cases"].append(dict(name="CSV/JSON export with original parameters and all planes", ok=True))
        dialog.close()
        return True


    def check_figures(self):
        from PyQt6.QtGui import QImage
        from .figure_export import write_png
        w = self.window
        paths = []
        for kind, tab, subpage in (("alignment", 1, None), ("cells", 2, None),
                                  ("scores", 3, None), ("iterations", 3, None),
                                  ("across", 4, 0), ("across", 4, 1)):
            w.tabs.setCurrentIndex(tab)
            if subpage is not None:
                w.aligner.across.pages.setCurrentIndex(subpage)
            for _ in range(4):
                self.app.processEvents()
            image, filename = w.figures.capture(kind)
            path = self.manifest.parent / filename
            write_png(image, path)
            loaded = QImage(str(path))
            # The full cell map follows the native ex-vivo pixel grid as well.
            width = w.aligner.view.ex_item.image.shape[1] if kind in ("alignment", "cells") else 1600
            assert not loaded.isNull() and loaded.width() == width
            assert loaded.text("Title") == image.text("Title")
            paths.append(str(path))
        self.report["figure_exports"] = paths
        self.report["cases"].append(dict(name="Six PNG figures from displayed plots with plane labels", ok=True))

    @staticmethod
    def check_imported_preview(w, role, plane, path):
        """Compare stored labels to the supplied NPY and the preview to retained regions."""
        record = w.segment_results[role, plane]
        assert record["source"] == "masks" and record["mask_file"]
        original = np.load(path, allow_pickle=False)
        np.testing.assert_array_equal(record["masks"], original)
        lower, upper = w.seg_panel.area_range(role)
        ids, areas = np.unique(original, return_counts=True)
        rejected = [label for label, area in zip(ids, areas, strict=True)
                    if label and (area < lower or (upper is not None and area > upper))]
        detected = int(np.count_nonzero(ids))
        w.set_plane(role, plane)
        viewer = w.viewers[role]
        assert viewer.mask_counts == (detected, detected - len(rejected))
        if rejected:
            original[np.isin(original, rejected)] = 0
        np.testing.assert_array_equal(viewer._mask, original)

    def check_imports(self):
        w, req = self.window, self.request
        if req.get("assign_masks"):
            if not self.check_assignment_editor():
                return False
            if not hasattr(self, "import_stage"):
                self.import_stage = 2
        if not hasattr(self, "import_stage"):
            self.import_stage = 0
        if self.import_stage == 0:
            assert w.mask_inputs.import_files("invivo", [req["in_mask"]], "current")
        elif self.import_stage == 1:
            assert w.segment_results["invivo", 1]["source"] == "masks", w.mask_inputs.panels["invivo"].message.text()
            assert w.mask_inputs.import_files("exvivo", req["import_files"], "stack")
        elif self.import_stage == 2:
            expected = req["planes"][-1:] if req.get("partial_masks") else req["planes"]
            self.check_imported_preview(w, "invivo", 1, req["in_mask"])
            for plane, path in zip(expected, req["import_files"], strict=True):
                self.check_imported_preview(w, "exvivo", plane, path)
            w.set_plane("exvivo", expected[0])
            w.tabs.setCurrentIndex(0)
            w.settings_tabs.setCurrentIndex(0)
            # No model file exists; imported masks must not depend on it.
            w.seg_panel.recipes["invivo"][0].setText(str(self.manifest.parent / "missing-model.pt"))
            if not req.get("partial_masks"):
                w.seg_panel.recipes["exvivo"][0].setText(str(self.manifest.parent / "missing-model.pt"))
        else:
            image = self.manifest.with_suffix(".masks.png")
            assert w.grab().save(str(image))
            self.report["mask_screenshot"] = str(image)
            self.report["cases"].append(dict(name="Mask import, mapping and preview", ok=True))
            return True
        self.import_stage += 1
        return False


    def check_assignment_editor(self):
        from .mask_editor import choice_index
        w, req = self.window, self.request
        if getattr(self, "assignments_done", False):
            return True
        stage = getattr(self, "assignment_stage", 0)
        dialog = w.mask_inputs.editor
        if dialog is not None and (dialog.reading or dialog.timer.isActive()):
            return False
        if stage == 0:
            assert w.mask_inputs.open_editor("invivo", [req["in_mask"]])
        elif stage == 1:
            assert dialog.preview._mask is not None
            assert not w.segment_results
            dialog.apply()
        elif stage == 2:
            assert dialog is None and w.segment_results["invivo", 1]["source"] == "masks"
            assert w.mask_inputs.open_editor("exvivo", req["import_files"])
        elif stage == 3:
            expected = req["planes"][-1:] if req.get("partial_masks") else req["planes"]
            for plane, path in zip(expected, req["import_files"], strict=True):
                key = (str(Path(path).resolve()), 1)
                combo = dialog.table.cellWidget(plane - 1, 1)
                combo.setCurrentIndex(choice_index(combo, key))
                assert dialog.choices[plane] == key
            assert all(role != "exvivo" for role, _ in w.segment_results)
        elif stage == 4:
            assert dialog.preview._mask is not None
            image = self.manifest.with_suffix(".assignments.png")
            assert dialog.grab().save(str(image))
            self.report["assignments_screenshot"] = str(image)
            dialog.apply()
        else:
            assert dialog is None
            self.report["cases"].append(dict(name="Batch catalog, manual assignments, preview and Apply", ok=True))
            self.assignments_done = True
            return True
        self.assignment_stage = stage + 1
        return False

    def check_size_controls(self):
        """Exercise actual packaged controls and filtered pixels, preserving run inputs."""
        from PyQt6.QtWidgets import QApplication
        w = self.window
        for role in ("invivo", "exvivo"):
            panel = w.seg_panel
            specify = panel.diameter_checks[role]
            assert not specify.isChecked() and panel.params(role).diameter is None
            assert not panel.recipes[role][1].isEnabled()
            specify.setChecked(True)
            assert panel.params(role).diameter == 19
            # Return to the native-scale run recipe before checking the shared
            # cache or showing a supplied mask with the original signature.
            specify.setChecked(False)
            assert panel.params(role).diameter is None
            plane = w.panels[role].plane.value()
            record = w.segment_results.get((role, plane))
            if record is None:
                continue
            masks = record["masks"].copy()
            labels, counts = np.unique(masks, return_counts=True)
            lo, hi, unlimited = panel.area_controls[role]
            original = panel.area_range(role)
            lo.setValue(int(counts[labels > 0].max(initial=0)) + 1)
            assert not w.viewers[role]._mask.any()
            assert w.viewers[role].mask_counts[1] == 0
            lo.setValue(0)
            unlimited.setChecked(True)
            np.testing.assert_array_equal(w.viewers[role]._mask, masks)
            lo.setValue(original[0])
            hi.setValue(original[1])
            unlimited.setChecked(False)
            np.testing.assert_array_equal(record["masks"], masks)
        w.tabs.setCurrentIndex(0)
        w.show_settings_page(w.seg_panel)
        QApplication.processEvents()
        path = self.manifest.with_suffix(".size-controls.png")
        assert w.grab().save(str(path))
        self.report["size_controls_screenshot"] = str(path)
        self.report["cases"].append(dict(name="Diameter mode and reversible area-filtered mask previews", ok=True))

    @staticmethod
    def check_plane_pairs(cells, record):
        """Candidates remain inspectable on unfinished planes but never count as final matches."""
        soma = record.get("soma", {})
        if record["ok"] and record.get("sp_status") == "done":
            count = record["sp_n_final"]
            prefix = ""
            assert cells._pair_kind == "final"
            assert f"{count} final pairs" in cells.caption_text
        else:
            assert record.get("sp_n_final") is None and not soma.get("id1") and not soma.get("id2")
            count = len(soma.get("candidate_id1") or [])
            if not count:
                assert cells._pair_kind is None
                assert not cells.matched_ex.isVisible()
                assert len(cells.matched_ex.points()) == cells.pair_details.table.rowCount() == 0
                return
            prefix = "candidate_"
            assert cells._pair_kind == "candidate"
            assert f"{count} candidate pairs from iteration {soma['candidate_iteration']}" in cells.caption_text
        assert len(cells.matched_ex.points()) == cells.pair_details.table.rowCount() == count
        assert len(soma[prefix + "pairs"]) == count
        np.testing.assert_array_equal(cells.ia, soma[prefix + "id1"])
        np.testing.assert_array_equal(cells.ib, soma[prefix + "id2"])

    def check_cell_clear(self):
        """Check real viewport paint events, not grab()-forced full rendering."""
        from PyQt6.QtCore import QObject, QEvent
        from PyQt6.QtTest import QTest
        class Watch(QObject):
            def __init__(self):
                super().__init__()
                self.regions = []
            def eventFilter(self, obj, event):
                if event.type() == QEvent.Type.Paint:
                    self.regions.append(event.region())
                return False
        self.timer.stop()
        cells = self.window.aligner.cells
        original = cells.record
        self.window.tabs.setCurrentWidget(cells)
        cells.detail_tabs.setCurrentWidget(cells.plot_scroll)
        QTest.qWait(100)
        cells.canvas.grab()
        viewport = cells.canvas.viewport()
        watch = Watch()
        viewport.installEventFilter(watch)
        try:
            cells.show_record(dict(plane=999, ok=True, sp_status="failed", assessment="uncertain",
                                   sp_reason="Test final statistics failed", soma={}), cells._shape_key)
            QTest.qWait(100)
            assert any(region.contains(viewport.rect()) for region in watch.regions)
            assert not cells.unmatched_ex.isVisible() and not cells.matched_ex.isVisible()
            assert not cells.pair.isEnabled() and not cells.save_png.isEnabled()
            self.report["cases"].append(dict(name="Failed SomaPrint plane repaints full old point-cloud extent", ok=True))
        finally:
            viewport.removeEventFilter(watch)
            if original is not None:
                cells.show_record(original, cells._shape_key)

    def check_display_tools(self):
        w = self.window
        payload = deepcopy(w.aligner.export_payload)
        config = w.aligner.settings(True)
        sidebar = w.settings_action.isChecked()
        w.settings_action.setChecked(False)
        for page, viewer in (("images", w.viewers["exvivo"]),
                             ("alignment", w.aligner.view), ("cells", w.aligner.cells)):
            w.tabs.setCurrentWidget(w.image_scroll if page == "images" else viewer)
            if page == "cells":
                viewer.detail_tabs.setCurrentWidget(viewer.plot_scroll)
            for _ in range(5):
                self.app.processEvents()
            plot_view = viewer.canvas.getViewBox() if page == "cells" else viewer.view
            before_size = plot_view.size()
            viewer.display.toggle.setChecked(True)
            for _ in range(5):
                self.app.processEvents()
            view = viewer.canvas.getViewBox() if page == "cells" else viewer.view
            assert view.size() == before_size
            assert w._display_dialog.isVisible() and not w._display_dialog.isModal()
            bounds = np.asarray(view.viewRange())
            if page == "images":
                pixels = viewer.image.image.copy()
                viewer.contrast.setValue(180)
                viewer.mask_opacity.setValue(55)
                viewer.masks_on.setChecked(True)
                np.testing.assert_array_equal(viewer.image.image, pixels)
            elif page == "alignment":
                self.check_preview_navigation()
                other = viewer.ex_item.getLevels().copy()
                viewer.contrasts[0].setValue(180)
                np.testing.assert_allclose(viewer.ex_item.getLevels(), other)
                np.testing.assert_allclose(viewer.in_item.getLevels(), viewer.single_items[0].getLevels())
                viewer.contrasts[1].setValue(80)
            else:
                viewer.point_size.setValue(10)
                viewer.unmatched_intensity.setValue(15)
                # By default the size follows the zoom within the slider's range, scaled by its value.
                low, high = viewer.point_size.minimum(), viewer.point_size.maximum()
                assert low * 10 / 7 - .5 <= viewer.matched_ex.opts["size"] <= high * 10 / 7 + .5
                viewer.adapt_size.setChecked(False)  # exactly the chosen size
                assert viewer.matched_ex.opts["size"] == 10
                viewer.adapt_size.setChecked(True)
            np.testing.assert_allclose(view.viewRange(), bounds)
            for _ in range(3):
                self.app.processEvents()
            shot = self.manifest.with_suffix(f".display-{page}.png")
            assert w.grab().save(str(shot))
            self.report[f"display_{page}_screenshot"] = str(shot)
            inspector = self.manifest.with_suffix(f".inspector-{page}.png")
            assert w._display_dialog.grab().save(str(inspector))
            self.report[f"inspector_{page}_screenshot"] = str(inspector)
            if page == "images":
                viewer.contrast.setValue(100)
                viewer.mask_opacity_auto.click()
                assert viewer.mask_opacity.value() == 26
                viewer.masks_on.setChecked(False)
            elif page == "alignment":
                for slider in viewer.contrasts:
                    slider.setValue(100)
            else:
                viewer.point_size.setValue(7)
                viewer.unmatched_intensity.setValue(29)
            viewer.display.toggle.setChecked(False)
        w.settings_action.setChecked(sidebar)
        assert w.aligner.settings(True) == config
        assert w.aligner.export_payload == payload
        self.report["cases"].append(dict(name="Local display controls preserve pixels, views and analysis snapshot", ok=True))

    def check_preview_navigation(self):
        view = self.window.aligner.view
        initial = np.asarray(view.view.viewRange())
        viewport = view.canvas.viewport()
        for preview in view.single_views:
            rect = preview.sceneBoundingRect()
            point = view.canvas.mapFromScene(rect.center() + QPointF(rect.width()*.1, 0))
            anchor = preview.mapSceneToView(view.canvas.mapToScene(point))
            event = QWheelEvent(QPointF(point), QPointF(viewport.mapToGlobal(point)),
                QPoint(), QPoint(0, 120), Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                Qt.ScrollPhase.NoScrollPhase, False)
            QApplication.sendEvent(viewport, event)
            self.app.processEvents()
            actual = preview.mapSceneToView(view.canvas.mapToScene(point))
            np.testing.assert_allclose([actual.x(), actual.y()], [anchor.x(), anchor.y()], atol=1e-6)
            zoomed = np.asarray(view.view.viewRange())
            assert np.all(np.diff(zoomed, axis=1) < np.diff(initial, axis=1))
            for kind, pos, button, buttons in (
                (QEvent.Type.MouseMove, point, Qt.MouseButton.NoButton, Qt.MouseButton.NoButton),
                (QEvent.Type.MouseButtonPress, point, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton),
                (QEvent.Type.MouseMove, point + QPoint(16, 12), Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton),
                (QEvent.Type.MouseButtonRelease, point + QPoint(16, 12), Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton)):
                QApplication.sendEvent(viewport, QMouseEvent(kind, QPointF(pos), QPointF(viewport.mapToGlobal(pos)),
                    button, buttons, Qt.KeyboardModifier.NoModifier))
                self.app.processEvents()
                time.sleep(.03)  # Respect the scene's native mouse-move rate limit.
            self.app.processEvents()
            moved = np.asarray(view.view.viewRange())
            assert not np.allclose(moved, zoomed)
            np.testing.assert_allclose(np.diff(moved, axis=1), np.diff(zoomed, axis=1), atol=1e-6)
            for other in view.single_views:
                np.testing.assert_allclose(other.state["targetRange"], moved, atol=1e-6)
            view.view.setRange(xRange=initial[0], yRange=initial[1], padding=0)
        self.report["cases"].append(dict(name="Both grayscale previews support anchored zoom and synchronized pan", ok=True))
