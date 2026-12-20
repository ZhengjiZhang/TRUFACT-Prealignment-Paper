"""Opt-in source/EXE acceptance through the actual Qt segmentation controls."""
import hashlib
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QGroupBox

from ._smoke import SmokeCheck
from .seg_process import worker_entry
from trufact_alignment.seg_cache import SegCache


class SegmentationCheck(SmokeCheck):
    def __init__(self, app, window, manifest):
        super().__init__(app, window, manifest)
        self.actions = iter(self.request["actions"])
        self.pending = None
        self.window.seg_panel.settings = QSettings(str(manifest.with_suffix(".ini")), QSettings.Format.IniFormat)
        self.window.seg_panel.python.setText(self.request["python"])
        self.window.segmenter.cache = SegCache(manifest.parent / "segmentation-cache")
        self.window.settings_tabs.setCurrentIndex(1)

    def tick(self):
        try:
            if time.monotonic() - self.started > self.request.get("timeout", 600):
                self.window.segmenter.stop()
                raise TimeoutError("Segmentation acceptance timed out.")
            if self.window.busy:
                return
            if self.pending:
                action = self.pending
                kind = action["action"]
                item = {"name": action["name"], "ok": True}
                if kind == "probe":
                    assert hasattr(self.window, "cellpose_environment"), self.window.seg_panel.environment_info.text()
                    self.report["environment_probe"] = self.window.cellpose_environment
                elif kind == "load":
                    loaded = self.window.loaded[action["role"]]
                    paths = action["path"] if isinstance(action["path"], list) else [action["path"]]
                    assert loaded.sources == tuple(Path(p).resolve() for p in paths)
                elif kind == "settings":
                    role = action["role"]
                    panel = self.window.seg_panel
                    params = panel.params(role)
                    assert params.normalize_dict["percentile"] == action["percentiles"]
                    assert params.normalize_dict["tile_norm_blocksize"] == action["window_px"]
                    if action.get("capture"):
                        group = panel.buttons[role].parentWidget()
                        assert isinstance(group, QGroupBox)
                        assert group.grab().save(str(self.manifest.with_suffix(f".{role}-settings.png")))
                        assert self.window.grab().save(str(self.manifest.with_suffix(".workspace.png")))
                elif kind == "batch":
                    batch = self.window.last_batch
                    assert batch["completed"] == action["count"], batch
                    assert batch["failed"] == 0 and "error" not in batch, batch
                    assert batch["model_loads"] == action["model_loads"], batch
                    assert self.window.segmenter.process.state().name == "NotRunning"
                    records = []
                    for row, job in enumerate(self.window.batch_rows):
                        role, plane = job["role"], job["plane"]
                        record = self.window.segment_results[role, plane]
                        assert record["source"] == action["source"]
                        if action["source"] != "cache":
                            assert str(record["device"]).startswith("cuda" if action["gpu"] else "cpu")
                        if getattr(sys, "frozen", False):
                            assert Path(record["worker_source"]).resolve().is_relative_to(worker_entry().parent.resolve())
                        self.window._show_batch_plane(row)
                        viewer = self.window.viewers[role]
                        viewer.masks_on.setChecked(True)
                        assert viewer.mask_item.image.shape[:2] == record["masks"].shape
                        assert hashlib.sha256(viewer.image.image.tobytes()).hexdigest() == self.batch_before[role, plane]
                        records.append(dict(role=role, plane=plane, cells=record["count"],
                            source=record["source"], device=record["device"],
                            mask_sha256=hashlib.sha256(record["masks"].tobytes()).hexdigest()))
                    assert self.window.seg_panel.batch_progress.value() == action["count"]
                    item.update(records=records, model_loads=batch["model_loads"])
                elif kind == "segment":
                    record = self.window.segment_results.get((action["role"], action.get("plane", 1)))
                    assert record is not None, self.window.seg_panel.messages[action["role"]].text()
                    assert record["source"] == action["source"], record
                    assert np.any(record["masks"] > 0), "No cells detected in the acceptance input."
                    if action["source"] != "cache":
                        expected = "cuda" if action["gpu"] else "cpu"
                        assert str(record["device"]).startswith(expected), record["device"]
                    if getattr(sys, "frozen", False):
                        assert Path(record["worker_source"]).resolve().is_relative_to(worker_entry().parent.resolve())
                    viewer = self.window.viewers[action["role"]]
                    viewer.masks_on.setChecked(True)
                    assert viewer.mask_item.image.shape[:2] == record["masks"].shape
                    assert hashlib.sha256(viewer.image.image.tobytes()).hexdigest() == self.before
                    item.update(source=record["source"], device=record["device"],
                                cells=int(np.count_nonzero(np.unique(record["masks"]) > 0)),
                                mask_sha256=hashlib.sha256(record["masks"].tobytes()).hexdigest(),
                                worker_source=record["worker_source"])
                self.report["cases"].append(item)
                self.pending = None
            action = next(self.actions, None)
            if action is None:
                self.finish()
                return
            if action.get("gpu") and not self.window.cellpose_environment["gpu_available"]:
                self.report["cases"].append({"name": action["name"], "skipped": "No CUDA GPU available"})
                return
            self.pending = action
            if action["action"] == "probe":
                self.window.seg_panel.check.click()
            elif action["action"] == "load":
                self.window.load_path(action["role"], action["path"])
            elif action["action"] == "settings":
                role = action["role"]
                panel = self.window.seg_panel
                panel.advanced_toggles[role].setChecked(True)
                low, high, local, window = panel.normalize_controls[role]
                low.setValue(action["percentiles"][0])
                high.setValue(action["percentiles"][1])
                local.setChecked(bool(action["window_px"]))
                if action["window_px"]:
                    window.setValue(action["window_px"])
                if action.get("capture"):
                    self.window.splitter.setSizes([398, self.window.width() - 398])
                    self.window.settings_pages[panel].ensureWidgetVisible(panel.buttons[role])
            elif action["action"] == "batch":
                self.window.seg_panel.gpu.setChecked(action["gpu"])
                self.window.seg_panel.use_cache.setChecked(True)
                self.window.panels["exvivo"].range_enabled.setChecked(False)
                self.window.set_plane("invivo", 1)
                self.batch_before = {(role, i + 1): hashlib.sha256(p.arr.tobytes()).hexdigest()
                                     for role, loaded in self.window.loaded.items()
                                     for i, p in enumerate(loaded.stack)}
                self.window.seg_panel.batch_button.click()
            else:
                role = action["role"]
                self.window.seg_panel.gpu.setChecked(action["gpu"])
                self.window.seg_panel.use_cache.setChecked(action.get("use_cache", True))
                self.window.set_plane(role, action.get("plane", 1))
                self.before = hashlib.sha256(self.window.viewers[role].image.image.tobytes()).hexdigest()
                self.window.seg_panel.buttons[role].click()
        except Exception:
            self.finish(traceback.format_exc())
