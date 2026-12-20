"""Opt-in packaged-app acceptance driver; no test framework is bundled."""
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

from PyQt6.QtCore import QPoint, QTimer
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QAbstractButton, QFileDialog


from .version import DISPLAY_NAME, VERSION


def loaded_windows_libraries():
    """Record native dependencies as well as Python module origins."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.EnumProcessModules.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.HMODULE),
                                         wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    kernel.GetModuleFileNameW.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    process = kernel.GetCurrentProcess()
    capacity = 256
    while True:
        modules = (wintypes.HMODULE * capacity)()
        needed = wintypes.DWORD()
        if not psapi.EnumProcessModules(process, modules, ctypes.sizeof(modules), ctypes.byref(needed)):
            raise ctypes.WinError(ctypes.get_last_error())
        if needed.value <= ctypes.sizeof(modules):
            break
        capacity = needed.value // ctypes.sizeof(wintypes.HMODULE)
    paths = []
    for module in modules[:needed.value // ctypes.sizeof(wintypes.HMODULE)]:
        buffer = ctypes.create_unicode_buffer(32768)
        if not kernel.GetModuleFileNameW(module, buffer, len(buffer)):
            raise ctypes.WinError(ctypes.get_last_error())
        paths.append(buffer.value)
    return paths


class SmokeCheck:
    def __init__(self, app, window, manifest):
        self.app, self.window, self.manifest = app, window, manifest
        self.request = json.loads(manifest.read_text(encoding="utf-8"))
        self.cases = iter(self.request["cases"])
        self.pending = None
        self.previous = None
        self.report = {"ok": False, "cases": [], "frozen": bool(getattr(sys, "frozen", False)),
                       "executable": sys.executable, "qt_platform": app.platformName()}
        self.timer = QTimer(window)
        self.timer.timeout.connect(self.tick)

    def start(self):
        self.started = time.monotonic()
        try:
            assert self.window.settings_action.isChecked()
            assert not self.window.results_action.isChecked()
            assert self.window.aligner.view.results_widget.isHidden()
            self.report["results_collapsed_at_startup"] = True
        except Exception:
            self.finish(traceback.format_exc())
            return
        self.timer.start(30)

    def verify_example_dialogs(self):
        expected = Path(self.request["example_directory"]).resolve()
        assert expected.is_dir(), expected
        self.report["initial_input_directories"] = {}
        for role, name in (("invivo", "getOpenFileName"), ("exvivo", "getOpenFileNames")):
            original = getattr(QFileDialog, name)
            calls = []
            def capture(parent, title, directory, filters):
                calls.append(title)
                assert Path(directory).resolve() == expected, directory
                self.report["initial_input_directories"][role] = directory
                return ([] if role == "exvivo" else ""), ""
            try:
                setattr(QFileDialog, name, capture)
                self.window.panels[role].open_button.click()
                hint = self.window.viewers[role].empty_hint
                assert hint.isVisible() and hint.isEnabled()
                self.app.processEvents()
                # Acceptance uses WA_DontShowOnScreen, so hit-test the viewport locally.
                assert self.window.viewers[role].canvas.viewport().childAt(QPoint(12, 12)) is hint
                hint.click()
                assert hint.isVisible(), "Cancelling must keep the canvas open action."
                assert len(calls) == 2, "Both the sidebar and empty canvas must open the picker."
            finally:
                setattr(QFileDialog, name, original)
        assert len(self.report["initial_input_directories"]) == 2
        self.report["empty_canvas_open_actions"] = True
        self.app.processEvents()
        self.window.grab().save(str(self.manifest.with_suffix(".empty-canvases.png")))

    def tick(self):
        try:
            if time.monotonic() - self.started > 120:
                raise TimeoutError("Preview acceptance check exceeded 120 seconds.")
            if self.window.busy:
                return
            # start() precedes show_saved_layout(); inspect widgets in the event loop.
            if self.request.get("example_directory") and not self.report.get("empty_canvas_open_actions"):
                self.verify_example_dialogs()
            if self.pending is not None:
                self.verify(self.pending)
            self.pending = next(self.cases, None)
            if self.pending is None:
                self.finish()
                return
            role = self.pending["role"]
            self.previous = self.window.loaded.get(role)
            self.window.load_path(role, self.pending["path"], self.pending.get("channel", 0))
        except Exception:
            self.finish(traceback.format_exc())

    def verify(self, case):
        role = case["role"]
        loaded = self.window.loaded.get(role)
        panel, viewer = self.window.panels[role], self.window.viewers[role]
        if case.get("error"):
            assert case["error"] in panel.message.text(), panel.message.text()
            assert loaded is self.previous
            if loaded is not None:
                assert viewer.filename.text() == loaded.path.name
        else:
            assert loaded is not None and loaded.path == Path(case["path"]).resolve(), panel.message.text()
            assert viewer.empty_hint.isHidden()
            assert len(loaded.stack) == case["planes"]
            assert loaded.channel_used == case["channel_used"]
            if case.get("grayscale"):
                assert not panel.channel.isEnabled()
                assert "Grayscale" in viewer.info.text()
                assert "unknown" not in panel.message.text().lower()
            for plane in case["checks"]:
                viewer.plane_slider.setValue(plane["number"])
                assert panel.plane.value() == plane["number"]
                array = viewer.image.image
                assert list(array.shape) == plane["shape"]
                assert hashlib.sha256(array.tobytes()).hexdigest() == plane["sha256"]
                viewer.contrast.setValue(200)
                viewer.color.setCurrentText("Green")
                assert hashlib.sha256(array.tobytes()).hexdigest() == plane["sha256"]
            viewer.contrast.setValue(100)
            viewer.color.setCurrentText("Auto")
            viewer.fit_button.click()
        self.report["cases"].append({"name": case["name"], "ok": True})

    def check_appearance(self):
        """Check the single shipped appearance in the live source/EXE session."""
        w = self.window
        tab = w.tabs.currentWidget()
        inputs = dict(w.loaded)
        masks = {key: result["masks"] for key, result in w.segment_results.items()}
        records = dict(w.aligner.records)
        payload = w.aligner.export_payload
        settings = w.aligner.settings(True)
        plane = w.panels["exvivo"].plane.value()
        assert w.styleSheet(), "The packaged appearance stylesheet was not applied."
        assert not any(button.text().replace("&", "") == "Appearance"
                       for button in w.findChildren(QAbstractButton))
        assert not {"Appearance", "Workbench", "Classic"}.intersection(
            action.text().replace("&", "") for action in w.findChildren(QAction))
        if records:
            w.tabs.setCurrentWidget(w.aligner.view)
        self.app.processEvents()
        assert w.aligner.settings(True) == settings
        assert all(w.loaded[key] is value for key, value in inputs.items())
        assert all(w.segment_results[key]["masks"] is value for key, value in masks.items())
        assert all(w.aligner.records[key] is value for key, value in records.items())
        assert w.aligner.export_payload is payload
        assert w.panels["exvivo"].plane.value() == plane
        screenshot = self.manifest.with_suffix(".classic-refined.png")
        assert w.grab().save(str(screenshot))
        self.report["appearance_screenshot"] = str(screenshot)
        settings_tab = w.settings_tabs.currentIndex()
        sidebar_open = w.settings_action.isChecked()
        allowed = w.allow_gpu.isChecked()
        try:
            w.show_settings_page(w.aligner.panel)
            w.allow_gpu.setChecked(True)
            self.app.processEvents()
            assert w.allow_gpu.isVisible() and w.aligner.panel.flip.isVisible()
            assert w.grab().save(str(self.manifest.with_suffix(".gpu-alignment.png")))
            w.allow_gpu.click()
            assert not w.seg_panel.gpu.isEnabled() and not w.aligner.panel.gpu.isEnabled()
            w.show_settings_page(w.seg_panel)
            w.settings_pages[w.seg_panel].ensureWidgetVisible(w.seg_panel.gpu)
            self.app.processEvents()
            assert w.grab().save(str(self.manifest.with_suffix(".gpu-segmentation.png")))
        finally:
            w.allow_gpu.setChecked(allowed)
            w.settings_tabs.setCurrentIndex(settings_tab)
            w.settings_action.setChecked(sidebar_open)
        w.tabs.setCurrentWidget(tab)
        self.report["cases"].append({"name": "Single Classic Refined appearance preserves session", "ok": True})

    def check_calibrated_scale(self):
        w = self.window
        panel, calibration = w.aligner.panel, w.pixel_calibration
        assert w.loaded["invivo"].path.name == "in_vivo_M1_2P.tif"
        assert w.loaded["exvivo"].path.name == "ex_vivo_M1_2P.tif"
        assert "0.342773" in calibration.hints["invivo"].text()
        assert "0.710227" in calibration.hints["exvivo"].text()
        assert calibration.fields["invivo"].value() == 1.31
        assert abs(calibration.fields["exvivo"].value() - 1 / 1.408001) < 0.0000005
        assert panel.auto_scale.isChecked() and not panel.use_pixel_scale.isEnabled()
        tab = w.settings_tabs.currentIndex()
        sidebar_open = w.settings_action.isChecked()
        scroll = w.settings_pages[w.input_settings]
        position = scroll.verticalScrollBar().value()
        original_scale = panel.lock_scale.value()
        try:
            w.show_settings_page(w.input_settings)
            assert calibration.confirm["invivo"].isChecked()
            assert calibration.fields["invivo"].cleanText() == "1.31"
            assert calibration.fields["exvivo"].cleanText() == "0.710227"
            calibration.confirm["exvivo"].click()
            assert panel.auto_scale.isChecked() and panel.use_pixel_scale.isEnabled()
            panel.use_pixel_scale.click()
            settings = panel.config()
            assert panel.use_pixel_scale.isChecked() and not settings["auto_scale"]
            assert abs(settings["lock_scale"] - 1.31 * 1.408001) < 0.000002
            scroll.ensureWidgetVisible(calibration.hints["exvivo"])
            self.app.processEvents()
            screenshot = self.manifest.with_suffix(".calibrated-scale.png")
            assert w.grab().save(str(screenshot))
            self.report["calibrated_scale"] = settings["lock_scale"]
            self.report["calibrated_scale_screenshot"] = str(screenshot)
            self.report["cases"].append({"name": "Bundled M1 pixel calibration and alignment scale", "ok": True})
        finally:
            panel.auto_scale.setChecked(True)
            panel.lock_scale.setValue(original_scale)
            calibration.confirm["exvivo"].setChecked(False)
            scroll.verticalScrollBar().setValue(position)
            w.settings_tabs.setCurrentIndex(tab)
            w.settings_action.setChecked(sidebar_open)

    def finish(self, error=None):
        self.timer.stop()
        try:
            if error is not None:
                raise RuntimeError(error)
            self.check_appearance()
            if self.request.get("check_calibrated_scale"):
                self.check_calibrated_scale()
            assert self.report["frozen"] == self.request.get("require_frozen", True)
            self.report["window_title"] = self.window.windowTitle()
            assert self.report["window_title"] == DISPLAY_NAME
            assert self.app.applicationDisplayName() == DISPLAY_NAME
            assert self.app.applicationVersion() == VERSION
            forbidden = {"torch", "cellpose", "streamlit", "somaprint", "trufact_alignment.pipeline"}
            assert not forbidden.intersection(sys.modules)
            if sys.platform == "win32":
                self.report["native_libraries"] = loaded_windows_libraries()
            origins = {name: str(module.__file__) for name, module in tuple(sys.modules.items())
                       if getattr(module, "__file__", None) and not str(module.__file__).startswith("<")}
            if self.report["frozen"]:
                bundle = Path(sys._MEIPASS).resolve()
                # These bootstrap scripts are embedded in the EXE and retain
                # relative __file__ names, unlike modules in the bundled PYZ.
                bootstrap = {name: f"{name}.py" for name in
                             ("struct", "pyimod01_archive", "pyimod02_importers",
                              "pyimod03_ctypes", "pyimod04_pywin32")}
                outside = {name: path for name, path in origins.items()
                           if not Path(path).resolve().is_relative_to(bundle)
                           and bootstrap.get(name) != path}
                assert not outside, outside
            self.report["module_origins"] = origins
            self.report["sys_path"] = sys.path
            self.report["ok"] = True
            screenshot = self.manifest.with_suffix(".png")
            assert self.window.grab().save(str(screenshot))
            self.report["screenshot"] = str(screenshot)
        except Exception:
            self.report["ok"] = False
            self.report["error"] = traceback.format_exc()
        self.manifest.with_suffix(".result.json").write_text(
            json.dumps(self.report, indent=2), encoding="utf-8")
        self.window.close()
        if not self.window.busy:
            self.app.exit(0 if self.report["ok"] else 1)
