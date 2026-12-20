"""Environment policy, real subprocess checks, and existing-mask compatibility."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile
import pytest
from PyQt6.QtCore import QTimer, QSettings
from PyQt6.QtWidgets import QPushButton
from trufact_desktop.compute_environment import readiness
from test_alignment import prepare


def test_valid_manual_python_selection_is_saved_and_invalid_choice_keeps_it(window, tmp_path):
    window.seg_panel.python.setText(sys.executable)
    assert window._python_path() == sys.executable
    settings = window.seg_panel.settings
    settings.sync()
    saved = QSettings(settings.fileName(), QSettings.Format.IniFormat)
    assert saved.value("cellpose_python") == sys.executable
    window.seg_panel.python.setText(str(tmp_path / "missing-python.exe"))
    with pytest.raises(ValueError, match="Python executable"):
        window._python_path()
    assert settings.value("cellpose_python") == sys.executable


@pytest.mark.parametrize("analysis,cellpose,needed,blocked,warning", [
    (True, True, True, False, False), (True, False, True, True, False),
    (True, False, False, False, True), (False, True, False, True, False),
    (False, False, True, True, False),
])
def test_capability_policy(analysis, cellpose, needed, blocked, warning):
    error, note = readiness(dict(analysis_available=analysis, cellpose_available=cellpose,
                                analysis_error="missing scipy", cellpose_error="missing cellpose"),
                            needs_segmentation=needed)
    assert bool(error) == blocked
    assert bool(note) == warning


def blocked_cellpose_entry(tmp_path, monkeypatch):
    from trufact_desktop.seg_process import worker_entry
    real = worker_entry()
    wrapper = tmp_path / "no-cellpose.py"
    wrapper.write_text("import sys,runpy,importlib.abc\n"
        "class NoCellpose(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname == 'cellpose' or fullname.startswith('cellpose.'):\n"
        "            raise ModuleNotFoundError('Cellpose deliberately unavailable')\n"
        "sys.meta_path.insert(0,NoCellpose())\n"
        f"sys.argv[0]={str(real)!r}\nrunpy.run_path({str(real)!r},run_name='__main__')\n", encoding="utf-8")
    monkeypatch.setattr("trufact_desktop.seg_process.worker_entry", lambda: wrapper)


def test_real_probe_without_cellpose_is_analysis_capable(window, wait_until, tmp_path, monkeypatch):
    blocked_cellpose_entry(tmp_path, monkeypatch)
    window.seg_panel.python.setText(sys.executable)
    window.check_environment()
    wait_until(lambda: not window.busy, timeout=90)
    report = window.cellpose_environment
    assert report["analysis_available"]
    assert not report["cellpose_available"]
    assert "deliberately unavailable" in report["cellpose_error"]
    assert "complete masks required" in window.seg_panel.environment_info.text()
    assert "torch" not in sys.modules


@pytest.mark.parametrize("missing", [False, True])
def test_one_click_without_cellpose_respects_mask_coverage(window, wait_until, tmp_path, monkeypatch, missing):
    prepare(window, wait_until, tmp_path)
    blocked_cellpose_entry(tmp_path, monkeypatch)
    if missing:
        del window.segment_results["exvivo", 3]
    calls = []
    monkeypatch.setattr(window.segmenter, "segment_many", lambda *a, **k: calls.append(True))
    window.pipeline_flow.start()
    wait_until(lambda: not window.busy, timeout=120)
    assert calls == []
    if missing:
        assert "Cellpose is required" in window.pipeline_flow.last_result["error"]
        assert window.aligner.last_run is None
    else:
        assert window.pipeline_flow.last_result["error"] is None
        assert window.aligner.records[1]["sp_n_final"] == 65
        assert "Warning: Cellpose is unavailable" in window.seg_panel.environment_info.text()


def test_single_segment_missing_cellpose_has_actionable_error(window, wait_until, tmp_path, monkeypatch):
    prepare(window, wait_until, tmp_path)
    blocked_cellpose_entry(tmp_path, monkeypatch)
    window.start_segmentation("invivo")
    wait_until(lambda: not window.busy, timeout=90)
    assert "Cellpose is required" in window.seg_panel.messages["invivo"].text()


def test_setup_has_two_choices_and_requires_check_then_explicit_use(app, tmp_path, monkeypatch):
    from trufact_desktop.environment_dialog import EnvironmentDialog
    dialog = EnvironmentDialog(sys.executable)
    try:
        labels = [b.text() for b in dialog.findChildren(QPushButton)]
        assert "Install Recommended Environment" in labels
        assert "Use an Existing Environment" in labels
        assert not any("browsing" in label.lower() for label in labels)
        assert dialog.selected is None and not dialog.use.isEnabled()
        report = dict(analysis_available=True, cellpose_available=False, cellpose_error="Not installed")
        monkeypatch.setattr(dialog.checker, "start", lambda python, cb: cb(dict(environment=report)))
        dialog._check()
        assert dialog.selected is None and dialog.use.isEnabled()
        dialog.paths.setCurrentText(str(tmp_path / "other.exe"))
        assert not dialog.use.isEnabled()
        dialog._use()
        assert dialog.selected is None
        dialog.paths.setCurrentText(sys.executable)
        dialog._check()
        dialog._use()
        assert dialog.selected["python"] == sys.executable
    finally:
        dialog.deleteLater()


def test_probe_cancel_retains_binding(window, wait_until, tmp_path, monkeypatch):
    prepare(window, wait_until, tmp_path)
    from trufact_desktop.seg_process import worker_entry
    real = worker_entry()
    wrapper = tmp_path / "slow-probe.py"
    wrapper.write_text(f"import time,runpy\ntime.sleep(30)\nrunpy.run_path({str(real)!r},run_name='__main__')")
    monkeypatch.setattr("trufact_desktop.seg_process.worker_entry", lambda: wrapper)
    before = window.seg_panel.python.text()
    window.pipeline_flow.start()
    QTimer.singleShot(30, window.stop_tasks)
    wait_until(lambda: not window.busy)
    assert window.pipeline_flow.last_result["cancelled"]
    assert window.seg_panel.python.text() == before
    assert window.aligner.last_run is None


def test_bootstrap_checksum_and_extraction(tmp_path, monkeypatch):
    from trufact_desktop import environment_install as install
    archive, executable = tmp_path / "uv.zip", tmp_path / "uv.exe"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("bin/uv.exe", b"expected executable")
        bundle.writestr("../unrelated.txt", b"must not extract")
    with pytest.raises(RuntimeError, match="SHA-256"):
        install.checked_uv(archive, executable)
    assert not executable.exists()
    monkeypatch.setattr(install, "UV_SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())
    install.checked_uv(archive, executable)
    assert executable.read_bytes() == b"expected executable"
    assert not (tmp_path.parent / "unrelated.txt").exists()


def test_install_network_failure_never_selects_an_environment(app, tmp_path, monkeypatch, wait_until):
    from trufact_desktop import environment_install as install
    def offline(*args, **kwargs):
        raise OSError("Network unavailable")
    monkeypatch.setattr(install.urllib.request, "urlopen", offline)
    worker = install.InstallEnvironment(root=tmp_path)
    worker.start()
    wait_until(lambda: not worker.isRunning())
    assert worker.result is None and "Network unavailable" in worker.error
    assert not list(tmp_path.glob("env-*/trufact-environment.json"))


def test_external_probe_uses_explicit_writable_jit_cache(window, wait_until, tmp_path, monkeypatch):
    directory = tmp_path / "separate-jit-cache"
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(directory))
    window.seg_panel.python.setText(sys.executable)
    window.check_environment()
    wait_until(lambda: not window.busy, timeout=90)
    assert window.cellpose_environment["analysis_available"]
    assert directory.is_dir()


def test_install_cancel_reaps_its_subprocess_tree(app, wait_until, tmp_path):
    import io
    import os
    import psutil
    from trufact_desktop.environment_install import InstallEnvironment
    pid_file = tmp_path / "child.pid"
    script = ("import subprocess,sys,time,pathlib; "
              "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'], "
              "creationflags=subprocess.CREATE_NO_WINDOW); "
              f"pathlib.Path({str(pid_file)!r}).write_text(str(child.pid)); time.sleep(60)")
    class SlowInstall(InstallEnvironment):
        def run(self):
            self.log = io.StringIO()
            try:
                self.command([sys.executable, "-c", script], dict(os.environ))
            except Exception as exc:
                self.error = str(exc)
    worker = SlowInstall(root=tmp_path)
    worker.start()
    try:
        wait_until(pid_file.is_file)
        worker.requestInterruption()
        wait_until(lambda: not worker.isRunning())
        assert "cancelled" in worker.error
        wait_until(lambda: not psutil.pid_exists(int(pid_file.read_text())))
    finally:
        worker.requestInterruption()
        worker.wait(10000)


@pytest.mark.parametrize("exists,compatible", [(True, True), (True, False), (False, True), (False, False)])
def test_weights_are_reused_or_published_only_after_load(tmp_path, monkeypatch, exists, compatible):
    import io
    import runpy
    import types
    import urllib.request
    from trufact_alignment import segmentation
    models = types.SimpleNamespace(MODEL_DIR=tmp_path, MODEL_NAMES=["cpsam"], _MODEL_URL="https://example.invalid/")
    monkeypatch.setitem(sys.modules, "cellpose", types.SimpleNamespace(models=models))
    target = tmp_path / "cpsam"
    if exists:
        target.write_bytes(b"original weights")
    downloads, loads = [], []
    def download(*args, **kwargs):
        downloads.append(args[0])
        return io.BytesIO(b"downloaded weights")
    def construct(*, pretrained_model, gpu):
        loads.append(pretrained_model)
        assert Path(pretrained_model).is_file() and gpu is False
        if not compatible:
            raise ValueError("Incompatible weights")
        return object()
    models.CellposeModel = construct
    monkeypatch.setattr(urllib.request, "urlopen", download)
    # Keep the real get_model/cache logic: temporary and final paths have
    # different keys even when their weight bytes are identical.
    monkeypatch.setattr(segmentation, "_MODELS", {})
    worker = runpy.run_path(str(Path(__file__).parents[1] / "worker/environment.py"))
    if compatible:
        result = worker["prepare_model"]("cpsam")
        assert result["reused"] == exists
    else:
        with pytest.raises(ValueError, match="Incompatible"):
            worker["prepare_model"]("cpsam")
    assert bool(downloads) == (not exists)
    if exists or compatible:
        assert target.read_bytes() == (b"original weights" if exists else b"downloaded weights")
    else:
        assert not target.exists()
    assert len(loads) == 1
    assert len(segmentation._MODELS) == int(compatible)
    assert not list(tmp_path.glob("trufact-model-*"))


def test_weights_published_by_another_setup_are_checked_without_retaining_two_models(tmp_path, monkeypatch):
    import io
    import runpy
    import types
    import urllib.request
    from trufact_alignment import segmentation

    target = tmp_path / "cpsam"
    cache_sizes, loaded_bytes = [], []
    def construct(*, pretrained_model, gpu):
        cache_sizes.append(len(segmentation._MODELS))
        loaded_bytes.append(Path(pretrained_model).read_bytes())
        return object()
    models = types.SimpleNamespace(MODEL_DIR=tmp_path, MODEL_NAMES=["cpsam"],
        _MODEL_URL="https://example.invalid/", CellposeModel=construct)
    monkeypatch.setitem(sys.modules, "cellpose", types.SimpleNamespace(models=models))
    monkeypatch.setattr(segmentation, "_MODELS", {})
    def download(*args, **kwargs):
        target.write_bytes(b"published by another setup")
        return io.BytesIO(b"our downloaded weights")
    monkeypatch.setattr(urllib.request, "urlopen", download)
    worker = runpy.run_path(str(Path(__file__).parents[1] / "worker/environment.py"))
    result = worker["prepare_model"]("cpsam")
    assert result["model"] == str(target)
    assert target.read_bytes() == b"published by another setup"
    assert loaded_bytes == [b"our downloaded weights", b"published by another setup"]
    assert cache_sizes == [0, 0]
    assert len(segmentation._MODELS) == 1


@pytest.mark.parametrize(("missing", "version", "analysis", "can_segment"), [
    (None, "4.2.1.1", True, True),
    ("torch", "4.2.1.1", True, False),
    (None, "3.1.1", True, False),
    ("scipy", "4.2.1.1", False, True),
])
def test_run_discovery_does_not_load_compute_libraries(monkeypatch, missing, version,
                                                      analysis, can_segment):
    import builtins
    import importlib.metadata
    import importlib.util
    import runpy
    from trufact_desktop.compute_environment import summary

    worker = runpy.run_path(str(Path(__file__).parents[1] / "worker/environment.py"))
    requested = []
    original = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.split(".")[0] in ("torch", "cellpose", "scipy", "numba", "trufact_alignment", "somaprint"):
            pytest.fail(f"Run discovery must leave {name} to the worker")
        return original(name, *args, **kwargs)

    def discover(name):
        requested.append(name)
        return None if name == missing else object()

    with monkeypatch.context() as patch:
        patch.setattr(importlib.util, "find_spec", discover)
        patch.setattr(importlib.metadata, "version", lambda name: version)
        patch.setattr(builtins, "__import__", guarded_import)
        report = worker["run_check"]()
    assert report["discovery_only"]
    assert report["analysis_available"] is analysis
    assert report["cellpose_available"] is can_segment
    assert "torch" in requested and all("." not in name for name in requested)
    assert "gpu_available" not in report and "alignment_gpu_available" not in report
    assert "Check environment" in summary(report)
    assert bool(readiness(report, needs_segmentation=False)[0]) == (not analysis)


def test_run_summary_keeps_only_a_matching_explicit_device_check(window):
    report = dict(analysis_available=True, cellpose_available=True, python=sys.executable,
                  cellpose_version="4.2.1.1")
    window.cellpose_environment = dict(report, gpu_available=True, gpu_name="Example GPU")
    window.update_environment_summary(dict(report, discovery_only=True))
    label = window.seg_panel.environment_summary
    assert "packages found" in label.text()
    assert "Last device check" in label.toolTip() and "Example GPU" in label.toolTip()
    for change in (dict(python="other-python"), dict(cellpose_version="4.3")):
        window.update_environment_summary(dict(report, discovery_only=True, **change))
        assert "Example GPU" not in label.toolTip()
        assert "CPU" not in label.toolTip()
