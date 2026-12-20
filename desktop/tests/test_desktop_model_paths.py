"""Relative weights stay tied to the GUI caller through actual Qt worker transport."""
from pathlib import Path
from test_alignment import prepare
from test_batch_segmentation import inputs
from trufact_alignment.model_identity import model_identity


def test_model_choices_use_environment_and_browse_keeps_each_role_independent(window, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QFileDialog
    panel = window.seg_panel
    model = panel.recipes["exvivo"][0]
    assert not model.isEditable()
    assert model.currentText() == "Cellpose-SAM (cpsam)"
    window.update_environment_summary({"models": ["cpsam", "cpdino"]})
    model.setCurrentIndex(model.findData("cpdino"))
    assert panel.params("exvivo").model == "cpdino"
    assert panel.params("invivo").model == "cpsam"

    weights = tmp_path / "custom weights.pt"
    weights.write_bytes(b"custom")
    answers = iter([("", ""), (str(weights), "")])
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: next(answers))
    for expected in ("cpdino", str(weights.resolve())):
        browse = model.count() - 1
        model.setCurrentIndex(browse)
        model.activated.emit(browse)
        assert panel.params("exvivo").model == expected
        assert model.currentData() == expected
    assert panel.params("invivo").model == "cpsam"


def test_model_discovery_lists_present_builtins_and_registered_files(tmp_path):
    from runpy import run_path
    from types import SimpleNamespace
    environment = run_path(str(Path(__file__).parents[1] / "worker/environment.py"))
    weights = tmp_path / "custom.pt"
    for path in (tmp_path / "cpsam", weights, tmp_path / "gui_models.txt", tmp_path / "unrelated.txt"):
        path.write_bytes(b"fixture")
    cellpose = SimpleNamespace(MODEL_DIR=tmp_path, MODEL_NAMES=["cpsam", "cpdino"],
                               get_user_models=lambda: ["custom.pt", "custom.pt", "missing.pt"])
    assert environment["installed_models"](cellpose) == ["cpsam", str(weights.resolve())]


def local_model(window, tmp_path, monkeypatch):
    caller = tmp_path / "caller"
    weights = caller / "weights" / "custom.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"caller weights")
    monkeypatch.chdir(caller)
    for role in ("invivo", "exvivo"):
        window.seg_panel.recipes[role][0].setText("weights/custom.pt")
        assert window.seg_panel.params(role).model == str(weights.resolve())
    return weights


def assert_identity(window, weights):
    for (role, _), record in window.segment_results.items():
        assert record["signature"] == window.seg_panel.signature(role)
        assert record["model_identity"] == model_identity(weights)
        assert record["signature"][1].model == str(weights.resolve())


def test_relative_model_current_batch_and_disk_cache(window, wait_until, tmp_path, monkeypatch):
    inputs(window, wait_until, tmp_path)
    weights = local_model(window, tmp_path, monkeypatch)
    window.start_segmentation("invivo", standin=1000)
    wait_until(lambda: not window.busy, timeout=30)
    assert ("invivo", 1) in window.segment_results
    assert_identity(window, weights)
    window.start_batch(standin=1000)
    wait_until(lambda: not window.busy, timeout=30)
    assert window.last_batch["completed"] == 4
    assert_identity(window, weights)
    window.segment_results.clear()
    window.start_batch(standin=1000)
    wait_until(lambda: not window.busy, timeout=30)
    assert window.last_batch["completed"] == 4
    assert all(r["source"] == "cache" for r in window.segment_results.values())
    assert_identity(window, weights)


def test_relative_model_pipeline_memory_manual_analysis_and_export(window, wait_until, tmp_path, monkeypatch):
    prepare(window, wait_until, tmp_path)
    window.segment_results.clear()
    weights = local_model(window, tmp_path, monkeypatch)
    flow = window.pipeline_flow
    flow.start(standin=1000)
    wait_until(lambda: not window.busy, timeout=90)
    assert not flow.last_result["error"], flow.last_result
    assert flow.last_result["segmentation"]["completed"] == 4
    assert_identity(window, weights)
    def unexpected(*args, **kwargs):
        raise AssertionError("Unchanged relative weights must reuse memory masks")
    monkeypatch.setattr(window.segmenter, "segment_many", unexpected)
    flow.start()
    wait_until(lambda: not window.busy, timeout=90)
    assert not flow.last_result["error"], flow.last_result
    assert flow.last_result["reused"] == 4
    window.aligner.start(analysis=True)
    wait_until(lambda: not window.busy, timeout=90)
    assert not window.aligner.last_run.get("error"), window.aligner.last_run
    payload = window.aligner.export_payload
    for role in ("invivo", "exvivo"):
        assert payload["submitted_config"][f"seg_{role}"]["model"] == str(weights.resolve())
    assert all(m["model_identity"] == model_identity(weights) for m in payload["masks"])
