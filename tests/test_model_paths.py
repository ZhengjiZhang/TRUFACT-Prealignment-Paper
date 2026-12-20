"""Local model references bind to the caller before any worker changes cwd."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from trufact_alignment.model_identity import model_identity, resolve_model_reference
from trufact_alignment.segmentation import SegParams, get_model, clear_model_cache
from trufact_alignment.seg_cache import SegCache, params_json
from trufact_alignment import seg_worker
from trufact_alignment.pipeline import PipelineConfig


@pytest.mark.parametrize("reference", ["weights/custom.pt", "./weights/custom.pt", "custom.pt"])
def test_local_params_and_json_keep_original_file_after_cwd_change(tmp_path, monkeypatch, reference):
    caller, worker = tmp_path / "caller", tmp_path / "worker"
    for folder, content in ((caller,"A"), (worker,"B")):
        path = folder / reference
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    monkeypatch.chdir(caller)
    params = SegParams(model=reference)
    expected = str((caller / reference).resolve())
    assert params.model == expected
    cfg = PipelineConfig(seg_invivo=params, seg_exvivo=params)
    record = json.dumps(cfg.to_dict())
    key = params_json(params)
    raw = params.to_dict(); raw["model"] = reference
    assert params_json(raw) == key
    assert raw["model"] == reference  # never mutate caller-owned dictionaries
    monkeypatch.chdir(worker)
    restored = PipelineConfig.from_dict(json.loads(record))
    assert restored.seg_invivo.model == restored.seg_exvivo.model == expected
    assert params_json(restored.seg_invivo) == key
    assert model_identity(restored.seg_invivo.model) != model_identity(reference)


def test_names_and_explicit_missing_paths_are_distinct(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert SegParams(model="cpsam").model == "cpsam"
    assert model_identity("cpsam") == "name:cpsam"
    assert "model_identity" not in json.loads(params_json(SegParams()))
    for reference in ("./custom.pt", "weights/custom.pt", str(tmp_path / "missing.pt")):
        resolved = resolve_model_reference(reference)
        assert Path(resolved).is_absolute()
        assert model_identity(resolved).startswith("missing:")
        assert SegParams(model=reference).model == resolved


def test_missing_explicit_file_never_reaches_cellpose_fallback(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []
    def create(**kw):
        calls.append(kw)
        return object()
    monkeypatch.setitem(sys.modules,"cellpose",SimpleNamespace(models=SimpleNamespace(CellposeModel=create)))
    clear_model_cache()
    try:
        with pytest.raises(FileNotFoundError,match="Model weights are not available locally"):
            get_model("./missing.pt",False)
        assert not calls
        get_model("cpsam",False)
        assert calls[0]["pretrained_model"] == "cpsam"
    finally:
        clear_model_cache()


@pytest.mark.parametrize("as_dict", [False, True])
@pytest.mark.parametrize("external", [False, True])
def test_worker_loads_caller_weights_and_reuses_same_cache(tmp_path, monkeypatch, as_dict, external):
    caller, worker = tmp_path / "caller", tmp_path / "worker"
    relative = "weights/custom.pt"
    for folder, threshold in ((caller,"3"), (worker,"30")):
        path=folder/relative; path.parent.mkdir(parents=True); path.write_text(threshold)
    # Real worker process and real get_model path, with a tiny Cellpose API double
    # whose output proves which file was actually opened (not just its hash).
    fake=tmp_path/"fake"/"cellpose"; fake.mkdir(parents=True)
    (fake/"__init__.py").write_text("")
    (fake/"models.py").write_text(
        "from pathlib import Path\nimport numpy as np\n"
        "class CellposeModel:\n"
        "    def __init__(self,gpu,pretrained_model):\n"
        "        self.threshold=float(Path(pretrained_model).read_text())\n"
        "    def eval(self,img,**kw):\n"
        "        return (img>self.threshold).astype(np.int32), [], []\n")
    repo=Path(seg_worker.__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH",str(repo)+os.pathsep+str(fake.parent))
    monkeypatch.delenv(seg_worker.STANDIN_ENV,raising=False)
    monkeypatch.setattr(seg_worker,"WORKER_CWD",worker)
    monkeypatch.chdir(caller)
    params=SegParams(model=relative,gpu=False)
    if as_dict:
        params=params.to_dict(); params["model"]=relative
    image=np.full((5,6),10,np.float32)
    cache=SegCache(tmp_path/"cache")
    kwargs=dict(cache=cache,python=sys.executable if external else None)
    first,stats=seg_worker.masks_for_batch([image],[params],**kwargs)
    assert stats.exit_code==0,stats.stderr_tail
    assert first[0].error is None,first[0].error
    assert first[0].source=="cellpose"
    assert first[0].model_identity==model_identity(caller/relative)
    np.testing.assert_array_equal(first[0].masks,np.ones(image.shape,np.int32))
    second,_=seg_worker.masks_for_batch([image],[params],**kwargs)
    assert second[0].source=="cache" and second[0].error is None
    np.testing.assert_array_equal(cache.get(image,params),first[0].masks)
    (caller/relative).write_text("50")
    third,_=seg_worker.masks_for_batch([image],[params],**kwargs)
    assert third[0].source=="cellpose" and third[0].error is None
    assert third[0].masks.max()==0
    assert third[0].model_identity!=first[0].model_identity
    if as_dict:
        assert params["model"]==relative


def test_given_masks_do_not_require_local_weights(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    params=SegParams(model="./absent.pt")
    image=np.ones((5,6),np.float32)
    got,stats=seg_worker.masks_for_batch([image],[params],given=[image])
    assert got[0].error is None and got[0].source=="masks"
    assert stats.exit_code is None
