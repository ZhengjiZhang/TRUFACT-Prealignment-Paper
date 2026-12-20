"""Custom weights must invalidate masks even when path, size and mtime stay fixed."""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from trufact_alignment.model_identity import model_identity
from trufact_alignment.seg_cache import SegCache, params_json
from trufact_alignment.segmentation import SegParams, get_model, clear_model_cache
from trufact_alignment.seg_worker import masks_for_batch


def replace_weights(path):
    stat = path.stat()
    path.write_bytes(b"weights-B")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))


def test_cache_tracks_contents_and_rejects_legacy_custom_entry(tmp_path):
    path = tmp_path / "custom model.pt"
    path.write_bytes(b"weights-A")
    params = SegParams(model=str(path))
    image = np.ones((4, 5), np.float32)
    cache = SegCache(tmp_path / "cache")
    old_file = cache.put(image, params, image)
    np.testing.assert_array_equal(cache.get(image, params), image)
    old_identity = model_identity(path)
    assert json.loads(params_json(params))["model_identity"] == old_identity
    replace_weights(path)
    assert model_identity(path) != old_identity
    assert cache.path_for(image, params) != old_file
    assert cache.get(image, params) is None
    # A copied/renamed entry cannot bypass the full metadata identity check.
    cache.path_for(image, params).write_bytes(old_file.read_bytes())
    assert cache.get(image, params) is None
    # Explicit worker identity can still retrieve that worker's earlier result.
    np.testing.assert_array_equal(cache.get(image, params, model_identity=old_identity), image)
    # Built-in names retain their original params JSON/cache namespace.
    assert "model_identity" not in json.loads(params_json(SegParams()))


def test_cached_model_object_is_reloaded_after_weights_change(tmp_path, monkeypatch):
    path = tmp_path / "model.pt"
    path.write_bytes(b"weights-A")
    calls = []

    def create(**kwargs):
        result = object()
        calls.append(result)
        return result

    monkeypatch.setitem(sys.modules, "cellpose", SimpleNamespace(models=SimpleNamespace(CellposeModel=create)))
    clear_model_cache()
    try:
        first = get_model(str(path), False)
        assert get_model(str(path), False) is first
        replace_weights(path)
        assert get_model(str(path), False) is not first
        assert len(calls) == 2
        from trufact_alignment.segmentation import _MODELS
        assert len(_MODELS) == 1
    finally:
        clear_model_cache()


@pytest.mark.parametrize("external", [False, True])
def test_worker_reuses_same_weights_but_recomputes_replacement(tmp_path, external):
    path = tmp_path / "custom.pt"
    path.write_bytes(b"weights-A")
    image = np.zeros((8, 8), np.float32)
    image[2:5, 2:5] = 10
    params = SegParams(model=str(path), gpu=False)
    cache = SegCache(tmp_path / "cache")
    kwargs = dict(cache=cache, python=sys.executable if external else None)
    first, _ = masks_for_batch([image], [params], standin=5, **kwargs)
    second, _ = masks_for_batch([image], [params], standin=50, **kwargs)
    assert first[0].source == "cellpose" and second[0].source == "cache"
    assert second[0].masks.max() == 1
    replace_weights(path)
    third, _ = masks_for_batch([image], [params], standin=50, **kwargs)
    assert third[0].error is None and third[0].source == "cellpose"
    assert third[0].masks.max() == 0
    assert third[0].model_identity != first[0].model_identity


@pytest.mark.parametrize("persist", [False, True])
def test_collection_uses_worker_identity_after_file_disappears(tmp_path, persist):
    path = tmp_path / "custom.pt"
    path.write_bytes(b"weights-A")
    expected = model_identity(path)
    image = np.ones((6, 6), np.float32)
    results, stats = masks_for_batch(
        [image], [SegParams(model=str(path))], python=sys.executable, standin=.5,
        cache=SegCache(tmp_path / "cache") if persist else None,
        progress=lambda *_: path.unlink(missing_ok=True),
    )
    assert stats.exit_code == 0 and results[0].error is None
    assert results[0].model_identity == expected
    np.testing.assert_array_equal(results[0].masks, image)
