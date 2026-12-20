# -*- coding: utf-8 -*-
"""Issue 8c: the segmentation cache and masks_for (given > cache > Cellpose).

* SegCache: keyed by image CONTENT + SegParams (the same pixels under another name or
  dtype hit; one changed pixel or one changed parameter misses); a hit returns the masks
  exactly; a corrupt or foreign .npz is a miss, never an error; stats / clear; the root
  comes from $TRUFACT_CACHE_DIR;
* masks_for: given masks win (shape-checked), then the cache, then segment_array whose
  result is put in the cache -- with a stand-in segmenter that counts its calls;
* a model that normalises its float32 input IN PLACE (what Cellpose's normalize_img does)
  neither breaks the cache key (the first real run missed every plane because the key was
  taken after eval) nor touches the caller's array;
* release_models empties get_model's cache.
"""
from __future__ import annotations
import numpy as np
import pytest

from trufact_alignment import segmentation
from trufact_alignment.segmentation import SegParams, masks_for, release_models, get_model, clear_model_cache
from trufact_alignment import seg_cache
from trufact_alignment.seg_cache import SegCache, image_key, params_key, default_root


def _img(seed=0, shape=(48, 40)):
    return np.random.default_rng(seed).integers(0, 4000, shape).astype(np.uint16)


def _masks(img):
    m, _ = __import__("scipy.ndimage", fromlist=["label"]).label(img > 2000)
    return m.astype(np.int32)


def test_keys_follow_content_and_params():
    a = _img(0)
    assert image_key(a) == image_key(a.astype(np.float32)) == image_key(a.astype(np.float64))
    b = a.copy(); b[3, 3] += 1
    assert image_key(a) != image_key(b)
    assert image_key(a) != image_key(a.reshape(40, 48))          # shape is part of the key
    p = SegParams(diameter=19)
    assert params_key(p) == params_key(SegParams.from_dict(p.to_dict()))
    assert params_key(p) != params_key(SegParams(diameter=20))
    assert params_key(p) == params_key(SegParams(diameter=19, min_area=16))
    assert params_key(p) == params_key(SegParams(diameter=19, max_area=None))
    assert params_key(p) != params_key(SegParams(diameter=None))


def test_get_put_stats_clear(tmp_path):
    c = SegCache(tmp_path / "seg")
    a = _img(1); p = SegParams(diameter=15); m = _masks(a)
    assert c.get(a, p) is None and c.stats()["n_files"] == 0
    path = c.put(a, p, m, source_name="stack.tif z=003")
    assert path is not None and path.exists() and path.suffix == ".npz"
    got = c.get(a, p)
    assert got is not None and got.dtype == np.int32 and np.array_equal(got, m)
    assert np.array_equal(c.get(a.astype(np.float32), p), m)     # same content, other dtype
    assert c.get(a, SegParams(diameter=16)) is None               # other recipe
    b = a.copy(); b[0, 0] ^= 1
    assert c.get(b, p) is None                                    # other content
    s = c.stats()
    assert s["n_files"] == 1 and s["bytes"] > 0 and s["root"] == str(tmp_path / "seg")
    with np.load(path) as z:                                      # what the file records
        assert str(z["source_name"]) == "stack.tif z=003" and int(z["format"]) == 1
    assert c.clear() == 1 and c.get(a, p) is None and c.stats()["n_files"] == 0
    assert "SegCache(" in repr(c)


def test_legacy_full_params_entry_is_migrated_without_resegmenting(tmp_path):
    c = SegCache(tmp_path / "seg", cellpose_version="test")
    img, params = _img(13), SegParams(min_area=15, max_area=800)
    masks = _masks(img)
    legacy_key = seg_cache.params_key(params, version="test", include_area=True)
    old_path = c.root / f"{image_key(img)[:20]}_{legacy_key[:12]}.npz"
    c.root.mkdir()
    np.savez(old_path, masks=masks, format=1, image_key=image_key(img),
             params=seg_cache.params_json(params, version="test", include_area=True))

    np.testing.assert_array_equal(c.get(img, params), masks)
    assert c.path_for(img, params).exists()
    np.testing.assert_array_equal(c.get(img, SegParams(min_area=25, max_area=None)), masks)


def test_cache_identity_uses_explicit_worker_version(tmp_path, monkeypatch):
    monkeypatch.setattr(seg_cache, "_CELLPOSE_VERSION", "none")
    img, params = _img(6), SegParams()
    masks = _masks(img)
    local = SegCache(tmp_path)
    remote = SegCache(tmp_path, cellpose_version="4.2.1.1")
    upgraded = SegCache(tmp_path, cellpose_version="4.2.1.2")
    path = remote.put(img, params, masks)
    assert path is not None
    assert local.get(img, params) is None and upgraded.get(img, params) is None
    np.testing.assert_array_equal(remote.get(img, params), masks)
    # Even a renamed file is checked against the full embedded version identity.
    local.path_for(img, params).write_bytes(path.read_bytes())
    assert local.get(img, params) is None
    assert seg_cache.cellpose_version() == "none"


def test_concurrent_writers_use_independent_temporary_files(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    cache = SegCache(tmp_path, cellpose_version="test")
    img, params = _img(7), SegParams()
    masks = _masks(img)
    ready = Barrier(2)
    save = np.savez_compressed
    temporary_names = []

    def synchronized_save(file, **data):
        temporary_names.append(str(getattr(file, "name", file)))
        save(file, **data)
        ready.wait(timeout=10)  # both files are written before either rename

    monkeypatch.setattr(seg_cache.np, "savez_compressed", synchronized_save)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(cache.put, img, params, masks) for _ in range(2)]
        paths = [f.result(timeout=15) for f in futures]
    assert all(p is not None for p in paths) and paths[0] == paths[1]
    assert len(set(temporary_names)) == 2
    np.testing.assert_array_equal(cache.get(img, params), masks)
    assert list(tmp_path.iterdir()) == [paths[0]]


def test_failed_cache_write_removes_its_temporary_file(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("write interrupted")
    monkeypatch.setattr(seg_cache.np, "savez_compressed", fail)
    assert SegCache(tmp_path).put(_img(1), SegParams(), _masks(_img(1))) is None
    assert list(tmp_path.iterdir()) == []


def test_unreadable_entries_are_misses(tmp_path):
    c = SegCache(tmp_path)
    a = _img(2); p = SegParams(); m = _masks(a)
    path = c.put(a, p, m)
    path.write_bytes(b"not an npz")
    assert c.get(a, p) is None
    np.savez(path, masks=m, format=99, image_key=image_key(a))    # a future format
    assert c.get(a, p) is None
    np.savez(path, masks=m[:-1], format=1, image_key=image_key(a))  # wrong shape
    assert c.get(a, p) is None
    # a put into an unwritable place is None, not an exception
    bad = SegCache(tmp_path / "file_not_dir")
    (tmp_path / "file_not_dir").write_text("x")
    assert bad.put(a, p, m) is None


def test_default_root_follows_env(monkeypatch, tmp_path):
    monkeypatch.setenv(seg_cache.CACHE_ENV, str(tmp_path / "custom"))
    assert default_root() == tmp_path / "custom" / "segmentation"
    assert SegCache().root == default_root()
    monkeypatch.delenv(seg_cache.CACHE_ENV)
    assert default_root().parts[-2:] == (".trufact_cache", "segmentation")


def test_masks_for_precedence(tmp_path, monkeypatch):
    calls = []

    def fake_segment(arr, params, model=None, return_flows=False):
        calls.append(np.asarray(arr).dtype)
        return _masks(arr)

    monkeypatch.setattr(segmentation, "segment_array", fake_segment)
    a = _img(3); p = SegParams(diameter=11); c = SegCache(tmp_path)
    # 1) nothing given, empty cache -> segmenter runs once, result cached
    m1, src = masks_for(a, p, cache=c, source_name="a.tif")
    assert src == "cellpose" and len(calls) == 1 and calls[0] == np.float32
    # 2) second call: the cache answers, the segmenter is not called
    m2, src = masks_for(a, p, cache=c)
    assert src == "cache" and np.array_equal(m1, m2) and len(calls) == 1
    # 3) other params -> segmenter again
    _, src = masks_for(a, SegParams(diameter=12), cache=c)
    assert src == "cellpose" and len(calls) == 2
    # 4) given masks win over a full cache, and are shape-checked
    given = np.zeros_like(m1); given[5:9, 5:9] = 7
    m4, src = masks_for(a, p, given=given, cache=c)
    assert src == "masks" and m4 is not m1 and np.array_equal(m4, given) and len(calls) == 2
    with pytest.raises(ValueError, match="px"):
        masks_for(a, p, given=given[:-1], cache=c)
    # 5) no cache object -> segmenter every time
    masks_for(a, p); masks_for(a, p)
    assert len(calls) == 4


class _InPlaceModel:
    """Like Cellpose on a float32 input: percentile-normalises the array in place."""
    def eval(self, img, channels=None, **kw):
        lo, hi = np.percentile(img, [1, 99])
        img -= lo
        img /= max(hi - lo, 1e-6)
        m, _ = __import__("scipy.ndimage", fromlist=["label"]).label(img > 0.5)
        return m.astype(np.int32), None, None


def test_in_place_model_keeps_the_key_and_the_callers_array(tmp_path):
    from trufact_alignment.segmentation import segment_array
    a = _img(4).astype(np.float32); before = a.copy()
    p = SegParams(); c = SegCache(tmp_path)
    m1, src1 = masks_for(a, p, cache=c, model=_InPlaceModel())
    assert src1 == "cellpose" and np.array_equal(a, before)              # a untouched
    assert c.get(a, p) is not None                                       # keyed on the RAW pixels
    m2, src2 = masks_for(a, p, cache=c, model=_InPlaceModel())
    assert src2 == "cache" and np.array_equal(m1, m2)
    assert c.stats()["n_files"] == 1
    # segment_array alone: the caller's float32 array survives eval; uint16 in -> same
    u = _img(5)
    segment_array(a, p, model=_InPlaceModel()); segment_array(u, p, model=_InPlaceModel())
    assert np.array_equal(a, before) and u.dtype == np.uint16
    # a precomputed key is what get/put use
    k = c.key(a)
    assert c.path_for(a, p, k) == c.path_for(a, p) and c.get(a, p, key=k) is not None
    assert c.get(a, p, key="0" * 40) is None


def test_release_models_empties_the_model_cache(monkeypatch):
    import sys, types
    clear_model_cache()
    fake = types.ModuleType("cellpose")
    fake.models = types.SimpleNamespace(CellposeModel=lambda gpu, pretrained_model: object())
    monkeypatch.setitem(sys.modules, "cellpose", fake)
    monkeypatch.setitem(sys.modules, "cellpose.models", fake.models)
    a = get_model("cpsam", False)
    assert get_model("cpsam", False) is a
    assert release_models() == 1 and release_models() == 0
    assert get_model("cpsam", False) is not a                     # rebuilt after the release
    clear_model_cache()
