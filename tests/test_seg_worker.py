# -*- coding: utf-8 -*-
"""Issue 8c-1b: Cellpose in a separate process (seg_worker), with the stand-in segmenter.

* masks_for_batch: given > cache > worker, in ONE real subprocess for all the images that
  need it; the worker writes into the cache and the client reads back (keys computed on
  the client, before anything touches the pixels); progress per image; stats (exit code,
  timings, peak RSS); the job directory is removed; cache=None uses a throw-away cache;
* per-image failures inside the worker are reported for that image only; a worker that
  dies leaves the pending images with its exit code and stderr tail; an interpreter that
  cannot start is an error, not an exception;
* the worker's protocol (main() called in-process): start / model / done / exit events;
* importing seg_worker pulls in neither torch nor cellpose.
"""
from __future__ import annotations
import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
import numpy as np
import pytest

from trufact_alignment import seg_worker
from trufact_alignment.seg_worker import masks_for_batch, MaskResult, WorkerStats
from trufact_alignment.seg_cache import SegCache
from trufact_alignment.segmentation import SegParams, centroids_from_masks

STANDIN = 1000.0


def _img(seed, shape=(64, 64)):
    rng = np.random.default_rng(seed)
    return ((rng.random(shape) > 0.985).astype(np.uint16) * 3000 + 100).astype(np.uint16)


def _ref(img):
    from scipy import ndimage
    return ndimage.label(np.asarray(img, np.float32) > STANDIN)[0].astype(np.int32)


def test_batch_given_cache_worker(tmp_path):
    imgs = [_img(i) for i in range(5)]
    p = SegParams(diameter=9)
    c = SegCache(tmp_path / "cache")
    c.put(imgs[1], p, _ref(imgs[1]))                              # 1 = a cache hit
    given = [None, None, _ref(imgs[2]), _ref(imgs[3])[:-1], None]  # 2 = given, 3 = wrong size
    ev = []
    res, st = masks_for_batch(imgs, [p] * 5, given=given, cache=c, source_names=[f"i{i}" for i in range(5)],
                              standin=STANDIN, progress=lambda d, n, i: ev.append((d, n, i)))
    assert [r.source for r in res] == ["cellpose", "cache", "masks", "", "cellpose"]
    assert res[3].error and "px" in res[3].error
    for i in (0, 1, 2, 4):
        assert res[i].error is None and np.array_equal(res[i].masks, _ref(imgs[i])), i
    assert ev == [(1, 5, 1), (2, 5, 2), (3, 5, 3), (4, 5, 0), (5, 5, 4)]
    assert st.n_items == 2 and st.exit_code == 0 and st.seconds > 0 and st.import_s is not None
    assert st.peak_rss_mb and st.peak_rss_mb > 10 and st.stderr_tail == ""
    assert res[0].seconds > 0 and res[4].seconds > 0
    assert c.stats()["n_files"] == 3                              # 1 (before) + 2 written by the worker
    assert c.get(imgs[0], p) is not None and c.get(imgs[4], p) is not None
    assert not list((tmp_path / "tmp").glob("segjob_*"))         # job dir removed
    # the same batch again: everything from the cache, no process
    ev2 = []
    res2, st2 = masks_for_batch(imgs, [p] * 5, given=given, cache=c, standin=STANDIN,
                              progress=lambda d, n, i: ev2.append((d, n, i)))
    assert [r.source for r in res2] == ["cache", "cache", "masks", "", "cache"] and st2.exit_code is None
    assert ev2 == [(i + 1, 5, i) for i in range(5)]  # no worker: still reaches 100%
    # centroids come out as they would from any mask
    cen, areas = centroids_from_masks(res[0].masks, SegParams(min_area=0, max_area=None))
    assert len(cen) == int(res[0].masks.max()) and len(cen) > 5


def test_area_filter_reuses_raw_masks_but_diameter_change_does_not(tmp_path):
    img = _img(21)
    cache = SegCache(tmp_path / "cache")
    automatic = SegParams(diameter=None, min_area=15, max_area=800)
    new_area = SegParams(diameter=None, min_area=30, max_area=None)
    manual = SegParams(diameter=19, min_area=30, max_area=None)

    first, first_stats = masks_for_batch([img], [automatic], cache=cache, standin=STANDIN)
    area, area_stats = masks_for_batch([img], [new_area], cache=cache, standin=STANDIN)
    changed, changed_stats = masks_for_batch([img], [manual], cache=cache, standin=STANDIN)
    restored, restored_stats = masks_for_batch([img], [automatic], cache=cache, standin=STANDIN)

    assert [first[0].source, area[0].source, changed[0].source, restored[0].source] == [
        "cellpose", "cache", "cellpose", "cache"]
    assert first_stats.n_items == changed_stats.n_items == 1
    assert area_stats.n_items == restored_stats.n_items == 0
    np.testing.assert_array_equal(first[0].masks, area[0].masks)
    np.testing.assert_array_equal(first[0].masks, restored[0].masks)
    assert cache.stats()["n_files"] == 2


def test_no_cache_uses_a_throwaway_dir(tmp_path, monkeypatch):
    # gettempdir() caches its answer. Changing TEMP alone can inspect a
    # concurrent application's live job instead of this worker's workspace.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    imgs = [_img(7), _img(8)]
    res, st = masks_for_batch(imgs, [SegParams()] * 2, cache=None, standin=STANDIN)
    assert [r.source for r in res] == ["cellpose", "cellpose"] and st.exit_code == 0
    assert all(np.array_equal(r.masks, _ref(i)) for r, i in zip(res, imgs))
    job_root = tmp_path / "trufact" / "tmp"
    assert job_root.is_dir()
    assert not list(job_root.glob("segjob_*"))


def test_worker_reports_per_image_errors(tmp_path):
    imgs = [_img(1), np.zeros((2, 8, 8), np.uint16), _img(2)]    # the 3D one fails inside the worker
    c = SegCache(tmp_path)
    res, st = masks_for_batch(imgs, [SegParams()] * 3, cache=c, standin=STANDIN)
    assert st.exit_code == 0 and st.n_items == 3
    assert res[0].source == "cellpose" and res[2].source == "cellpose"
    assert res[1].error and "2D" in res[1].error and res[1].masks is None


def test_worker_death_and_missing_interpreter(tmp_path, monkeypatch):
    dead = tmp_path / "dead_worker.py"
    dead.write_text("import sys, json\n"
                    "print(json.dumps(dict(event='start', import_s=0.0)), flush=True)\n"
                    "print(json.dumps(dict(event='done', index=0, k=1, seconds=0.1)), flush=True)\n"
                    "sys.stderr.write('boom: simulated crash\\n'); sys.exit(3)\n")
    monkeypatch.setattr(seg_worker, "WORKER_ARGS", [str(dead)])   # a script instead of -m the module
    imgs = [_img(1), _img(2)]
    c = SegCache(tmp_path / "cache")
    ev = []
    res, st = masks_for_batch(imgs, [SegParams()] * 2, cache=c, standin=STANDIN,
                             progress=lambda d, n, i: ev.append((d, n, i)))
    assert st.exit_code == 3 and "simulated crash" in st.stderr_tail
    assert all(r.error and "exit code 3" in r.error and "simulated crash" in r.error for r in res), res
    assert c.stats()["n_files"] == 0
    assert ev == [(1, 2, 0), (2, 2, 1)]  # unresolved image is reported after worker death
    monkeypatch.undo()
    ev.clear()
    res, st = masks_for_batch(imgs, [SegParams()] * 2, cache=c, python=str(tmp_path / "no_such_python"),
                             progress=lambda d, n, i: ev.append((d, n, i)))
    assert st.exit_code == -1 and all("could not start" in r.error for r in res)
    assert ev == [(1, 2, 0), (2, 2, 1)]


def test_worker_protocol_in_process(tmp_path):
    imgs = [_img(3), _img(4)]
    p = SegParams(diameter=11)
    from trufact_alignment.seg_cache import image_key
    keys = [image_key(i) for i in imgs]
    job = tmp_path / "job.npz"
    manifest = dict(items=[dict(index=i, key=keys[i], source_name=f"s{i}", params=p.to_dict()) for i in (0, 1)])
    np.savez(job, manifest=json.dumps(manifest), img_0=imgs[0], img_1=imgs[1])
    out = io.StringIO()
    with redirect_stdout(out):
        rc = seg_worker.main(["--job", str(job), "--cache", str(tmp_path / "c"), "--standin", str(STANDIN)])
    assert rc == 0
    events = [json.loads(l) for l in out.getvalue().splitlines() if l.startswith("{")]
    kinds = [e["event"] for e in events]
    assert kinds == ["start", "model", "image", "done", "image", "done", "exit"], kinds
    assert events[1]["model"] == "cpsam" and events[2]["index"] == 0 and events[4]["index"] == 1
    assert events[3]["n_cells"] == int(_ref(imgs[0]).max()) and events[-1]["seconds"] > 0
    c = SegCache(tmp_path / "c")
    assert np.array_equal(c.get(imgs[0], p), _ref(imgs[0])) and np.array_equal(c.get(imgs[1], p), _ref(imgs[1]))


def test_standin_env_and_dataclasses(tmp_path, monkeypatch):
    monkeypatch.setenv(seg_worker.STANDIN_ENV, str(STANDIN))
    res, st = masks_for_batch([_img(9)], [SegParams()], cache=SegCache(tmp_path))
    assert res[0].source == "cellpose" and "--standin" in st.command
    assert MaskResult().source == "" and WorkerStats().to_dict()["exit_code"] is None
    with pytest.raises(ValueError):
        masks_for_batch([_img(1)], [])


@pytest.mark.parametrize("weights_exist", [False, True])
def test_local_models_only_never_falls_back_to_download(tmp_path, monkeypatch, weights_exist):
    import types
    import trufact_alignment.segmentation as segmentation
    from trufact_alignment.seg_cache import image_key

    model_path = tmp_path / "custom-local"
    if weights_exist:
        model_path.write_bytes(b"stand-in weights")
    fake_cellpose = types.ModuleType("cellpose")
    fake_cellpose.models = types.SimpleNamespace(MODEL_DIR=tmp_path)
    monkeypatch.setitem(sys.modules, "cellpose", fake_cellpose)
    calls = []
    def get_model(name, gpu):
        calls.append((name, gpu))
        model = seg_worker._Standin(STANDIN)
        model.device = "cpu"
        return model
    monkeypatch.setattr(segmentation, "get_model", get_model)
    image = _img(20)
    params = SegParams(model="custom-local", gpu=False)
    job = tmp_path / "job.npz"
    manifest = dict(use_cache=False, items=[dict(index=0, key=image_key(image), params=params.to_dict())])
    np.savez(job, manifest=json.dumps(manifest), img_0=image)
    output = io.StringIO()
    with redirect_stdout(output):
        seg_worker.main(["--job", str(job), "--cache", str(tmp_path / "cache"), "--local-models-only"])
    events = [json.loads(line) for line in output.getvalue().splitlines() if line.startswith("{")]
    if weights_exist:
        assert calls == [(str(model_path.resolve()), False)]
        assert next(e for e in events if e["event"] == "model")["device"] == "cpu"
        assert any(e["event"] == "done" for e in events)
    else:
        assert not calls
        assert "not available locally" in next(e for e in events if e["event"] == "error")["error"]


def test_worker_found_from_any_cwd(tmp_path, monkeypatch):
    """The worker is `python -m trufact_alignment.seg_worker`, run in the package's parent
    directory, so the package is found without being installed and whatever the client's
    own working directory is (Issue 10)."""
    monkeypatch.chdir(tmp_path)
    res, st = masks_for_batch([_img(12)], [SegParams()], cache=SegCache(tmp_path / "c"), standin=STANDIN)
    assert res[0].source == "cellpose" and st.exit_code == 0, st.stderr_tail
    assert st.command[1:3] == ["-m", "trufact_alignment.seg_worker"]
    assert (seg_worker.WORKER_CWD / "trufact_alignment" / "__init__.py").is_file()


def test_module_import_is_light():
    import subprocess
    import os
    code = ("import sys, trufact_alignment.seg_worker; "
            "print(sorted(k for k in ('skimage', 'roifile', 'cellpose', 'torch', 'streamlit') if k in sys.modules))")
    env = dict(os.environ, PYTHONPATH=str(seg_worker.WORKER_CWD))          # the repo root, as pytest.ini has it
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == "[]", out.stdout


def _versioned_worker(version):
    # A real subprocess with a different package identity; Cellpose is not required.
    return ["-c", "import sys; import trufact_alignment.seg_cache as c; "
            f"c._CELLPOSE_VERSION={version!r}; "
            "from trufact_alignment.seg_worker import main; rc=main(); "
            "assert 'torch' not in sys.modules and 'cellpose' not in sys.modules; sys.exit(rc)"]


@pytest.mark.parametrize("persistent", [True, False])
def test_worker_identity_collects_results_when_parent_version_differs(tmp_path, monkeypatch, persistent):
    from trufact_alignment import seg_cache
    import tempfile
    monkeypatch.setattr(seg_cache, "_CELLPOSE_VERSION", "none")
    monkeypatch.setattr(seg_worker, "WORKER_ARGS", _versioned_worker("4.2.1.1"))
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    cache = SegCache(tmp_path / "cache") if persistent else None
    img, params = _img(15), SegParams()
    results, stats = masks_for_batch([img], [params], cache=cache, standin=STANDIN)
    assert stats.exit_code == 0 and stats.cellpose_version == "4.2.1.1"
    assert results[0].error is None and results[0].source == "cellpose"
    np.testing.assert_array_equal(results[0].masks, _ref(img))
    assert seg_cache.cellpose_version() == "none"
    if persistent:
        assert cache.get(img, params) is None
        np.testing.assert_array_equal(SegCache(cache.root, cellpose_version="4.2.1.1").get(img, params), _ref(img))
    else:
        assert not list(tmp_path.rglob("*.npz"))  # temporary transport removed


def test_external_python_checks_its_own_cache_and_invalidates_upgrades(tmp_path, monkeypatch):
    from trufact_alignment import seg_cache
    monkeypatch.setattr(seg_cache, "_CELLPOSE_VERSION", "none")
    monkeypatch.setattr(seg_worker, "WORKER_ARGS", _versioned_worker("4.2.1.1"))
    img, params = _img(16), SegParams()
    cache = SegCache(tmp_path / "cache")
    cache.put(img, params, np.zeros_like(img))  # a parent-environment entry must not win
    results, stats = masks_for_batch([img], [params], cache=cache, python=sys.executable, standin=STANDIN)
    assert stats.exit_code == 0 and results[0].source == "cellpose"
    np.testing.assert_array_equal(results[0].masks, _ref(img))
    # With no stand-in, a miss would import real Cellpose and fail the worker assertion.
    monkeypatch.delenv(seg_worker.STANDIN_ENV, raising=False)
    progress = []
    results, stats = masks_for_batch([img], [params], cache=cache, python=sys.executable,
                                     progress=lambda done, total, i: progress.append((done, total, i)))
    assert stats.exit_code == 0 and stats.model_load_s is None
    assert results[0].source == "cache" and results[0].error is None
    assert progress == [(1, 1, 0)]
    np.testing.assert_array_equal(results[0].masks, _ref(img))
    monkeypatch.setattr(seg_worker, "WORKER_ARGS", _versioned_worker("4.2.1.2"))
    results, stats = masks_for_batch([img], [params], cache=cache, python=sys.executable, standin=STANDIN)
    assert stats.exit_code == 0 and stats.cellpose_version == "4.2.1.2"
    assert results[0].source == "cellpose" and results[0].error is None
    assert cache.stats()["n_files"] == 3  # parent version, old worker, upgraded worker


def test_external_python_keeps_cache_hits_when_cellpose_import_fails(tmp_path, monkeypatch):
    from trufact_alignment import seg_cache

    monkeypatch.setattr(seg_cache, "_CELLPOSE_VERSION", "none")
    monkeypatch.delenv(seg_worker.STANDIN_ENV, raising=False)
    # Run the real worker, but fail only its Cellpose import, without relying on a
    # broken installation in the test environment.
    worker_code = """
import importlib
import sys
from trufact_alignment import seg_cache, seg_worker

seg_cache._CELLPOSE_VERSION = '4.2.1.1'
original_import = importlib.import_module
def broken_cellpose(name, *args, **kwargs):
    if name == 'cellpose':
        raise ImportError('simulated broken Cellpose dependency')
    return original_import(name, *args, **kwargs)
importlib.import_module = broken_cellpose
sys.exit(seg_worker.main())
"""
    monkeypatch.setattr(seg_worker, "WORKER_ARGS", ["-c", worker_code])
    images, params = [_img(17), _img(18)], SegParams()
    cache = SegCache(tmp_path / "cache")
    worker_cache = SegCache(cache.root, cellpose_version="4.2.1.1")
    expected = _ref(images[0])
    worker_cache.put(images[0], params, expected)
    progress = []

    results, stats = masks_for_batch(
        images, [params] * 2, cache=cache, python=sys.executable,
        progress=lambda done, total, i: progress.append((done, total, i)),
    )

    assert results[0].error is None and results[0].source == "cache"
    np.testing.assert_array_equal(results[0].masks, expected)
    assert results[1].masks is None
    assert "ImportError: simulated broken Cellpose dependency" in results[1].error
    assert stats.exit_code != 0 and stats.cellpose_version == "4.2.1.1"
    assert stats.import_s is not None and stats.import_s > 0
    assert stats.model_load_s is None
    assert progress == [(1, 2, 0), (2, 2, 1)]
    assert worker_cache.stats()["n_files"] == 1
    np.testing.assert_array_equal(worker_cache.get(images[0], params), expected)
    assert seg_cache.cellpose_version() == "none"


@pytest.mark.parametrize("params", [{}, {"diameter": 9}])
def test_partial_parameter_mapping_uses_worker_defaults_and_cache(tmp_path, params):
    image = _img(21)
    cache = SegCache(tmp_path / "cache")
    first, stats = masks_for_batch([image], [params], cache=cache, standin=STANDIN)
    assert stats.exit_code == 0 and first[0].error is None
    np.testing.assert_array_equal(first[0].masks, _ref(image))
    second, stats = masks_for_batch([image], [SegParams.from_dict(params)], cache=cache)
    assert second[0].source == "cache" and stats.exit_code is None


def test_progress_cancellation_reaps_running_worker(tmp_path, monkeypatch):
    import subprocess
    import time
    class Cancel(BaseException):
        pass
    code = "import json,time; print(json.dumps(dict(event='done',index=0)),flush=True); time.sleep(30)"
    monkeypatch.setattr(seg_worker, "WORKER_ARGS", ["-c", code])
    actual_popen = subprocess.Popen
    children = []
    def tracked(*args, **kwargs):
        child = actual_popen(*args, **kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(seg_worker.subprocess, "Popen", tracked)
    def cancel(*args):
        raise Cancel("rerun")
    started = time.monotonic()
    try:
        with pytest.raises(Cancel, match="rerun"):
            masks_for_batch([_img(1)], [SegParams()], cache=SegCache(tmp_path / "cache"), progress=cancel)
        assert len(children) == 1 and children[0].poll() is not None
        assert children[0].stdout.closed
        assert time.monotonic() - started < 15
        assert not list((tmp_path / "tmp").glob("segjob_*"))
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.wait()


def test_parent_model_read_error_preserves_other_masks(tmp_path, monkeypatch):
    original = seg_worker.model_identity
    def identity(name):
        if name == "unreadable":
            raise PermissionError("weights are unreadable")
        return original(name)
    monkeypatch.setattr(seg_worker, "model_identity", identity)
    image = _img(1)
    cache = SegCache(tmp_path / "cache")
    cache.put(image, SegParams(), _ref(image))
    progress = []
    masks, stats = masks_for_batch([image] * 3,
        [SegParams(model="unreadable"), SegParams(), SegParams(model="unreadable")],
        cache=cache, given=[None, None, _ref(image)], progress=lambda *args: progress.append(args))
    assert "could not read model weights" in masks[0].error
    assert [m.source for m in masks] == ["", "cache", "masks"]
    assert stats.exit_code is None and len(progress) == 3


def test_unicode_worker_protocol_overrides_inherited_console_encoding(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONIOENCODING", "ascii")
    code = ("import json,sys; print('细胞模型 μ',flush=True); "
            "print(json.dumps(dict(event='error',index=0,error='权重不存在'),ensure_ascii=False),flush=True); "
            "print('分割记录',file=sys.stderr,flush=True)")
    monkeypatch.setattr(seg_worker, "WORKER_ARGS", ["-c", code])
    result, stats = masks_for_batch([_img(1)], [SegParams()], cache=SegCache(tmp_path / "中文缓存"),
                                    source_names=["图片 μ.tif"])
    assert stats.exit_code == 0 and result[0].error == "权重不存在"
    assert stats.stderr_tail == "分割记录"


def test_fused_worker_falls_back_with_unmodified_image_and_preserves_cache(tmp_path, monkeypatch):
    from trufact_alignment.seg_cache import image_key
    version = "4.2.1.1"
    monkeypatch.setattr(seg_worker, "cellpose_version", lambda: version)
    monkeypatch.setitem(sys.modules, "cellpose", object())
    images = [_img(i).astype(np.float32) for i in range(2)]
    items = [dict(index=i, key=image_key(img), params=SegParams().to_dict())
             for i, img in enumerate(images)]
    job = tmp_path / "job.npz"
    np.savez(job, manifest=json.dumps({"items": items}), img_0=images[0], img_1=images[1])
    attempts = []
    class Broken:
        def _trufact_masks(self, arr, params):
            attempts.append("fast")
            arr.fill(0)
            raise RuntimeError("simulated unsupported driver")
    def native(name, gpu, local):
        attempts.append((name, gpu, local))
        return seg_worker._Standin(STANDIN)
    monkeypatch.setattr(seg_worker, "_try_accelerated", lambda *args: Broken())
    monkeypatch.setattr(seg_worker, "_native_model", native)
    cache = SegCache(tmp_path / "cache", cellpose_version=version)
    for _ in range(2):
        assert seg_worker.main(["--job", str(job), "--cache", str(cache.root), "--local-models-only"]) == 0
        for img in images:
            np.testing.assert_array_equal(cache.get(img, SegParams()), _ref(img))
    assert attempts == ["fast", ("cpsam", True, True)]


def test_fused_worker_keeps_custom_models_versions_settings_and_cpu_native(monkeypatch):
    def check(name="cpsam", gpu=True, version="4.2.1.1", **options):
        items = [dict(index=0, params=SegParams(**options))]
        assert seg_worker._try_accelerated(name, gpu, version, items, {0: _img(5)}) is None
    check(gpu=False)
    check(name="my_model")
    check(version="4.1.1")
    check(diameter=8)
    check(flow_threshold=0.)
    monkeypatch.setenv("TRUFACT_NATIVE_CELLPOSE", "1")
    check()
