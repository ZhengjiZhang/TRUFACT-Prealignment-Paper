# -*- coding: utf-8 -*-
"""seg_worker.py -- Cellpose in a separate process (Issue 8c-1b).

Why a process: Cellpose brings PyTorch, its libraries and a CUDA context into whatever
process loads it, and none of that can be given back from inside the process -- Python
cannot unload a C extension and PyTorch does not expose the CUDA context. Dropping the
model (8c-1's release_models) returned about 0.5 GB of a 10 GB footprint. A process that
exits gives everything back, at once, by the operating system's rules.

The design, in one line: the only channel between the two processes is the segmentation
cache (seg_cache.SegCache).

    client (GUI / CLI, never imports torch)          worker (this file, run as a module)
    ---------------------------------------          -----------------------------------
    masks_for_batch(images, params, ...)
      given masks?  -> "masks"
      local cache hit? -> "cache" (explicit external Python checks inside the worker)
      the rest      -> job.npz  ----------------->   python -m trufact_alignment.seg_worker
                                                              --job job.npz --cache DIR
                                                       import cellpose, load the model once
                                                       per (model, gpu), segment each image,
                                                       cache.put(...), one JSON line per step
                       <---- stdout: start (Cellpose version) / import (timing) / model / done (source) / error / exit
      cache.get(..., worker identity)                exits -> OS reclaims torch + CUDA + all
      -> [MaskResult], stats(peak RSS, timings, ...)

Per-image failures are reported as "error" events and leave the other images alone; a
worker that dies (import failure, crash) leaves every pending image with the exit code and
the tail of its stderr as the error. stderr goes to a file (Cellpose's progress bars would
fill a pipe), stdout is the protocol. Temporary files live under <cache root>/../tmp and
are removed afterwards; with cache=None a throw-away cache directory is used.

    --standin THRESHOLD   tests only: a threshold + label segmenter instead of Cellpose,
                          on the identical code path (also via $TRUFACT_SEG_STANDIN).
"""
from __future__ import annotations
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from trufact_alignment.seg_cache import SegCache, image_key, cellpose_version
from trufact_alignment.model_identity import model_identity

# The worker is started as `python -m trufact_alignment.seg_worker ...` from the directory
# that holds the package (the repo root), which `-m` puts on the worker's sys.path -- so the
# package is found whether or not it is pip-installed. Tests swap WORKER_ARGS for a script.
WORKER_ARGS = ["-m", "trufact_alignment.seg_worker"]
WORKER_CWD = Path(__file__).resolve().parents[1]
STANDIN_ENV = "TRUFACT_SEG_STANDIN"


# =========================================================================== #
# Client side
# =========================================================================== #
@dataclass
class MaskResult:
    masks: Optional[np.ndarray] = None
    source: str = ""                                    # "masks" | "cache" | "cellpose" | ""
    error: Optional[str] = None
    seconds: float = 0.0                                # the worker's time on this image
    model_identity: Optional[str] = None                 # actual worker weights, not the parent's file


@dataclass
class WorkerStats:
    """What the segmentation process reported (None values = it never ran)."""
    n_items: int = 0
    exit_code: Optional[int] = None
    seconds: Optional[float] = None                     # wall-clock of the whole process
    import_s: Optional[float] = None                    # worker setup + import cellpose/torch
    model_load_s: Optional[float] = None                # loading the model weights (sum over groups)
    peak_rss_mb: Optional[float] = None
    cellpose_version: Optional[str] = None               # reported by the interpreter doing the work
    stderr_tail: str = ""
    command: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return dict(n_items=self.n_items, exit_code=self.exit_code, seconds=self.seconds,
                    import_s=self.import_s, model_load_s=self.model_load_s,
                    peak_rss_mb=self.peak_rss_mb, cellpose_version=self.cellpose_version,
                    stderr_tail=self.stderr_tail)


def masks_for_batch(images: Sequence[np.ndarray], params: Sequence, *, given=None, cache=None,
                    source_names=None, progress: Optional[Callable[[int, int, int], None]] = None,
                    python: Optional[str] = None, standin: Optional[float] = None,
                    keep_tmp: bool = False):
    """The masks of several images: per image, given masks > the cache > Cellpose in ONE
    worker process for all the images that need it. Returns ([MaskResult], WorkerStats).
    `given[i]` is a shape-checked mask or None; `cache` a SegCache or None (then a throw-away
    cache directory is used and removed); `progress(done, total, index)` counts ALL images,
    including given masks, cache hits and failed images, as each is resolved.
    With an explicit `python`, the worker checks cache entries in its own Cellpose
    version namespace before importing Cellpose. Results use its reported identity."""
    n = len(images)
    if len(params) != n:
        raise ValueError("one SegParams per image")
    # Parent and worker must hash the same complete parameters, even for a
    # partial mapping supplied through the public API.
    from trufact_alignment.segmentation import SegParams
    params = [SegParams.from_dict(p.to_dict() if hasattr(p, "to_dict") else p).to_dict()
              for p in params]
    given = list(given) if given is not None else [None] * n
    names = list(source_names) if source_names is not None else [""] * n
    results = [MaskResult() for _ in range(n)]
    stats = WorkerStats()
    completed = 0

    def report_resolved(i):
        nonlocal completed
        completed += 1
        if progress is not None:
            progress(completed, n, i)

    if standin is None and os.environ.get(STANDIN_ENV):
        standin = float(os.environ[STANDIN_ENV])

    keys = [None] * n
    todo: List[int] = []
    identities = {}
    for i in range(n):
        img = images[i]
        if given[i] is not None:
            m = np.asarray(given[i])
            if tuple(m.shape) != tuple(img.shape):
                results[i] = MaskResult(error=f"given masks are {m.shape[1]}x{m.shape[0]} px but the image "
                                              f"is {img.shape[1]}x{img.shape[0]} px")
            else:
                results[i] = MaskResult(m, "masks")
            report_resolved(i)
            continue
        keys[i] = image_key(img)
        if cache is not None and python is None:
            name = params[i].get("model", "cpsam")
            try:
                if name not in identities:
                    identities[name] = model_identity(name)
            except OSError as exc:
                results[i] = MaskResult(error=f"could not read model weights: {exc}")
                report_resolved(i)
                continue
            m = cache.get(img, params[i], key=keys[i], model_identity=identities[name])
            if m is not None:
                results[i] = MaskResult(m, "cache", model_identity=identities[name])
                report_resolved(i)
                continue
        todo.append(i)
    if not todo:
        return results, stats

    # ---- the job file + the worker process ---------------------------------------- #
    work_cache = cache
    tmp_root = (cache.root.parent if cache is not None else Path(tempfile.gettempdir()) / "trufact") / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="segjob_", dir=str(tmp_root)))
    proc = None
    try:
        if work_cache is None:
            work_cache = SegCache(tmp_dir / "cache")
        job = tmp_dir / "job.npz"
        manifest = dict(use_cache=cache is not None,
                        items=[dict(index=i, key=keys[i], source_name=names[i],
                                    params=params[i])
                               for i in todo])
        np.savez(job, manifest=json.dumps(manifest), **{f"img_{i}": np.asarray(images[i]) for i in todo})
        cmd = [python or sys.executable, *WORKER_ARGS, "--job", str(job), "--cache", str(work_cache.root)]
        if standin is not None:
            cmd += ["--standin", str(standin)]
        stats.command = cmd
        stats.n_items = len(todo)
        err_path = tmp_dir / "stderr.txt"
        t0 = time.perf_counter()
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        done_idx: List[int] = []
        with open(err_path, "w", encoding="utf-8") as err_f:
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err_f, text=True, encoding="utf-8", env=env,
                                        cwd=str(WORKER_CWD))
            except OSError as e:                       # no such interpreter
                stats.exit_code, stats.stderr_tail = -1, f"could not start {cmd[0]}: {e}"
                for i in todo:
                    results[i] = MaskResult(error=f"segmentation process could not start: {e}")
                    report_resolved(i)
                return results, stats
            for line in proc.stdout:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                kind = ev.get("event")
                if kind == "start":
                    stats.import_s = ev.get("import_s")
                    stats.cellpose_version = ev.get("cellpose_version")
                elif kind == "import":
                    stats.import_s = ev.get("import_s")
                elif kind == "model":
                    stats.model_load_s = (stats.model_load_s or 0.0) + float(ev.get("load_s", 0.0))
                elif kind == "done":
                    i = int(ev["index"]); done_idx.append(i)
                    results[i].seconds = float(ev.get("seconds", 0.0))
                    results[i].source = ev.get("source", "cellpose")
                    results[i].model_identity = ev.get("model_identity")
                    report_resolved(i)
                elif kind == "error":
                    i = int(ev["index"]); done_idx.append(i)
                    results[i] = MaskResult(error=str(ev.get("error", "segmentation failed")))
                    report_resolved(i)
                elif kind == "exit":
                    stats.peak_rss_mb = ev.get("peak_rss_mb")
            proc.wait()
        stats.exit_code = int(proc.returncode)
        stats.seconds = time.perf_counter() - t0
        try:
            tail = err_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
            stats.stderr_tail = "\n".join(tail[-12:])
        except OSError:
            pass

        # ---- collect: what the worker wrote is read back from the cache ------------- #
        result_cache = SegCache(work_cache.root, cellpose_version=stats.cellpose_version)
        for i in todo:
            if results[i].error is not None:
                continue
            m = result_cache.get(images[i], params[i], key=keys[i],
                                 model_identity=results[i].model_identity) if i in done_idx else None
            if m is not None:
                results[i].masks = m
            elif stats.exit_code != 0:
                results[i] = MaskResult(error=f"segmentation process failed (exit code {stats.exit_code})"
                                              + (f": {stats.stderr_tail.splitlines()[-1]}" if stats.stderr_tail else ""))
            else:
                results[i] = MaskResult(error="segmentation process ended without a result for this image")
            if i not in done_idx:
                report_resolved(i)
    finally:
        # Streamlit rerun/stop signals inherit BaseException. Always stop and reap
        # the worker before removing its job/cache files, while preserving the signal.
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            finally:
                if proc.stdout is not None:
                    proc.stdout.close()
        if not keep_tmp:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return results, stats


# =========================================================================== #
# Worker side (python -m trufact_alignment.seg_worker)
# =========================================================================== #
class _Standin:
    """Tests only: threshold + connected components, so the whole protocol runs without
    Cellpose (same eval signature, same code path through segment_array)."""
    def __init__(self, threshold):
        self.threshold = float(threshold)

    def eval(self, img, channels=None, **kw):
        from scipy import ndimage
        masks, _ = ndimage.label(img > self.threshold)
        return masks.astype(np.int32), None, None


def _peak_rss_mb() -> Optional[float]:
    try:
        import psutil
        mi = psutil.Process().memory_info()
        peak = getattr(mi, "peak_wset", None)          # Windows: peak working set
        if peak:
            return float(peak) / 2 ** 20
        return float(mi.rss) / 2 ** 20
    except Exception:                                  # noqa: BLE001
        pass
    try:
        import resource
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(ru) / (2 ** 20 if sys.platform == "darwin" else 1024)
    except Exception:                                  # noqa: BLE001
        return None


def _emit(**ev):
    sys.stdout.write(json.dumps(ev) + "\n")
    sys.stdout.flush()


def _native_model(name, gpu, local_only):
    from trufact_alignment.segmentation import get_model
    if local_only:
        from cellpose import models
        model_path = Path(name)
        cached_path = Path(models.MODEL_DIR) / name
        if not model_path.is_file() and not cached_path.is_file():
            raise FileNotFoundError(f"Model weights are not available locally: {name}. "
                                    "Choose an existing model file or install its weights in Cellpose first.")
        name = str((model_path if model_path.is_file() else cached_path).resolve())
    return get_model(name, gpu)


def _try_accelerated(name, gpu, version, items, images):
    """The native route remains authoritative outside the tested 2-D configuration."""
    if (not gpu or name != "cpsam" or version != "4.2.1.1"
            or os.environ.get("TRUFACT_NATIVE_CELLPOSE") == "1"):
        return None
    from trufact_alignment.segmentation import SegParams
    defaults = SegParams().eval_kwargs()
    if any(it["params"].eval_kwargs() != defaults or images[it["index"]].ndim != 2
           for it in items):
        return None
    try:
        from importlib import metadata
        if metadata.version("torch") not in ("2.12.1+cu130", "2.12.1+cu132"):
            return None
        from trufact_alignment._cpsam_cuda import load_fused
        return load_fused(version)
    except Exception as exc:
        print(f"Using native Cellpose ({type(exc).__name__}: {exc})", file=sys.stderr)
        return None


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="TRU-FACT segmentation worker (see the module doc)")
    ap.add_argument("--job", required=True, help="job .npz written by masks_for_batch")
    ap.add_argument("--cache", required=True, help="segmentation cache directory to write into")
    ap.add_argument("--standin", type=float, default=None, help="tests only: threshold segmenter")
    ap.add_argument("--local-models-only", action="store_true",
                    help="Require existing model weights; do not let Cellpose download a model.")
    a = ap.parse_args(argv)
    t_start = time.perf_counter()

    with np.load(a.job, allow_pickle=False) as z:
        manifest = json.loads(str(z["manifest"]))
        images = {int(it["index"]): np.asarray(z[f"img_{int(it['index'])}"]) for it in manifest["items"]}
    version = cellpose_version()
    cache = SegCache(a.cache, cellpose_version=version)

    t0 = time.perf_counter()
    from trufact_alignment.segmentation import SegParams, segment_array
    items = [dict(it, params=SegParams.from_dict(it["params"])) for it in manifest["items"]]
    pending, cached = [], []
    identities = {}
    _emit(event="start", pid=os.getpid(), n=len(items), import_s=time.perf_counter() - t0,
          cellpose_version=version)
    for it in items:
        try:
            name = it["params"].model
            if name not in identities:
                identities[name] = model_identity(name)
            it["model_identity"] = identities[name]
        except OSError as exc:
            _emit(event="error", index=it["index"], error=f"could not read model weights: {exc}")
            continue
        hit = (cache.get(images[it["index"]], it["params"], key=it["key"], model_identity=it["model_identity"])
               if manifest.get("use_cache", True) else None)
        (cached if hit is not None else pending).append(it)

    k = 0
    for it in cached:
        k += 1
        _emit(event="done", index=it["index"], k=k, seconds=0.0, source="cache", model_identity=it["model_identity"])
    # Publish cache hits before importing Cellpose: an import failure must only
    # fail the pending images. Keep the import duration even when it raises.
    if pending and a.standin is None:
        import importlib
        try:
            importlib.import_module("cellpose")
        finally:
            _emit(event="import", import_s=time.perf_counter() - t0)
    groups: Dict[tuple, list] = {}
    for it in pending:
        groups.setdefault((it["params"].model, it["params"].gpu), []).append(it)
    for (model_name, gpu), group in groups.items():
        t0 = time.perf_counter()
        try:
            model = None
            if a.standin is not None:
                model = _Standin(a.standin)
            elif len(groups) == 1:
                model = _try_accelerated(model_name, gpu, version, group, images)
            fast = model is not None and a.standin is None
            if model is None:
                model = _native_model(model_name, gpu, a.local_models_only)
        except Exception as e:                         # noqa: BLE001
            for it in group:
                k += 1
                _emit(event="error", index=it["index"], k=k, error=f"could not load the model: {type(e).__name__}: {e}")
            continue
        _emit(event="model", model=model_name, gpu=bool(gpu),
              accelerated=fast, device=str(getattr(model, "device", "unknown")), load_s=time.perf_counter() - t0)
        for it in group:
            k += 1
            i = int(it["index"])
            _emit(event="image", index=i)
            t1 = time.perf_counter()
            try:
                if fast:
                    try:
                        # Cellpose can normalize its input in place. Always
                        # preserve the original for retries and cache keys.
                        masks = model._trufact_masks(np.array(images[i], np.float32, copy=True), it["params"])
                    except Exception as exc:
                        print(f"Retrying with native Cellpose ({type(exc).__name__}: {exc})", file=sys.stderr)
                        fast = False
                        model = None
                if not fast:
                    if model is None:
                        # Release hooks and buffers before retrying this frame.
                        import gc
                        gc.collect()
                        model = _native_model(model_name, gpu, a.local_models_only)
                    masks = segment_array(images[i], it["params"], model=model)
                path = cache.put(images[i], it["params"], masks, source_name=it.get("source_name"), key=it["key"],
                                 model_identity=it["model_identity"])
                if path is None:
                    raise OSError(f"could not write the cache entry in {cache.root}")
                _emit(event="done", index=i, k=k, seconds=time.perf_counter() - t1,
                      n_cells=int(masks.max()), accelerated=fast, source="cellpose", model_identity=it["model_identity"])
            except Exception as e:                     # noqa: BLE001
                _emit(event="error", index=i, k=k, error=f"{type(e).__name__}: {e}")
    _emit(event="exit", peak_rss_mb=_peak_rss_mb(), seconds=time.perf_counter() - t_start)
    return 0


if __name__ == "__main__":
    sys.exit(main())
