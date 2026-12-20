# -*- coding: utf-8 -*-
"""Cross-plane parallelism: run the per-plane pipeline (select_pose -> evidence, i.e.
everything after segmentation, SomaPrint included) for many ex-vivo planes at once.

    results = align_planes(A, planes, params, sp=..., n_null=6, max_workers=None)

The planes are distributed over a pool of worker PROCESSES (min(cores-1, n_planes, 16) by
default; `max_workers=1` is a pool of one). Every worker imports the core, aligns its planes
and returns PlaneResults. With the same resolved backend and parameters, results are
identical to running the planes one after another in this process.

Why always a separate process, even for one worker: the calling process typically also hosts
Cellpose / PyTorch, whose thread pools slow every small numpy operation of the alignment
several-fold (measured: 2.2 s -> 0.43 s per plane on the same machine). Workers are fresh
processes with BLAS limited to one thread and a bounded Numba pool per worker.
`in_process=True` runs the loop in the calling process instead (scripts, tests).

Backends: each worker scores candidates with the backend `params.backend` names. Several
processes may share the GPU, but each initialises its own CUDA context. "auto" takes
CUDA whenever available so even short stacks receive full candidate coverage. Automatic
worker counts are reduced to amortise contexts over CUDA_MIN_PLANES_PER_WORKER planes.
If CUDA fails inside a worker (no device, out of memory) that plane is
redone on the CPU backend and `PlaneResult.note` says so.

Memory: no worker count, automatic or manual, may exceed what MEM_FRACTION (80%) of the
memory available at launch holds at MEM_PER_WORKER_MB per process; a count that was cut
says so in the plan's reason. Each PlaneResult carries the worker's resident memory
(rss_mb) so the footprint constants can be checked against real runs.

`flip_width`: the GUI mirrors the in-vivo cloud about its image width, (W-1) - col. Pass W
(a plain number pickles; a closure would not); None = the core's default mirror x -> -x.
A failed plane is a PlaneResult with `error` set, never an exception out of the pool.
"""
from __future__ import annotations
from .backend_errors import ScoringBackendError
import os
import time
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, List, Optional, Sequence

import numpy as np

from trufact_alignment import asterism
from trufact_alignment import backend_cuda
from trufact_alignment.verify_select import select_pose, AlignParams, SelectResult
from trufact_alignment.decision import evidence, Evidence, SomaPrintParams

MAX_AUTO_WORKERS = 16
# A worker process pays ~1 s to create its CUDA context (contended when many start at
# once); CUDA then saves ~0.1 s of candidate scoring per plane. Below this many planes per
# worker the GPU costs more than it saves (measured: 50 planes / 16 workers, CUDA 10.5 s
# vs CPU 6.1 s wall).
CUDA_MIN_PLANES_PER_WORKER = 10
# Memory budget: worker processes may use this fraction of the memory available at launch,
# at a conservative per-process footprint (the core's imports incl. SomaPrint's sklearn /
# pandas ~0.2-0.3 GB, plus a CUDA context's host-side share). PlaneResult.rss_mb reports
# what a worker actually used, so these numbers can be checked against real runs.
MEM_FRACTION = 0.8
MEM_PER_WORKER_MB = {"numba": 400.0, "cuda": 1000.0}


def available_memory_mb():
    """Memory available right now (MB), or None when psutil is not installed."""
    try:
        import psutil
        return float(psutil.virtual_memory().available) / 2 ** 20
    except Exception:                                   # noqa: BLE001
        return None


def memory_fit(backend, avail_mb):
    """How many workers of this backend fit in MEM_FRACTION of `avail_mb` (>= 1), or None
    when the available memory is unknown."""
    if avail_mb is None:
        return None
    return max(1, int(float(avail_mb) * MEM_FRACTION // MEM_PER_WORKER_MB[backend]))


def process_rss_mb():
    """This process's resident memory (MB), or None without psutil."""
    try:
        import psutil
        return float(psutil.Process().memory_info().rss) / 2 ** 20
    except Exception:                                   # noqa: BLE001
        return None


_rss_mb = process_rss_mb


@dataclass(frozen=True)
class RunPlan:
    """How align_planes will run: worker count, the scoring backend every worker gets, and
    a one-line English reason whenever a rule decided "auto" or changed the worker count
    (the memory budget applies to a manual count too -- the run says so, never silently)."""
    workers: int
    backend: str                       # "numba" | "cuda" (never "auto")
    reason: Optional[str] = None

    @property
    def caption(self):
        return self.backend + (f" ({self.reason})" if self.reason else "")


def plan_run(n_planes, backend="auto", max_workers=None, avail_mb=None):
    """Resolve the worker count and scoring backend for a run over `n_planes` planes.

    backend "numba": CPU. "cuda": the GPU (raises if none, as resolve_backend does); with
    max_workers=None the worker count is cut to ceil(n / CUDA_MIN_PLANES_PER_WORKER) so
    each context is amortised. "auto": CUDA whenever a device is usable, else CPU.
    max_workers=None = the
    auto count (auto_workers); an explicit count is kept as given -- except that no count,
    automatic or manual, may exceed what MEM_FRACTION of the available memory holds at the
    backend's per-worker footprint (memory_fit). avail_mb: override the measured available
    memory (tests); None = measure now."""
    n = int(n_planes)
    if backend not in asterism.BACKENDS:
        raise ValueError(f"backend must be one of {asterism.BACKENDS}, got {backend!r}")
    manual = max_workers is not None
    workers = auto_workers(n) if not manual else max(1, min(int(max_workers), max(n, 1)))
    if n == 0:
        return RunPlan(workers=workers, backend=asterism.resolve_backend(backend))
    avail = available_memory_mb() if avail_mb is None else float(avail_mb)
    reasons: List[str] = []

    def cap(be):
        nonlocal workers
        fit = memory_fit(be, avail)
        if fit is not None and workers > fit:
            reasons.append(f"workers cut from {workers} to {fit}: {MEM_FRACTION:.0%} of {avail / 1024:.1f} GB "
                           f"free memory fits {fit} at ~{MEM_PER_WORKER_MB[be] / 1024:.1f} GB each")
            workers = fit

    if backend == "numba":
        cap("numba")
        return RunPlan(workers=workers, backend="numba", reason="; ".join(reasons) or None)
    if backend == "cuda" or (backend == "auto" and backend_cuda.is_available()):
        asterism.resolve_backend("cuda")                      # raises when no device
        if backend == "auto":
            reasons.append("auto: CUDA available; full candidate scoring")
        if not manual:
            fit = max(1, -(-n // CUDA_MIN_PLANES_PER_WORKER))      # ceil
            if fit < workers:
                reasons.append(f"workers cut to {fit} so each keeps the GPU busy")
                workers = fit
        cap("cuda")
        return RunPlan(workers=workers, backend="cuda", reason="; ".join(reasons) or None)
    # auto without a CUDA device retains the CPU budget and memory limit.
    cap("numba")
    reasons.append("auto: no CUDA device")
    return RunPlan(workers=workers, backend="numba", reason="; ".join(reasons))


@dataclass
class PlaneResult:
    index: int
    sel: Optional[SelectResult] = None
    ev: Optional[Evidence] = None
    error: Optional[str] = None
    note: Optional[str] = None         # e.g. "cuda failed (...): redone on numba"
    wall: float = 0.0                  # seconds, this plane, inside its worker
    rss_mb: Optional[float] = None     # the worker's resident memory after this plane (MB)
    arrived: Optional[float] = None    # seconds after the pool was created that this result reached
                                       # the parent (arrived - wall of the first result = start-up)

    @property
    def ok(self):
        return self.error is None and self.sel is not None and self.sel.ok and self.ev is not None

    @property
    def backend_used(self):
        return self.sel.backend_used if self.sel is not None else None


def _flip_cols(P, width):
    out = np.asarray(P, float).copy()
    out[:, 1] = (float(width) - 1.0) - out[:, 1]
    return out


def flip_fn_for(width):
    """The mirror select_pose should use: the GUI's image-width mirror, or the default."""
    return partial(_flip_cols, width=float(width)) if width is not None else None


def _search(A, B, params, flip_width):
    """An independent search. No callbacks, pairing, ranking or shared RNG here."""
    started = time.perf_counter()
    note = None
    try:
        sel = select_pose(A, B, params, flip_fn=flip_fn_for(flip_width))
    except ScoringBackendError as e:
        if params.backend == "numba":
            raise
        # a CUDA-side failure (no device after all, out of memory, driver error): CPU
        note = f"{params.backend} scoring failed ({type(e).__name__}: {e}); redone on numba"
        sel = select_pose(A, B, replace(params, backend="numba"), flip_fn=flip_fn_for(flip_width))
    return sel, note, time.perf_counter() - started


class SearchAhead:
    """Completed searches from this run, usable once after exact input checks.

    Store neither masks nor pairing decisions. The final job independently
    extracts the two filtered point clouds from its validated masks and
    derives its per-plane parameters. Only a byte-identical ordered pair,
    the same mirror width, settings and backend can consume a search.
    """
    def __init__(self):
        self._results = {}
        self.used = 0

    @staticmethod
    def _key(A, B, params, width):
        return (A.shape, A.tobytes(), B.shape, B.tobytes(), tuple(vars(params).items()), width)

    def prepare(self, A, B, params, width):
        A, B = (np.ascontiguousarray(x, float) for x in (A, B))
        key = self._key(A, B, params, width)
        result = _search(A, B, params, width)
        if result[1] is None and result[0].ok:
            self._results[key] = result

    def take(self, A, B, params, width):
        result = self._results.pop(self._key(A, B, params, width), None)
        if result is None:
            return None
        try:
            if result[0].backend_used != asterism.resolve_backend(params.backend):
                return None
        except ScoringBackendError:
            return None
        ready = Future()
        ready.set_result(result)
        self.used += 1
        return ready


def run_plane(index, A, B, params, sp=None, in_pixel_um=None, n_null=6, flip_width=None,
              on_stage=None, *, _pending=None):
    """The per-plane pipeline for ONE plane (what every worker runs): select_pose ->
    evidence. Returns a PlaneResult; exceptions become its `error`. A CUDA failure falls
    back to the CPU backend for this plane (recorded in `note`)."""
    t0 = time.perf_counter()
    note = None
    if on_stage is not None:
        on_stage("alignment", index, None)
    try:
        if _pending is None:
            sel, note, _ = _search(A, B, params, flip_width)
        else:
            sel, note, search_s = _pending.result()
            # Record work for this plane, independent of queueing behind previous layers.
            t0 = time.perf_counter() - search_s
        if not sel.ok:
            return PlaneResult(index=index, sel=sel, error=f"alignment failed: {sel.failure}",
                               note=note, wall=time.perf_counter() - t0, rss_mb=_rss_mb())
        if on_stage is not None:
            on_stage("alignment_ready", index, sel)
        stage_kwargs = ({"on_somaprint": lambda: on_stage("somaprint", index, None)}
                        if on_stage is not None else {})
        ev = evidence(sel.invivo_used, B, sel.final_transform, params, sel=sel, sp=sp,
                      in_pixel_um=in_pixel_um, n_null=n_null, seed=int(params.seed), **stage_kwargs)   # (review R10)
        return PlaneResult(index=index, sel=sel, ev=ev, note=note, wall=time.perf_counter() - t0,
                           rss_mb=_rss_mb())
    except Exception as e:                      # noqa: BLE001 -- reported, not raised
        return PlaneResult(index=index, error=f"{type(e).__name__}: {e}", note=note,
                           wall=time.perf_counter() - t0, rss_mb=_rss_mb())


def _worker(task):
    return run_plane(**task)


def auto_workers(n_planes):
    return max(1, min((os.cpu_count() or 2) - 1, int(n_planes), MAX_AUTO_WORKERS))


# Keep native BLAS/OpenMP at one thread. Numba uses its own pool, with a
# process-aware budget shared by the sequential stages of a plane.
_WORKER_ENV = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "NUMBA_THREADING_LAYER": "workqueue"}


def _worker_threads(workers):
    available = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    return max(1, min(8, available // max(1, workers)))


def _search_width(A, planes, params, flip_width=None):
    """Bound live searches by host memory, leaving room for the UI and SomaPrint.

    Budget every source triangle that survives the *existing* shape rules,
    with all of its neighbours, even if none will pass the ratio gate. The
    two orientations run sequentially. Reuse these exact source arrays in
    the worker threads. A small or unusual job can always run serially.
    """
    if len(planes) < 3 or os.environ.get("TRUFACT_SERIAL_SEARCH") == "1":
        return 0
    from numba import config, get_num_threads
    if config.ENABLE_CUDASIM or get_num_threads() < 4:
        return 0
    free = available_memory_mb()
    if not free or free < 320 or A.ndim != 2 or A.shape[1] != 2:
        return 0
    shapes = {(p.k, p.min_shape, p.min_sep, p.seed) for p in params}
    if len(shapes) != 1:
        return 0
    k, min_shape, min_sep, seed = shapes.pop()
    if not asterism._cacheable_source(A, k):
        return 0
    try:
        sources = [A]
        if any(p.check_flip for p in params):
            from trufact_alignment.verify_select import default_flip
            sources.append((flip_fn_for(flip_width) or default_flip)(A))
        triangles = max(len(asterism._source_triangles(
            src.tobytes(), k, min_shape, min_sep, seed)[0]) for src in sources)
    except Exception:
        # Report invalid geometry in the usual per-plane failure path.
        return 0
    slots = min(4, get_num_threads() // 2, len(planes))
    largest = max(triangles * p.n_neighbors * 224 +
                  len(B) * p.k_b * (p.k_b - 1) // 2 * 128 for B, p in zip(planes, params))
    per_search = max(96., largest / 2**20 + 32.)
    return max(0, min(slots, int((free * .7 - 96.) // per_search)))


def _search_threads(count):
    # Limit nested CPU work per independent task. Numba's mask is thread-local.
    from numba import set_num_threads
    set_num_threads(count)


def align_planes(A, planes: Sequence[Any], params, *, sp: Optional[SomaPrintParams] = None,
                 in_pixel_um=None, n_null=6, flip_width=None, max_workers=None,
                 progress=None, in_process=False, plan: Optional[RunPlan] = None, on_stage=None,
                 overlap_search=False, prepared_searches=None) -> List[PlaneResult]:
    """Align in-vivo cloud A to every plane in `planes` (a list of (M_i, 2) ex-vivo clouds).

    params : one AlignParams for all planes, or a list with one per plane (the GUI's scale
             prior is per plane). Their `backend` must agree; it is the run's requested
             backend, resolved ONCE for the whole run by plan_run (see the module doc).
    sp     : SomaPrintParams or None (no SomaPrint).
    max_workers : None = auto (cores-1, at most 16, at most n_planes); 1 = a pool of one.
    plan   : a RunPlan from plan_run (the GUI builds it first to show it); None = computed
             here from params[0].backend and max_workers.
    in_process : run in the calling process instead of a pool (scripts / tests); the
             backend is then resolved by select_pose itself (one process, one context).
    progress(done, total, result) is called in THIS process as each plane completes.
    Returns PlaneResults in plane order."""
    if on_stage is not None and not in_process:
        raise ValueError("Stage callbacks require in_process=True.")
    planes = list(planes)
    n = len(planes)
    if n == 0:
        return []
    plist = list(params) if isinstance(params, (list, tuple)) else [params] * n
    if len(plist) != n:
        raise ValueError(f"{len(plist)} AlignParams for {n} planes")
    if len({p.backend for p in plist}) != 1:
        raise ValueError("all planes of one run must request the same backend")
    A = np.ascontiguousarray(A, float)

    if in_process:
        out = []
        t_pool = time.perf_counter()
        ready = {}
        if prepared_searches is not None:
            for i, B in enumerate(planes):
                prepared = prepared_searches.take(A, np.ascontiguousarray(B, float), plist[i], flip_width)
                if prepared is not None:
                    ready[i] = prepared
        width = (_search_width(A, planes, plist, flip_width)
                 if overlap_search and n - len(ready) >= 3 else 0)
        # Compute only the independent transforms ahead. Preview, Verify
        # diagnostics, SomaPrint and progress stay on the consumer thread,
        # in input order. A failed search stays attached to its own plane.
        if width:
            from numba import get_num_threads
            threads = max(1, min(4, get_num_threads() // width))
            if width >= 2 and (plist[0].backend == "cuda" or
                               (plist[0].backend == "auto" and backend_cuda.is_available())):
                threads = 1
        with (ThreadPoolExecutor(max_workers=width, initializer=_search_threads,
                                 initargs=(threads,)) if width else nullcontext()) as pool:
            pending = {}
            for i, B in enumerate(planes):
                if pool is not None:
                    while len(pending) <= width and (j := i + len(pending)) < n:
                        pending[j] = ready.pop(j, None) or pool.submit(
                            _search, A, np.ascontiguousarray(planes[j], float), plist[j], flip_width)
                kwargs = {"on_stage": on_stage} if on_stage is not None else {}
                if pending:
                    kwargs["_pending"] = pending.pop(i)
                elif ready:
                    kwargs["_pending"] = ready.pop(i, None)
                r = run_plane(i, A, np.ascontiguousarray(B, float), plist[i], sp=sp,
                              in_pixel_um=in_pixel_um, n_null=n_null, flip_width=flip_width, **kwargs)
                r.arrived = time.perf_counter() - t_pool
                out.append(r)
                if progress is not None:
                    progress(len(out), n, r)
        return out

    if plan is None:
        plan = plan_run(n, plist[0].backend, max_workers)
    workers = plan.workers
    tasks = [dict(index=i, A=A, B=np.ascontiguousarray(B, float),
                  params=replace(plist[i], backend=plan.backend), sp=sp,
                  in_pixel_um=in_pixel_um, n_null=n_null, flip_width=flip_width)
             for i, B in enumerate(planes)]

    # worker processes: fresh (no Cellpose / PyTorch thread pools), one BLAS thread each
    env = {"NUMBA_NUM_THREADS": str(_worker_threads(min(workers, n))), **_WORKER_ENV}
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        import multiprocessing as mp
        results: List[Optional[PlaneResult]] = [None] * n
        done = 0
        t_pool = time.perf_counter()
        with ProcessPoolExecutor(max_workers=min(workers, n), mp_context=mp.get_context("spawn")) as ex:
            futs = {ex.submit(_worker, t): t["index"] for t in tasks}
            for f in as_completed(futs):
                i = futs[f]
                try:
                    r = f.result()
                except Exception as e:              # noqa: BLE001 -- a crashed worker
                    r = PlaneResult(index=i, error=f"worker: {type(e).__name__}: {e}")
                r.arrived = time.perf_counter() - t_pool
                results[i] = r
                done += 1
                if progress is not None:
                    progress(done, n, r)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return [r for r in results]            # type: ignore[misc]


def work_share(results):
    """Where the per-plane CPU/GPU time went, summed over planes: dict(prealign, score,
    somaprint, total) in seconds (the alignment phase's wall-clock is what the caller
    measures; these are shares of the work), plus worker_rss_mb = the largest resident
    memory any worker reported (None when unknown), startup_s = the pool's start-up as
    seen from the parent (the first result's arrival minus its own work: interpreter +
    imports + numba cache loading; None without results), and span_s = the last arrival."""
    pre = score = sp = 0.0
    rss = [r.rss_mb for r in results if r.rss_mb is not None]
    arrivals = [(r.arrived - r.wall, r.arrived) for r in results if r.arrived is not None]
    for r in results:
        if r.sel is not None:
            pre += float(r.sel.timings.get("total", 0.0))
            score += float(r.sel.timings.get("score", 0.0))
        if r.ev is not None:
            pre += float(r.ev.timings.get("inliers", 0.0)) + float(r.ev.timings.get("verify", 0.0))
            sp += float(r.ev.timings.get("somaprint", 0.0))
    return dict(prealign=pre, score=score, somaprint=sp, total=pre + sp,
                worker_rss_mb=(max(rss) if rss else None),
                startup_s=(max(0.0, min(a for a, _ in arrivals)) if arrivals else None),
                span_s=(max(b for _, b in arrivals) if arrivals else None))
