# -*- coding: utf-8 -*-
"""Issue 7: align_planes (cross-plane parallelism) -- worker processes (a pool of one, a
pool of two) give exactly the in-process results; failures are values; a CUDA failure inside
a plane falls back to the CPU backend; the GUI's image-width mirror is reproduced.
plan_run: "auto" takes CUDA whenever available for full candidate coverage;
automatic CUDA workers are trimmed to amortise context startup."""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np
import pytest

from trufact_alignment import asterism
from trufact_alignment import backend_cuda
from trufact_alignment.align_planes import (align_planes, run_plane, flip_fn_for, auto_workers, work_share,
                          PlaneResult, MAX_AUTO_WORKERS, plan_run, RunPlan, CUDA_MIN_PLANES_PER_WORKER,
                          memory_fit, available_memory_mb, MEM_FRACTION, MEM_PER_WORKER_MB)

PLENTY = 10 ** 6            # MB of "available memory" for tests that are not about memory
_SYN = np.load(Path(__file__).resolve().parent / "fixtures" / "synthetic_pairs.npz")
from trufact_alignment.decision import SomaPrintParams
from _synth import FIXTURE_SPECS
from make_golden import GUI, PRIOR_ERR, band_for
from trufact_alignment.verify_select import AlignParams


def _params(truth_s, **over):
    prior = truth_s * (1.0 + PRIOR_ERR)
    kw = dict(scale_prior=prior, scale_band_abs=band_for(prior), inlier_radius=GUI["inlier_thr"],
              k=GUI["k"], k_b=GUI["k_b"], n_neighbors=GUI["n_neighbors"], code_tol=GUI["code_tol"],
              max_hyp=GUI["max_hyp"], check_flip=True, refine_max_iters=GUI["refine_max_iters"], seed=GUI["seed"])
    kw.update(over)
    return AlignParams(**kw)


def _stack(sp):
    """4 planes for in-vivo A0: its true partner, two unrelated clouds, another fixture's B."""
    A = sp["A0"]; rng = np.random.default_rng(1)
    planes = [sp["B0"], rng.random((400, 2)) * 900, sp["B4"], rng.random((350, 2)) * 800]
    return A, planes, _params(float(sp["s0"]))


def _strip(ev_dict):
    return {k: v for k, v in ev_dict.items() if k != "timings"}


def _same(a, b):
    assert a.ok and b.ok and a.index == b.index
    assert a.sel.final_transform.s == b.sel.final_transform.s
    assert np.array_equal(a.sel.final_transform.R, b.sel.final_transform.R) and np.array_equal(a.sel.final_transform.t, b.sel.final_transform.t)
    assert a.sel.final_verify == b.sel.final_verify and a.sel.used_flip == b.sel.used_flip
    assert [c.to_dict() for c in a.sel.shortlist] == [c.to_dict() for c in b.sel.shortlist]
    assert _strip(a.ev.to_dict()) == _strip(b.ev.to_dict())
    assert a.wall > 0 and b.wall > 0


def test_pool_equals_in_process(synthetic_pairs):
    A, planes, p = _stack(synthetic_pairs)
    seen = []
    ref = align_planes(A, planes, p, sp=SomaPrintParams(), n_null=6, in_process=True,
                       progress=lambda d, n, r: seen.append((d, n, r.index)))
    assert [d for d, _, _ in seen] == [1, 2, 3, 4] and all(n == 4 for _, n, _ in seen)
    one = align_planes(A, planes, [p] * 4, sp=SomaPrintParams(), n_null=6, max_workers=1)   # a pool of one
    two = align_planes(A, planes, [p] * 4, sp=SomaPrintParams(), n_null=6, max_workers=2)
    assert [r.index for r in one] == [0, 1, 2, 3] == [r.index for r in two]
    expected_backend = "cuda" if backend_cuda.is_available() else "numba"
    assert plan_run(4, "auto", 1).backend == expected_backend == plan_run(4, "auto", 2).backend
    for a, b, c in zip(ref, one, two):
        _same(a, b); _same(a, c)
        assert b.backend_used == expected_backend == c.backend_used
        assert b.note is None and c.note is None
    # the true partner is plane 0 and is judged so; the others are noise
    assert ref[0].ev.sp_verdict == "correct" and ref[0].ev.final_verify > 150
    assert all(r.ev.final_verify < 20 for r in ref[1:])
    ws = work_share(two)
    assert ws["total"] > 0 and 0 <= ws["score"] <= ws["prealign"] <= ws["total"] and ws["somaprint"] > 0
    # workers report their resident memory (psutil is installed here); a few hundred MB
    assert ws["worker_rss_mb"] is not None and 50 < ws["worker_rss_mb"] < 4000
    assert all(r.rss_mb is not None for r in two)
    # the pool's start-up as seen from the parent: every result records when it arrived;
    # the first arrival minus its own work is the start-up (interpreter + imports + numba
    # cache); in-process runs have no start-up to speak of
    assert all(r.arrived is not None and r.arrived >= r.wall for r in two)
    assert ws["startup_s"] is not None and 0.0 <= ws["startup_s"] < 120.0 and ws["span_s"] >= ws["startup_s"]
    ws_ref = work_share(ref)
    assert ws_ref["startup_s"] is not None and ws_ref["startup_s"] < 1.0


def test_cuda_failure_falls_back_to_cpu(synthetic_pairs, monkeypatch):
    A, planes, p = _stack(synthetic_pairs)
    ref = run_plane(0, A, planes[0], AlignParams(**{**p.to_dict(), "backend": "numba"}), n_null=0)
    from numba.cuda.cudadrv.error import CudaDriverError
    # pretend a device exists but every CUDA call blows up (out of memory, driver error...)
    monkeypatch.setattr(backend_cuda, "is_available", lambda: True)
    monkeypatch.setattr(backend_cuda, "_count_inliers_cuda",
                        lambda *a, **k: (_ for _ in ()).throw(CudaDriverError("CUDA_ERROR_OUT_OF_MEMORY")))
    r = run_plane(0, A, planes[0], p, n_null=0)
    assert r.ok and r.backend_used == "numba" and r.note and "redone on numba" in r.note
    assert r.sel.final_transform.s == ref.sel.final_transform.s and r.sel.final_verify == ref.sel.final_verify
    assert r.sel.meta["candidate_budget"] == p.cpu_candidate_budget(len(A), len(planes[0]))
    # an explicit CPU request never touches CUDA; an explicit CUDA request also falls back
    r2 = run_plane(0, A, planes[0], AlignParams(**{**p.to_dict(), "backend": "numba"}), n_null=0)
    assert r2.ok and r2.note is None and r2.backend_used == "numba"
    r3 = run_plane(0, A, planes[0], AlignParams(**{**p.to_dict(), "backend": "cuda"}), n_null=0)
    assert r3.ok and r3.backend_used == "numba" and "cuda scoring failed" in r3.note


def test_failure_is_a_value_not_an_exception(synthetic_pairs):
    A, planes, p = _stack(synthetic_pairs)
    rng = np.random.default_rng(0)
    bad = rng.random((8, 2)) * 5000 + 10000                  # nothing to match
    out = align_planes(A, [planes[0], bad], p, sp=None, n_null=0, in_process=True)
    assert out[0].ok and not out[1].ok and out[1].error and out[1].sel is not None
    out2 = align_planes(A, [bad, planes[0]], p, sp=None, n_null=0, max_workers=2)
    assert not out2[0].ok and out2[0].error and out2[1].ok
    assert out2[1].sel.final_verify == out[0].sel.final_verify
    assert align_planes(A, [], p) == []
    with pytest.raises(ValueError):
        align_planes(A, planes, [p, p])


def test_flip_width_is_the_gui_mirror(synthetic_pairs):
    A = synthetic_pairs["A0"]
    W = 1024.0
    gui = A.copy().astype(np.float64); gui[:, 1] = (W - 1.0) - gui[:, 1]      # the GUI's expression
    f = flip_fn_for(W)
    assert np.array_equal(f(A), gui)
    assert flip_fn_for(None) is None
    r = run_plane(3, A, synthetic_pairs["B1"], _params(float(synthetic_pairs["s1"])), n_null=0, flip_width=W)
    assert isinstance(r, PlaneResult) and r.index == 3


def test_auto_workers_bounds():
    n = os.cpu_count() or 2
    assert 1 <= auto_workers(1) <= 1
    assert auto_workers(100) == max(1, min(n - 1, MAX_AUTO_WORKERS))
    assert auto_workers(3) <= 3


def test_plan_run_rule(monkeypatch):
    assert plan_run(50, "numba", 16, avail_mb=PLENTY) == RunPlan(16, "numba", None)
    assert plan_run(0, "numba").backend == "numba"
    with pytest.raises(ValueError):
        plan_run(5, "opencl")
    # no device: auto -> CPU with a reason; explicit CUDA is an error (as resolve_backend)
    monkeypatch.setattr(backend_cuda, "is_available", lambda: False)
    p = plan_run(50, "auto", 16, avail_mb=PLENTY)
    assert p.backend == "numba" and "no CUDA" in p.reason and p.workers == 16
    with pytest.raises(RuntimeError):
        plan_run(50, "cuda", 16, avail_mb=PLENTY)
    # a device: even a short stack gets full CUDA candidate coverage
    monkeypatch.setattr(backend_cuda, "is_available", lambda: True)
    assert plan_run(50, "auto", 16, avail_mb=PLENTY).backend == "cuda"
    assert plan_run(50, "auto", 5, avail_mb=PLENTY).backend == "cuda"              # exactly K
    assert plan_run(50, "auto", 4, avail_mb=PLENTY).backend == "cuda"
    assert plan_run(1, "auto", 1, avail_mb=PLENTY).backend == "cuda"
    assert plan_run(9, "auto", 1, avail_mb=PLENTY).backend == "cuda"
    assert plan_run(10, "auto", 1, avail_mb=PLENTY).backend == "cuda"
    p = plan_run(50, "auto", 16, avail_mb=PLENTY)
    assert "full candidate scoring" in p.reason and p.caption.startswith("cuda (auto")
    # explicit CUDA + automatic workers: only ceil(n / K) workers; an explicit count is kept
    p = plan_run(25, "cuda", None, avail_mb=PLENTY)
    assert p.backend == "cuda" and p.workers == min(3, auto_workers(25)) and (p.reason is None or "workers cut" in p.reason)
    assert plan_run(25, "cuda", 8, avail_mb=PLENTY) == RunPlan(8, "cuda", None)
    assert plan_run(200, "cuda", None, avail_mb=PLENTY).workers == auto_workers(200)   # enough planes for every worker
    # auto workers: the rule sees the auto count; a manual count never exceeds the planes
    assert plan_run(3, "auto", None, avail_mb=PLENTY).workers == 1
    assert plan_run(3, "numba", 32, avail_mb=PLENTY).workers == 3


def test_plan_run_memory_budget(monkeypatch):
    """No worker count, automatic or manual, exceeds MEM_FRACTION of the available memory
    at the backend's footprint; a cut is explained; unknown memory = no cut."""
    assert memory_fit("numba", None) is None
    assert memory_fit("numba", 4000) == int(4000 * MEM_FRACTION // MEM_PER_WORKER_MB["numba"]) == 8
    assert memory_fit("cuda", 4000) == 3 and memory_fit("numba", 10) == 1          # never below 1
    monkeypatch.setattr(backend_cuda, "is_available", lambda: False)
    p = plan_run(50, "numba", 16, avail_mb=4000)                                  # manual 16 -> 8
    assert p.workers == 8 and "workers cut from 16 to 8" in p.reason and "80%" in p.reason and "3.9 GB" in p.reason
    p = plan_run(50, "auto", None, avail_mb=2000)                                 # auto -> at most 4
    assert p.workers == min(4, auto_workers(50)) and ("workers cut" in p.reason or auto_workers(50) <= 4)
    assert plan_run(50, "numba", 16, avail_mb=PLENTY).reason is None              # plenty: untouched
    assert plan_run(50, "numba", 16, avail_mb=None).workers <= 16                 # measured now
    # CUDA: the larger footprint applies once CUDA is chosen (auto and explicit)
    monkeypatch.setattr(backend_cuda, "is_available", lambda: True)
    p = plan_run(100, "auto", 5, avail_mb=3000)          # 20 planes/worker -> cuda; 3000*0.8/1000 = 2
    assert p.backend == "cuda" and p.workers == 2 and "auto: CUDA available" in p.reason and "cut from 5 to 2" in p.reason
    p = plan_run(100, "cuda", 8, avail_mb=3000)
    assert p.backend == "cuda" and p.workers == 2 and "cut from 8 to 2" in p.reason
    # the measured number exists on this machine (psutil) and is sane
    a = available_memory_mb()
    assert a is None or a > 100
    # a plan with a cut count is what the pool actually gets: two planes, budget for one worker
    A, planes, prm = _stack(_SYN)
    plan = plan_run(2, "numba", 2, avail_mb=500)
    assert plan.workers == 1
    out = align_planes(A, planes[:2], prm, sp=None, n_null=0, plan=plan)
    assert len(out) == 2 and out[0].ok


def test_align_planes_rejects_mixed_backends(synthetic_pairs):
    A, planes, p = _stack(synthetic_pairs)
    with pytest.raises(ValueError):
        align_planes(A, planes[:2], [p, AlignParams(**{**p.to_dict(), "backend": "numba"})], sp=None, n_null=0)


def test_seed_reaches_the_evidence(synthetic_pairs, monkeypatch):
    """Review R10: AlignParams.seed used to stop at select_pose; evidence() (the random
    null poses) silently ran with its default seed 0. Now the plane's seed is handed on,
    and the same seed reproduces the null statistics while another seed draws differently."""
    from trufact_alignment import align_planes as ap
    seen = []
    real = ap.evidence

    def spy(*a, **kw):
        seen.append(kw.get("seed"))
        return real(*a, **kw)

    monkeypatch.setattr(ap, "evidence", spy)
    A, planes, p = _stack(synthetic_pairs)
    r7 = run_plane(0, A, planes[0], AlignParams(**{**p.to_dict(), "seed": 7}), n_null=4)
    r7b = run_plane(0, A, planes[0], AlignParams(**{**p.to_dict(), "seed": 7}), n_null=4)
    r9 = run_plane(0, A, planes[0], AlignParams(**{**p.to_dict(), "seed": 9}), n_null=4)
    assert seen == [7, 7, 9] and r7.ok and r9.ok
    assert (r7.ev.null_mean, r7.ev.null_max) == (r7b.ev.null_mean, r7b.ev.null_max)     # reproducible
    assert r7.ev.n_null == 4 and (r7.ev.null_mean, r7.ev.null_max) != (r9.ev.null_mean, r9.ev.null_max)


@pytest.mark.parametrize("backend", ["auto", "cuda", "numba"])
def test_algorithm_errors_are_not_retried_as_cuda_failures(monkeypatch, backend):
    from trufact_alignment import align_planes as module
    calls = []
    def broken(*args, **kwargs):
        calls.append(args[2].backend)
        raise ValueError("invalid geometry input")
    monkeypatch.setattr(module, "select_pose", broken)
    result = run_plane(0, np.zeros((4, 2)), np.zeros((4, 2)), AlignParams(scale_prior=1, scale_band_abs=.2, inlier_radius=5, backend=backend), n_null=0)
    assert not result.ok and result.note is None
    assert "ValueError: invalid geometry input" in result.error and calls == [backend]


def test_cuda_kernel_programming_error_is_not_marked_recoverable(monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("bad kernel input shape")
    monkeypatch.setattr(backend_cuda, "_count_inliers_cuda", broken)
    monkeypatch.setattr(backend_cuda, "cuda", object())
    with pytest.raises(ValueError, match="bad kernel input shape"):
        backend_cuda.count_inliers_cuda(None, None, None, None, None, None, None)


def test_stage_observer_preserves_results_and_precedes_somaprint(synthetic_pairs):
    A, planes, p = _stack(synthetic_pairs)
    reference = align_planes(A, planes[:1], p, sp=SomaPrintParams(), n_null=0, in_process=True)
    events = []
    seen = align_planes(A, planes[:1], p, sp=SomaPrintParams(), n_null=0, in_process=True,
        on_stage=lambda stage, index, selection: events.append((stage, index, selection)))
    assert [stage for stage, _, _ in events] == ["alignment", "alignment_ready", "somaprint"]
    assert events[1][2] is seen[0].sel
    _same(reference[0], seen[0])
    with pytest.raises(ValueError, match="in_process"):
        align_planes(A, planes[:1], p, on_stage=lambda *args: None)


def test_overlap_orders_callbacks_reuses_full_search_and_isolates_failure(synthetic_pairs, monkeypatch):
    import threading
    from trufact_alignment import align_planes as mod
    from dataclasses import replace
    A, planes, p = _stack(synthetic_pairs)
    p = replace(p, backend="numba")
    search = mod._search
    thread = threading.get_ident()
    calls = []
    def observe(*args):
        calls.append(threading.get_ident())
        if len(args[1]) == 400:
            raise ValueError("per-plane failure")
        return search(*args)
    monkeypatch.setattr(mod, "_search", observe)
    monkeypatch.setattr(mod, "_search_width", lambda *args: 2)
    # The verification core only requires one Numba thread per candidate search.
    results = []
    for overlap in (False, True):
        seen = []
        def stage(name, i, selection):
            assert threading.get_ident() == thread
            seen.append((i, name))
        calls.clear()
        out = align_planes(A, planes, p, sp=SomaPrintParams(), in_process=True,
                           flip_width=1024, on_stage=stage, overlap_search=overlap)
        assert len(calls) == len(planes)
        assert all((t != thread) == overlap for t in calls)
        assert [r.index for r in out] == list(range(len(planes)))
        assert out[1].error == "ValueError: per-plane failure"
        assert [i for i, name in seen if name == "alignment"] == list(range(len(planes)))
        results.append((out, seen))
    assert results[0][1] == results[1][1]
    for a, b in zip(results[0][0], results[1][0]):
        if a.index != 1:
            _same(a, b)


def test_search_width_guardrails(monkeypatch, synthetic_pairs):
    from dataclasses import replace
    import numba
    from trufact_alignment import align_planes as mod
    A, planes, p = _stack(synthetic_pairs)
    monkeypatch.delenv("TRUFACT_SERIAL_SEARCH", raising=False)
    monkeypatch.setattr(mod, "available_memory_mb", lambda: PLENTY)
    monkeypatch.setattr(numba, "get_num_threads", lambda: 12)
    monkeypatch.setattr(numba.config, "ENABLE_CUDASIM", 0)
    assert mod._search_width(A, planes, [p] * 4, 1024) == 4
    assert mod._search_width(A, planes[:1], [p]) == 0
    assert mod._search_width(A, planes, [p] * 3 + [replace(p, seed=p.seed + 1)]) == 0
    monkeypatch.setenv("TRUFACT_SERIAL_SEARCH", "1")
    assert mod._search_width(A, planes, [p] * 4) == 0
    monkeypatch.delenv("TRUFACT_SERIAL_SEARCH")
    monkeypatch.setattr(mod, "available_memory_mb", lambda: 153.)
    assert mod._search_width(A, planes, [p] * 4) == 0


def test_early_search_requires_identical_inputs_and_is_used_only_once(synthetic_pairs, monkeypatch):
    from dataclasses import replace
    from trufact_alignment import align_planes as mod
    A, planes, p = _stack(synthetic_pairs)
    p = replace(p, backend="numba")
    b = planes[0]
    buf = mod.SearchAhead()
    buf.prepare(A, b, p, 512)
    assert buf.take(A[::-1], b, p, 512) is None
    assert buf.take(A, b[::-1], p, 512) is None
    assert buf.take(A, b, p, 513) is None
    assert buf.take(A, b, replace(p, check_flip=False), 512) is None
    assert buf.take(A, np.nextafter(b, np.inf), p, 512) is None
    assert buf.used == 0
    ordinary = run_plane(0, A, b, p, sp=SomaPrintParams(), flip_width=512)
    def unexpected(*args, **kwargs):
        pytest.fail("recomputed a complete, identical search")
    monkeypatch.setattr(mod, "_search", unexpected)
    result, = align_planes(A, [b], p, sp=SomaPrintParams(), in_process=True,
                           flip_width=512, prepared_searches=buf)
    _same(ordinary, result)
    assert buf.used == 1 and buf.take(A, b, p, 512) is None
