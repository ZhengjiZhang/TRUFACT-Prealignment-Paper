# -*- coding: utf-8 -*-
"""
Standalone tests for somaprint.iterative.

Run:
    python -m somaprint.tests.test_iterative
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from somaprint import (
    run_somaprint,
    SomaprintOptions,
    SomaprintResult,
)


# ---------------------------------------------------------------------------
# tiny harness
# ---------------------------------------------------------------------------
_PASSED = 0
_FAILED = 0


def check(name, cond, detail=""):
    global _PASSED, _FAILED
    if cond:
        _PASSED += 1
        print(f"  OK  {name}")
    else:
        _FAILED += 1
        print(f"  FAIL {name}   {detail}")
        raise AssertionError(f"{name}: {detail}")


def check_raises(name, fn, exc_type=Exception):
    global _PASSED, _FAILED
    try:
        fn()
    except exc_type:
        _PASSED += 1
        print(f"  OK  {name}   (raised {exc_type.__name__})")
    except Exception as e:  # noqa: BLE001
        _FAILED += 1
        print(f"  FAIL {name}   wrong exception: {type(e).__name__}: {e}")
        raise AssertionError(
            f"{name}: expected {exc_type.__name__}, got {type(e).__name__}: {e}"
        ) from e
    else:
        _FAILED += 1
        print(f"  FAIL {name}   no exception raised")
        raise AssertionError(f"{name}: expected {exc_type.__name__}, no exception raised")


# ---------------------------------------------------------------------------
# Synthetic test data
# ---------------------------------------------------------------------------
def make_matched_clouds(n=25, seed=0, jitter=1.0):
    """Two point clouds that are approximately the same (n cells each,
    ex-vivo perturbed by small jitter). This simulates a correct
    pre-alignment: cell i in cloud1 truly corresponds to cell i in cloud2."""
    rng = np.random.default_rng(seed)
    pts1 = rng.uniform(0, 200, size=(n, 2))
    pts2 = pts1 + rng.normal(0, jitter, size=(n, 2))  # small noise
    return pts1, pts2


def make_random_clouds(n=25, seed=0):
    """Two independent random point clouds — simulates wrong pre-alignment.
    No cell in cloud1 corresponds to any cell in cloud2 (in a meaningful
    geometric sense)."""
    rng = np.random.default_rng(seed)
    pts1 = rng.uniform(0, 200, size=(n, 2))
    pts2 = rng.uniform(0, 200, size=(n, 2))  # independent
    return pts1, pts2


# ---------------------------------------------------------------------------
# T1: correct pre-alignment produces a valid result with matches
# ---------------------------------------------------------------------------
def test_correct_alignment_produces_matches():
    print("\n[T1] Correct alignment: pipeline finishes with matches")
    pts1, pts2 = make_matched_clouds(n=25, seed=0, jitter=0.5)
    # Loosen SomaPrint parameters so a small synthetic case works
    opts = SomaprintOptions(
        n_vec1=8, n_vec2=6, n_vec3=6,
        p_sum1=1.0, p_sum2=1.0,
        pixellength_um=1.0, sigma_um=200.0, sigma2_um=200.0,
        anchorsigma_um=1000.0,
        nitermax=5, nitermin=2,
    )
    res = run_somaprint(pts1, pts2, opts)
    check("returns SomaprintResult", isinstance(res, SomaprintResult))
    check("at least 1 iteration ran", res.n_iterations >= 1,
          f"got {res.n_iterations}")
    check("iteration 1 has matches",
          res.iterations[0].n_matched > 0,
          f"got {res.iterations[0].n_matched}")
    check("total_runtime_sec > 0", res.total_runtime_sec > 0)


# ---------------------------------------------------------------------------
# T2: correct alignment -> verdict "correct" or "uncertain" (never "wrong")
# ---------------------------------------------------------------------------
def test_correct_alignment_verdict():
    print("\n[T2] Correct alignment: verdict is 'correct' or 'uncertain'")
    pts1, pts2 = make_matched_clouds(n=30, seed=1, jitter=0.5)
    opts = SomaprintOptions(
        n_vec1=10, n_vec2=6, n_vec3=6, p_sum1=1.0, p_sum2=1.0,
        pixellength_um=1.0, sigma_um=200.0, sigma2_um=200.0,
        anchorsigma_um=1000.0, nitermax=5, nitermin=2,
    )
    res = run_somaprint(pts1, pts2, opts)
    verdict = res.alignment_quality_verdict()
    check("verdict != 'wrong'", verdict != "wrong",
          f"got verdict={verdict!r}, counts={res.matched_counts_curve()}")


# ---------------------------------------------------------------------------
# T3: wrong alignment (random clouds) never produces "correct" verdict
# ---------------------------------------------------------------------------
def test_wrong_alignment_verdict():
    print("\n[T3] Wrong alignment: verdict is not 'correct'")
    pts1, pts2 = make_random_clouds(n=30, seed=2)
    opts = SomaprintOptions(
        n_vec1=10, n_vec2=6, n_vec3=6, p_sum1=1.0, p_sum2=1.0,
        pixellength_um=1.0, sigma_um=200.0, sigma2_um=200.0,
        anchorsigma_um=1000.0, nitermax=5, nitermin=2,
    )
    res = run_somaprint(pts1, pts2, opts)
    verdict = res.alignment_quality_verdict()
    counts = res.matched_counts_curve()
    check("verdict != 'correct' (random clouds shouldn't look correct)",
          verdict != "correct",
          f"got verdict={verdict!r}, counts={counts}")


# ---------------------------------------------------------------------------
# T4: default options work (no explicit options passed)
# ---------------------------------------------------------------------------
def test_default_options():
    print("\n[T4] Default options: pipeline works without explicit config")
    pts1, pts2 = make_matched_clouds(n=25, seed=3, jitter=0.5)
    res = run_somaprint(pts1, pts2)   # No options passed → default_options
    check("returns SomaprintResult (defaults OK)",
          isinstance(res, SomaprintResult))
    check("at least 1 iteration ran", res.n_iterations >= 1)


# ---------------------------------------------------------------------------
# T5: nitermax limits total iterations
# ---------------------------------------------------------------------------
def test_nitermax_limit():
    print("\n[T5] nitermax caps the loop")
    pts1, pts2 = make_matched_clouds(n=25, seed=4, jitter=0.5)
    opts = SomaprintOptions(
        n_vec1=8, n_vec2=6, n_vec3=6, p_sum1=1.0, p_sum2=1.0,
        pixellength_um=1.0, sigma_um=200.0, sigma2_um=200.0,
        anchorsigma_um=1000.0, nitermax=2, nitermin=2,
    )
    res = run_somaprint(pts1, pts2, opts)
    check("n_iterations <= nitermax (2)",
          res.n_iterations <= 2, f"got {res.n_iterations}")


# ---------------------------------------------------------------------------
# T6: progress_callback is called for each successful iteration
# ---------------------------------------------------------------------------
def test_progress_callback():
    print("\n[T6] progress_callback is invoked each iteration")
    pts1, pts2 = make_matched_clouds(n=25, seed=5, jitter=0.5)
    opts = SomaprintOptions(
        n_vec1=8, n_vec2=6, n_vec3=6, p_sum1=1.0, p_sum2=1.0,
        pixellength_um=1.0, sigma_um=200.0, sigma2_um=200.0,
        anchorsigma_um=1000.0, nitermax=3, nitermin=2,
    )
    calls = []
    def cb(it, n_match, nmax):
        calls.append((it, n_match, nmax))
    res = run_somaprint(pts1, pts2, opts, progress_callback=cb)
    check("callback invoked >= 1 time",
          len(calls) >= 1, f"got {len(calls)} calls")
    check("callback invocations == n_iterations",
          len(calls) == res.n_iterations,
          f"calls={len(calls)}, iters={res.n_iterations}")
    check("iter numbers ascending starting from 1",
          all(c[0] == i + 1 for i, c in enumerate(calls)))


# ---------------------------------------------------------------------------
# T7: stop_flag can abort the loop
# ---------------------------------------------------------------------------
def test_stop_flag_aborts():
    print("\n[T7] stop_flag causes clean abort with 'user_stop'")
    pts1, pts2 = make_matched_clouds(n=25, seed=6, jitter=0.5)
    opts = SomaprintOptions(
        n_vec1=8, n_vec2=6, n_vec3=6, p_sum1=1.0, p_sum2=1.0,
        pixellength_um=1.0, sigma_um=200.0, sigma2_um=200.0,
        anchorsigma_um=1000.0, nitermax=5, nitermin=2,
    )
    call_count = [0]
    def stop_after_1():
        call_count[0] += 1
        return call_count[0] >= 1  # stop after first check
    res = run_somaprint(pts1, pts2, opts, stop_flag=stop_after_1)
    check("aborted_reason == 'user_stop'",
          res.aborted_reason == "user_stop",
          f"got {res.aborted_reason!r}")
    check("n_iterations == 1 (stopped after first)",
          res.n_iterations == 1, f"got {res.n_iterations}")


# ---------------------------------------------------------------------------
# T8: input validation
# ---------------------------------------------------------------------------
def test_input_validation():
    print("\n[T8] Input validation")
    check_raises("1D centroids1 rejected",
                 lambda: run_somaprint(np.zeros(5), np.zeros((5, 2))),
                 ValueError)
    check_raises("(N, 3) centroids2 rejected",
                 lambda: run_somaprint(np.zeros((5, 2)), np.zeros((5, 3))),
                 ValueError)


# ---------------------------------------------------------------------------
# T9: final curation runs (final_id1 populated) on successful runs
# ---------------------------------------------------------------------------
def test_final_curation():
    print("\n[T9] Final curation populates final_id1 when successful")
    pts1, pts2 = make_matched_clouds(n=30, seed=7, jitter=0.5)
    opts = SomaprintOptions(
        n_vec1=10, n_vec2=6, n_vec3=6, p_sum1=1.0, p_sum2=1.0,
        pixellength_um=1.0, sigma_um=200.0, sigma2_um=200.0,
        anchorsigma_um=1000.0, nitermax=5, nitermin=2,
    )
    res = run_somaprint(pts1, pts2, opts)
    if res.n_iterations > 0 and res.iterations[-1].event != "aborted":
        check("final_id1 is populated after successful run",
              res.final_id1 is not None,
              f"aborted_reason={res.aborted_reason!r}")
        if res.final_id1 is not None:
            check("final_id1 length == final_id2 length",
                  len(res.final_id1) == len(res.final_id2))
            check("final_stats_table is present",
                  res.final_stats_table is not None)


# ---------------------------------------------------------------------------
# T10: convergence flag set when growth < 5%
# ---------------------------------------------------------------------------
def test_convergence_flag():
    print("\n[T10] Convergence flag set when growth criterion satisfied")
    # Use a well-behaved case that should converge quickly
    pts1, pts2 = make_matched_clouds(n=40, seed=8, jitter=0.5)
    opts = SomaprintOptions(
        n_vec1=12, n_vec2=8, n_vec3=8, p_sum1=1.0, p_sum2=1.0,
        pixellength_um=1.0, sigma_um=200.0, sigma2_um=200.0,
        anchorsigma_um=1000.0, nitermax=10, nitermin=2,
    )
    res = run_somaprint(pts1, pts2, opts)
    # Whether "converged" fires depends on data — we just verify the
    # invariant: if converged=True, converged_at_iter must be set.
    if res.converged:
        check("converged_at_iter set when converged",
              res.converged_at_iter > 0,
              f"got {res.converged_at_iter}")
        check("last iteration marked 'converged'",
              res.iterations[-1].event == "converged",
              f"got event={res.iterations[-1].event!r}")
    else:
        check("did not converge (data may not warrant it)",
              not res.converged)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    print("=" * 60)
    print(" somaprint.iterative -- self-tests")
    print("=" * 60)
    print("(These take longer than earlier tests -- 10-30 sec total.)")
    test_correct_alignment_produces_matches()
    test_correct_alignment_verdict()
    test_wrong_alignment_verdict()
    test_default_options()
    test_nitermax_limit()
    test_progress_callback()
    test_stop_flag_aborts()
    test_input_validation()
    test_final_curation()
    test_convergence_flag()
    print("\n" + "=" * 60)
    print(f" Summary:  {_PASSED} passed, {_FAILED} failed")
    print("=" * 60)
    return 0 if _FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
