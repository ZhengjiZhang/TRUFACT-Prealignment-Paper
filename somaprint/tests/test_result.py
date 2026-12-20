# -*- coding: utf-8 -*-
"""
Standalone tests for somaprint.result.

Run directly:
    python -m somaprint.tests.test_result
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from somaprint import IterationRecord, SomaprintResult


# ---------------------------------------------------------------------------
# tiny test harness
# ---------------------------------------------------------------------------
_PASSED = 0
_FAILED = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global _PASSED, _FAILED
    if cond:
        _PASSED += 1
        print(f"  OK  {name}")
    else:
        _FAILED += 1
        print(f"  FAIL {name}   {detail}")
        raise AssertionError(f"{name}: {detail}")


def check_raises(name: str, fn, exc_type=Exception) -> None:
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


def make_iteration_record(iter_idx: int, n_matched: int,
                          cutoff: float = 50.0) -> IterationRecord:
    """Helper: create a valid IterationRecord for testing."""
    ids = np.arange(n_matched, dtype=np.int64)
    tbl = pd.DataFrame({
        "id1": ids,
        "id2": ids + 100,
        "score": np.full(n_matched, 80.0),
        "posterior": np.full(n_matched, 0.01),
        "LR": np.full(n_matched, 0.03),
        "pvalue": np.full(n_matched, 0.005),
    })
    return IterationRecord(
        iter=iter_idx,
        n_matched=n_matched,
        cutoff=cutoff,
        lr_cut=0.05,
        null_mu=10.0,
        null_sigma=5.0,
        id_accepted_1=ids,
        id_accepted_2=ids + 100,
        per_pair_table=tbl,
    )


# ---------------------------------------------------------------------------
# T1: empty SomaprintResult defaults
# ---------------------------------------------------------------------------
def test_empty_result():
    print("\n[T1] Empty SomaprintResult defaults")
    r = SomaprintResult()
    check("iterations is empty list", r.iterations == [])
    check("n_iterations == 0", r.n_iterations == 0)
    check("n_final == 0", r.n_final == 0)
    check("converged is False", r.converged is False)
    check("converged_at_iter == -1", r.converged_at_iter == -1)
    check("aborted_reason is None", r.aborted_reason is None)
    check("total_runtime_sec == 0", r.total_runtime_sec == 0.0)
    check("last_iteration() is None", r.last_iteration() is None)


# ---------------------------------------------------------------------------
# T2: IterationRecord validation
# ---------------------------------------------------------------------------
def test_iteration_record_validation():
    print("\n[T2] IterationRecord __post_init__ validation")

    # Valid record
    rec = make_iteration_record(1, 5)
    check("valid record constructs OK", rec.n_matched == 5)

    # Mismatched id_accepted_1 vs id_accepted_2 length
    check_raises(
        "different length id arrays raises",
        lambda: IterationRecord(
            iter=1, n_matched=3, cutoff=1.0, lr_cut=0.05,
            null_mu=0.0, null_sigma=1.0,
            id_accepted_1=np.array([0, 1, 2]),
            id_accepted_2=np.array([100, 101]),  # only 2!
        ),
        ValueError,
    )

    # n_matched inconsistent with id arrays
    check_raises(
        "n_matched != len(id_accepted_1) raises",
        lambda: IterationRecord(
            iter=1, n_matched=5, cutoff=1.0, lr_cut=0.05,
            null_mu=0.0, null_sigma=1.0,
            id_accepted_1=np.array([0, 1, 2]),  # 3 elements, but n_matched=5
            id_accepted_2=np.array([100, 101, 102]),
        ),
        ValueError,
    )


# ---------------------------------------------------------------------------
# T3: add_iteration and matched_counts_curve
# ---------------------------------------------------------------------------
def test_add_iteration():
    print("\n[T3] add_iteration and matched_counts_curve")
    r = SomaprintResult()
    r.add_iteration(make_iteration_record(1, 50))
    r.add_iteration(make_iteration_record(2, 75))
    r.add_iteration(make_iteration_record(3, 82))

    check("n_iterations == 3", r.n_iterations == 3)
    check("matched_counts_curve == [50, 75, 82]",
          r.matched_counts_curve() == [50, 75, 82])
    check("last_iteration().iter == 3", r.last_iteration().iter == 3)


def test_cutoffs_curve():
    print("\n[T4] cutoffs_curve")
    r = SomaprintResult()
    r.add_iteration(make_iteration_record(1, 50, cutoff=40.0))
    r.add_iteration(make_iteration_record(2, 75, cutoff=45.0))
    r.add_iteration(make_iteration_record(3, 82, cutoff=48.0))
    check("cutoffs_curve == [40, 45, 48]",
          r.cutoffs_curve() == [40.0, 45.0, 48.0])


# ---------------------------------------------------------------------------
# T5-T7: alignment_quality_verdict
# ---------------------------------------------------------------------------
def test_verdict_correct_monotone():
    print("\n[T5] Verdict: monotone-growing curve -> 'correct'")
    r = SomaprintResult()
    for i, n in enumerate([50, 75, 82, 84], start=1):
        r.add_iteration(make_iteration_record(i, n))
    check("verdict == 'correct'",
          r.alignment_quality_verdict() == "correct",
          f"got {r.alignment_quality_verdict()!r}")
    check("is_alignment_correct_heuristic == True",
          r.is_alignment_correct_heuristic() is True)


def test_verdict_plateau_correct():
    print("\n[T6] Verdict: plateau (grow then flat) -> 'correct'")
    r = SomaprintResult()
    for i, n in enumerate([50, 75, 80, 80, 80], start=1):
        r.add_iteration(make_iteration_record(i, n))
    check("verdict == 'correct'",
          r.alignment_quality_verdict() == "correct",
          f"got {r.alignment_quality_verdict()!r}")


def test_verdict_wrong_collapse():
    print("\n[T7] Verdict: collapsing curve -> 'wrong'")
    r = SomaprintResult()
    for i, n in enumerate([50, 30, 15, 5], start=1):
        r.add_iteration(make_iteration_record(i, n))
    check("verdict == 'wrong'",
          r.alignment_quality_verdict() == "wrong",
          f"got {r.alignment_quality_verdict()!r}")
    check("is_alignment_correct_heuristic == False",
          r.is_alignment_correct_heuristic() is False)


def test_verdict_uncertain_small():
    print("\n[T8] Verdict: only 1 iteration -> 'uncertain'")
    r = SomaprintResult()
    r.add_iteration(make_iteration_record(1, 50))
    check("verdict == 'uncertain'",
          r.alignment_quality_verdict() == "uncertain",
          f"got {r.alignment_quality_verdict()!r}")


def test_verdict_tolerance():
    print("\n[T9] 10% dip within tolerance -> still 'correct'")
    r = SomaprintResult()
    # 100 -> 92 -> 95: small dip, but 92 >= 100*0.9 = 90 (within slack)
    for i, n in enumerate([100, 92, 95], start=1):
        r.add_iteration(make_iteration_record(i, n))
    check("verdict == 'correct' (10% slack)",
          r.alignment_quality_verdict() == "correct",
          f"got {r.alignment_quality_verdict()!r}")


# ---------------------------------------------------------------------------
# T10: n_final
# ---------------------------------------------------------------------------
def test_n_final():
    print("\n[T10] n_final property")
    r = SomaprintResult()
    check("n_final = 0 when not set", r.n_final == 0)
    r.final_id1 = np.arange(42, dtype=np.int64)
    r.final_id2 = np.arange(42, 84, dtype=np.int64)
    check("n_final = 42 when set", r.n_final == 42)


# ---------------------------------------------------------------------------
# T11: to_dict serialization
# ---------------------------------------------------------------------------
def test_to_dict_shape():
    print("\n[T11] to_dict produces JSON-friendly structure")
    r = SomaprintResult(converged=True, converged_at_iter=3, total_runtime_sec=12.5)
    r.add_iteration(make_iteration_record(1, 50))
    r.add_iteration(make_iteration_record(2, 75))
    r.add_iteration(make_iteration_record(3, 82))
    r.final_id1 = np.arange(80, dtype=np.int64)
    r.final_id2 = np.arange(80, 160, dtype=np.int64)

    d = r.to_dict()

    # Structural checks
    check("dict has 'iterations' key", "iterations" in d)
    check("dict has 'n_iterations' key", d.get("n_iterations") == 3)
    check("dict has 'n_final' key", d.get("n_final") == 80)
    check("dict has 'converged' == True", d.get("converged") is True)
    check("dict has 'converged_at_iter' == 3",
          d.get("converged_at_iter") == 3)
    check("dict has 'total_runtime_sec' == 12.5",
          d.get("total_runtime_sec") == 12.5)
    check("dict has 'matched_counts_curve' == [50, 75, 82]",
          d.get("matched_counts_curve") == [50, 75, 82])
    check("dict has 'alignment_quality_verdict' == 'correct'",
          d.get("alignment_quality_verdict") == "correct")
    check("dict has 'final_id1' as list",
          isinstance(d.get("final_id1"), list) and len(d["final_id1"]) == 80)

    # Iteration substructure
    it0 = d["iterations"][0]
    check("iteration 0 has 'iter' == 1", it0.get("iter") == 1)
    check("iteration 0 has 'n_matched' == 50", it0.get("n_matched") == 50)
    check("iteration 0 has 'per_pair_table' as dict (from pandas)",
          isinstance(it0.get("per_pair_table"), dict))


def test_to_dict_omits_score_matrices_by_default():
    print("\n[T12] to_dict omits score matrices by default")
    rec = make_iteration_record(1, 5)
    rec.score_weighted = np.random.rand(10, 20)
    rec.score_raw = np.random.rand(10, 20)

    r = SomaprintResult()
    r.add_iteration(rec)

    d_default = r.to_dict()
    check("score_weighted NOT in default dict",
          "score_weighted" not in d_default["iterations"][0])
    check("score_raw NOT in default dict",
          "score_raw" not in d_default["iterations"][0])

    d_full = r.to_dict(include_score_matrices=True)
    check("score_weighted IS in dict when requested",
          "score_weighted" in d_full["iterations"][0])
    check("score_weighted is a list-of-lists (JSON-friendly)",
          isinstance(d_full["iterations"][0]["score_weighted"], list))


# ---------------------------------------------------------------------------
# T13: JSON round-trip via json.dumps
# ---------------------------------------------------------------------------
def test_json_serializable():
    print("\n[T13] to_dict result is actually JSON-serializable")
    import json
    r = SomaprintResult(converged=True, converged_at_iter=2)
    r.add_iteration(make_iteration_record(1, 30))
    r.add_iteration(make_iteration_record(2, 45))

    d = r.to_dict()
    try:
        s = json.dumps(d)
        check("json.dumps succeeded", isinstance(s, str) and len(s) > 100)
    except (TypeError, ValueError) as e:
        check("json.dumps succeeded", False, str(e))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    print("=" * 60)
    print(" somaprint.result -- self-tests")
    print("=" * 60)
    test_empty_result()
    test_iteration_record_validation()
    test_add_iteration()
    test_cutoffs_curve()
    test_verdict_correct_monotone()
    test_verdict_plateau_correct()
    test_verdict_wrong_collapse()
    test_verdict_uncertain_small()
    test_verdict_tolerance()
    test_n_final()
    test_to_dict_shape()
    test_to_dict_omits_score_matrices_by_default()
    test_json_serializable()
    print("\n" + "=" * 60)
    print(f" Summary:  {_PASSED} passed, {_FAILED} failed")
    print("=" * 60)
    return 0 if _FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
