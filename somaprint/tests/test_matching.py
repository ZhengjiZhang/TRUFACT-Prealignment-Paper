# -*- coding: utf-8 -*-
"""
Standalone tests for somaprint.matching.

Run directly (no pytest needed):
    python -m somaprint.tests.test_matching
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from somaprint import greedy_one_to_one_match, MatchingResult


# ---------------------------------------------------------------------------
# tiny test harness
# ---------------------------------------------------------------------------
_PASSED = 0
_FAILED = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global _PASSED, _FAILED
    if cond:
        _PASSED += 1
        print(f"  ✓ {name}")
    else:
        _FAILED += 1
        print(f"  ✗ {name}   {detail}")
        raise AssertionError(f"{name}: {detail}")


def check_close(name: str, actual, expected, tol: float = 1e-9) -> None:
    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    if a.shape != e.shape:
        check(name, False, f"shape mismatch: {a.shape} vs {e.shape}")
        return
    diff = np.abs(a - e)
    ok = np.all(diff <= tol)
    check(name, ok, f"max diff = {diff.max()}\n"
                     f"     actual   = {a}\n"
                     f"     expected = {e}")


def check_raises(name: str, fn, exc_type=Exception) -> None:
    global _PASSED, _FAILED
    try:
        fn()
    except exc_type:
        _PASSED += 1
        print(f"  ✓ {name}   (raised {exc_type.__name__})")
    except Exception as e:  # noqa: BLE001
        _FAILED += 1
        print(f"  ✗ {name}   wrong exception: {type(e).__name__}: {e}")
        raise AssertionError(
            f"{name}: expected {exc_type.__name__}, got {type(e).__name__}: {e}"
        ) from e
    else:
        _FAILED += 1
        print(f"  ✗ {name}   no exception raised")
        raise AssertionError(f"{name}: expected {exc_type.__name__}, no exception raised")


# ---------------------------------------------------------------------------
# T1: hand-computed 3×3 matrix
# ---------------------------------------------------------------------------
def test_hand_computed_3x3():
    print("\n[T1] Hand-computed 3×3 matrix (greedy behavior)")
    # Row 0 best is col 1 (score 90). After that, row 0 zeroed.
    # Row 1 best is col 0 (score 70). Row 2 best is col 2 (score 40).
    S = np.array([
        [10, 90, 30],   # picks (0, 1) at score 90 first
        [70, 20, 50],   # then picks (1, 0) at score 70
        [15, 25, 40],   # then picks (2, 2) at score 40
    ], dtype=np.float64)

    r = greedy_one_to_one_match(S)

    check("n_matches = 3", r.n_matches == 3, f"got {r.n_matches}")
    check_close("id_cell1 = [0, 1, 2]", r.id_cell1, [0, 1, 2])
    check_close("id_cell2 = [1, 0, 2]", r.id_cell2, [1, 0, 2])
    check_close("best_scores = [90, 70, 40]", r.best_scores, [90, 70, 40])

    # 2nd-best in row 0 at time of pairing:
    #   [10, ZERO, 30] sorted desc = [30, 10, 0]  → wait, at match time row 0 not zeroed yet
    #   Actually at match time no columns are zeroed yet either! (first iter)
    #   Row 0 sorted: [90, 30, 10] → best=90, 2nd=30, 3rd=10
    check_close("secondbest[0] = 30 (row 0, no zeroing yet)",
                r.secondbest_scores[0], 30.0)
    check_close("thirdbest[0] = 10", r.thirdbest_scores[0], 10.0)

    # 2nd-best in row 1 at time of pairing:
    #   Col 1 was zeroed after iter 1. Row 1 now: [70, ZERO, 50]
    #   sorted desc: [70, 50, 0] → best=70, 2nd=50, 3rd=0
    check_close("secondbest[1] = 50 (col 1 zeroed)",
                r.secondbest_scores[1], 50.0)
    check_close("thirdbest[1] = 0", r.thirdbest_scores[1], 0.0)

    # Row 2 at time of pairing (col 1 and col 0 both zeroed):
    #   Row 2 now: [ZERO, ZERO, 40] → best=40, 2nd=0, 3rd=0
    check_close("secondbest[2] = 0", r.secondbest_scores[2], 0.0)


# ---------------------------------------------------------------------------
# T2: secondbest_global (unzeroed) matches hand computation
# ---------------------------------------------------------------------------
def test_secondbest_global():
    print("\n[T2] secondbest_global uses the ORIGINAL matrix (no zeroing)")
    S = np.array([
        [10, 90, 30],
        [70, 20, 50],
        [15, 25, 40],
    ], dtype=np.float64)

    r = greedy_one_to_one_match(S)

    # Row 0: raw sort desc [90, 30, 10] → 2nd = 30, col = 2
    # Row 1: raw sort desc [70, 50, 20] → 2nd = 50, col = 2
    # Row 2: raw sort desc [40, 25, 15] → 2nd = 25, col = 1
    check_close("secondbest_global = [30, 50, 25]",
                r.secondbest_scores_global, [30, 50, 25])
    check_close("secondbest_col_global = [2, 2, 1]",
                r.secondbest_col_global, [2, 2, 1])


# ---------------------------------------------------------------------------
# T3: identity matrix → diagonal matches
# ---------------------------------------------------------------------------
def test_identity_matrix():
    print("\n[T3] Identity scores → diagonal matching")
    # 5×5 identity: each cell perfectly matches itself
    S = np.eye(5, dtype=np.float64)
    r = greedy_one_to_one_match(S)

    check("n_matches = 5", r.n_matches == 5, f"got {r.n_matches}")
    check_close("id_cell1 = [0..4] (some order)", np.sort(r.id_cell1),
                np.arange(5))
    check_close("id_cell2 = [0..4]", np.sort(r.id_cell2), np.arange(5))
    # For identity matrix: match (i, i) with score 1.0
    check("all pairs are (i, i)", np.all(r.id_cell1 == r.id_cell2),
          f"id1={r.id_cell1}, id2={r.id_cell2}")
    check_close("all best_scores = 1", r.best_scores, np.ones(5))


# ---------------------------------------------------------------------------
# T4: positive_only stops at first zero max
# ---------------------------------------------------------------------------
def test_positive_only_stops_early():
    print("\n[T4] positive_only=True stops when max <= 0")
    # 3×3 with only 2 positive entries
    S = np.zeros((3, 3), dtype=np.float64)
    S[0, 2] = 5.0
    S[2, 0] = 3.0

    r = greedy_one_to_one_match(S, positive_only=True)
    check("n_matches = 2 (stopped after both positives consumed)",
          r.n_matches == 2, f"got {r.n_matches}")
    # Check specific pairs
    pairs = set(zip(r.id_cell1.tolist(), r.id_cell2.tolist()))
    check("pair (0, 2) captured", (0, 2) in pairs)
    check("pair (2, 0) captured", (2, 0) in pairs)


def test_positive_only_all_zero():
    print("\n[T5] All-zero matrix → no matches")
    S = np.zeros((4, 4), dtype=np.float64)
    r = greedy_one_to_one_match(S)
    check("n_matches = 0", r.n_matches == 0)
    check("id_cell1 empty", r.id_cell1.size == 0)
    check("best_scores empty", r.best_scores.size == 0)


# ---------------------------------------------------------------------------
# T6: rectangular matrix (N_in != N_ex)
# ---------------------------------------------------------------------------
def test_rectangular_matrix():
    print("\n[T6] Rectangular matrix: 3 in-vivo, 5 ex-vivo")
    # 3×5 where each in-vivo cell has a clear winner
    S = np.array([
        [1, 2, 9, 4, 5],    # picks col 2 (score 9)
        [8, 3, 4, 2, 1],    # picks col 0 (score 8)
        [1, 7, 2, 3, 4],    # picks col 1 (score 7)
    ], dtype=np.float64)

    r = greedy_one_to_one_match(S)
    check("n_matches = 3 (min(3, 5))", r.n_matches == 3, f"got {r.n_matches}")
    check_close("id_cell1 = [0, 1, 2]", np.sort(r.id_cell1), [0, 1, 2])
    # Verify each row went to its argmax
    pairs = dict(zip(r.id_cell1.tolist(), r.id_cell2.tolist()))
    check("row 0 → col 2", pairs[0] == 2)
    check("row 1 → col 0", pairs[1] == 0)
    check("row 2 → col 1", pairs[2] == 1)


def test_rectangular_reverse():
    print("\n[T7] Rectangular matrix: 5 in-vivo, 3 ex-vivo (more rows than cols)")
    # 5×3: only 3 columns to match to, so 3 in-vivo cells will win
    S = np.array([
        [9, 1, 2],
        [1, 8, 2],
        [1, 2, 7],
        [5, 1, 1],   # loses to row 0 for col 0
        [1, 5, 1],   # loses to row 1 for col 1
    ], dtype=np.float64)

    r = greedy_one_to_one_match(S)
    check("n_matches = 3 (min(5, 3))", r.n_matches == 3, f"got {r.n_matches}")
    check_close("id_cell1 = [0, 1, 2]", r.id_cell1, [0, 1, 2])
    check_close("id_cell2 = [0, 1, 2]", r.id_cell2, [0, 1, 2])


# ---------------------------------------------------------------------------
# T8: n_matches property and ratios
# ---------------------------------------------------------------------------
def test_n_matches_property():
    print("\n[T8] n_matches property")
    S = np.eye(4)
    r = greedy_one_to_one_match(S)
    check("n_matches property returns int", isinstance(r.n_matches, int))
    check("n_matches = 4", r.n_matches == 4)


def test_ratios_property():
    print("\n[T9] ratios = best / secondbest")
    S = np.array([
        [10, 5, 1],     # picked second: col 1 is already zeroed, 2nd=1
        [3, 20, 1],     # picked first: global maximum 20, 2nd=3
        [1, 1, 4],      # (2, 2) best=4, 2nd=0 (both cols zeroed) → ratio inf
    ], dtype=np.float64)
    r = greedy_one_to_one_match(S)
    ratios = r.ratios
    check_close("greedy row order = [1, 0, 2]", r.id_cell1, [1, 0, 2])
    check_close("greedy column order = [1, 0, 2]", r.id_cell2, [1, 0, 2])
    check_close("ratio[0] = 20/3", ratios[0], 20.0/3.0)
    check_close("ratio[1] = 10/1 = 10", ratios[1], 10.0)
    # ratio[2]: 4 / 0 = inf (huge number due to eps floor)
    check("ratio[2] > 1e10 (huge, 2nd = 0)", ratios[2] > 1e10,
          f"got {ratios[2]}")


# ---------------------------------------------------------------------------
# T10: does not mutate input
# ---------------------------------------------------------------------------
def test_does_not_mutate_input():
    print("\n[T10] Input matrix not mutated")
    S = np.array([
        [10, 90, 30],
        [70, 20, 50],
        [15, 25, 40],
    ], dtype=np.float64)
    S_orig = S.copy()
    _ = greedy_one_to_one_match(S)
    check_close("input matrix unchanged", S, S_orig)


# ---------------------------------------------------------------------------
# T11: input validation
# ---------------------------------------------------------------------------
def test_input_validation():
    print("\n[T11] Input validation")
    check_raises("1D input raises",
                 lambda: greedy_one_to_one_match(np.array([1, 2, 3])),
                 ValueError)
    check_raises("3D input raises",
                 lambda: greedy_one_to_one_match(np.zeros((2, 3, 4))),
                 ValueError)


# ---------------------------------------------------------------------------
# T12: edge case — single row or column
# ---------------------------------------------------------------------------
def test_single_row():
    print("\n[T12] 1×5 single-row matrix")
    S = np.array([[1, 5, 3, 8, 2]], dtype=np.float64)
    r = greedy_one_to_one_match(S)
    check("n_matches = 1", r.n_matches == 1)
    check("pair = (0, 3)", (r.id_cell1[0], r.id_cell2[0]) == (0, 3))
    check_close("best = 8", r.best_scores[0], 8.0)
    check_close("secondbest = 5", r.secondbest_scores[0], 5.0)


def test_single_column():
    print("\n[T13] 5×1 single-column matrix")
    S = np.array([[1], [5], [3], [8], [2]], dtype=np.float64)
    r = greedy_one_to_one_match(S)
    check("n_matches = 1", r.n_matches == 1)
    check("pair = (3, 0)", (r.id_cell1[0], r.id_cell2[0]) == (3, 0))
    # Only 1 column → no 2nd best
    check("secondbest is NaN (only 1 col)",
          np.isnan(r.secondbest_scores[0]))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    print("=" * 60)
    print(" somaprint.matching — self-tests")
    print("=" * 60)
    test_hand_computed_3x3()
    test_secondbest_global()
    test_identity_matrix()
    test_positive_only_stops_early()
    test_positive_only_all_zero()
    test_rectangular_matrix()
    test_rectangular_reverse()
    test_n_matches_property()
    test_ratios_property()
    test_does_not_mutate_input()
    test_input_validation()
    test_single_row()
    test_single_column()
    print("\n" + "=" * 60)
    print(f" Summary:  {_PASSED} passed, {_FAILED} failed")
    print("=" * 60)
    return 0 if _FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
