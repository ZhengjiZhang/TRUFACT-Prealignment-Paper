# -*- coding: utf-8 -*-
"""
Standalone tests for somaprint.scoring.

Run:
    python -m somaprint.tests.test_scoring
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from somaprint import compute_somaprint_round1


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


def check_close(name, actual, expected, tol=1e-9):
    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    if a.shape != e.shape:
        check(name, False, f"shape mismatch: {a.shape} vs {e.shape}")
        return
    d = float(np.abs(a - e).max()) if a.size else 0.0
    check(name, d <= tol, f"max diff = {d}\n     actual   = {a}\n     expected = {e}")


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
# helper: generate a small random point cloud
# ---------------------------------------------------------------------------
def random_cloud(n: int, seed: int = 0, scale: float = 100.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(0, scale, size=(n, 2))


# ---------------------------------------------------------------------------
# T1: identical inputs -> diagonal is 100
# ---------------------------------------------------------------------------
def test_identical_clouds_diagonal_is_100():
    print("\n[T1] Same point cloud on both sides -> diagonal score = 100")
    pts = random_cloud(20, seed=42)
    sw, sr = compute_somaprint_round1(pts, pts, n_vec=5, p_sum=1.0,
                                        sigma_px=1e9)  # huge sigma -> no spatial penalty
    diag_sr = np.diag(sr)
    diag_sw = np.diag(sw)
    check_close("all diagonal raw scores == 100",
                diag_sr, np.full(20, 100.0), tol=1e-9)
    check_close("all diagonal weighted scores == 100 (sigma huge)",
                diag_sw, np.full(20, 100.0), tol=1e-6)


# ---------------------------------------------------------------------------
# T2: identical inputs -> off-diagonals < 100
# ---------------------------------------------------------------------------
def test_off_diagonal_below_diagonal():
    print("\n[T2] Off-diagonal scores are lower than diagonal")
    pts = random_cloud(15, seed=1)
    sw, sr = compute_somaprint_round1(pts, pts, n_vec=5, p_sum=1.0,
                                        sigma_px=1e9)
    # For each row, the raw diagonal should be the max
    diag_is_row_max = np.all(np.argmax(sr, axis=1) == np.arange(15))
    check("diagonal is row max in every row", diag_is_row_max)
    diag_gt_off = True
    for i in range(15):
        row = sr[i].copy()
        row[i] = -np.inf
        diag_gt_off &= sr[i, i] > row.max()
    check("diagonal strictly > any off-diagonal", diag_gt_off)


# ---------------------------------------------------------------------------
# T3: spatial penalty decreases score with distance
# ---------------------------------------------------------------------------
def test_spatial_penalty():
    print("\n[T3] Weighted score < raw score when cells are far apart")
    pts1 = random_cloud(10, seed=0, scale=10.0)
    # Shift cloud 2 by 100 units so the spatial penalty is active
    pts2 = pts1 + np.array([100.0, 0.0])
    sw, sr = compute_somaprint_round1(pts1, pts2, n_vec=4, p_sum=1.0,
                                        sigma_px=20.0)
    # Raw scores should be relatively high (identical geometry, just shifted)
    check("raw scores mostly > 90 (identical geometry)",
          float(sr.diagonal().mean()) > 90.0,
          f"mean diagonal raw = {sr.diagonal().mean()}")
    # But weighted scores are basically zero due to 100 px shift vs sigma=20
    check("weighted diagonal near 0 (sigma << shift)",
          float(sw.max()) < 1e-3,
          f"max weighted = {sw.max()}")


# ---------------------------------------------------------------------------
# T4: sigma tunes penalty softness
# ---------------------------------------------------------------------------
def test_sigma_scales_penalty():
    print("\n[T4] Larger sigma -> weaker spatial penalty")
    pts1 = random_cloud(10, seed=0, scale=10.0)
    pts2 = pts1 + np.array([50.0, 0.0])
    _, sr = compute_somaprint_round1(pts1, pts2, n_vec=4, p_sum=1.0,
                                       sigma_px=10.0)
    sw_small, _ = compute_somaprint_round1(pts1, pts2, n_vec=4, p_sum=1.0,
                                             sigma_px=10.0)
    sw_large, _ = compute_somaprint_round1(pts1, pts2, n_vec=4, p_sum=1.0,
                                             sigma_px=200.0)
    check("large sigma -> larger max weighted score",
          sw_large.max() > sw_small.max(),
          f"small: {sw_small.max():.4f}, large: {sw_large.max():.4f}")


# ---------------------------------------------------------------------------
# T5: n_vec_ex different from n_vec
# ---------------------------------------------------------------------------
def test_different_n_vec_ex():
    print("\n[T5] Asymmetric n_vec / n_vec_ex works")
    pts1 = random_cloud(15, seed=1)
    pts2 = random_cloud(30, seed=2)
    sw, sr = compute_somaprint_round1(pts1, pts2, n_vec=5, p_sum=1.0,
                                        sigma_px=100.0, n_vec_ex=10)
    check("output shape (15, 30)", sw.shape == (15, 30), f"got {sw.shape}")
    check("no NaN in output", not np.isnan(sw).any())
    check("no Inf in output", not np.isinf(sw).any())
    check("all scores in [0, 100]",
          bool(np.all((sw >= 0) & (sw <= 100.0))))


# ---------------------------------------------------------------------------
# T6: output shape and dtype
# ---------------------------------------------------------------------------
def test_output_shape():
    print("\n[T6] Output shape and dtype")
    sw, sr = compute_somaprint_round1(random_cloud(7, 0), random_cloud(11, 1),
                                        n_vec=3, p_sum=0.66, sigma_px=50.0)
    check("weighted shape (7, 11)", sw.shape == (7, 11))
    check("raw shape (7, 11)", sr.shape == (7, 11))
    check("weighted dtype float64", sw.dtype == np.float64)
    check("raw dtype float64", sr.dtype == np.float64)


# ---------------------------------------------------------------------------
# T7: p_sum affects raw scores
# ---------------------------------------------------------------------------
def test_p_sum_effect():
    print("\n[T7] Smaller p_sum -> higher raw scores (uses only best pairs)")
    # Key trick: cell 0's 4 neighbors in pts1 vs pts2 agree on 3 positions
    # but the "outlier" neighbor is placed differently in the two clouds.
    # → 3 vector pairs align perfectly (distance 0);
    # → the 4th pair has a huge distance (mismatched outlier).
    # With p_sum=1.0 we average all 4 (including the bad pair) -> low score.
    # With p_sum=0.75 we take only top 3 (best) -> perfect score 100.
    pts1 = np.array([
        [0.0, 0.0],     # cell 0
        [1.0, 0.0],     # neighbor a
        [0.0, 1.0],     # neighbor b
        [-1.0, 0.0],    # neighbor c
        [50.0, 0.0],    # outlier @ +50
    ])
    pts2 = np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
        [-50.0, 0.0],   # outlier @ -50 — DIFFERENT
    ])
    _, sr_all = compute_somaprint_round1(pts1, pts2, n_vec=4, p_sum=1.0,
                                          sigma_px=1e9)
    _, sr_top3 = compute_somaprint_round1(pts1, pts2, n_vec=4, p_sum=0.75,
                                           sigma_px=1e9)
    check("p_sum=0.75 -> cell 0 diagonal = 100 (best 3 pairs are perfect)",
          abs(sr_top3[0, 0] - 100.0) < 1e-6,
          f"got {sr_top3[0, 0]:.3f}")
    check("p_sum=1.0 -> cell 0 diagonal << 100 (outlier drags score down)",
          sr_all[0, 0] < 20.0,
          f"got {sr_all[0, 0]:.3f}")
    check("top3 diagonal > all diagonal",
          sr_top3[0, 0] > sr_all[0, 0],
          f"top3={sr_top3[0, 0]:.3f}, all={sr_all[0, 0]:.3f}")


# ---------------------------------------------------------------------------
# T8: input validation
# ---------------------------------------------------------------------------
def test_input_validation():
    print("\n[T8] Input validation")
    pts = random_cloud(10)
    check_raises("1D centroids1 rejected",
                 lambda: compute_somaprint_round1(np.array([1., 2., 3.]), pts),
                 ValueError)
    check_raises("(N, 3) centroids rejected",
                 lambda: compute_somaprint_round1(np.zeros((10, 3)), pts),
                 ValueError)
    check_raises("n_vec < 2 rejected",
                 lambda: compute_somaprint_round1(pts, pts, n_vec=1),
                 ValueError)
    check_raises("p_sum = 0 rejected",
                 lambda: compute_somaprint_round1(pts, pts, p_sum=0.0),
                 ValueError)
    check_raises("p_sum > 1 rejected",
                 lambda: compute_somaprint_round1(pts, pts, p_sum=1.5),
                 ValueError)
    check_raises("sigma_px <= 0 rejected",
                 lambda: compute_somaprint_round1(pts, pts, sigma_px=0.0),
                 ValueError)
    check_raises("n_vec >= N_in rejected",
                 lambda: compute_somaprint_round1(pts, pts, n_vec=100),
                 ValueError)


# ---------------------------------------------------------------------------
# T9: empty input handling
# ---------------------------------------------------------------------------
def test_empty_input():
    print("\n[T9] Empty centroids give empty score matrix")
    empty = np.zeros((0, 2), dtype=np.float64)
    pts = random_cloud(5)
    sw, sr = compute_somaprint_round1(empty, pts, n_vec=3)
    check("(0, 5) shape", sw.shape == (0, 5))
    sw, sr = compute_somaprint_round1(pts, empty, n_vec=3)
    check("(5, 0) shape", sw.shape == (5, 0))


# ---------------------------------------------------------------------------
# T10: symmetry sanity — swap arguments gives transpose
# ---------------------------------------------------------------------------
def test_transpose_sanity():
    print("\n[T10] Swapping (map1, map2) gives (approx) transposed score matrix")
    # This only holds when n_vec == n_vec_ex, and modulo greedy tie-breaking
    pts1 = random_cloud(8, seed=3)
    pts2 = random_cloud(8, seed=4)
    _, sr_ab = compute_somaprint_round1(pts1, pts2, n_vec=4, p_sum=1.0,
                                          sigma_px=1e9, n_vec_ex=4)
    _, sr_ba = compute_somaprint_round1(pts2, pts1, n_vec=4, p_sum=1.0,
                                          sigma_px=1e9, n_vec_ex=4)
    # Should be approximately transpose (greedy tie-breaks may differ slightly)
    d = float(np.abs(sr_ab - sr_ba.T).max())
    check("score(map1, map2) ~= score(map2, map1).T (within 1e-8)",
          d < 1e-8, f"max diff = {d}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    print("=" * 60)
    print(" somaprint.scoring -- self-tests")
    print("=" * 60)
    test_identical_clouds_diagonal_is_100()
    test_off_diagonal_below_diagonal()
    test_spatial_penalty()
    test_sigma_scales_penalty()
    test_different_n_vec_ex()
    test_output_shape()
    test_p_sum_effect()
    test_input_validation()
    test_empty_input()
    test_transpose_sanity()
    print("\n" + "=" * 60)
    print(f" Summary:  {_PASSED} passed, {_FAILED} failed")
    print("=" * 60)
    return 0 if _FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
