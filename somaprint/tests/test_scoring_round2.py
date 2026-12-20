# -*- coding: utf-8 -*-
"""
Standalone tests for somaprint.scoring.compute_somaprint_round2plus.

Run:
    python -m somaprint.tests.test_scoring_round2
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from somaprint import compute_somaprint_round2plus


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


def random_cloud(n, seed=0, scale=100.0):
    return np.random.default_rng(seed).uniform(0, scale, size=(n, 2))


# ---------------------------------------------------------------------------
# T1: perfect correspondence + perfect anchors -> diagonal = 100
# ---------------------------------------------------------------------------
def test_perfect_correspondence():
    print("\n[T1] pts1 == pts2, all cells are anchors -> diagonal = 100")
    pts = random_cloud(15, seed=0)
    # Every cell is an anchor, both sides
    anchor_ids = np.arange(15, dtype=np.int64)
    sw, sr = compute_somaprint_round2plus(
        pts, pts, anchor_ids, anchor_ids,
        n_vec=5, p_sum=1.0, sigma_px=1e9,
        anchor_sigma_px=None,  # disable anchor penalty for pure test
    )
    diag = np.diag(sr)
    check("all diagonal raw scores == 100",
          np.allclose(diag, 100.0),
          f"got diag = {diag[:5]}")


# ---------------------------------------------------------------------------
# T2: partial anchor set (subset of cells)
# ---------------------------------------------------------------------------
def test_partial_anchors():
    print("\n[T2] Only a subset of cells are anchors")
    pts = random_cloud(20, seed=1)
    # Anchors are cells 0, 3, 7, 11, 15 (5 anchors)
    anchor_ids = np.array([0, 3, 7, 11, 15], dtype=np.int64)
    sw, sr = compute_somaprint_round2plus(
        pts, pts, anchor_ids, anchor_ids,
        n_vec=3, p_sum=1.0, sigma_px=1e9,
        anchor_sigma_px=None,
    )
    check("shape (20, 20)", sr.shape == (20, 20), f"got {sr.shape}")
    # Diagonal is best per row for every row when anchors correctly line up
    diag_is_row_max = np.all(np.argmax(sr, axis=1) == np.arange(20))
    check("diagonal is row max", diag_is_row_max)


# ---------------------------------------------------------------------------
# T3: wrong anchor correspondence -> low diagonal
# ---------------------------------------------------------------------------
def test_wrong_anchor_correspondence():
    print("\n[T3] Scrambled anchor_ids2 -> diagonal is NOT high")
    pts = random_cloud(15, seed=2)
    anchor_ids1 = np.arange(15, dtype=np.int64)
    # Scramble anchor_ids2 so anchor_ids1[k] and anchor_ids2[k] are unrelated
    rng = np.random.default_rng(99)
    anchor_ids2 = rng.permutation(15).astype(np.int64)
    # Ensure at least half are scrambled (not identity)
    while np.mean(anchor_ids1 == anchor_ids2) > 0.3:
        anchor_ids2 = rng.permutation(15).astype(np.int64)

    _, sr = compute_somaprint_round2plus(
        pts, pts, anchor_ids1, anchor_ids2,
        n_vec=5, p_sum=1.0, sigma_px=1e9,
        anchor_sigma_px=None,
    )
    # Diagonal should be substantially less than 100 because anchor vectors
    # don't correspond
    check("mean diagonal < 50 (wrong anchors -> low scores)",
          float(np.diag(sr).mean()) < 50.0,
          f"mean diagonal = {np.diag(sr).mean():.2f}")


# ---------------------------------------------------------------------------
# T4: anchor penalty reduces score for cells far from anchors
# ---------------------------------------------------------------------------
def test_anchor_penalty():
    print("\n[T4] Cells far from all anchors receive lower scores")
    # Put anchors clustered at origin, plus one cell far away
    anchors_pos = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0],
                             [-1.0, 0.0], [0.0, -1.0]])
    far_cell = np.array([[500.0, 500.0]])  # far from all anchors
    pts = np.vstack([anchors_pos, far_cell])
    anchor_ids = np.array([0, 1, 2, 3, 4], dtype=np.int64)

    # Compute score matrix on identical clouds
    _, sr = compute_somaprint_round2plus(
        pts, pts, anchor_ids, anchor_ids,
        n_vec=3, p_sum=1.0, sigma_px=1e9,
        anchor_sigma_px=10.0,  # small sigma -> strong penalty for far cells
    )
    # Diagonal for anchor cells: 100 (no penalty for anchors, they ARE nearby)
    # Diagonal for far cell (index 5): heavily penalized
    diag_anchors = np.diag(sr)[:5]
    diag_far = sr[5, 5]
    check("anchor cells: diagonal ~= 100",
          bool(np.all(diag_anchors > 90.0)),
          f"got {diag_anchors}")
    check("far cell: diagonal near 0",
          diag_far < 1.0,
          f"got {diag_far}")


# ---------------------------------------------------------------------------
# T5: output shape and dtype
# ---------------------------------------------------------------------------
def test_output_shape():
    print("\n[T5] Output shape and dtype")
    pts1 = random_cloud(10, seed=3)
    pts2 = random_cloud(15, seed=4)
    anchor_ids1 = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    anchor_ids2 = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    sw, sr = compute_somaprint_round2plus(
        pts1, pts2, anchor_ids1, anchor_ids2,
        n_vec=3, sigma_px=50.0, anchor_sigma_px=100.0,
    )
    check("weighted shape (10, 15)", sw.shape == (10, 15))
    check("raw shape (10, 15)", sr.shape == (10, 15))
    check("weighted dtype float64", sw.dtype == np.float64)
    check("raw dtype float64", sr.dtype == np.float64)


# ---------------------------------------------------------------------------
# T6: anchor_sigma_px=None disables anchor penalty
# ---------------------------------------------------------------------------
def test_anchor_penalty_disabled():
    print("\n[T6] anchor_sigma_px=None -> no anchor penalty")
    pts = random_cloud(10, seed=5)
    anchor_ids = np.arange(10, dtype=np.int64)
    _, sr_off = compute_somaprint_round2plus(
        pts, pts, anchor_ids, anchor_ids,
        n_vec=4, sigma_px=1e9, anchor_sigma_px=None,
    )
    _, sr_on = compute_somaprint_round2plus(
        pts, pts, anchor_ids, anchor_ids,
        n_vec=4, sigma_px=1e9, anchor_sigma_px=1.0,  # heavy penalty
    )
    # With anchor penalty ON and small sigma, scores drop significantly
    check("penalty off: diagonal >= 100",
          bool(np.all(np.diag(sr_off) >= 100.0 - 1e-6)))
    check("penalty on with small sigma: diagonal < 100",
          bool(np.all(np.diag(sr_on) < np.diag(sr_off))),
          f"off diag[0]={sr_off[0,0]}, on diag[0]={sr_on[0,0]}")


# ---------------------------------------------------------------------------
# T7: input validation
# ---------------------------------------------------------------------------
def test_input_validation():
    print("\n[T7] Input validation")
    pts = random_cloud(10)
    a = np.array([0, 1, 2], dtype=np.int64)
    b = np.array([0, 1], dtype=np.int64)

    check_raises("mismatched anchor lengths rejected",
                 lambda: compute_somaprint_round2plus(pts, pts, a, b),
                 ValueError)
    check_raises("1D centroids rejected",
                 lambda: compute_somaprint_round2plus(np.zeros(5), pts, a, a),
                 ValueError)
    check_raises("bad anchor index rejected",
                 lambda: compute_somaprint_round2plus(
                     pts, pts,
                     np.array([0, 100], dtype=np.int64),
                     np.array([0, 1], dtype=np.int64),
                 ),
                 ValueError)
    check_raises("p_sum = 0 rejected",
                 lambda: compute_somaprint_round2plus(
                     pts, pts, a, a, p_sum=0.0
                 ),
                 ValueError)
    check_raises("sigma_px = 0 rejected",
                 lambda: compute_somaprint_round2plus(
                     pts, pts, a, a, sigma_px=0.0
                 ),
                 ValueError)
    check_raises("anchor_sigma_px = 0 rejected (must be > 0 or None)",
                 lambda: compute_somaprint_round2plus(
                     pts, pts, a, a, anchor_sigma_px=0.0
                 ),
                 ValueError)


# ---------------------------------------------------------------------------
# T8: n_vec clamping
# ---------------------------------------------------------------------------
def test_n_vec_clamp():
    print("\n[T8] n_vec is clamped to available anchors")
    pts = random_cloud(20, seed=7)
    # Only 3 anchors — but request n_vec=10
    anchor_ids = np.array([0, 5, 10], dtype=np.int64)
    _, sr = compute_somaprint_round2plus(
        pts, pts, anchor_ids, anchor_ids,
        n_vec=10, sigma_px=1e9, anchor_sigma_px=None,
    )
    check("returns valid (N, N) result despite n_vec > K",
          sr.shape == (20, 20) and not np.isnan(sr).any())


# ---------------------------------------------------------------------------
# T9: empty input handling
# ---------------------------------------------------------------------------
def test_empty_input():
    print("\n[T9] Empty inputs produce empty output")
    empty = np.zeros((0, 2))
    pts = random_cloud(5)
    a = np.array([0, 1], dtype=np.int64)

    sw, sr = compute_somaprint_round2plus(empty, pts, a, a)
    check("(0, 5) shape", sw.shape == (0, 5))
    sw, sr = compute_somaprint_round2plus(pts, empty, a, a)
    check("(5, 0) shape", sw.shape == (5, 0))


# ---------------------------------------------------------------------------
# T10: sanity: rotated pts2 with correct anchors preserves vector geometry
# ---------------------------------------------------------------------------
def test_rotation_invariance_is_broken():
    print("\n[T10] SomaPrint is NOT rotation-invariant (expected)")
    # SomaPrint uses raw 2D vectors, so a rotation between pts1 and pts2
    # should break the match — even if anchor correspondences are correct.
    pts1 = random_cloud(10, seed=8)
    theta = np.pi / 4  # 45 degrees
    R = np.array([[np.cos(theta), -np.sin(theta)],
                   [np.sin(theta),  np.cos(theta)]])
    pts2 = pts1 @ R.T  # rotated

    anchor_ids = np.arange(10, dtype=np.int64)
    _, sr_no_rot = compute_somaprint_round2plus(
        pts1, pts1, anchor_ids, anchor_ids,
        n_vec=4, sigma_px=1e9, anchor_sigma_px=None,
    )
    _, sr_rot = compute_somaprint_round2plus(
        pts1, pts2, anchor_ids, anchor_ids,
        n_vec=4, sigma_px=1e9, anchor_sigma_px=None,
    )
    check("no rotation: diagonal ~= 100",
          bool(np.all(np.diag(sr_no_rot) > 99.0)))
    check("rotated: diagonal << 100 (rotation breaks match)",
          float(np.diag(sr_rot).mean()) < 50.0,
          f"got mean = {np.diag(sr_rot).mean():.2f}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    print("=" * 60)
    print(" somaprint.scoring.compute_somaprint_round2plus -- self-tests")
    print("=" * 60)
    test_perfect_correspondence()
    test_partial_anchors()
    test_wrong_anchor_correspondence()
    test_anchor_penalty()
    test_output_shape()
    test_anchor_penalty_disabled()
    test_input_validation()
    test_n_vec_clamp()
    test_empty_input()
    test_rotation_invariance_is_broken()
    print("\n" + "=" * 60)
    print(f" Summary:  {_PASSED} passed, {_FAILED} failed")
    print("=" * 60)
    return 0 if _FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
