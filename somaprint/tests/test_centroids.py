# -*- coding: utf-8 -*-
"""
Standalone tests for somaprint.centroids.

Run directly (no pytest needed):
    python -m somaprint.tests.test_centroids
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from somaprint import (
    mass_centroid_from_labeled_mask,
    bbox_center_from_mask_stack,
    bbox_center_from_labeled_mask,
    rowcol_to_xy,
    xy_to_rowcol,
    drop_empty_centroids,
)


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
    check(name, ok, f"max diff = {diff.max()}\n     actual   = {a}\n     expected = {e}")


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
# helpers to build test data
# ---------------------------------------------------------------------------

def make_labeled_two_squares() -> np.ndarray:
    """
    10x10 canvas with 2 solid square cells:
      cell 1: rows 1..3, cols 2..4  → center at (2, 3)
      cell 2: rows 5..7, cols 6..8  → center at (6, 7)
    """
    m = np.zeros((10, 10), dtype=np.int32)
    m[1:4, 2:5] = 1
    m[5:8, 6:9] = 2
    return m


def make_stack_two_squares() -> np.ndarray:
    """(H, W, 2) float stack; same two cells as make_labeled_two_squares."""
    stack = np.zeros((10, 10, 2), dtype=np.float32)
    stack[1:4, 2:5, 0] = 1.0
    stack[5:8, 6:9, 1] = 1.0
    return stack


# ---------------------------------------------------------------------------
# T1: mass_centroid_from_labeled_mask correctness
# ---------------------------------------------------------------------------
def test_mass_centroid():
    print("\n[T1] mass_centroid_from_labeled_mask on solid squares")
    m = make_labeled_two_squares()
    c = mass_centroid_from_labeled_mask(m)

    check("shape (2, 2)", c.shape == (2, 2), f"got {c.shape}")
    # Solid 3x3 square rows 1..3 cols 2..4 → center of mass = (2.0, 3.0)
    check_close("cell 1 center of mass = (2, 3)", c[0], (2.0, 3.0))
    # Solid 3x3 square rows 5..7 cols 6..8 → center of mass = (6.0, 7.0)
    check_close("cell 2 center of mass = (6, 7)", c[1], (6.0, 7.0))


def test_mass_centroid_empty():
    print("\n[T2] mass_centroid: empty mask returns (0, 2) array")
    m = np.zeros((10, 10), dtype=np.int32)
    c = mass_centroid_from_labeled_mask(m)
    check("returns shape (0, 2)", c.shape == (0, 2), f"got {c.shape}")


def test_mass_centroid_1d_shape_ok():
    print("\n[T3] mass_centroid: single cell reshaped to (1, 2)")
    m = np.zeros((5, 5), dtype=np.int32)
    m[1:4, 1:4] = 1
    c = mass_centroid_from_labeled_mask(m)
    check("shape (1, 2)", c.shape == (1, 2), f"got {c.shape}")
    check_close("center = (2, 2)", c[0], (2.0, 2.0))


# ---------------------------------------------------------------------------
# T4: bbox_center matches MATLAB semantics
# ---------------------------------------------------------------------------
def test_bbox_center_from_stack():
    print("\n[T4] bbox_center_from_mask_stack (MATLAB compat)")
    stack = make_stack_two_squares()
    centroids, lx, ly = bbox_center_from_mask_stack(stack, threshold=0.3)

    check("centroids shape (2, 2)", centroids.shape == (2, 2),
          f"got {centroids.shape}")
    check("centroids dtype = int64", centroids.dtype == np.int64,
          f"got {centroids.dtype}")

    # rows 1..3 → (1+3)/2 = 2   (MATLAB: round((min+max)/2))
    # cols 2..4 → (2+4)/2 = 3
    check("cell 1 bbox center = (2, 3)",
          tuple(centroids[0]) == (2, 3), f"got {tuple(centroids[0])}")
    # rows 5..7 → 6, cols 6..8 → 7
    check("cell 2 bbox center = (6, 7)",
          tuple(centroids[1]) == (6, 7), f"got {tuple(centroids[1])}")

    check("lx (heights) = [3, 3]", np.array_equal(lx, [3, 3]),
          f"got {lx}")
    check("ly (widths)  = [3, 3]", np.array_equal(ly, [3, 3]),
          f"got {ly}")


def test_bbox_center_from_stack_empty_cell():
    print("\n[T5] bbox_center_from_mask_stack: empty cell → (0, 0)")
    stack = np.zeros((10, 10, 3), dtype=np.float32)
    stack[2:5, 2:5, 0] = 1.0
    # cell 1 (index 1) is empty entirely
    stack[2:5, 6:9, 2] = 1.0
    centroids, lx, ly = bbox_center_from_mask_stack(stack)

    check("empty cell centroid = (0, 0)",
          tuple(centroids[1]) == (0, 0), f"got {tuple(centroids[1])}")
    check("empty cell lx = 0", lx[1] == 0)
    check("empty cell ly = 0", ly[1] == 0)


def test_bbox_center_threshold_effect():
    print("\n[T6] bbox_center threshold filters low pixels")
    stack = np.zeros((10, 10, 1), dtype=np.float32)
    stack[3:6, 3:6, 0] = 1.0      # main body
    stack[0, 0, 0] = 0.2           # noise below default threshold (0.3)
    centroids, _, _ = bbox_center_from_mask_stack(stack, threshold=0.3)
    check("noise at (0,0) ignored → center at (4, 4)",
          tuple(centroids[0]) == (4, 4), f"got {tuple(centroids[0])}")

    # If we lower threshold, the noise pixel dominates the bbox
    centroids2, _, _ = bbox_center_from_mask_stack(stack, threshold=0.1)
    # rows 0..5 → 3, cols 0..5 → 3 → but round((0+5)/2)=3 (banker's rounding = 2)
    # Python's round uses banker's rounding: round(2.5) = 2, round(3.5) = 4
    # Actually (0+5)/2 = 2.5 → round(2.5) = 2 in Python 3
    check("threshold=0.1 picks up noise", tuple(centroids2[0]) == (2, 2),
          f"got {tuple(centroids2[0])}")


# ---------------------------------------------------------------------------
# T7: bbox_center_from_labeled_mask consistency
# ---------------------------------------------------------------------------
def test_bbox_center_from_labeled_matches_stack():
    print("\n[T7] bbox_center from labeled mask matches stack version")
    labeled = make_labeled_two_squares()
    stack = make_stack_two_squares()

    from_labeled = bbox_center_from_labeled_mask(labeled)
    from_stack, _, _ = bbox_center_from_mask_stack(stack, threshold=0.3)

    check("labeled and stack methods agree",
          np.array_equal(from_labeled, from_stack),
          f"labeled:\n{from_labeled}\nstack:\n{from_stack}")


# ---------------------------------------------------------------------------
# T8: mass vs bbox agreement for symmetric shapes
# ---------------------------------------------------------------------------
def test_mass_vs_bbox_symmetric():
    print("\n[T8] mass and bbox centers agree on symmetric shapes")
    labeled = make_labeled_two_squares()
    mass = mass_centroid_from_labeled_mask(labeled)
    bbox = bbox_center_from_labeled_mask(labeled)
    # For 3x3 solid squares, both should be integer and equal
    check_close("mass ≈ bbox for symmetric squares", mass, bbox, tol=1e-9)


# ---------------------------------------------------------------------------
# T9: rowcol / xy swap
# ---------------------------------------------------------------------------
def test_swap():
    print("\n[T9] rowcol_to_xy and xy_to_rowcol")
    rc = np.array([[2, 3], [6, 7]], dtype=np.float64)
    xy = rowcol_to_xy(rc)
    check_close("(2,3) → (3,2)", xy[0], (3.0, 2.0))
    check_close("(6,7) → (7,6)", xy[1], (7.0, 6.0))

    # Round-trip
    rc2 = xy_to_rowcol(xy)
    check_close("round-trip preserves values", rc2, rc)

    # Not modified in place
    xy[0, 0] = 999
    check("input not modified in place",
          rc[0, 0] == 2, f"rc[0,0] = {rc[0, 0]}")


def test_swap_bad_shape():
    print("\n[T10] swap functions reject wrong shape")
    check_raises("1D array raises",
                 lambda: rowcol_to_xy(np.array([1, 2, 3])), ValueError)
    check_raises("3-col array raises",
                 lambda: rowcol_to_xy(np.zeros((5, 3))), ValueError)


# ---------------------------------------------------------------------------
# T11: drop_empty_centroids
# ---------------------------------------------------------------------------
def test_drop_empty():
    print("\n[T11] drop_empty_centroids filters (0, 0) rows")
    centroids = np.array([
        [2, 3],
        [0, 0],
        [6, 7],
        [0, 0],
        [1, 1],
    ], dtype=np.int64)
    filtered, mask = drop_empty_centroids(centroids)
    check("3 rows survive", filtered.shape[0] == 3,
          f"got {filtered.shape[0]}")
    check("kept mask: [T, F, T, F, T]",
          np.array_equal(mask, [True, False, True, False, True]),
          f"got {mask}")
    check("first kept centroid is (2, 3)",
          tuple(filtered[0]) == (2, 3), f"got {tuple(filtered[0])}")


# ---------------------------------------------------------------------------
# T12: input validation
# ---------------------------------------------------------------------------
def test_input_validation():
    print("\n[T12] input validation")
    check_raises("mass_centroid rejects 1D",
                 lambda: mass_centroid_from_labeled_mask(np.zeros(5, dtype=np.int32)),
                 ValueError)
    check_raises("mass_centroid rejects 3D",
                 lambda: mass_centroid_from_labeled_mask(np.zeros((5, 5, 5), dtype=np.int32)),
                 ValueError)
    check_raises("bbox_stack rejects 2D",
                 lambda: bbox_center_from_mask_stack(np.zeros((5, 5))),
                 ValueError)
    check_raises("bbox_labeled rejects 3D",
                 lambda: bbox_center_from_labeled_mask(np.zeros((5, 5, 5), dtype=np.int32)),
                 ValueError)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    print("=" * 60)
    print(" somaprint.centroids — self-tests")
    print("=" * 60)
    test_mass_centroid()
    test_mass_centroid_empty()
    test_mass_centroid_1d_shape_ok()
    test_bbox_center_from_stack()
    test_bbox_center_from_stack_empty_cell()
    test_bbox_center_threshold_effect()
    test_bbox_center_from_labeled_matches_stack()
    test_mass_vs_bbox_symmetric()
    test_swap()
    test_swap_bad_shape()
    test_drop_empty()
    test_input_validation()
    print("\n" + "=" * 60)
    print(f" Summary:  {_PASSED} passed, {_FAILED} failed")
    print("=" * 60)
    return 0 if _FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
