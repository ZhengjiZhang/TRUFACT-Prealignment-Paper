"""Shared CPU/CUDA lookup and exact floating-point cutoffs for inlier scoring."""
from __future__ import annotations

import math
from typing import NamedTuple

from numba import njit
import numpy as np


class ScoreGrid(NamedTuple):
    xmin: float
    ymin: float
    nx: int
    ny: int
    cells: np.ndarray
    targets: np.ndarray
    stride: int  # Padded subcell row length, or zero for the ordinary CSR grid.
    inverse: float
    cutoff: float

    @property
    def refined(self):
        return self.stride != 0


def _grid_reciprocal(radius, nx, ny):
    """Use multiplication only if it gives exactly the same bins as division.

    The two positive monotone operations must cross each relevant integer
    at the same pair of consecutive floats. This includes the outer edge
    and, by sign symmetry, negative coordinates.
    """
    n = max(nx, ny, 2) + 1
    if n > 65536 or not 1.e-140 < radius < 1.e140:
        return 0.
    inv = 1. / radius
    k = np.arange(1, n + 1, dtype=np.float64)
    right = radius * k
    right = np.where(right / radius < k, np.nextafter(right, np.inf), right)
    left = np.nextafter(right, -np.inf)
    if np.all((left / radius < k) & (right / radius >= k)
              & (left * inv < k) & (right * inv >= k)):
        return inv
    return 0.


def _squared_cutoff(radius):
    """First nonnegative float whose rounded square root reaches radius."""
    if not radius > 0:
        return 0.
    value = radius * radius
    while math.sqrt(value) < radius:
        value = math.nextafter(value, math.inf)
    while value > 0 and math.sqrt(math.nextafter(value, 0.)) >= radius:
        value = math.nextafter(value, 0.)
    return value


@njit(cache=True)
def _refined_cells(B, radius, xmin, ymin, nx, ny, off, idx):
    """Split each coarse query cell into 4x4 squares, in units of radius.

    Only discard targets outside the circle at every point of a square,
    or farther than another target throughout it. The *difference* of
    squared distances is affine. Its minimum is its value at the center
    minus twice the half-width times the L1 separation of the two targets.
    At the asymmetric border (truncation towards zero), keep the full list.
    """
    # int(x) truncates towards zero. At the origin the coarse interval
    # (-1,1) spans seven values of int(4*x), from -3 to 3. Three extra
    # rows/columns here let the hot loop use one conversion per axis.
    codes = np.zeros(((nx + 2) * 4 + 3, (ny + 2) * 4 + 3), np.int32)
    targets = np.empty(16 * len(idx), np.int32)
    bx, by = (B[:, 0] - xmin) / radius, (B[:, 1] - ymin) / radius
    half = 0.125
    # Coordinates are bounded to 4096 grid units. Distances to candidates
    # are at most a few units. Keep uncertain cases for the original exact
    # pixel-space comparison, including the strict radius and rounded ties.
    guard = 1.e-7
    pos = 0
    for gx in range(nx + 2):
        for gy in range(ny + 2):
            cell = gx * (ny + 2) + gy
            start, end = off[cell], off[cell + 1]
            if start == end:
                continue
            border = gx <= 1 or gy <= 1
            for u in range(4):
                x = gx - 1 + (u + .5) / 4
                for v in range(4):
                    y = gy - 1 + (v + .5) / 4
                    first, inside = pos, -1
                    for k in range(start, end):
                        j = idx[k]
                        ax, ay = abs(bx[j] - x), abs(by[j] - y)
                        dx, dy = max(0., ax - half), max(0., ay - half)
                        if not border:
                            if dx * dx + dy * dy > 1. + guard:
                                continue
                            dominated = False
                            for l in range(start, end):
                                other = idx[l]
                                ox, oy = x - bx[other], y - by[other]
                                margin = 2 * half * (abs(bx[j] - bx[other]) + abs(by[j] - by[other]))
                                if ax * ax + ay * ay - (ox * ox + oy * oy) > margin + guard:
                                    dominated = True
                                    break
                            if dominated:
                                continue
                            if (ax + half) ** 2 + (ay + half) ** 2 < 1. - guard:
                                inside = j
                        targets[pos] = j
                        pos += 1
                    count = pos - first
                    if count:
                        # Zero = empty. Positive = one guaranteed hit (id+1).
                        # Negative = offset and 8-bit length of a short list.
                        if count == 1 and inside >= 0:
                            code = inside + 1
                            pos = first
                        else:
                            code = -(first * 256 + count)
                        cx = gx * 4 + u + (3 if gx else 0)
                        cy = gy * 4 + v + (3 if gy else 0)
                        codes[cx, cy] = code
    # Border cells always use the unpruned list, so the duplicates
    # reference exactly the same targets, in the same order.
    for k in range(4, 7):
        codes[k, :] = codes[7, :]
        codes[:, k] = codes[:, 7]
    return codes.ravel(), targets[:pos]


def scoring_grid(B, radius, grid, work=0, *, backend="numba", compact_cpu=False):
    """Bound the build cost, precision range and workspace of the refined grid."""
    xmin, ymin, nx, ny, off, idx = grid
    inverse = _grid_reciprocal(radius, nx, ny) if work >= 500_000 else 0.
    cutoff = _squared_cutoff(radius)
    # The maximum offset must fit in the upper 23 bits of a positive int32.
    # On CUDA, a small batch finishes before subcell construction and
    # upload can pay off. Skip that extra JIT kernel on short image runs.
    refine_at = 120_000_000 if backend == "cuda" else 20_000_000
    compact = compact_cpu and backend == "numba" and 0 < len(B) <= 16384
    if compact:
        refine_at = 2_000_000
    refined = (work >= refine_at and (compact or len(B) >= 512) and len(idx) * 16 < 2 ** 23
               and max(nx, ny) <= 4096 and len(off) <= 100_000
               and 1.e-120 < radius < 1.e120 and np.diff(off).max() <= 32)
    if refined:
        off, idx = _refined_cells(B, radius, *grid)
    elif len(idx) < 2 ** 31:
        off, idx = off.astype(np.int32), idx.astype(np.int32)
    stride = (ny + 2) * 4 + 3 if refined else 0
    return ScoreGrid(xmin, ymin, nx, ny, off, idx, stride, inverse, cutoff)


@njit(cache=True, nogil=True)
def packed_cells(cells, targets):
    """CPU index. Only valid on a refined grid with <= 16,384 targets.

    Leave misses and definite hits unchanged. Short lists fit in two
    15-bit slots with 1-based target IDs. Longer ones retain their original
    range, tagged by bit 30. Refinement bounds the offset to 23 bits and
    the count to 32, so the tagged payload needs at most 31 bits.
    """
    lookup = cells.copy()
    for i, code in enumerate(cells):
        if code >= 0:
            continue
        start, n = (-code) >> 8, (-code) & 255
        if n == 1:
            lookup[i] = -(targets[start] + 1)
        elif n == 2:
            lookup[i] = -((targets[start] + 1) + ((targets[start+1] + 1) << 15))
        else:
            lookup[i] = -((1 << 30) + (start << 6) + n)
    return lookup


def make_point_counter(claim=None, *, packed=False):
    """Compile one shared point loop per backend, with different target marks.

    A CPU thread owns the whole pose and a reusable stamp array. CUDA lanes
    share a bitset, so the device provides an atomic test-and-set. Keeping
    the loop here avoids Numba array reference counting *per point*.
    """
    cpu = claim is None
    if packed and not cpu:
        raise ValueError("Packed CPU cells require the stamp array")

    def count_points(A, cs, cR, ct, B, radius, xmin, ymin, nx, ny, cells, targets,
                     stride, inverse, cutoff, marks, c, first, step):
        s = cs[c]
        r00, r01 = cR[c, 0, 0], cR[c, 0, 1]
        r10, r11 = cR[c, 1, 0], cR[c, 1, 1]
        t0, t1 = ct[c, 0], ct[c, 1]
        count = 0
        if cpu:
            marks[0] = c  # Reserved for empty cells, always already counted.
        for i in range(first, A.shape[0], step):
            a0, a1 = A[i, 0], A[i, 1]
            px = s * (a0 * r00 + a1 * r01) + t0
            py = s * (a0 * r10 + a1 * r11) + t1
            if inverse:
                x = (px - xmin) * inverse
                y = (py - ymin) * inverse
            else:
                x = (px - xmin) / radius
                y = (py - ymin) / radius
            best, bj = cutoff, -1
            if stride:
                cx, cy = int(x * 4) + 7, int(y * 4) + 7
                if cx < 0 or cx >= (nx + 2) * 4 + 3 or cy < 0 or cy >= stride:
                    continue
                code = cells[cx * stride + cy]
                if cpu and code >= 0:
                    count += int(marks[code] != c)
                    marks[code] = c
                    continue
                if packed and code > -(1 << 30):
                    id1, id2 = (-code) & 32767, (-code) >> 15
                    x0, y0 = px - B[id1-1, 0], py - B[id1-1, 1]
                    d1 = x0*x0 + y0*y0
                    hit = id1 * int(d1 < cutoff)
                    if id2:
                        x1, y1 = px - B[id2-1, 0], py - B[id2-1, 1]
                        d2 = x1*x1 + y1*y1
                        if d2 < min(cutoff, d1) and (not hit or d2 < d1 * (1. - 1.e-14)
                                                       or math.sqrt(d2) < math.sqrt(d1)):
                            hit = id2
                    count += int(marks[hit] != c)
                    marks[hit] = c
                    continue
                if code == 0:
                    continue
                if packed:
                    start = ((-code) - (1 << 30)) >> 6
                    end = start + ((-code) & 63)
                elif code > 0:
                    bj = code - 1
                    start = end = 0
                else:
                    start = (-code) >> 8
                    end = start + ((-code) & 255)
            else:
                gx, gy = int(x), int(y)
                if gx < -1 or gx > nx or gy < -1 or gy > ny:
                    continue
                cell = (gx + 1) * (ny + 2) + gy + 1
                start, end = cells[cell], cells[cell + 1]
            for q in range(start, end):
                j = targets[q]
                dx = px - B[j, 0]
                dy = py - B[j, 1]
                d2 = dx * dx + dy * dy
                # Two distinct squares can round to the same root. In that
                # narrow range compare the original roots. The strict test
                # keeps the first (lowest) index on ties.
                if d2 < best and (bj < 0 or d2 < best * (1. - 1.e-14)
                                  or math.sqrt(d2) < math.sqrt(best)):
                    best, bj = d2, j
            if bj >= 0:
                if cpu:
                    if marks[bj + 1] != c:
                        marks[bj + 1] = c
                        count += 1
                elif claim(marks, bj):
                    count += 1
        return count

    return count_points
