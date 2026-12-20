"""Exact 2D nearest-neighbour search for bounded triangle side ratios.

The grid only certifies strictly ordered neighbours. Ambiguous queries use
the original cKDTree, with the original k, to retain SciPy's ordering at ties.
"""
from concurrent.futures import ThreadPoolExecutor
import math

from numba import njit
import numpy as np
from scipy.spatial import cKDTree


@njit(cache=True)
def _bins(points, width):
    # Descriptors range from zero to one, inclusive of the right edge.
    stride = width + 1
    ids = np.empty(len(points), np.int32)
    counts = np.zeros(stride * stride, np.int32)
    for j in range(len(points)):
        cell = int(points[j, 0] * width) * stride + int(points[j, 1] * width)
        ids[j] = cell
        counts[cell] += 1
    off = np.zeros(len(counts) + 1, np.int32)
    for c in range(len(counts)):
        off[c + 1] = off[c] + counts[c]
        counts[c] = off[c]
    x, y = np.empty(len(points)), np.empty(len(points))
    indices = np.empty(len(points), np.int32)
    for j in range(len(points)):
        pos = counts[ids[j]]
        x[pos], y[pos], indices[pos] = points[j, 0], points[j, 1], j
        counts[ids[j]] += 1
    return off, x, y, indices


@njit(cache=True, nogil=True)
def _query(queries, k, width, off, x, y, indices, distances, matches, fallback):
    """Search concentric squares. Test a lower bound on all unvisited bins."""
    stride = width + 1
    d = np.empty(k + 1)
    ids = np.empty(k + 1, np.int64)
    # All pruning comparisons are in squared *bin* units. With width
    # bounded at 2048 and at most 12 rings this easily covers rounding in
    # bin coordinates. The guard only widens the search.
    guard = 1.e-7
    for i in range(len(queries)):
        px, py = queries[i, 0], queries[i, 1]
        u, v = px * width, py * width
        gx, gy = int(u), int(v)
        edge = min(u - gx, gx + 1 - u, v - gy, gy + 1 - v)
        d[k] = np.inf
        n = 0
        for ring in range(12):
            for cx in range(max(0, gx - ring), min(width, gx + ring) + 1):
                # Top and bottom rows are complete. The intervening rows
                # contribute just the two sides, without repeated corners.
                step = 1 if abs(cx - gx) == ring else 2 * ring
                for cy in range(gy - ring, gy + ring + 1, step):
                    if cy < 0 or cy > width:
                        continue
                    cell = cx * stride + cy
                    if n > k:
                        dx = max(0., cx - u, u - cx - 1.)
                        dy = max(0., cy - v, v - cy - 1.)
                        if dx * dx + dy * dy > d[k] * width * width + guard:
                            continue
                    for j in range(off[cell], off[cell + 1]):
                        dx, dy = px - x[j], py - y[j]
                        r2 = dx * dx + dy * dy
                        if r2 < d[k]:
                            pos = min(n, k)
                            while pos > 0 and r2 < d[pos - 1]:
                                d[pos], ids[pos] = d[pos - 1], ids[pos - 1]
                                pos -= 1
                            d[pos], ids[pos] = r2, indices[j]
                            n = min(k + 1, n + 1)
            # Also find neighbour k+1 to detect a tie at the requested cut.
            if n > k and d[k] * width * width + guard < (ring + edge) ** 2:
                break
        else:
            fallback[i] = True
            continue
        for j in range(k):
            distances[i, j], matches[i, j] = math.sqrt(d[j]), ids[j]
            if d[j + 1] - d[j] <= max(d[j + 1] * 1.e-13, 1.e-290):
                fallback[i] = True


class ShapeIndex:
    """Per-plane shape index. Use only for large 2D queries with small k."""

    def __init__(self, points):
        self.points = points
        self.tree = None
        self.width = min(2048, int(math.sqrt(len(points))))
        if not (points.shape[1] == 2 and 0 < len(points) < 2 ** 31
                and points.min() >= 0. and points.max() <= 1.):
            self.grid = None
            return
        self.grid = _bins(points, self.width)
        if np.diff(self.grid[0]).max() > 512:
            # A pathological concentration of identical or near-identical
            # triangles can otherwise cause a quadratic scan of one bin.
            self.grid = None

    def _reference(self, queries, k, workers):
        if self.tree is None:
            self.tree = cKDTree(self.points)
        return self.tree.query(queries, k=k, workers=workers)

    def query(self, queries, k, workers):
        if (self.grid is None or not 2 <= k < len(self.points) or not len(queries)
                or queries.shape[1] != 2 or not (queries.min() >= 0. and queries.max() <= 1.)):
            return self._reference(queries, k, workers)
        distances = np.empty((len(queries), k))
        matches = np.empty((len(queries), k), np.int64)
        fallback = np.zeros(len(queries), np.bool_)

        def process(start):
            sl = slice(start, start + 1024)
            _query(queries[sl], k, self.width, *self.grid, distances[sl], matches[sl], fallback[sl])

        if workers > 1 and len(queries) >= 4096:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(process, range(0, len(queries), 1024)))
        else:
            _query(queries, k, self.width, *self.grid, distances, matches, fallback)
        if fallback.any():
            distances[fallback], matches[fallback] = self._reference(queries[fallback], k, workers)
        return distances, matches
