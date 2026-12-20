# -*- coding: utf-8 -*-
"""
somaprint.scoring
=================

Compute pair-wise SomaPrint similarity scores between two cell maps.

Two variants:

* :func:`compute_somaprint_round1` — first iteration.  Each cell's SomaPrint
  is built from its own n_vec nearest neighbors; vectors are matched greedily
  between the two cells' SomaPrints.
* :func:`compute_somaprint_round2plus` — later iterations, using anchor
  correspondences from the previous round (one-to-one, no greedy).

Ports of ``Core_function/Somaprint_ComputeSomaprint(Anchor).m``.

Performance (v1 — optimized)
----------------------------
The old pure-numpy double loop over N_in x N_ex pairs took ~10-60 s for
realistic sizes.  This version applies the same speedups as the reference
``somaprint-py-main``:

1. **Numba njit + prange** on the inner scoring loop (compiled, multicore).
2. **Sparse candidate restriction** (``num_comparisons``): only score each
   in-vivo cell against its k nearest ex-vivo cells (KDTree).  Because the
   spatial penalty ``exp(-d^2/2sigma^2)`` makes far-apart pairs ~0 anyway,
   dropping them (score 0) is numerically negligible and never affects the
   greedy match.  Complexity O(N_in*N_ex*...) -> O(N_in*k*...).

Scores and spatial weights are stored at candidate positions internally.
Public scoring calls still return dense (N_in, N_ex) arrays; the iterative
pipeline keeps candidate storage through matching and statistics. Dense arrays
are materialized for diagnostics or to reproduce exact GMM pre-filter boundary
comparisons. The candidate limit and scoring formulas are unchanged.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.spatial import cKDTree
from numba import get_num_threads, njit, prange

from ._scores import CandidateScores


# ---------------------------------------------------------------------------
# Candidate selection (KDTree): k nearest ex-vivo cells per in-vivo cell
# ---------------------------------------------------------------------------
def _build_candidates(centroids1, centroids2, num_comparisons, *, tree=None):
    """
    Return (cand_idx, cand_cnt):
      cand_idx : (N_in, k) int64 — ex-vivo candidate indices per in-vivo cell
      cand_cnt : (N_in,)  int64 — number of valid candidates in each row (= k)
    If num_comparisons is None / <=0 / >= N_ex, returns ALL ex-vivo cells
    (dense mode) so the njit kernel reproduces the exact dense result.
    """
    N_in = len(centroids1)
    N_ex = len(centroids2)
    if num_comparisons is None or num_comparisons <= 0 or num_comparisons >= N_ex:
        cand_idx = np.tile(np.arange(N_ex, dtype=np.int64), (N_in, 1))
        cand_cnt = np.full(N_in, N_ex, dtype=np.int64)
        return np.ascontiguousarray(cand_idx), cand_cnt
    k = int(num_comparisons)
    if tree is None:
        tree = cKDTree(centroids2)
    _, idx = tree.query(centroids1, k=k, workers=_query_threads(N_in, k))
    idx = np.asarray(idx, dtype=np.int64)
    if idx.ndim == 1:
        idx = idx[:, None]
    cand_cnt = np.full(N_in, idx.shape[1], dtype=np.int64)
    return np.ascontiguousarray(idx), cand_cnt


def _query_threads(n, k=1):
    """Avoid starting a thread per logical CPU for every small query."""
    return min(get_num_threads(), 6, max(1, n // (256 if k >= 64 else 512)))


class _ScoringGeometry:
    """Geometry shared only within one run with fixed, pre-aligned coordinates.

    Initialize lazily, after the scoring functions' existing input checks.
    Candidate-only weights are retained for at most the two configured sigmas;
    distance/difference temporaries are released after preparation.
    Anchor-dependent quantities remain local to each round.
    """

    def __init__(self, centroids1, centroids2, num_comparisons, sigmas):
        self.centroids1 = centroids1
        self.centroids2 = centroids2
        self.num_comparisons = num_comparisons
        self.sigmas = tuple(dict.fromkeys(sigmas))
        self._tree = None
        self._candidates = None
        self._weights = None

    @property
    def tree(self):
        if self._tree is None:
            self._tree = cKDTree(self.centroids2)
        return self._tree

    def candidates(self):
        if self._candidates is None:
            self._candidates = _build_candidates(
                self.centroids1, self.centroids2, self.num_comparisons, tree=self.tree,
            )
        return self._candidates

    def spatial_weight(self, sigma_px):
        if self._weights is None:
            columns, _ = self.candidates()
            # Reuse two candidate-sized buffers. Each subtraction has its
            # own result, so neither input coordinate array is modified.
            dx = self.centroids1[:, 0, None] - self.centroids2[:, 0][columns]
            dy = self.centroids1[:, 1, None] - self.centroids2[:, 1][columns]
            dx *= dx
            dy *= dy
            dx += dy
            distance = np.sqrt(dx, out=dx)
            del dx, dy
            self._weights = {
                sigma: np.exp(-0.5 * (distance / sigma) ** 2) for sigma in self.sigmas
            }
        return self._weights[sigma_px]


# ---------------------------------------------------------------------------
# Numba kernels
# ---------------------------------------------------------------------------
@njit(parallel=True, fastmath=True, cache=True)
def _round1_kernel(vec1_all, vec2_all, cand_idx, cand_cnt, n_sum, out_raw):
    """
    Round-1 greedy scoring for candidate pairs only.
    vec1_all: (N_in, n_vec, 2)   vec2_all: (N_ex, n_vec_ex, 2)
    Fills out_raw[i, c] = 100/(d_bar+1) for candidate c of row i.
    """
    N_in = vec1_all.shape[0]
    n_vec = vec1_all.shape[1]
    n_vec_ex = vec2_all.shape[1]
    for i in prange(N_in):
        d_mat = np.empty((n_vec, n_vec_ex), dtype=np.float64)
        row_min = np.empty(n_vec, dtype=np.float64)
        row_col = np.empty(n_vec, dtype=np.int64)
        picked = np.empty(n_sum, dtype=np.float64)
        cnt = cand_cnt[i]
        for c in range(cnt):
            j = cand_idx[i, c]
            # Save the distance matrix and the first minimum in each row.
            for a in range(n_vec):
                v1x = vec1_all[i, a, 0]
                v1y = vec1_all[i, a, 1]
                val = 1.0e18
                col = -1
                for b in range(n_vec_ex):
                    dx = v1x - vec2_all[j, b, 0]
                    dy = v1y - vec2_all[j, b, 1]
                    d = math.sqrt(dx * dx + dy * dy)
                    d_mat[a, b] = d
                    if d < val:
                        val, col = d, b
                row_min[a], row_col[a] = val, col
            # Removing a column invalidates only rows whose minimum was
            # there. Strict comparisons preserve row-major greedy ties.
            for it in range(n_sum):
                best = 1.0e18
                bp = -1
                for a in range(n_vec):
                    if row_min[a] < best:
                        best, bp = row_min[a], a
                picked[it] = best
                if bp == -1 or it + 1 == n_sum:
                    continue
                bq = row_col[bp]
                row_min[bp], row_col[bp] = 1.0e18, -1
                for a in range(n_vec):
                    d_mat[a, bq] = 1.0e18
                    if row_col[a] == bq:
                        val = 1.0e18
                        col = -1
                        for b in range(n_vec_ex):
                            if d_mat[a, b] < val:
                                val, col = d_mat[a, b], b
                        row_min[a], row_col[a] = val, col
            # mean of the smallest n_sum picked (already ascending)
            s = 0.0
            for it in range(n_sum):
                s += picked[it]
            d_bar = s / n_sum
            out_raw[i, c] = 100.0 / (d_bar + 1.0)


@njit(parallel=True, fastmath=True, cache=True)
def _round2_kernel(vec1_all, anchor_pos2_sel, c2, cand_idx, cand_cnt,
                   n_sum, truncate, out_raw):
    """
    Round-2+ one-to-one scoring for candidate pairs only (no greedy).
    vec1_all       : (N_in, nvu, 2) = anchor_pos1[sel_i] - centroids1[i]
    anchor_pos2_sel: (N_in, nvu, 2) = anchor_pos2[sel_i] (map2 anchor positions)
    c2             : (N_ex, 2)      = centroids2
    Fills out_raw[i, c] = 100/(d_bar+1) (anchor/spatial penalties applied later).
    """
    N_in = vec1_all.shape[0]
    nvu = vec1_all.shape[1]
    for i in prange(N_in):
        dist = np.empty(nvu, dtype=np.float64)
        cnt = cand_cnt[i]
        for c in range(cnt):
            j = cand_idx[i, c]
            c2x = c2[j, 0]
            c2y = c2[j, 1]
            for k in range(nvu):
                v2x = anchor_pos2_sel[i, k, 0] - c2x
                v2y = anchor_pos2_sel[i, k, 1] - c2y
                dx = vec1_all[i, k, 0] - v2x
                dy = vec1_all[i, k, 1] - v2y
                dist[k] = math.sqrt(dx * dx + dy * dy)
            if truncate and n_sum < nvu:
                s = 0.0
                for t in range(n_sum):
                    bmin = 1.0e18
                    bidx = -1
                    for k in range(nvu):
                        if dist[k] < bmin:
                            bmin = dist[k]
                            bidx = k
                    s += bmin
                    dist[bidx] = 1.0e18   # mask; refilled next candidate
                d_bar = s / n_sum
            else:
                s = 0.0
                for k in range(nvu):
                    s += dist[k]
                d_bar = s / nvu
            out_raw[i, c] = 100.0 / (d_bar + 1.0)


# ---------------------------------------------------------------------------
# Public: Round 1 SomaPrint
# ---------------------------------------------------------------------------
def compute_somaprint_round1(
    centroids1: np.ndarray,
    centroids2: np.ndarray,
    n_vec: int = 15,
    p_sum: float = 0.66,
    sigma_px: float = 76.3,
    n_vec_ex: int | None = None,
    num_comparisons: int | None = None,
    *,
    _geometry: _ScoringGeometry | None = None,
    _compact: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[CandidateScores, CandidateScores]:
    """
    Round-1 SomaPrint scores (see module docstring for the algorithm).

    ``num_comparisons`` : if set (int), only score each in-vivo cell against its
    k = num_comparisons nearest ex-vivo cells (big speedup, negligible effect
    since far pairs have ~0 spatial weight).  None = dense (all pairs).

    Returns (score_weighted, score_raw), both (N_in, N_ex). The internal
    iterative caller uses _compact=True to avoid materializing dense arrays.
    """
    centroids1 = np.ascontiguousarray(centroids1, dtype=np.float64)
    centroids2 = np.ascontiguousarray(centroids2, dtype=np.float64)

    if centroids1.ndim != 2 or centroids1.shape[1] != 2:
        raise ValueError(f"centroids1 must have shape (N, 2), got {centroids1.shape}")
    if centroids2.ndim != 2 or centroids2.shape[1] != 2:
        raise ValueError(f"centroids2 must have shape (N, 2), got {centroids2.shape}")
    if n_vec_ex is None:
        n_vec_ex = n_vec
    if n_vec < 2:
        raise ValueError(f"n_vec must be >= 2 (got {n_vec})")
    if n_vec_ex < 2:
        raise ValueError(f"n_vec_ex must be >= 2 (got {n_vec_ex})")
    if not (0.0 < p_sum <= 1.0):
        raise ValueError(f"p_sum must be in (0, 1] (got {p_sum})")
    if sigma_px <= 0:
        raise ValueError(f"sigma_px must be > 0 (got {sigma_px})")

    N_in = len(centroids1)
    N_ex = len(centroids2)
    if N_in == 0 or N_ex == 0:
        return _empty_scores(N_in, N_ex, _compact)
    if n_vec >= N_in:
        raise ValueError(f"n_vec ({n_vec}) must be < N_in ({N_in})")
    if n_vec_ex >= N_ex:
        raise ValueError(f"n_vec_ex ({n_vec_ex}) must be < N_ex ({N_ex})")

    n_sum = max(1, int(round(n_vec * p_sum)))
    if _geometry is None:
        _geometry = _ScoringGeometry(centroids1, centroids2, num_comparisons, (sigma_px,))

    # Step 1: n_vec nearest neighbors (k=n+1 to drop self)
    _, nbr_idx1 = cKDTree(centroids1).query(centroids1, k=n_vec + 1, workers=_query_threads(N_in))
    nbr_idx1 = nbr_idx1[:, 1:]
    tree2 = _geometry.tree
    _, nbr_idx2 = tree2.query(centroids2, k=n_vec_ex + 1, workers=_query_threads(N_ex))
    nbr_idx2 = nbr_idx2[:, 1:]

    vec1_all = np.ascontiguousarray(centroids1[nbr_idx1] - centroids1[:, None, :])
    vec2_all = np.ascontiguousarray(centroids2[nbr_idx2] - centroids2[:, None, :])

    # Step 2: scores (njit, candidate-restricted)
    cand_idx, cand_cnt = _geometry.candidates()
    score_raw = np.zeros(cand_idx.shape, dtype=np.float64)
    _round1_kernel(vec1_all, vec2_all, cand_idx, cand_cnt, int(n_sum), score_raw)

    # Step 3: spatial-distance penalty at candidate positions only.
    return _score_outputs(cand_idx, score_raw, _geometry.spatial_weight(sigma_px),
                          (N_in, N_ex), _compact)


def _nearest_anchors(centers, anchors, n_vec_use):
    """Return the historical argsort slice and mean distance, skipping one.

    Large runs need just a few of hundreds of anchors. Query one past the
    slice, including the skipped point. Ties anywhere in that prefix (or
    at either boundary) require NumPy's original full-row argsort. A KD-tree
    is free to order equal distances differently.
    """
    take = n_vec_use + 1
    if len(anchors) < max(48, 2 * take) or not np.isfinite(anchors).all() or not np.isfinite(centers).all():
        diff = centers[:, None, :] - anchors[None, :, :]
        distances = np.sqrt(np.sum(diff * diff, axis=2))
        order = np.argsort(distances, axis=1)
        sel = order[:, 1:take] if len(anchors) > 1 else order[:, :1]
        return sel, np.mean(np.take_along_axis(distances, sel, axis=1), axis=1)

    d, idx = cKDTree(anchors).query(centers, k=take + 1, workers=_query_threads(len(centers)))
    ambiguous = np.any(d[:, 1:] <= d[:, :-1], axis=1) | ~np.isfinite(d[:, -1])
    sel = idx[:, 1:take].copy()
    if ambiguous.any():
        diff = centers[ambiguous, None, :] - anchors[None, :, :]
        distances = np.sqrt(np.sum(diff * diff, axis=2))
        sel[ambiguous] = np.argsort(distances, axis=1)[:, 1:take]
    # Keep NumPy's original arithmetic and summation order for the penalty.
    diff = centers[:, None, :] - anchors[sel]
    return sel, np.mean(np.sqrt(np.sum(diff * diff, axis=2)), axis=1)


# ---------------------------------------------------------------------------
# Public: Round 2+ SomaPrint (uses anchor cells)
# ---------------------------------------------------------------------------
def compute_somaprint_round2plus(
    centroids1: np.ndarray,
    centroids2: np.ndarray,
    anchor_ids1: np.ndarray,
    anchor_ids2: np.ndarray,
    n_vec: int = 10,
    p_sum: float = 1.0,
    sigma_px: float = 76.3,
    anchor_sigma_px: float | None = 190.8,
    num_comparisons: int | None = None,
    *,
    _geometry: _ScoringGeometry | None = None,
    _compact: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[CandidateScores, CandidateScores]:
    """
    Round-2+ SomaPrint scores using anchor correspondences (see module docstring).
    ``num_comparisons`` behaves as in :func:`compute_somaprint_round1`.
    Returns (score_weighted, score_raw), both (N_in, N_ex).
    """
    centroids1 = np.ascontiguousarray(centroids1, dtype=np.float64)
    centroids2 = np.ascontiguousarray(centroids2, dtype=np.float64)
    anchor_ids1 = np.asarray(anchor_ids1, dtype=np.int64).ravel()
    anchor_ids2 = np.asarray(anchor_ids2, dtype=np.int64).ravel()

    if centroids1.ndim != 2 or centroids1.shape[1] != 2:
        raise ValueError(f"centroids1 must have shape (N, 2), got {centroids1.shape}")
    if centroids2.ndim != 2 or centroids2.shape[1] != 2:
        raise ValueError(f"centroids2 must have shape (N, 2), got {centroids2.shape}")
    if len(anchor_ids1) != len(anchor_ids2):
        raise ValueError(
            f"anchor_ids1 and anchor_ids2 must have the same length "
            f"(got {len(anchor_ids1)} vs {len(anchor_ids2)})"
        )
    if not (0.0 < p_sum <= 1.0):
        raise ValueError(f"p_sum must be in (0, 1] (got {p_sum})")
    if sigma_px <= 0:
        raise ValueError(f"sigma_px must be > 0 (got {sigma_px})")
    if anchor_sigma_px is not None and anchor_sigma_px <= 0:
        raise ValueError(f"anchor_sigma_px must be > 0 or None (got {anchor_sigma_px})")
    if n_vec < 2:
        raise ValueError(f"n_vec must be >= 2 (got {n_vec})")

    N_in = len(centroids1)
    N_ex = len(centroids2)
    K = len(anchor_ids1)
    if N_in == 0 or N_ex == 0 or K == 0:
        return _empty_scores(N_in, N_ex, _compact)

    if (anchor_ids1.min(initial=0) < 0
            or (K > 0 and anchor_ids1.max(initial=-1) >= N_in)):
        raise ValueError(f"anchor_ids1 has out-of-range indices (must be in [0, {N_in - 1}])")
    if (anchor_ids2.min(initial=0) < 0
            or (K > 0 and anchor_ids2.max(initial=-1) >= N_ex)):
        raise ValueError(f"anchor_ids2 has out-of-range indices (must be in [0, {N_ex - 1}])")

    n_vec_use = min(n_vec, max(K - 1, 1))
    n_sum = max(1, int(round(n_vec_use * p_sum)))
    truncate = n_sum < n_vec_use

    anchor_pos1 = centroids1[anchor_ids1]                      # (K, 2)
    anchor_pos2 = centroids2[anchor_ids2]                      # (K, 2)

    sel, mean_anchor = _nearest_anchors(centroids1, anchor_pos1, n_vec_use)
    vec1_all = np.ascontiguousarray(anchor_pos1[sel] - centroids1[:, None, :])
    anchor_pos2_sel = np.ascontiguousarray(anchor_pos2[sel])            # (N_in, nvu, 2)

    # scores (njit, candidate-restricted)
    if _geometry is None:
        _geometry = _ScoringGeometry(centroids1, centroids2, num_comparisons, (sigma_px,))
    cand_idx, cand_cnt = _geometry.candidates()
    c2 = np.ascontiguousarray(centroids2)
    score_raw = np.zeros(cand_idx.shape, dtype=np.float64)
    _round2_kernel(vec1_all, anchor_pos2_sel, c2, cand_idx, cand_cnt,
                   int(n_sum), bool(truncate), score_raw)

    # anchor-distance penalty (per-row constant)
    if anchor_sigma_px is not None:
        penalty = np.exp(-0.5 * (mean_anchor / anchor_sigma_px) ** 2)   # (N_in,)
        score_raw *= penalty[:, None]

    return _score_outputs(cand_idx, score_raw, _geometry.spatial_weight(sigma_px),
                          (N_in, N_ex), _compact)


def _score_outputs(columns, raw, weights, shape, compact):
    weighted = CandidateScores(columns, raw * weights, shape)
    unweighted = CandidateScores(columns, raw, shape)
    if compact:
        return weighted, unweighted
    return weighted.to_dense(), unweighted.to_dense()


def _empty_scores(n_rows, n_cols, compact):
    if compact:
        columns = np.empty((n_rows, 0), dtype=np.int64)
        return tuple(CandidateScores(columns, np.zeros((n_rows, 0)), (n_rows, n_cols))
                     for _ in range(2))
    return np.zeros((n_rows, n_cols)), np.zeros((n_rows, n_cols))
