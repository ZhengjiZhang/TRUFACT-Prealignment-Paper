# -*- coding: utf-8 -*-
"""
somaprint.matching
==================

Greedy one-to-one cell matching from a similarity score matrix.

This is a port of the ``Step 1: Find the one-to-one match`` block from
MATLAB ``Core_function/Somaprint_ComputeMatchStatistics.m`` (see also
the standalone ``Somaprint_ComputeMatch.m``).

Algorithm
---------

Given a score matrix ``S`` of shape ``(N_in, N_ex)`` where higher values
mean "more likely to be the same cell":

1. Copy ``S`` into a working matrix ``S'``.
2. Find the largest entry ``S'[i, j]``.  If it is <= 0, stop.
3. Record the pair ``(i, j)`` and its score.
4. Also record, for row ``i`` at THIS moment (before zeroing),
   the second- and third-largest values in the row.  These will be used
   later as the null-distribution samples for statistical judgment.
5. Zero out row ``i`` and column ``j`` in ``S'``.
6. Go to step 2.

Notes on the "secondbest" score
-------------------------------
MATLAB captures ``secondbest(i)`` **after** previous iterations may have
already zeroed some columns.  Effectively, ``secondbest(i)`` is
"the runner-up in row ``i``, excluding any competitors already claimed
by earlier matches".  This is the value that ``ComputeMatchStatistics``
uses to fit the H0 (null) Gaussian.

For completeness we also compute ``secondbest_global`` — the raw 2nd best
in the ORIGINAL, un-zeroed row.  MATLAB tracks this too (see
``Somaprint_ComputeMatchStatistics.m`` line 90-93) but does not use it in
the default flow.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq

import numpy as np
from numba import njit

from ._scores import CandidateScores


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class MatchingResult:
    """
    Container for the output of :func:`greedy_one_to_one_match`.

    All arrays are of length K = number of accepted (positive-score) pairs,
    where K <= min(N_in, N_ex).

    Attributes
    ----------
    id_cell1 : ndarray[int64], shape (K,)
        Row indices (in-vivo cell indices) of accepted matches.
    id_cell2 : ndarray[int64], shape (K,)
        Column indices (ex-vivo cell indices) of accepted matches.  Paired
        element-wise with ``id_cell1``: match k is ``(id_cell1[k], id_cell2[k])``.
    best_scores : ndarray[float64], shape (K,)
        Score at ``score_matrix[id_cell1[k], id_cell2[k]]`` (equals the running
        max at the time of pairing).
    secondbest_scores : ndarray[float64], shape (K,)
        Greedy second-best: 2nd-largest value in row ``id_cell1[k]`` at the
        time of pairing (i.e., after earlier columns had already been zeroed).
        **This is what MATLAB uses for H0 fitting.**
    thirdbest_scores : ndarray[float64], shape (K,)
        Greedy third-best (same semantics).
    secondbest_scores_global : ndarray[float64], shape (K,)
        Raw second-best in the ORIGINAL, un-zeroed row.  Provided for
        completeness (MATLAB tracks it as an alternative null but does
        not use it by default).
    secondbest_col_global : ndarray[int64], shape (K,)
        Column index of ``secondbest_scores_global`` in the original matrix.
    """
    id_cell1: np.ndarray
    id_cell2: np.ndarray
    best_scores: np.ndarray
    secondbest_scores: np.ndarray
    thirdbest_scores: np.ndarray
    secondbest_scores_global: np.ndarray
    secondbest_col_global: np.ndarray

    @property
    def n_matches(self) -> int:
        """Number of accepted (positive-score) matches K."""
        return int(len(self.id_cell1))

    @property
    def ratios(self) -> np.ndarray:
        """
        Ratio ``best / secondbest`` for each accepted pair.  Higher means
        the match is more distinctive relative to the runner-up.  Undefined
        (returns inf) when secondbest is 0.
        """
        eps = np.finfo(np.float64).tiny
        return self.best_scores / np.maximum(self.secondbest_scores, eps)


# ---------------------------------------------------------------------------
# Core algorithm
# ---------------------------------------------------------------------------

def greedy_one_to_one_match(
    score_matrix: np.ndarray | CandidateScores,
    positive_only: bool = True,
) -> MatchingResult:
    """
    Greedy one-to-one matching with global-argmax / row-column removal semantics.

    Parameters
    ----------
    score_matrix : ndarray, shape (N_in, N_ex)
        Similarity scores.  Higher = better match.  Zeros and negatives are
        treated as "no match possible" and terminate the loop.
    positive_only : bool, default True
        Stop as soon as the running maximum is <= 0.  This matches MATLAB
        behavior (``if max(max(...)) > 0``).  Set to False to keep pairing
        until every row or column is exhausted, regardless of sign.

    Returns
    -------
    MatchingResult
        See dataclass docstring.

    Notes
    -----
    * Non-destructive: the input matrix is never modified.
    * Deterministic: given identical input, produces identical output.  Under
      exact ties, the earliest flat-index (row-major, C order) is chosen —
      this differs from MATLAB (column-major) only in tie-breaking behavior,
      which is astronomically unlikely for floating-point scores.
    * Finite nonnegative scores with positive_only=True use a heap of row
      maxima for candidate lists and a stable sort for dense matrices.
      Other inputs retain the original dense search behavior.
    """
    if isinstance(score_matrix, CandidateScores):
        values = score_matrix.values
        if positive_only and np.isfinite(values).all() and (values >= 0).all():
            return _match_sparse_candidates(score_matrix)
        # Preserve the dense API's behavior for signed/nonfinite scores and
        # positive_only=False, including its handling of zeroed rows.
        score_matrix = score_matrix.to_dense()
    if score_matrix.ndim != 2:
        raise ValueError(
            f"score_matrix must be 2D (N_in, N_ex), got shape {score_matrix.shape}"
        )

    original = np.asarray(score_matrix, dtype=np.float64)
    # The SomaPrint path has finite, nonnegative scores and stops at zero.
    # Keep the original dense behavior for the public API's other inputs
    # (notably positive_only=False, whose zeroed rows can win again).
    if positive_only and np.isfinite(original).all() and (original >= 0).all():
        return _match_ranked_candidates(original)

    # Working copy — will be mutated
    S = np.asarray(score_matrix, dtype=np.float64).copy()
    M, N = S.shape

    # --- Precompute per-row secondbest_global from the ORIGINAL matrix -----
    # For rows that never win a match we don't need this, but it's cheap to
    # compute all at once and index later.
    original = np.asarray(score_matrix, dtype=np.float64)
    # Row-wise sort descending; take columns 1 (2nd best) and their argsort col idx
    if N >= 2:
        sorted_desc = np.argsort(-original, axis=1)  # (M, N)
        secondbest_global_full = original[np.arange(M), sorted_desc[:, 1]]
        secondbest_col_global_full = sorted_desc[:, 1].astype(np.int64)
    else:
        # Only 1 ex-vivo cell — no 2nd best possible
        secondbest_global_full = np.full(M, np.nan, dtype=np.float64)
        secondbest_col_global_full = np.full(M, -1, dtype=np.int64)

    # --- Greedy loop -------------------------------------------------------
    id1_list: list[int] = []
    id2_list: list[int] = []
    best_list: list[float] = []
    second_list: list[float] = []
    third_list: list[float] = []
    second_global_list: list[float] = []
    second_col_global_list: list[int] = []

    max_iter = min(M, N)
    for _ in range(max_iter):
        # Global argmax
        flat_idx = int(np.argmax(S))
        i, j = np.unravel_index(flat_idx, S.shape)
        current_max = float(S[i, j])

        if positive_only and current_max <= 0.0:
            break  # No more meaningful matches
        if not positive_only and not np.isfinite(current_max):
            break

        # Sort THIS row (with already-zeroed columns) descending
        # to grab secondbest, thirdbest with greedy semantics.
        row_sorted = np.sort(S[i, :])[::-1]  # descending
        best_val = float(row_sorted[0])          # should equal current_max
        second_val = float(row_sorted[1]) if N >= 2 else float("nan")
        third_val = float(row_sorted[2]) if N >= 3 else float("nan")

        # Record
        id1_list.append(int(i))
        id2_list.append(int(j))
        best_list.append(best_val)
        second_list.append(second_val)
        third_list.append(third_val)
        second_global_list.append(float(secondbest_global_full[i]))
        second_col_global_list.append(int(secondbest_col_global_full[i]))

        # Zero out this row and column
        S[i, :] = 0.0
        S[:, j] = 0.0

    # --- Assemble result ---------------------------------------------------
    return MatchingResult(
        id_cell1=np.asarray(id1_list, dtype=np.int64),
        id_cell2=np.asarray(id2_list, dtype=np.int64),
        best_scores=np.asarray(best_list, dtype=np.float64),
        secondbest_scores=np.asarray(second_list, dtype=np.float64),
        thirdbest_scores=np.asarray(third_list, dtype=np.float64),
        secondbest_scores_global=np.asarray(second_global_list, dtype=np.float64),
        secondbest_col_global=np.asarray(second_col_global_list, dtype=np.int64),
    )


def _match_ranked_candidates(scores: np.ndarray) -> MatchingResult:
    """Same greedy choices, without rescanning the full matrix per match.

    Scores never change except when a row/column is removed. Sorting positive
    entries once and skipping occupied endpoints therefore gives the same
    sequence as repeated argmax. Stable sorting preserves argmax's row-major
    tie order. Row statistics are taken BEFORE occupying the chosen column.
    """
    n_rows, n_cols = scores.shape
    flat = scores.ravel()
    candidates = np.flatnonzero(flat > 0)
    candidates = candidates[np.argsort(-flat[candidates], kind="stable")]
    used_rows = np.zeros(n_rows, dtype=bool)
    used_cols = np.zeros(n_cols, dtype=bool)
    ids1, ids2, best, second, third, second_global, col_global = ([] for _ in range(7))
    for index in candidates:
        i, j = divmod(int(index), n_cols)
        if used_rows[i] or used_cols[j]:
            continue
        original_row = scores[i]
        row = original_row.copy()
        row[used_cols] = 0.0
        descending = np.sort(row)[::-1]
        ids1.append(i)
        ids2.append(j)
        best.append(float(descending[0]))
        second.append(float(descending[1]) if n_cols >= 2 else float("nan"))
        third.append(float(descending[2]) if n_cols >= 3 else float("nan"))
        # Use the same argsort as the old implementation, including ties.
        col = int(np.argsort(-original_row)[1]) if n_cols >= 2 else -1
        col_global.append(col)
        second_global.append(float(original_row[col]) if col >= 0 else float("nan"))
        used_rows[i] = True
        used_cols[j] = True
        if len(ids1) == min(n_rows, n_cols):
            break
    return MatchingResult(
        id_cell1=np.asarray(ids1, dtype=np.int64),
        id_cell2=np.asarray(ids2, dtype=np.int64),
        best_scores=np.asarray(best, dtype=np.float64),
        secondbest_scores=np.asarray(second, dtype=np.float64),
        thirdbest_scores=np.asarray(third, dtype=np.float64),
        secondbest_scores_global=np.asarray(second_global, dtype=np.float64),
        secondbest_col_global=np.asarray(col_global, dtype=np.int64),
    )


@njit(cache=True)
def _available_max(columns, values, used, i):
    best, col = 0.0, -1
    for k in range(values.shape[1]):
        v, j = values[i, k], columns[i, k]
        if (v > best or (v == best and j < col)) and not used[j]:
            best, col = v, j
    return -best, i, col


@njit(cache=True)
def _match_rows(columns, values, n_cols):
    """A claimed column can only decrease the remaining row maxima.

    Each heap entry is an upper bound until its column is checked. Refresh
    stale entries only at the root. A live root therefore wins exactly the
    same global argmax, including row-major ties. Only one entry per row.
    """
    used = np.zeros(n_cols, np.bool_)
    heap = [_available_max(columns, values, used, i) for i in range(len(values))]
    heapq.heapify(heap)
    size = min(len(values), n_cols)
    rows = np.empty(size, np.int64)
    cols = np.empty(size, np.int64)
    best = np.empty(size)
    second = np.empty(size)
    third = np.empty(size)
    global_second = np.empty(size)
    global_col = np.empty(size, np.int64)
    n = 0
    while heap and n < size:
        neg, i, j = heapq.heappop(heap)
        if neg >= 0:
            break
        if used[j]:
            entry = _available_max(columns, values, used, i)
            if entry[0] < 0:
                heapq.heappush(heap, entry)
            continue

        # The winner is known. Find the next two available scores excluding
        # it, and the original row's second score including occupied columns.
        # Implicit and already claimed entries contribute zeros.
        v2 = v3 = g1 = g2 = 0.0
        j1 = j2 = -1
        for k in range(values.shape[1]):
            v, c = values[i, k], columns[i, k]
            if v > g1:
                g2, j2 = g1, j1 if g1 > g2 else -1
                g1, j1 = v, c
            elif v > g2:
                g2, j2 = v, c
            elif v == g2:
                j2 = -1
            if c != j and not used[c]:
                if v > v2:
                    v3, v2 = v2, v
                elif v > v3:
                    v3 = v
        rows[n], cols[n], best[n] = i, j, -neg
        second[n] = v2 if n_cols >= 2 else np.nan
        third[n] = v3 if n_cols >= 3 else np.nan
        global_second[n] = g2 if n_cols >= 2 else np.nan
        global_col[n] = j2 if g1 > g2 else -1
        used[j] = True
        n += 1
    return (rows[:n], cols[:n], best[:n], second[:n], third[:n],
            global_second[:n], global_col[:n])


def _match_sparse_candidates(scores: CandidateScores) -> MatchingResult:
    columns = np.ascontiguousarray(scores.columns, dtype=np.int64)
    values = np.ascontiguousarray(scores.values, dtype=np.float64)
    n_rows, n_cols = scores.shape
    if columns.shape != values.shape or len(columns) != n_rows:
        raise ValueError("Candidate columns and scores must describe the same rows")
    if columns.size and (columns.min() < 0 or columns.max() >= n_cols):
        raise IndexError("Candidate column out of range")
    result = MatchingResult(*_match_rows(columns, values, n_cols))
    if n_cols >= 2:
        # NumPy's default argsort is unstable on ties, including implicit
        # zeros. Reconstruct only ambiguous rows for the historical column ID.
        for pos in np.flatnonzero(result.secondbest_col_global < 0):
            i = result.id_cell1[pos]
            row = np.zeros(n_cols)
            row[columns[i]] = values[i]
            result.secondbest_col_global[pos] = np.argsort(-row)[1]
    return result
