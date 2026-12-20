# -*- coding: utf-8 -*-
"""
somaprint.iterative
===================

Top-level SomaPrint orchestrator: iteratively run round 1 → round 2+ →
convergence check → final posterior curation.

Ports MATLAB ``Core_function/Somaprint_Iterative.m``.

Main entry point
----------------
:func:`run_somaprint`

Input assumption
----------------
``centroids1`` (in-vivo) and ``centroids2`` (ex-vivo) must be **already
pre-aligned** into a common coordinate system (typically by
TEASER2D_lite's RANSAC → refinement pipeline).  SomaPrint does not do
pre-alignment itself; it refines cell-level correspondences given a
pre-existing global transform.

Convergence
-----------
Follows MATLAB's rule: iteration terminates when

    iter >= 3  AND  iter >= options.nitermin  AND
    n_matched(iter) < 1.05 * n_matched(iter - 1)

This catches both "plateau" (correct alignment) and "collapse" (wrong
alignment) with the same condition — see the paper's Fig. S3G/H.  The
per-iteration matched counts curve is available on the result via
``result.matched_counts_curve()`` and gets a rough auto-verdict via
``result.alignment_quality_verdict()``.
"""

from __future__ import annotations

import time
from typing import Callable, Optional

import numpy as np

from .options import SomaprintOptions
from .scoring import compute_somaprint_round1, compute_somaprint_round2plus, _ScoringGeometry
from .statistics import match_statistics_and_accept, _accept_from_fitted_statistics
from .result import IterationRecord, SomaprintResult


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_somaprint(
    centroids1: np.ndarray,
    centroids2: np.ndarray,
    options: Optional[SomaprintOptions] = None,
    progress_callback: Optional[Callable[[int, int, int], None]] = None,
    stop_flag: Optional[Callable[[], bool]] = None,
    *,
    retain_score_matrices: bool = True,
) -> SomaprintResult:
    """
    Run the iterative SomaPrint algorithm end-to-end.

    Parameters
    ----------
    centroids1 : ndarray, shape (N_in, 2)
        In-vivo cell centroids, in the shared (post-pre-alignment)
        coordinate system.  Row-col or y-x — pick one convention and stick
        to it, but be consistent with ``centroids2``.
    centroids2 : ndarray, shape (N_ex, 2)
        Ex-vivo cell centroids, in the same coordinate system as
        ``centroids1``.
    options : SomaprintOptions, optional
        Parameter set.  If None, defaults to :func:`default_options` (a
        fresh :class:`SomaprintOptions`).
    progress_callback : callable(iter, n_matched, nitermax), optional
        Called after each iteration completes.  Useful for GUI progress
        bars.  Return value is ignored.
    stop_flag : callable() -> bool, optional
        Called after each iteration.  If it returns True, the loop aborts
        with ``aborted_reason = "user_stop"``.
    retain_score_matrices : bool, default True
        Retain full raw/weighted matrices in each iteration for diagnostics.
        Batch GUI/CLI callers set False: all pair tables, fits and curves are
        still retained. Internally scoring and matching use candidate lists;
        full matrices are materialized for these diagnostic records (and rare
        GMM pre-filter rounding-boundary checks).

    Returns
    -------
    SomaprintResult
        See :class:`somaprint.SomaprintResult`.  Key fields:

        * ``iterations``      — per-iteration snapshots
        * ``final_id1/2``     — curated final match list (posterior cutoff)
        * ``final_stats_table`` — per-pair stats for the final list
        * ``converged``       — True if the 5% growth criterion triggered
        * ``matched_counts_curve()`` — key diagnostic sequence
        * ``alignment_quality_verdict()`` — "correct" / "wrong" / "uncertain"

    Notes
    -----
    The iteration structure mirrors MATLAB ``Somaprint_Iterative.m``:

      * iter 1: :func:`compute_somaprint_round1`
                (n_vec1, p_sum1, sigma_um, ex-vivo pool = foldexvivo × n_vec1)
      * iter 2: :func:`compute_somaprint_round2plus`
                (n_vec2, p_sum2, sigma2_um, anchorsigma_um)
      * iter 3+: :func:`compute_somaprint_round2plus`
                 (n_vec3, p_sum2, sigma2_um, anchorsigma_um)

    LR cutoffs use ``lr_first`` for iter 1, ``lr_rest`` for iter 2+.
    After the loop, final curation reuses the last match table and fitted
    distributions with a posterior probability cutoff (no refitting).
    """
    # --- Validation --------------------------------------------------------
    centroids1 = np.ascontiguousarray(centroids1, dtype=np.float64)
    centroids2 = np.ascontiguousarray(centroids2, dtype=np.float64)
    if centroids1.ndim != 2 or centroids1.shape[1] != 2:
        raise ValueError(
            f"centroids1 must have shape (N, 2), got {centroids1.shape}"
        )
    if centroids2.ndim != 2 or centroids2.shape[1] != 2:
        raise ValueError(
            f"centroids2 must have shape (N, 2), got {centroids2.shape}"
        )
    if options is None:
        options = SomaprintOptions()

    scaled = options.scaled()
    result = SomaprintResult()
    t_start = time.time()

    # State carried between iterations
    prev_id1: Optional[np.ndarray] = None
    prev_id2: Optional[np.ndarray] = None
    last_stats = None
    geometry = _ScoringGeometry(
        centroids1, centroids2, scaled.num_comparisons,
        (scaled.sigma_px, scaled.sigma2_px),
    )

    # --- Main iteration loop ---------------------------------------------
    for iiii in range(1, options.nitermax + 1):
        # Step 1: compute score matrix (branch on iteration number)
        if iiii == 1:
            n_vec_ex = int(round(options.foldexvivo * options.n_vec1))
            n_vec_ex = max(n_vec_ex, 2)
            try:
                sw, sr = compute_somaprint_round1(
                    centroids1, centroids2,
                    n_vec=options.n_vec1,
                    p_sum=options.p_sum1,
                    sigma_px=scaled.sigma_px,
                    n_vec_ex=n_vec_ex,
                    num_comparisons=scaled.num_comparisons,
                    _geometry=geometry,
                    _compact=True,
                )
            except ValueError as e:
                result.aborted_reason = (
                    f"round-1 scoring failed at iter {iiii}: {e}"
                )
                break
            lr_cut_used = options.lr_first
        else:
            # Round 2+ needs anchors from the previous iteration
            n_vec_used = options.n_vec2 if iiii == 2 else options.n_vec3
            if prev_id1 is None or len(prev_id1) <= n_vec_used:
                # Not enough anchors → abort cleanly (matches MATLAB)
                n_anchors = 0 if prev_id1 is None else len(prev_id1)
                result.aborted_reason = (
                    f"insufficient anchors at iter {iiii}: "
                    f"have {n_anchors}, need > {n_vec_used}"
                )
                break
            try:
                sw, sr = compute_somaprint_round2plus(
                    centroids1, centroids2,
                    anchor_ids1=prev_id1,
                    anchor_ids2=prev_id2,
                    n_vec=n_vec_used,
                    p_sum=options.p_sum2,
                    sigma_px=scaled.sigma2_px,
                    anchor_sigma_px=scaled.anchorsigma_px,
                    num_comparisons=scaled.num_comparisons,
                    _geometry=geometry,
                    _compact=True,
                )
            except ValueError as e:
                result.aborted_reason = (
                    f"round-2+ scoring failed at iter {iiii}: {e}"
                )
                break
            lr_cut_used = options.lr_rest

        # Step 2: statistical judgment (LR-based during intermediate rounds)
        stats = match_statistics_and_accept(
            sw,
            lr_cut=lr_cut_used,
            method=options.method,
            lambda_reg=options.lambda_reg,
            gmm_filter=options.gmm_filter,
            use_posterior_for_final=False,
        )
        last_stats = stats

        # Step 3: log this iteration
        rec = IterationRecord(
            iter=iiii,
            n_matched=stats.n_accepted,
            cutoff=stats.cutoff if np.isfinite(stats.cutoff) else 0.0,
            lr_cut=lr_cut_used,
            null_mu=stats.null_mu if np.isfinite(stats.null_mu) else 0.0,
            null_sigma=stats.null_sigma if np.isfinite(stats.null_sigma) else 0.0,
            id_accepted_1=stats.id_accepted_1,
            id_accepted_2=stats.id_accepted_2,
            per_pair_table=stats.per_pair_table,
            score_weighted=sw.to_dense() if retain_score_matrices else None,
            score_raw=sr.to_dense() if retain_score_matrices else None,
            gmm_fit=stats.gmm_params,
            mean_accepted_score=(
                float(stats.per_pair_table.loc[
                    stats.per_pair_table["accepted"], "score"
                ].mean())
                if stats.fit_ok and stats.n_accepted > 0
                else 0.0
            ),
            max_score=float(sw.max()),
            event="step",
            statistics_ok=stats.fit_ok,
        )
        # No next round/final pass needs the old matrices. In diagnostic mode
        # the record owns them; in lightweight mode release them immediately.
        del sw, sr

        # If stats fitting failed, record and stop
        if not stats.fit_ok:
            rec.event = "aborted"
            rec.reason = stats.error_message
            result.add_iteration(rec)
            result.aborted_reason = (
                f"statistics failed at iter {iiii}: {stats.error_message}"
            )
            break

        result.add_iteration(rec)

        if progress_callback:
            try:
                progress_callback(iiii, stats.n_accepted, options.nitermax)
            except Exception:  # noqa: BLE001
                pass  # ignore GUI callback errors — they must not break the loop

        # Step 4: convergence check (MATLAB rule: iter >= 3, growth < 5%)
        if iiii >= 3 and iiii >= options.nitermin:
            prev_n = result.iterations[-2].n_matched
            curr_n = result.iterations[-1].n_matched
            if curr_n < prev_n * 1.05:
                rec.event = "converged"
                result.converged = True
                result.converged_at_iter = iiii
                break

        # Carry accepted matches into next iteration as anchors
        prev_id1 = stats.id_accepted_1
        prev_id2 = stats.id_accepted_2

        # User cancel check
        if stop_flag is not None:
            try:
                should_stop = bool(stop_flag())
            except Exception:  # noqa: BLE001
                should_stop = False
            if should_stop:
                rec.event = "aborted"
                rec.reason = "user_stop"
                result.aborted_reason = "user_stop"
                break

    # --- Final curation: reuse fitted stats with posterior cutoff --------
    #     (MATLAB does this in the demo script's Step 4)
    if (last_stats is not None
            and result.iterations
            and result.iterations[-1].event != "aborted"):
        final = _accept_from_fitted_statistics(
            last_stats,
            lr_cut=options.lr_rest,  # not used when use_posterior=True
            use_posterior_for_final=True,
            posterior_cut=options.posterior_cut_final,
        )
        if final.fit_ok:
            result.final_id1 = final.id_accepted_1
            result.final_id2 = final.id_accepted_2
            result.final_stats_table = final.per_pair_table
        else:
            result.aborted_reason = f"final statistics failed: {final.error_message}"

    result.total_runtime_sec = time.time() - t_start
    return result
