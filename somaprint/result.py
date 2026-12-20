# -*- coding: utf-8 -*-
"""
somaprint.result
================

Output data containers for the SomaPrint iterative algorithm.

Two dataclasses:

* :class:`IterationRecord` — snapshot of one iteration (score matrix,
  accepted matches, statistical fit, cutoff).
* :class:`SomaprintResult` — top-level output of :func:`somaprint.run_somaprint`,
  containing the per-iteration history, final curated match list, and
  convenience methods for alignment-quality diagnosis.

The critical insight from Wang, Jiang, Sun et al. (Fig. S3G, H):

    Iteration-over-iteration MATCHED COUNT is itself a strong diagnostic:
    correct pre-alignment produces a monotone-growing curve that plateaus;
    incorrect pre-alignment produces a plateau/drop.

:py:meth:`SomaprintResult.matched_counts_curve` and
:py:meth:`SomaprintResult.alignment_quality_verdict` expose this signal
so the GUI can flag suspect alignments automatically.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Optional

import numpy as np

try:
    import pandas as pd
    _HAS_PANDAS = True
except ImportError:  # pragma: no cover
    pd = None  # type: ignore
    _HAS_PANDAS = False


# ---------------------------------------------------------------------------
# Per-iteration snapshot
# ---------------------------------------------------------------------------

@dataclass
class IterationRecord:
    """
    Everything worth remembering about one iteration of the SomaPrint loop.

    Attributes
    ----------
    iter : int
        1-indexed iteration number.
    n_matched : int
        Number of accepted matches after applying the LR cutoff at this
        iteration (equals ``len(id_accepted_1)``).
    cutoff : float
        Score threshold that decided accept/reject at this iteration.  Any
        greedy-matched pair with score > cutoff is in ``id_accepted_*``.
    lr_cut : float
        Likelihood-ratio threshold used to compute ``cutoff``.
    null_mu, null_sigma : float
        Parameters of the fitted H0 (null) Gaussian — used to compute
        p-values and likelihood ratios.
    id_accepted_1 : np.ndarray, shape (K,)
        Accepted in-vivo cell indices.
    id_accepted_2 : np.ndarray, shape (K,)
        Accepted ex-vivo cell indices (paired element-wise with id_accepted_1).
    per_pair_table : pd.DataFrame or None
        One row per candidate match (from greedy one-to-one).  Columns:
        ``id1, id2, score, posterior, LR, pvalue``.  The subset with
        ``score > cutoff`` corresponds to ``id_accepted_*``.
    mean_accepted_score, max_score : float
        Quick numerical diagnostics.
    score_weighted, score_raw : np.ndarray or None
        Full score matrices from this iteration.  Optional (memory-heavy) —
        run_somaprint(retain_score_matrices=False) leaves these as None while
        retaining pair tables, fits and curves for plotting and export.
    gmm_fit : dict or None
        Serialized parameters of the 2-component GMM fit:
        ``{mu1, sigma1, p1, mu2, sigma2, p2}``.  We store as a dict (not the
        sklearn object) so :class:`IterationRecord` stays picklable/JSONable.
    event : str
        Free-text label describing what happened.  Values:
          - ``"step"``       — normal iteration
          - ``"converged"``  — this was the last iteration; convergence hit
          - ``"aborted"``    — algorithm stopped early (see ``reason``)
    reason : str, optional
        If ``event == "aborted"``, explains why (e.g. "not enough anchors").
    """
    iter: int
    n_matched: int
    cutoff: float
    lr_cut: float
    null_mu: float
    null_sigma: float

    id_accepted_1: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.int64)
    )
    id_accepted_2: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.int64)
    )
    per_pair_table: Optional[Any] = None  # pd.DataFrame when pandas available

    mean_accepted_score: float = 0.0
    max_score: float = 0.0

    score_weighted: Optional[np.ndarray] = None
    score_raw: Optional[np.ndarray] = None
    gmm_fit: Optional[dict] = None

    event: str = "step"
    reason: Optional[str] = None
    statistics_ok: bool = True       # False: n_matched is a failure placeholder, not an observation

    def __post_init__(self) -> None:
        if len(self.id_accepted_1) != len(self.id_accepted_2):
            raise ValueError(
                f"id_accepted_1 and id_accepted_2 must have equal length "
                f"(got {len(self.id_accepted_1)} vs {len(self.id_accepted_2)})"
            )
        if len(self.id_accepted_1) != self.n_matched:
            # Not fatal — sometimes we want to log a case where the counts
            # disagree — but warn via ValueError so it surfaces in tests.
            raise ValueError(
                f"n_matched ({self.n_matched}) does not match "
                f"len(id_accepted_1) ({len(self.id_accepted_1)})"
            )


# ---------------------------------------------------------------------------
# Top-level result
# ---------------------------------------------------------------------------

@dataclass
class SomaprintResult:
    """
    Complete output of :func:`somaprint.run_somaprint`.

    Attributes
    ----------
    iterations : list of IterationRecord
        One entry per iteration executed (length = number of iterations,
        typically 3-5).
    final_id1, final_id2 : np.ndarray
        Curated final match list, after applying the posterior-probability
        cutoff (more conservative than the LR cutoff used per-iteration).
        Populated by :func:`run_somaprint` after the loop finishes.
    final_stats_table : pd.DataFrame
        Per-pair statistics for the final list.
    converged : bool
        True if the "matched-count grew by less than 5%" convergence
        criterion was hit.
    converged_at_iter : int
        Iteration at which convergence was detected (-1 if never).
    aborted_reason : str, optional
        If the loop stopped for a non-convergence reason (insufficient
        anchors, user cancel, ...), this is the human-readable explanation.
    total_runtime_sec : float
        Wall-clock time of the whole ``run_somaprint`` call.
    """
    iterations: list[IterationRecord] = field(default_factory=list)

    final_id1: Optional[np.ndarray] = None
    final_id2: Optional[np.ndarray] = None
    final_stats_table: Optional[Any] = None

    converged: bool = False
    converged_at_iter: int = -1
    aborted_reason: Optional[str] = None
    total_runtime_sec: float = 0.0

    # ------------------------------------------------------------------
    # Convenience methods
    # ------------------------------------------------------------------
    def add_iteration(self, rec: IterationRecord) -> None:
        """Append a new iteration record to the history."""
        self.iterations.append(rec)

    @property
    def n_iterations(self) -> int:
        """How many iterations were actually run."""
        return len(self.iterations)

    @property
    def n_final(self) -> int:
        """Number of matches in the final curated list (after posterior cut)."""
        if self.final_id1 is None:
            return 0
        return int(len(self.final_id1))

    def matched_counts_curve(self) -> list[int]:
        """
        Accepted-match counts from iterations with valid statistics, in order.
        Failed statistics do not contribute a zero; inspect each record's statistics_ok
        and the result's aborted_reason to distinguish missing evidence from real zero.

        This is the **key diagnostic** for pre-alignment quality:

        * **Monotone non-decreasing → plateau**: correct pre-alignment
        * **Drop / stays flat at low value**: incorrect pre-alignment

        See :py:meth:`alignment_quality_verdict` for an automatic verdict.
        """
        return [it.n_matched for it in self.iterations if it.statistics_ok]

    def cutoffs_curve(self) -> list[float]:
        """Per-iteration score cutoffs (useful for plots)."""
        return [it.cutoff for it in self.iterations]

    def last_iteration(self) -> Optional[IterationRecord]:
        """Convenience: last iteration record, or None if empty."""
        return self.iterations[-1] if self.iterations else None

    # ------------------------------------------------------------------
    # Alignment-quality heuristics
    # ------------------------------------------------------------------
    def is_alignment_correct_heuristic(
        self, monotone_tolerance: float = 0.9,
    ) -> bool:
        """
        Coarse heuristic: is the pre-alignment likely correct?

        Rule: matched count must be **non-decreasing** across iterations, up
        to a slack factor ``monotone_tolerance`` (default 0.9 allows a 10%
        dip from statistical noise).  Requires ≥ 2 iterations to have an
        opinion.
        """
        counts = self.matched_counts_curve()
        if len(counts) < 2:
            return False
        for i in range(len(counts) - 1):
            if counts[i + 1] < monotone_tolerance * counts[i]:
                return False
        return True

    def alignment_quality_verdict(self) -> str:
        """
        Three-way verdict on pre-alignment quality:

        * ``"correct"``   — monotone growth or plateau (paper's Fig. S3G, H shape)
        * ``"wrong"``     — clear drop or collapse
        * ``"uncertain"`` — not enough iterations or ambiguous curve

        Meant as a rough auto-flag, not a substitute for looking at the plot.
        """
        counts = self.matched_counts_curve()
        if len(counts) < 2:
            return "uncertain"

        # Correct: monotone (with tolerance) AND ends higher than / near start
        if self.is_alignment_correct_heuristic():
            return "correct"

        # Wrong: ended much lower than peak
        peak = max(counts)
        if peak > 0 and counts[-1] < 0.5 * peak:
            return "wrong"

        # Otherwise: ambiguous
        return "uncertain"

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    def to_dict(self, include_score_matrices: bool = False) -> dict:
        """
        JSON-friendly dict of the whole result.

        By default, per-iteration score matrices are **omitted** (they can be
        tens of MB each).  Set ``include_score_matrices=True`` to include
        them (converted to nested lists).
        """
        def _rec_to_dict(rec: IterationRecord) -> dict:
            d = {
                "iter": rec.iter,
                "n_matched": rec.n_matched,
                "cutoff": float(rec.cutoff),
                "lr_cut": float(rec.lr_cut),
                "null_mu": float(rec.null_mu),
                "null_sigma": float(rec.null_sigma),
                "id_accepted_1": rec.id_accepted_1.tolist(),
                "id_accepted_2": rec.id_accepted_2.tolist(),
                "mean_accepted_score": float(rec.mean_accepted_score),
                "max_score": float(rec.max_score),
                "gmm_fit": rec.gmm_fit,
                "event": rec.event,
                "reason": rec.reason,
                "statistics_ok": rec.statistics_ok,
            }
            if rec.per_pair_table is not None and _HAS_PANDAS:
                d["per_pair_table"] = rec.per_pair_table.to_dict(orient="list")
            elif rec.per_pair_table is not None:
                d["per_pair_table"] = rec.per_pair_table  # already dict/list
            if include_score_matrices:
                if rec.score_weighted is not None:
                    d["score_weighted"] = rec.score_weighted.tolist()
                if rec.score_raw is not None:
                    d["score_raw"] = rec.score_raw.tolist()
            return d

        out: dict = {
            "iterations": [_rec_to_dict(r) for r in self.iterations],
            "n_iterations": self.n_iterations,
            "n_final": self.n_final,
            "converged": self.converged,
            "converged_at_iter": self.converged_at_iter,
            "aborted_reason": self.aborted_reason,
            "total_runtime_sec": self.total_runtime_sec,
            "matched_counts_curve": self.matched_counts_curve(),
            "alignment_quality_verdict": self.alignment_quality_verdict(),
        }
        if self.final_id1 is not None:
            out["final_id1"] = self.final_id1.tolist()
        if self.final_id2 is not None:
            out["final_id2"] = self.final_id2.tolist()
        if self.final_stats_table is not None and _HAS_PANDAS:
            out["final_stats_table"] = self.final_stats_table.to_dict(orient="list")
        return out
