# -*- coding: utf-8 -*-
"""
somaprint.visualization
=======================

Matplotlib plotting for SomaPrint results.  All functions return a
``matplotlib.figure.Figure`` object — the caller decides whether to
``fig.savefig(...)``, hand it to ``streamlit.pyplot(fig)``, or embed it
in a Jupyter notebook.

Design principles
-----------------
* **No streamlit import** — this module must be usable headless.
* **Dark background style** — matches the existing TEASER2D_lite GUI.
* **Color convention** consistent with ``app_gui_refined.py``:

    ex-vivo target        magenta
    in-vivo raw           lime
    matched cells         yellow
    unmatched cells       cyan
    null (H_0) histogram  blue
    signal (best) hist    orange

* Every plotting function accepts a fitted result / DataFrame and returns
  a single Figure.  No mutable state.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import matplotlib.pyplot as plt

from .result import IterationRecord, SomaprintResult

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None  # type: ignore


# ---------------------------------------------------------------------------
# Global style defaults (opt-in via _use_dark_style())
# ---------------------------------------------------------------------------
_COLOR_EXVIVO   = "magenta"
_COLOR_INVIVO   = "lime"
_COLOR_MATCHED  = "yellow"
_COLOR_UNMATCH  = "cyan"
_COLOR_NULL     = "#7070FF"   # bluish
_COLOR_SIGNAL   = "#FFA84D"   # orangish
_COLOR_CUTOFF   = "#DDDDDD"


def _use_dark_style():
    """Apply a dark background to the current figure. Called by each plot."""
    plt.style.use("dark_background")


# ---------------------------------------------------------------------------
# 1) Score distribution + GMM / Gaussian fits + cutoff line
# ---------------------------------------------------------------------------
def plot_score_distribution(
    record: IterationRecord,
    xmax: Optional[float] = None,
    n_bins: int = 40,
) -> plt.Figure:
    """
    Histogram of best and 2nd-best scores at one iteration, with the fitted
    H_0 Gaussian, GMM overlay, and cutoff line.

    Parameters
    ----------
    record : IterationRecord
        A single iteration snapshot (needs ``per_pair_table`` and ``gmm_fit``).
    xmax : float, optional
        Right edge of the histogram range.  Defaults to
        ``max(score) + 5``.
    n_bins : int, default 40
    """
    _use_dark_style()
    fig, ax = plt.subplots(figsize=(9, 5))

    if record.per_pair_table is None or len(record.per_pair_table) == 0:
        ax.text(0.5, 0.5, "no candidate pairs", ha="center", va="center",
                transform=ax.transAxes, fontsize=14)
        ax.set_title(f"Iteration {record.iter}: no data")
        return fig

    tbl = record.per_pair_table
    best = tbl["score"].to_numpy()
    # We don't have secondbest stored explicitly, but the greedy matching
    # would have given us access — for simplicity we plot only the best
    # distribution here; the null Gaussian shows where 2nd-best sat.

    xmax = float(xmax) if xmax is not None else float(best.max()) + 5.0
    bins = np.linspace(0, xmax, n_bins + 1)

    ax.hist(best, bins=bins, density=True, color=_COLOR_SIGNAL, alpha=0.55,
            label="best scores")

    x = np.linspace(0, xmax, 400)

    # Null Gaussian
    if np.isfinite(record.null_mu) and np.isfinite(record.null_sigma) and record.null_sigma > 0:
        from scipy import stats as _sps
        null_pdf = _sps.norm.pdf(x, record.null_mu, record.null_sigma)
        ax.plot(x, null_pdf, color=_COLOR_NULL, lw=2,
                label=f"H0 Gaussian (μ={record.null_mu:.1f}, σ={record.null_sigma:.1f})")

    # GMM overlay
    if record.gmm_fit is not None:
        from scipy import stats as _sps
        g = record.gmm_fit
        gmm_pdf = (g["p1"] * _sps.norm.pdf(x, g["mu1"], g["sigma1"])
                   + g["p2"] * _sps.norm.pdf(x, g["mu2"], g["sigma2"]))
        ax.plot(x, gmm_pdf, color=_COLOR_SIGNAL, lw=2, ls="--",
                label=(f"GMM (low: μ={g['mu1']:.1f} p={g['p1']:.2f} | "
                       f"high: μ={g['mu2']:.1f} p={g['p2']:.2f})"))

    # Cutoff line
    if np.isfinite(record.cutoff) and record.cutoff > 0:
        ax.axvline(record.cutoff, color=_COLOR_CUTOFF, ls=":", lw=2,
                    label=f"cutoff = {record.cutoff:.2f}")

    ax.set_xlabel("SomaPrint score")
    ax.set_ylabel("density")
    ax.set_title(f"Iteration {record.iter}: score distribution "
                 f"(n_matched = {record.n_matched})")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2) Matched-count vs iteration — THE key diagnostic
# ---------------------------------------------------------------------------
def plot_matched_count_curve(
    result: SomaprintResult,
    annotate_verdict: bool = True,
) -> plt.Figure:
    """
    Line + marker plot of matched cell count over iterations.  Correct
    pre-alignment produces monotone growth / plateau; wrong pre-alignment
    produces a drop.  This is the paper's Fig. S3G/H diagnostic.

    Parameters
    ----------
    result : SomaprintResult
    annotate_verdict : bool
        If True, adds a text banner with ``alignment_quality_verdict()``.
    """
    _use_dark_style()
    fig, ax = plt.subplots(figsize=(9, 5))

    counts = result.matched_counts_curve()
    if len(counts) == 0:
        ax.text(0.5, 0.5, result.aborted_reason or "no valid statistics recorded", ha="center", va="center",
                transform=ax.transAxes, fontsize=14)
        return fig

    iters = [it.iter for it in result.iterations if it.statistics_ok]
    verdict = result.alignment_quality_verdict()
    verdict_color = {
        "correct": "lime",
        "wrong": "orangered",
        "uncertain": "gold",
    }.get(verdict, "white")

    ax.plot(iters, counts, "o-", color=verdict_color, lw=2, ms=10,
            markerfacecolor=verdict_color, markeredgecolor="white",
            markeredgewidth=1.5)

    # Annotate each point with its count value
    for it, n in zip(iters, counts):
        ax.annotate(str(n), (it, n),
                     textcoords="offset points", xytext=(0, 10),
                     ha="center", color="white", fontsize=11)

    # Convergence marker
    if result.converged and result.converged_at_iter > 0:
        ax.axvline(result.converged_at_iter, color="cyan", ls="--", alpha=0.6,
                    label=f"converged @ iter {result.converged_at_iter}")

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Matched cell count")
    ax.set_title("Matched count over iterations (paper Fig. S3G/H)")
    if result.aborted_reason:
        fig.suptitle(f"Run incomplete: {result.aborted_reason}", fontsize=10)
    ax.set_xticks(iters)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=10)

    if annotate_verdict:
        ax.text(0.02, 0.95,
                f"valid-curve heuristic: {verdict.upper()}",
                transform=ax.transAxes,
                color=verdict_color, fontsize=14, fontweight="bold",
                verticalalignment="top",
                bbox=dict(facecolor="black", edgecolor=verdict_color,
                           alpha=0.7, boxstyle="round,pad=0.4"))

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3) Iteration convergence 4-panel
# ---------------------------------------------------------------------------
def plot_iteration_convergence(result: SomaprintResult) -> plt.Figure:
    """
    4-panel diagnostic: matched count, cutoff, null_mu, mean accepted score,
    all over iterations.
    """
    _use_dark_style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))

    if not result.iterations:
        for ax in axes.flat:
            ax.text(0.5, 0.5, "no iterations", ha="center", va="center",
                    transform=ax.transAxes)
        return fig

    iters = [it.iter for it in result.iterations]
    counts = [it.n_matched if it.statistics_ok else np.nan for it in result.iterations]
    cutoffs = [it.cutoff if it.statistics_ok else np.nan for it in result.iterations]
    mu_H0s = [it.null_mu if it.statistics_ok else np.nan for it in result.iterations]
    mean_scores = [it.mean_accepted_score if it.statistics_ok else np.nan for it in result.iterations]
    if result.aborted_reason:
        fig.suptitle(f"Run incomplete: {result.aborted_reason}", fontsize=10)

    axes[0, 0].plot(iters, counts, "o-", color="lime", lw=2, ms=8)
    axes[0, 0].set_title("Matched cell count")
    axes[0, 0].set_xlabel("Iteration"); axes[0, 0].set_ylabel("count")

    axes[0, 1].plot(iters, cutoffs, "s-", color=_COLOR_CUTOFF, lw=2, ms=8)
    axes[0, 1].set_title("Score cutoff")
    axes[0, 1].set_xlabel("Iteration"); axes[0, 1].set_ylabel("cutoff")

    axes[1, 0].plot(iters, mu_H0s, "d-", color=_COLOR_NULL, lw=2, ms=8)
    axes[1, 0].set_title("H0 (null) mean")
    axes[1, 0].set_xlabel("Iteration"); axes[1, 0].set_ylabel("μ_H0")

    axes[1, 1].plot(iters, mean_scores, "o-", color=_COLOR_SIGNAL, lw=2, ms=8)
    axes[1, 1].set_title("Mean score of accepted pairs")
    axes[1, 1].set_xlabel("Iteration"); axes[1, 1].set_ylabel("mean score")

    for ax in axes.flat:
        ax.set_xticks(iters)
        ax.grid(alpha=0.3)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4) Cell match scatter — unmatched cells + one marker per accepted pair
# ---------------------------------------------------------------------------
def plot_cell_match_scatter(
    centroids1: np.ndarray,
    centroids2: np.ndarray,
    id_matched_1: Optional[np.ndarray] = None,
    id_matched_2: Optional[np.ndarray] = None,
    coord_convention: str = "rowcol",
    draw_lines: bool = True,
    title: str = "Cell matches",
) -> plt.Figure:
    """
    Show unmatched cells and one yellow circle per pair at its ex-vivo position.

    Accepted cells are excluded from both background clouds. Thin yellow lines
    show the residual from each transformed in-vivo cell to its ex-vivo partner;
    only the ex-vivo endpoint has a yellow marker.

    Parameters
    ----------
    centroids1, centroids2 : ndarray, shape (N, 2)
        Transformed in-vivo and reference ex-vivo cells, in the same coordinate system.
    id_matched_1, id_matched_2 : ndarray, optional
        Paired indices of accepted matches (length K).  If None, no
        highlighting or connections are drawn.
    coord_convention : {"rowcol", "xy"}
        "rowcol" flips y-axis so it displays like an image (row 0 on top).
    draw_lines : bool, default True
        Connect paired positions with thin translucent lines behind the markers.
        Set False to show the ex-vivo markers without connections.
    """
    _use_dark_style()
    fig, ax = plt.subplots(figsize=(10, 8))

    if coord_convention == "rowcol":
        x1, y1 = centroids1[:, 1], centroids1[:, 0]
        x2, y2 = centroids2[:, 1], centroids2[:, 0]
    else:
        x1, y1 = centroids1[:, 0], centroids1[:, 1]
        x2, y2 = centroids2[:, 0], centroids2[:, 1]

    has_matches = (id_matched_1 is not None and id_matched_2 is not None
                   and len(id_matched_1) == len(id_matched_2) and len(id_matched_1) > 0)
    unmatched1 = np.ones(len(centroids1), dtype=bool)
    unmatched2 = np.ones(len(centroids2), dtype=bool)
    if has_matches:
        unmatched1[id_matched_1] = False
        unmatched2[id_matched_2] = False

    ax.scatter(x2[unmatched2], y2[unmatched2], c=_COLOR_EXVIVO, s=25, alpha=0.6,
                label=f"Unmatched ex-vivo (N={unmatched2.sum()})")
    ax.scatter(x1[unmatched1], y1[unmatched1], c=_COLOR_INVIVO, s=25, alpha=0.6,
                label=f"Unmatched in-vivo (N={unmatched1.sum()})")

    if has_matches:
        mx2, my2 = x2[id_matched_2], y2[id_matched_2]
        ax.scatter(mx2, my2, c=_COLOR_MATCHED, s=36, marker="o",
                    edgecolor="black", lw=0.5,
                    label=f"Matched pairs (N={len(id_matched_2)}; at ex-vivo positions)")

        if draw_lines:
            mx1, my1 = x1[id_matched_1], y1[id_matched_1]
            for k in range(len(id_matched_1)):
                ax.plot([mx1[k], mx2[k]], [my1[k], my2[k]],
                         color=_COLOR_MATCHED, lw=0.5, alpha=0.5, zorder=0.9)

    ax.set_aspect("equal")
    if coord_convention == "rowcol":
        ax.invert_yaxis()
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5) Score matrix heatmap
# ---------------------------------------------------------------------------
def plot_score_heatmap(
    score_matrix: np.ndarray,
    id_matched_1: Optional[np.ndarray] = None,
    id_matched_2: Optional[np.ndarray] = None,
    max_display: int = 400,
    title: str = "Score matrix",
) -> plt.Figure:
    """
    Heatmap of the score matrix, with accepted match locations marked with
    small circles.  Auto-downsamples if too large.
    """
    _use_dark_style()
    fig, ax = plt.subplots(figsize=(10, 8))

    S = np.asarray(score_matrix)
    N_in, N_ex = S.shape
    step_in = max(1, N_in // max_display)
    step_ex = max(1, N_ex // max_display)
    S_display = S[::step_in, ::step_ex]

    im = ax.imshow(S_display, cmap="viridis", aspect="auto",
                    origin="upper", interpolation="nearest")
    plt.colorbar(im, ax=ax, label="score")

    if id_matched_1 is not None and id_matched_2 is not None:
        ax.scatter(id_matched_2 // step_ex, id_matched_1 // step_in,
                    s=40, facecolor="none", edgecolor="white", lw=1.2,
                    label=f"accepted ({len(id_matched_1)})")
        ax.legend(loc="upper right", fontsize=9)

    ax.set_xlabel(f"ex-vivo cell (N={N_ex}, step={step_ex})")
    ax.set_ylabel(f"in-vivo cell (N={N_in}, step={step_in})")
    ax.set_title(title)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 6) Per-pair statistics scatter (score vs posterior/LR/pvalue)
# ---------------------------------------------------------------------------
def plot_per_pair_stats(
    per_pair_table,
    statistic: str = "posterior",
    log_y: bool = True,
) -> plt.Figure:
    """
    Scatter: score (x) vs a chosen statistic (y).  Accepted rows highlighted.

    Parameters
    ----------
    per_pair_table : pd.DataFrame
        Must contain columns ``score``, ``accepted``, and the chosen statistic.
    statistic : {"posterior", "LR", "pvalue"}
    log_y : bool, default True
        Use log scale on y-axis (statistics span many orders of magnitude).
    """
    if per_pair_table is None or len(per_pair_table) == 0:
        _use_dark_style()
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.text(0.5, 0.5, "no candidate pairs", ha="center", va="center",
                transform=ax.transAxes, fontsize=14)
        return fig
    if statistic not in ("posterior", "LR", "pvalue"):
        raise ValueError(f"statistic must be posterior/LR/pvalue (got {statistic!r})")
    if statistic not in per_pair_table.columns:
        raise ValueError(f"column {statistic!r} missing from per_pair_table")

    _use_dark_style()
    fig, ax = plt.subplots(figsize=(9, 5))

    tbl = per_pair_table
    scores = tbl["score"].to_numpy()
    stats_ = tbl[statistic].to_numpy()
    accepted = tbl["accepted"].to_numpy() if "accepted" in tbl.columns else np.zeros(len(tbl), bool)

    ax.scatter(scores[~accepted], stats_[~accepted], s=15,
                c=_COLOR_UNMATCH, alpha=0.5,
                label=f"rejected ({int((~accepted).sum())})")
    ax.scatter(scores[accepted], stats_[accepted], s=25,
                c=_COLOR_MATCHED, alpha=0.9, edgecolor="black", lw=0.5,
                label=f"accepted ({int(accepted.sum())})")

    if log_y:
        ax.set_yscale("log")
        # Avoid log(0) issues by clipping display
        eps = 1e-300
        if np.any(stats_ > eps):
            ymin = max(np.min(stats_[stats_ > 0]) / 10, eps)
            ax.set_ylim(bottom=ymin)

    ax.axhline(0.05, color=_COLOR_CUTOFF, ls="--", alpha=0.6,
                label="0.05 threshold")

    ax.set_xlabel("SomaPrint score")
    ax.set_ylabel(statistic)
    ax.set_title(f"Per-pair statistics: score vs {statistic}")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 7) Composite summary figure — one call, everything at a glance
# ---------------------------------------------------------------------------
def plot_iteration_summary(
    result: SomaprintResult,
    centroids1: Optional[np.ndarray] = None,
    centroids2: Optional[np.ndarray] = None,
) -> plt.Figure:
    """
    Compact 3-panel summary suitable for a Streamlit "results" screen:

      * Top-left:  matched count curve (with verdict banner)
      * Top-right: last iteration's score distribution
      * Bottom:    cell match scatter (if centroids provided) or
                    per-pair stats scatter (if not).
    """
    _use_dark_style()
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.3])

    # Top-left: matched count curve
    ax1 = fig.add_subplot(gs[0, 0])
    if result.iterations:
        counts = result.matched_counts_curve()
        iters = list(range(1, len(counts) + 1))
        verdict = result.alignment_quality_verdict()
        color = {"correct": "lime", "wrong": "orangered",
                  "uncertain": "gold"}.get(verdict, "white")
        ax1.plot(iters, counts, "o-", color=color, lw=2, ms=10,
                  markeredgecolor="white", markeredgewidth=1)
        for it, n in zip(iters, counts):
            ax1.annotate(str(n), (it, n),
                          textcoords="offset points", xytext=(0, 10),
                          ha="center", color="white", fontsize=10)
        ax1.set_title(f"Matched count over iterations  |  verdict: {verdict.upper()}",
                       color=color)
        ax1.set_xlabel("Iteration"); ax1.set_ylabel("count")
        ax1.set_xticks(iters); ax1.grid(alpha=0.3)

    # Top-right: last iteration score distribution
    ax2 = fig.add_subplot(gs[0, 1])
    if result.iterations:
        last = result.iterations[-1]
        if last.per_pair_table is not None and len(last.per_pair_table) > 0:
            best = last.per_pair_table["score"].to_numpy()
            xmax = float(best.max()) + 5.0
            bins = np.linspace(0, xmax, 40)
            ax2.hist(best, bins=bins, density=True, color=_COLOR_SIGNAL,
                      alpha=0.55, label="best scores")

            x = np.linspace(0, xmax, 400)
            if np.isfinite(last.null_mu) and last.null_sigma > 0:
                from scipy import stats as _sps
                ax2.plot(x, _sps.norm.pdf(x, last.null_mu, last.null_sigma),
                          color=_COLOR_NULL, lw=2, label="H0")
            if last.gmm_fit is not None:
                from scipy import stats as _sps
                g = last.gmm_fit
                gmm_pdf = (g["p1"] * _sps.norm.pdf(x, g["mu1"], g["sigma1"])
                           + g["p2"] * _sps.norm.pdf(x, g["mu2"], g["sigma2"]))
                ax2.plot(x, gmm_pdf, "--", color=_COLOR_SIGNAL, lw=2, label="GMM")
            if np.isfinite(last.cutoff) and last.cutoff > 0:
                ax2.axvline(last.cutoff, color=_COLOR_CUTOFF, ls=":", lw=2,
                             label=f"cutoff={last.cutoff:.1f}")
        ax2.set_title(f"Iteration {last.iter}: score distribution")
        ax2.set_xlabel("score"); ax2.set_ylabel("density")
        ax2.legend(fontsize=8); ax2.grid(alpha=0.3)

    # Bottom: match scatter or per-pair stats
    ax3 = fig.add_subplot(gs[1, :])
    if centroids1 is not None and centroids2 is not None:
        id1 = result.final_id1 if result.final_id1 is not None else \
              (result.iterations[-1].id_accepted_1 if result.iterations else None)
        id2 = result.final_id2 if result.final_id2 is not None else \
              (result.iterations[-1].id_accepted_2 if result.iterations else None)

        x1, y1 = centroids1[:, 1], centroids1[:, 0]
        x2, y2 = centroids2[:, 1], centroids2[:, 0]
        ax3.scatter(x2, y2, c=_COLOR_EXVIVO, s=15, alpha=0.55,
                     label=f"ex-vivo (N={len(centroids2)})")
        ax3.scatter(x1, y1, c=_COLOR_INVIVO, s=15, alpha=0.55,
                     label=f"in-vivo (N={len(centroids1)})")

        if id1 is not None and id2 is not None and len(id1) > 0:
            m1 = centroids1[id1]; m2 = centroids2[id2]
            mx1, my1 = m1[:, 1], m1[:, 0]
            mx2, my2 = m2[:, 1], m2[:, 0]
            ax3.scatter(mx1, my1, c=_COLOR_MATCHED, s=40,
                         edgecolor="black", lw=0.4,
                         label=f"matched ({len(id1)})")
            for k in range(len(id1)):
                ax3.plot([mx1[k], mx2[k]], [my1[k], my2[k]],
                          color=_COLOR_MATCHED, lw=0.4, alpha=0.5)

        ax3.set_aspect("equal"); ax3.invert_yaxis()
        ax3.set_title("Cell match overlay (in-vivo + ex-vivo, matched pairs connected)")
        ax3.legend(fontsize=9); ax3.grid(alpha=0.3)
    else:
        # Fall back: per-pair stats scatter for last iteration
        if result.iterations:
            last = result.iterations[-1]
            if last.per_pair_table is not None and len(last.per_pair_table) > 0:
                tbl = last.per_pair_table
                acc = tbl["accepted"].to_numpy()
                ax3.scatter(tbl["score"][~acc], tbl["posterior"][~acc],
                             s=12, c=_COLOR_UNMATCH, alpha=0.5, label="rejected")
                ax3.scatter(tbl["score"][acc], tbl["posterior"][acc],
                             s=20, c=_COLOR_MATCHED, alpha=0.9,
                             edgecolor="black", lw=0.5, label="accepted")
                ax3.set_yscale("log"); ax3.axhline(0.05, color=_COLOR_CUTOFF,
                                                     ls="--", alpha=0.5,
                                                     label="0.05")
                ax3.set_xlabel("score"); ax3.set_ylabel("posterior")
                ax3.set_title("Per-pair posterior vs score (last iteration)")
                ax3.legend(fontsize=9); ax3.grid(alpha=0.3, which="both")

    fig.suptitle("SomaPrint iteration summary", fontsize=14, y=0.995)
    fig.tight_layout()
    return fig
