# -*- coding: utf-8 -*-
"""
Standalone smoke tests for somaprint.visualization.

We don't do visual regression here — just verify that every plotting
function returns a matplotlib Figure without crashing across a range of
inputs (empty, small, typical).

Run:
    python -m somaprint.tests.test_visualization
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend; no display needed
import matplotlib.pyplot as plt

from somaprint import (
    SomaprintResult, IterationRecord,
    plots,   # the visualization submodule
)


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


def make_record(n=8, iter_num=1, cutoff=45.0):
    """Construct an IterationRecord with realistic-looking data."""
    ids = np.arange(n, dtype=np.int64)
    tbl = pd.DataFrame({
        "id1": ids,
        "id2": ids + 100,
        "score": np.linspace(30, 90, n),
        "posterior": np.linspace(0.5, 0.001, n),
        "LR": np.linspace(0.8, 0.001, n),
        "pvalue": np.linspace(0.4, 0.001, n),
        "accepted": np.linspace(30, 90, n) > cutoff,
    })
    accepted_mask = tbl["accepted"].to_numpy()  # pandas Series -> np.bool_[]
    return IterationRecord(
        iter=iter_num,
        n_matched=int(accepted_mask.sum()),
        cutoff=cutoff,
        lr_cut=0.05,
        null_mu=25.0,
        null_sigma=6.0,
        id_accepted_1=ids[accepted_mask],
        id_accepted_2=(ids + 100)[accepted_mask],
        per_pair_table=tbl,
        gmm_fit=dict(mu1=20.0, sigma1=6.0, p1=0.4,
                     mu2=75.0, sigma2=8.0, p2=0.6),
        mean_accepted_score=70.0,
        max_score=90.0,
    )


def make_result(counts=(20, 35, 42, 44)):
    """Construct a SomaprintResult populated with fake iterations."""
    r = SomaprintResult()
    for i, n in enumerate(counts, 1):
        r.add_iteration(make_record(n=n, iter_num=i))
    return r


# ---------------------------------------------------------------------------
# T1: plot_score_distribution — realistic + empty
# ---------------------------------------------------------------------------
def test_plot_score_distribution():
    print("\n[T1] plot_score_distribution")
    rec = make_record(n=10)
    fig = plots.plot_score_distribution(rec)
    check("returns a Figure", isinstance(fig, plt.Figure))
    plt.close(fig)

    # Empty record (n_matched = 0, no candidate pairs)
    empty_rec = IterationRecord(
        iter=1, n_matched=0, cutoff=0.0, lr_cut=0.05,
        null_mu=0.0, null_sigma=1.0,
        id_accepted_1=np.empty(0, dtype=np.int64),
        id_accepted_2=np.empty(0, dtype=np.int64),
    )
    fig2 = plots.plot_score_distribution(empty_rec)
    check("empty record still returns Figure", isinstance(fig2, plt.Figure))
    plt.close(fig2)


# ---------------------------------------------------------------------------
# T2: plot_matched_count_curve — three verdict scenarios
# ---------------------------------------------------------------------------
def test_plot_matched_count_curve():
    print("\n[T2] plot_matched_count_curve for correct/wrong/uncertain")
    for label, counts in [
        ("correct: monotone growth", (30, 55, 62, 64)),
        ("wrong: collapse",           (40, 20, 8, 2)),
        ("uncertain: only 1 iter",    (35,)),
    ]:
        fig = plots.plot_matched_count_curve(make_result(counts))
        check(f"{label} -> Figure", isinstance(fig, plt.Figure))
        plt.close(fig)


def test_plot_matched_empty():
    print("\n[T3] plot_matched_count_curve on empty result")
    fig = plots.plot_matched_count_curve(SomaprintResult())
    check("empty result returns Figure", isinstance(fig, plt.Figure))
    plt.close(fig)


# ---------------------------------------------------------------------------
# T4: plot_iteration_convergence
# ---------------------------------------------------------------------------
def test_plot_iteration_convergence():
    print("\n[T4] plot_iteration_convergence 4-panel")
    fig = plots.plot_iteration_convergence(make_result())
    check("returns Figure", isinstance(fig, plt.Figure))
    check("has 4 axes", len(fig.axes) == 4, f"got {len(fig.axes)}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# T5: plot_cell_match_scatter
# ---------------------------------------------------------------------------
def test_plot_cell_match_scatter():
    print("\n[T5] plot_cell_match_scatter")
    np.random.seed(0)
    c1 = np.random.uniform(0, 100, size=(20, 2))
    c2 = np.random.uniform(0, 100, size=(25, 2))
    id1 = np.array([0, 5, 10])
    id2 = np.array([1, 7, 12])
    fig = plots.plot_cell_match_scatter(c1, c2, id1, id2)
    check("with matches returns Figure", isinstance(fig, plt.Figure))
    plt.close(fig)

    # No matches given
    fig2 = plots.plot_cell_match_scatter(c1, c2)
    check("without matches returns Figure", isinstance(fig2, plt.Figure))
    plt.close(fig2)

    # XY convention
    fig3 = plots.plot_cell_match_scatter(c1, c2, id1, id2,
                                          coord_convention="xy")
    check("xy convention returns Figure", isinstance(fig3, plt.Figure))
    plt.close(fig3)


# ---------------------------------------------------------------------------
# T6: plot_score_heatmap
# ---------------------------------------------------------------------------
def test_plot_score_heatmap():
    print("\n[T6] plot_score_heatmap")
    S = np.random.uniform(0, 100, size=(30, 40))
    id1 = np.array([2, 8, 15])
    id2 = np.array([5, 12, 20])
    fig = plots.plot_score_heatmap(S, id1, id2)
    check("with matches returns Figure", isinstance(fig, plt.Figure))
    plt.close(fig)

    # Large matrix triggers downsampling path
    S_big = np.random.uniform(0, 100, size=(1000, 1200))
    fig2 = plots.plot_score_heatmap(S_big)
    check("large matrix -> Figure (downsampled)", isinstance(fig2, plt.Figure))
    plt.close(fig2)


# ---------------------------------------------------------------------------
# T7: plot_per_pair_stats for all three statistics
# ---------------------------------------------------------------------------
def test_plot_per_pair_stats():
    print("\n[T7] plot_per_pair_stats for posterior/LR/pvalue")
    tbl = make_record(n=15).per_pair_table
    for stat in ("posterior", "LR", "pvalue"):
        fig = plots.plot_per_pair_stats(tbl, statistic=stat)
        check(f"statistic={stat} -> Figure", isinstance(fig, plt.Figure))
        plt.close(fig)


def test_plot_per_pair_stats_edge_cases():
    print("\n[T8] plot_per_pair_stats edge cases")
    tbl = make_record(n=15).per_pair_table
    # Bad statistic name
    try:
        plots.plot_per_pair_stats(tbl, statistic="nonsense")
        check("bad statistic raises", False)
    except ValueError:
        check("bad statistic raises ValueError", True)
    # Empty table
    fig = plots.plot_per_pair_stats(None)
    check("None table -> Figure", isinstance(fig, plt.Figure))
    plt.close(fig)


# ---------------------------------------------------------------------------
# T9: plot_iteration_summary
# ---------------------------------------------------------------------------
def test_plot_iteration_summary():
    print("\n[T9] plot_iteration_summary composite")
    r = make_result()
    # With centroids
    np.random.seed(2)
    c1 = np.random.uniform(0, 100, size=(20, 2))
    c2 = np.random.uniform(0, 100, size=(25, 2))
    r.final_id1 = np.array([0, 5, 10])
    r.final_id2 = np.array([1, 7, 12])
    fig = plots.plot_iteration_summary(r, c1, c2)
    check("with centroids returns Figure", isinstance(fig, plt.Figure))
    plt.close(fig)

    # Without centroids (falls back to per-pair stats)
    fig2 = plots.plot_iteration_summary(r)
    check("without centroids returns Figure", isinstance(fig2, plt.Figure))
    plt.close(fig2)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    print("=" * 60)
    print(" somaprint.visualization -- smoke tests")
    print("=" * 60)
    test_plot_score_distribution()
    test_plot_matched_count_curve()
    test_plot_matched_empty()
    test_plot_iteration_convergence()
    test_plot_cell_match_scatter()
    test_plot_score_heatmap()
    test_plot_per_pair_stats()
    test_plot_per_pair_stats_edge_cases()
    test_plot_iteration_summary()
    print("\n" + "=" * 60)
    print(f" Summary:  {_PASSED} passed, {_FAILED} failed")
    print("=" * 60)
    return 0 if _FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
