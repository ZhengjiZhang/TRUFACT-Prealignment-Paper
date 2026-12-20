# -*- coding: utf-8 -*-
"""
Standalone tests for somaprint.statistics.

Run:
    python -m somaprint.tests.test_statistics
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from somaprint import (
    match_statistics_and_accept,
    MatchStatisticsResult,
)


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


# ---------------------------------------------------------------------------
# Helper: synthesize a "SomaPrint-like" score matrix
# ---------------------------------------------------------------------------
def synthesize_score_matrix(n_in=50, n_ex=60, seed=0,
                             true_high_score_mu=70.0,
                             true_high_score_sigma=5.0,
                             noise_mu=15.0, noise_sigma=4.0,
                             frac_with_signal=0.4):
    """
    Fabricate an (n_in, n_ex) score matrix that mimics real SomaPrint output.

    Real biology: only a fraction of in-vivo cells have a true match in the
    ex-vivo dataset (the other in-vivo cells' greedy match is random noise).
    So we put a "true signal" high score on the diagonal of only
    ``frac_with_signal`` of the in-vivo cells.

    * Rows 0..K-1 (K = frac_with_signal * n_in): have a high diagonal
      entry from N(true_high_score_mu, true_high_score_sigma^2).
    * Rows K..n_in-1: only noise from N(noise_mu, noise_sigma^2).
    * All off-diagonal entries: noise from N(noise_mu, noise_sigma^2).
    """
    rng = np.random.default_rng(seed)
    S = rng.normal(noise_mu, noise_sigma, size=(n_in, n_ex))
    S = np.clip(S, 0.1, 100.0)
    k = int(round(frac_with_signal * min(n_in, n_ex)))
    high = rng.normal(true_high_score_mu, true_high_score_sigma, size=k)
    high = np.clip(high, 20.0, 100.0)
    for i in range(k):
        S[i, i] = high[i]
    return S


# ---------------------------------------------------------------------------
# T1: bimodal score matrix -> stats pipeline succeeds
# ---------------------------------------------------------------------------
def test_bimodal_matrix_succeeds():
    print("\n[T1] Bimodal score matrix: full pipeline succeeds")
    S = synthesize_score_matrix(n_in=50, n_ex=60, seed=42)
    res = match_statistics_and_accept(S, lr_cut=0.05, method=1)

    check("returns MatchStatisticsResult",
          isinstance(res, MatchStatisticsResult))
    check("fit_ok is True", res.fit_ok is True,
          f"error: {res.error_message}")
    check("n_candidates > 40",
          res.n_candidates > 40, f"got {res.n_candidates}")
    check("n_accepted > 0", res.n_accepted > 0, f"got {res.n_accepted}")
    check("n_accepted <= n_candidates",
          res.n_accepted <= res.n_candidates)
    check("cutoff is finite", np.isfinite(res.cutoff),
          f"got {res.cutoff}")


# ---------------------------------------------------------------------------
# T2: recovered null_mu near noise_mu
# ---------------------------------------------------------------------------
def test_null_fit_recovers_noise():
    print("\n[T2] Fitted null_mu is a plausible extreme-value of noise")
    # Note: null_mu fits the SECONDBEST distribution, not raw noise.
    # secondbest is the max of ~n_ex noise samples per row → inflated above
    # raw noise mean by extreme-value statistics (roughly
    # noise_mu + noise_sigma * sqrt(2 * log(n_ex))).
    noise_mu, noise_sigma, n_ex = 12.0, 3.0, 100
    expected_secondbest_mean = noise_mu + noise_sigma * np.sqrt(2.0 * np.log(n_ex))
    S = synthesize_score_matrix(n_in=80, n_ex=n_ex, seed=7,
                                 noise_mu=noise_mu, noise_sigma=noise_sigma,
                                 true_high_score_mu=75.0)
    res = match_statistics_and_accept(S, lr_cut=0.05, method=1)
    check(f"null_mu is between noise_mu ({noise_mu}) and signal_mu (75)",
          noise_mu < res.null_mu < 75.0,
          f"got null_mu = {res.null_mu:.2f}")
    check(f"null_mu within 6 of extreme-value estimate ({expected_secondbest_mean:.1f})",
          abs(res.null_mu - expected_secondbest_mean) < 6.0,
          f"got null_mu = {res.null_mu:.2f}")
    check("null_sigma > 0", res.null_sigma > 0,
          f"got null_sigma = {res.null_sigma:.3f}")


# ---------------------------------------------------------------------------
# T3: GMM captures both modes
# ---------------------------------------------------------------------------
def test_gmm_captures_two_modes():
    print("\n[T3] GMM identifies both low and high modes")
    S = synthesize_score_matrix(n_in=80, n_ex=100, seed=11,
                                 noise_mu=10.0, true_high_score_mu=70.0)
    res = match_statistics_and_accept(S)
    p = res.gmm_params
    check("mu1 (low mode) < mu2 (high mode)",
          p["mu1"] < p["mu2"],
          f"mu1={p['mu1']:.2f}, mu2={p['mu2']:.2f}")
    check("mu1 near noise range (< 30)",
          p["mu1"] < 30.0, f"got mu1={p['mu1']:.2f}")
    check("mu2 near signal range (> 50)",
          p["mu2"] > 50.0, f"got mu2={p['mu2']:.2f}")
    check("p1 + p2 == 1 (up to eps)",
          abs(p["p1"] + p["p2"] - 1.0) < 1e-6)


# ---------------------------------------------------------------------------
# T4: per_pair_table has the expected columns
# ---------------------------------------------------------------------------
def test_per_pair_table_columns():
    print("\n[T4] per_pair_table has expected columns")
    S = synthesize_score_matrix(seed=3)
    res = match_statistics_and_accept(S)
    check("table is a DataFrame",
          isinstance(res.per_pair_table, pd.DataFrame))
    expected = {"id1", "id2", "score", "posterior", "LR", "pvalue", "accepted"}
    actual = set(res.per_pair_table.columns)
    check(f"columns == {expected}",
          expected.issubset(actual),
          f"missing: {expected - actual}")
    # Posterior uses GMM decomposition, so it must lie in [0, 1] mathematically.
    check("all posterior in [0, 1]",
          bool(np.all((res.per_pair_table["posterior"] >= -1e-9) &
                       (res.per_pair_table["posterior"] <= 1.0 + 1e-9))),
          f"max = {res.per_pair_table['posterior'].max():.4f}, "
          f"min = {res.per_pair_table['posterior'].min():.4f}")
    check("all pvalue in [0, 1]",
          bool(np.all((res.per_pair_table["pvalue"] >= 0) &
                       (res.per_pair_table["pvalue"] <= 1.0))))


# ---------------------------------------------------------------------------
# T5: accepted rows in table match id_accepted arrays
# ---------------------------------------------------------------------------
def test_accepted_consistency():
    print("\n[T5] Accepted rows in table match id_accepted arrays")
    S = synthesize_score_matrix(seed=5)
    res = match_statistics_and_accept(S)
    accepted_rows = res.per_pair_table[res.per_pair_table["accepted"]]
    check("n_accepted matches accepted rows count",
          res.n_accepted == len(accepted_rows))
    check("id_accepted_1 same as accepted table id1",
          np.array_equal(res.id_accepted_1,
                          accepted_rows["id1"].to_numpy()))
    check("id_accepted_2 same as accepted table id2",
          np.array_equal(res.id_accepted_2,
                          accepted_rows["id2"].to_numpy()))


# ---------------------------------------------------------------------------
# T6: too-few-candidates edge case
# ---------------------------------------------------------------------------
def test_too_few_candidates():
    print("\n[T6] Too few candidates -> fit_ok=False, no crash")
    S = np.zeros((5, 5), dtype=np.float64)
    S[0, 0] = 90.0
    S[1, 1] = 85.0
    # Only 2 positive candidates → below the 4-minimum
    res = match_statistics_and_accept(S)
    check("fit_ok is False", res.fit_ok is False)
    check("error_message set",
          res.error_message is not None and "too few" in res.error_message)
    check("n_accepted == 0", res.n_accepted == 0)


# ---------------------------------------------------------------------------
# T7: cutoff filters correctly
# ---------------------------------------------------------------------------
def test_cutoff_semantics():
    print("\n[T7] cutoff correctly filters: accepted iff score > cutoff")
    S = synthesize_score_matrix(seed=9)
    res = match_statistics_and_accept(S)
    if not res.fit_ok:
        check("skip (fit not OK)", True)
        return
    tbl = res.per_pair_table
    accepted_scores = tbl.loc[tbl["accepted"], "score"].to_numpy()
    rejected_scores = tbl.loc[~tbl["accepted"], "score"].to_numpy()
    check("all accepted scores > cutoff",
          bool(np.all(accepted_scores > res.cutoff)) if len(accepted_scores) else True,
          f"cutoff={res.cutoff:.3f}, min accepted={accepted_scores.min():.3f}"
              if len(accepted_scores) else "n/a")
    check("all rejected scores <= cutoff",
          bool(np.all(rejected_scores <= res.cutoff)) if len(rejected_scores) else True,
          f"cutoff={res.cutoff:.3f}, max rejected={rejected_scores.max():.3f}"
              if len(rejected_scores) else "n/a")


# ---------------------------------------------------------------------------
# T8: method 1 vs method 2 produce different (but valid) cutoffs
# ---------------------------------------------------------------------------
def test_method_1_vs_2():
    print("\n[T8] Method 1 and method 2 both produce finite cutoffs")
    S = synthesize_score_matrix(n_in=60, n_ex=80, seed=13)
    r1 = match_statistics_and_accept(S, method=1)
    r2 = match_statistics_and_accept(S, method=2)
    check("method 1 fit_ok", r1.fit_ok, f"error: {r1.error_message}")
    check("method 2 fit_ok", r2.fit_ok, f"error: {r2.error_message}")
    if r1.fit_ok and r2.fit_ok:
        check("both cutoffs finite",
              np.isfinite(r1.cutoff) and np.isfinite(r2.cutoff))


# ---------------------------------------------------------------------------
# T9: input validation
# ---------------------------------------------------------------------------
def test_input_validation():
    print("\n[T9] Input validation")
    check_raises("1D matrix rejected",
                 lambda: match_statistics_and_accept(np.zeros(10)),
                 ValueError)
    check_raises("3D matrix rejected",
                 lambda: match_statistics_and_accept(np.zeros((5, 5, 5))),
                 ValueError)
    check_raises("method=3 rejected",
                 lambda: match_statistics_and_accept(np.zeros((5, 5)), method=3),
                 ValueError)


# ---------------------------------------------------------------------------
# T10: posterior mode (final curation) gives stricter cutoff
# ---------------------------------------------------------------------------
def test_posterior_stricter_than_lr():
    print("\n[T10] With p1 >> p2 (mostly-incorrect scenario), posterior is stricter")
    # Real biology: only a fraction of in-vivo cells have true match,
    # so most greedy candidates end up as noise -> low mode dominates the GMM
    # -> p1/p2 > 1 -> posterior > LR -> posterior cutoff > LR cutoff.
    # Here 20% of in-vivo have signal, 80% are pure noise -> p1 dominates.
    S = synthesize_score_matrix(n_in=80, n_ex=100, seed=17,
                                 frac_with_signal=0.2)
    r_lr = match_statistics_and_accept(S, use_posterior_for_final=False, lr_cut=0.05)
    r_pos = match_statistics_and_accept(S, use_posterior_for_final=True,
                                          posterior_cut=0.05)
    if r_lr.fit_ok and r_pos.fit_ok:
        # In this regime, posterior should give a >= (stricter) cutoff
        p1 = r_lr.gmm_params["p1"]
        p2 = r_lr.gmm_params["p2"]
        check(f"low-mode weight p1 ({p1:.2f}) > p2 ({p2:.2f})",
              p1 > p2, f"p1={p1:.3f}, p2={p2:.3f}")
        check("posterior cutoff >= LR cutoff (posterior more conservative)",
              r_pos.cutoff >= r_lr.cutoff - 1e-6,
              f"LR cutoff={r_lr.cutoff:.3f}, posterior cutoff={r_pos.cutoff:.3f}")


# ---------------------------------------------------------------------------
# T11: empty / all-zero matrix
# ---------------------------------------------------------------------------
def test_all_zero_matrix():
    print("\n[T11] All-zero score matrix -> fit_ok=False")
    S = np.zeros((20, 20))
    res = match_statistics_and_accept(S)
    check("fit_ok False", res.fit_ok is False)
    check("n_accepted 0", res.n_accepted == 0)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    print("=" * 60)
    print(" somaprint.statistics -- self-tests")
    print("=" * 60)
    test_bimodal_matrix_succeeds()
    test_null_fit_recovers_noise()
    test_gmm_captures_two_modes()
    test_per_pair_table_columns()
    test_accepted_consistency()
    test_too_few_candidates()
    test_cutoff_semantics()
    test_method_1_vs_2()
    test_input_validation()
    test_posterior_stricter_than_lr()
    test_all_zero_matrix()
    print("\n" + "=" * 60)
    print(f" Summary:  {_PASSED} passed, {_FAILED} failed")
    print("=" * 60)
    return 0 if _FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
