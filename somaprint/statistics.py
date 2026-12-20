# -*- coding: utf-8 -*-
"""
somaprint.statistics
====================

Statistical judgment on SomaPrint score matrices.

Ports the Step 2-4 logic of MATLAB ``Somaprint_ComputeMatchStatistics.m``:

1. Do greedy one-to-one matching → ``best`` and ``secondbest`` scores.
2. Fit a Gaussian to ``secondbest`` → **H₀ (null) distribution**.
3. Fit a 2-component Gaussian Mixture to ``best`` → separates the mixture
   of correct + incorrect matches.
4. Compute three statistical judgments for every candidate pair:

   * ``p-value``  — probability that H₀ produces a score at least as high
   * ``LR``       — likelihood ratio ``pdf_H0(x) / pdf_H1(x)``
                    (smaller = pair is more likely correct)
   * ``posterior``— Bayesian ``P(H₀ | x)`` (smaller = more likely correct)

5. Use the first score on the ascending search grid where the chosen
   statistic falls below its threshold as ``cutoff``. Accept every candidate
   pair whose score exceeds it, even if LR / posterior rises again later.

The output is bundled into :class:`MatchStatisticsResult`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Callable

import numpy as np
from scipy import stats
import pandas as pd

# sklearn is a hard dependency for the GMM fit.  Failing to import → clear
# error at module load, not a mysterious NameError deep inside the algorithm.
from sklearn.mixture import GaussianMixture

from .matching import greedy_one_to_one_match, MatchingResult
from ._scores import CandidateScores


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class MatchStatisticsResult:
    """
    Complete output of :func:`match_statistics_and_accept`.

    Attributes
    ----------
    id_accepted_1, id_accepted_2 : ndarray[int64]
        Row/column indices of accepted matches.  Length == n_accepted.
    cutoff : float
        Score threshold used to accept pairs.  Pairs with
        ``score > cutoff`` were accepted.
    per_pair_table : pd.DataFrame
        One row per candidate match (from greedy).  Columns::

            id1        int64
            id2        int64
            score      float64
            posterior  float64
            LR         float64
            pvalue     float64
            accepted   bool

        ``accepted[k]`` is True iff ``score[k] > cutoff``. LR and posterior
        remain raw diagnostics: an accepted high-score pair can exceed their
        thresholds when the fitted statistic rebounds in the right tail.
        LR can be 0 or inf when the true ratio exceeds float64's range;
        cutoff selection uses log statistics without this conversion.
    null_mu, null_sigma : float
        Fitted parameters of the H₀ Gaussian (fit to secondbest scores).
    gmm_params : dict
        Parameters of the 2-component GMM fit to best scores.  Sorted so
        that mu1 < mu2::

            {"mu1", "sigma1", "p1",   # low mode = "incorrect" match cluster
             "mu2", "sigma2", "p2"}   # high mode = "correct" match cluster
    method : int
        Which null was used to compute LR/posterior (1 or 2).
    lr_cut : float
        LR threshold used to determine cutoff.
    n_accepted : int
        Number of pairs accepted.
    n_candidates : int
        Number of one-to-one candidate pairs from greedy matching.
    fit_ok : bool
        True if the GMM fit succeeded.  False → cutoff and posterior
        columns are NaN, but pvalue and (rough) LR still available from
        the null fit alone.
    error_message : str, optional
        Human-readable explanation when ``fit_ok`` is False.
    """
    id_accepted_1: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.int64)
    )
    id_accepted_2: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.int64)
    )
    cutoff: float = float("nan")
    per_pair_table: Optional[pd.DataFrame] = None
    null_mu: float = float("nan")
    null_sigma: float = float("nan")
    gmm_params: Optional[dict] = None
    method: int = 1
    lr_cut: float = 0.05
    n_accepted: int = 0
    n_candidates: int = 0
    fit_ok: bool = False
    error_message: Optional[str] = None


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _fit_null_gaussian(secondbest: np.ndarray) -> tuple[float, float]:
    """
    Fit a Normal distribution to secondbest scores via method of moments
    (identical to MATLAB ``fitdist(x, 'normal')`` for well-behaved data).

    Returns
    -------
    mu, sigma : float
        Mean and (biased-corrected) standard deviation.
    """
    x = np.asarray(secondbest, dtype=np.float64)
    x = x[np.isfinite(x)]  # drop NaN / Inf
    if len(x) < 2:
        return float("nan"), float("nan")
    mu = float(np.mean(x))
    sigma = float(np.std(x, ddof=1))  # sample std (n-1), like MATLAB
    if sigma <= 0:
        sigma = 1e-9
    return mu, sigma


def _build_gmm_seed(
    best_scores: np.ndarray,
    secondbest_scores: np.ndarray,
    null_mu: float,
    null_sigma: float,
) -> dict:
    """
    Build the seeded initialization for the 2-component GMM, mirroring
    MATLAB's ``S`` struct construction.

    Rule:
      * Low mode  = mean(secondbest), var(secondbest)
      * High mode = mean of scores > (null_mu + 3·null_sigma), if ≥ 2 exist;
                    otherwise max(score) with variance = var(secondbest) / 2
      * p_high = fraction of scores > (null_mu + 3·null_sigma), or 1/N min.
    """
    best = np.asarray(best_scores, dtype=np.float64)
    second = np.asarray(secondbest_scores, dtype=np.float64)
    second = second[np.isfinite(second)]

    high_thresh = null_mu + 3.0 * null_sigma
    high_scores = best[best > high_thresh]

    low_mu = float(np.mean(second)) if len(second) else 0.0
    low_var = max(float(np.var(second, ddof=1)) if len(second) > 1 else 1.0, 1e-9)

    if len(high_scores) >= 2:
        high_mu = float(np.mean(high_scores))
        high_var = max(float(np.var(high_scores, ddof=1)), 1e-9)
        p_high = float(len(high_scores)) / max(len(best), 1)
    else:
        high_mu = float(np.max(best)) if len(best) else low_mu + 1.0
        high_var = max(low_var / 2.0, 1e-9)
        p_high = 1.0 / max(len(best), 1)

    p_high = max(min(p_high, 1.0 - 1e-6), 1e-6)  # keep in (0, 1)
    return dict(
        low_mu=low_mu, low_var=low_var,
        high_mu=high_mu, high_var=high_var,
        p_low=1.0 - p_high, p_high=p_high,
    )


def _fit_gmm_two_component(
    best_scores: np.ndarray,
    seed: dict,
    lambda_reg: float,
    gmm_filter: float,
    score_matrix_for_filter: np.ndarray | CandidateScores | None = None,
) -> tuple[Optional[GaussianMixture], Optional[str]]:
    """
    Fit a 2-component full-covariance Gaussian mixture to best_scores,
    seeded from :func:`_build_gmm_seed`.

    Parameters
    ----------
    best_scores : ndarray
    seed : dict
        Output of :func:`_build_gmm_seed`.
    lambda_reg : float
        sklearn's ``reg_covar``.
    gmm_filter : float
        Score pre-filter (MATLAB: if >= 0, only scores above
        ``mean(matrix) + gmm_filter · std(matrix)`` are used).  Set < 0 to
        disable.
    score_matrix_for_filter : optional
        Dense or candidate-indexed scores, used only for the filter threshold.
        Implicit zeros count towards the full-matrix mean and standard deviation.

    Returns
    -------
    (gmm, error) — one is None:
        gmm is a fitted :class:`GaussianMixture` on success,
        or None on failure (with ``error`` describing why).
    """
    scores = np.asarray(best_scores, dtype=np.float64)
    scores = scores[np.isfinite(scores)]

    if gmm_filter >= 0 and score_matrix_for_filter is not None:
        if isinstance(score_matrix_for_filter, CandidateScores):
            mean, std = score_matrix_for_filter.finite_mean_std()
        else:
            flat = score_matrix_for_filter.ravel()
            flat = flat[np.isfinite(flat)]
            mean, std = (np.mean(flat), np.std(flat)) if len(flat) else (np.nan, np.nan)
        if not np.isnan(mean):
            thresh = float(mean + gmm_filter * std)
            if (isinstance(score_matrix_for_filter, CandidateScores)
                    and np.any(np.isclose(scores, thresh, rtol=1e-12, atol=0.))):
                # Sparse reductions change floating-point summation order.
                # At the strict > boundary, reproduce the original reduction
                # before deciding which samples enter the GMM. This tolerance
                # triggers recomputation only; it never relaxes acceptance.
                flat = score_matrix_for_filter.to_dense().ravel()
                flat = flat[np.isfinite(flat)]
                thresh = float(np.mean(flat) + gmm_filter * np.std(flat))
            scores = scores[scores > thresh]

    if len(scores) < 4:
        return None, f"too few samples to fit GMM ({len(scores)} < 4)"

    means_init = np.array([[seed["low_mu"]], [seed["high_mu"]]])
    precisions_init = 1.0 / np.array([[[seed["low_var"]]],
                                       [[seed["high_var"]]]])
    weights_init = np.array([seed["p_low"], seed["p_high"]])

    try:
        gmm = GaussianMixture(
            n_components=2,
            covariance_type="full",
            reg_covar=lambda_reg,
            n_init=1,
            means_init=means_init,
            precisions_init=precisions_init,
            weights_init=weights_init,
            max_iter=200,
            random_state=0,
        )
        gmm.fit(scores.reshape(-1, 1))
    except Exception as e:  # noqa: BLE001
        return None, f"GMM fit failed: {e}"

    return gmm, None


def _extract_gmm_params(gmm: GaussianMixture) -> dict:
    """
    Extract sorted low/high mode parameters from a fitted GMM.

    Returns dict with keys mu1, sigma1, p1, mu2, sigma2, p2
    where subscript 1 = low mode, 2 = high mode (mu1 < mu2).
    """
    means = gmm.means_.flatten()             # shape (2,)
    covs = gmm.covariances_.flatten()        # shape (2,) for 1D full-cov
    weights = gmm.weights_.flatten()
    order = np.argsort(means)
    return dict(
        mu1=float(means[order[0]]),
        sigma1=float(np.sqrt(covs[order[0]])),
        p1=float(weights[order[0]]),
        mu2=float(means[order[1]]),
        sigma2=float(np.sqrt(covs[order[1]])),
        p2=float(weights[order[1]]),
    )


def _make_log_statistic_functions(
    null_mu: float, null_sigma: float,
    gmm_params: dict, method: int,
) -> tuple[Callable, Callable, Callable, float]:
    """
    Build log-LR / log-posterior / null right-tail callables and the search anchor.

    Returns:
        log_LR, log_posterior, H0_sf, mu_H0

    Density ratios must be evaluated in log space: ordinary PDFs may both
    underflow to zero, and flooring a denominator can invent a low ratio
    (and hence a qualifying cutoff) where none exists.

    Note on posterior consistency
    -----------------------------
    LR / p-value can use *any* null (2nd-best Gaussian OR GMM low mode),
    controlled by ``method``:
      * method=1: H₀ = fitted Gaussian to 2nd-best scores  (MATLAB default)
      * method=2: H₀ = GMM low mode
    But the **posterior** ``P(H₀|x) = p₁·pdf_H₀(x) / pdf_mixture(x)`` only
    stays in [0, 1] when the pdf_H₀ in the numerator and pdf_mixture in the
    denominator come from the same decomposition — i.e., pdf_H₀ **must** be
    the GMM low mode.  So for posterior we always use ``gmm_low_logpdf``,
    regardless of method.  This matches MATLAB's behavior (posterior is
    only computed there when method=2, i.e., when the null already IS the
    GMM low mode).
    """
    mu1, sigma1 = gmm_params["mu1"], gmm_params["sigma1"]
    mu2, sigma2 = gmm_params["mu2"], gmm_params["sigma2"]

    H1_logpdf = lambda x: stats.norm.logpdf(x, loc=mu2, scale=sigma2)        # noqa: E731
    gmm_low_logpdf = lambda x: stats.norm.logpdf(x, loc=mu1, scale=sigma1)   # noqa: E731

    if method == 1:
        mu_H0 = null_mu
        H0_logpdf = lambda x: stats.norm.logpdf(x, loc=null_mu, scale=null_sigma)  # noqa: E731
        H0_sf = lambda x: stats.norm.sf(x, loc=null_mu, scale=null_sigma)  # noqa: E731
    elif method == 2:
        mu_H0 = mu1
        H0_logpdf = gmm_low_logpdf
        H0_sf = lambda x: stats.norm.sf(x, loc=mu1, scale=sigma1)          # noqa: E731
    else:
        raise ValueError(f"method must be 1 or 2 (got {method})")

    def log_LR(x):
        return H0_logpdf(x) - H1_logpdf(x)

    log_prior_odds = np.log(gmm_params["p2"]) - np.log(gmm_params["p1"])

    def log_posterior(x):
        # log(P(low | x)) = -log(1 + weighted_high / weighted_low).
        # Subtract log densities before adding the prior odds so identical
        # far-tail densities still give the component's prior probability.
        log_odds = (H1_logpdf(x) - gmm_low_logpdf(x)) + log_prior_odds
        return -np.logaddexp(0., log_odds)

    return log_LR, log_posterior, H0_sf, mu_H0


def _find_cutoff_from_statistic(
    x_range: np.ndarray,
    statistic_values: np.ndarray,
    threshold: float,
) -> float:
    """
    Find the first x on the ascending grid with statistic_values(x) < threshold.

    This selects the lower crossing even if LR / posterior rises again at
    high scores. The caller accepts all scores above this cutoff, rather
    than applying the statistic threshold separately to each pair.

    Returns NaN if the statistic never drops below the threshold.
    """
    valid = statistic_values < threshold
    if not np.any(valid):
        return float("nan")
    # Picking the statistic closest to the threshold can select the upper
    # crossing of a U-shaped curve. Pick the first qualifying score instead.
    return float(x_range[np.argmax(valid)])


# ---------------------------------------------------------------------------
# Public: top-level judgment pipeline
# ---------------------------------------------------------------------------

def match_statistics_and_accept(
    score_matrix: np.ndarray | CandidateScores,
    lr_cut: float = 0.05,
    method: int = 1,
    lambda_reg: float = 0.001,
    gmm_filter: float = 0.0,
    use_posterior_for_final: bool = False,
    posterior_cut: float = 0.05,
    x_range_max: float = 100.0,
    x_range_step: float = 0.001,
) -> MatchStatisticsResult:
    """
    Full statistical pipeline: match → fit → judge → accept.

    Parameters
    ----------
    score_matrix : ndarray, shape (N_in, N_ex)
        SomaPrint weighted score matrix from :mod:`somaprint.scoring`.
    lr_cut : float
        LR threshold used to locate the leftmost score cutoff. Acceptance
        is then score > cutoff, including scores beyond a later LR rebound.
        Ignored if ``use_posterior_for_final`` is True.
    method : int, 1 or 2
        Choice of H₀ null distribution.
    lambda_reg : float
        GMM regularization strength (``reg_covar``).
    gmm_filter : float
        Score pre-filter for GMM fitting.  See :func:`_fit_gmm_two_component`.
    use_posterior_for_final : bool
        If True, use posterior probability instead of LR to locate the
        leftmost score cutoff. It can be higher or lower than the LR cutoff.
    posterior_cut : float
        Threshold when ``use_posterior_for_final`` is True.
    x_range_max, x_range_step : float
        Grid resolution for the cutoff search.

    Returns
    -------
    MatchStatisticsResult
    """
    if score_matrix.ndim != 2:
        raise ValueError(
            f"score_matrix must be 2D, got shape {score_matrix.shape}"
        )
    if method not in (1, 2):
        raise ValueError(f"method must be 1 or 2 (got {method})")

    # --- Step 1: Greedy one-to-one matching -------------------------------
    match = greedy_one_to_one_match(score_matrix)
    n_cand = match.n_matches

    if n_cand < 4:
        # Not enough candidates to do meaningful statistics
        return MatchStatisticsResult(
            method=method, lr_cut=lr_cut,
            n_candidates=n_cand,
            fit_ok=False,
            error_message=f"too few candidates ({n_cand} < 4)",
        )

    best = match.best_scores
    second = match.secondbest_scores

    # --- Step 2: Fit H₀ Gaussian to 2nd-best --------------------------------
    null_mu, null_sigma = _fit_null_gaussian(second)
    if not np.isfinite(null_mu) or not np.isfinite(null_sigma):
        return MatchStatisticsResult(
            method=method, lr_cut=lr_cut,
            n_candidates=n_cand,
            fit_ok=False,
            error_message="could not fit null Gaussian (bad 2nd-best data)",
        )

    # --- Step 3: Fit 2-component GMM to best -------------------------------
    seed = _build_gmm_seed(best, second, null_mu, null_sigma)
    gmm, gmm_err = _fit_gmm_two_component(
        best, seed, lambda_reg, gmm_filter, score_matrix,
    )
    if gmm is None:
        return MatchStatisticsResult(
            null_mu=null_mu, null_sigma=null_sigma,
            method=method, lr_cut=lr_cut,
            n_candidates=n_cand,
            fit_ok=False,
            error_message=gmm_err,
        )
    gmm_params = _extract_gmm_params(gmm)

    # --- Step 4: Build stable log statistics ------------------------------
    log_LR, log_posterior, H0_sf, _ = _make_log_statistic_functions(
        null_mu, null_sigma, gmm_params, method,
    )

    # --- Step 5: Compute per-pair statistics -------------------------------
    # LR and p-value follow the user-selected null (via `method`).
    # Posterior ALWAYS uses the GMM low mode as its null so it stays in
    # [0, 1] (see _make_log_statistic_functions docstring for why).
    scores = best
    # Direct right tails preserve representable small probabilities lost by 1 - CDF.
    pvalues = H0_sf(scores)
    # Ordinary-scale diagnostics can reach 0 / inf outside float64 range;
    # cutoff decisions below always compare the unexponentiated log values.
    with np.errstate(over="ignore", under="ignore"):
        LRs = np.exp(log_LR(scores))
        posteriors = np.exp(log_posterior(scores))

    fitted = MatchStatisticsResult(
        per_pair_table=pd.DataFrame({
            "id1": match.id_cell1, "id2": match.id_cell2, "score": scores,
            "posterior": posteriors, "LR": LRs, "pvalue": pvalues,
        }),
        null_mu=null_mu, null_sigma=null_sigma, gmm_params=gmm_params,
        method=method, lr_cut=lr_cut, n_candidates=n_cand, fit_ok=True,
    )
    return _accept_from_fitted_statistics(
        fitted, lr_cut=lr_cut, use_posterior_for_final=use_posterior_for_final,
        posterior_cut=posterior_cut, x_range_max=x_range_max, x_range_step=x_range_step,
    )


def _accept_from_fitted_statistics(
    fitted: MatchStatisticsResult,
    *,
    lr_cut: float = 0.05,
    use_posterior_for_final: bool = False,
    posterior_cut: float = 0.05,
    x_range_max: float = 100.0,
    x_range_step: float = 0.001,
) -> MatchStatisticsResult:
    """Apply a cutoff to an existing successful fit, without matching/refitting.

    The iterative final pass reuses the last LR result here. Its table and
    parameters describe the same score matrix, independently of which cutoff
    was used to mark accepted pairs. Copy the table so final curation cannot
    change the last iteration's LR acceptance mask.
    """
    null_mu, null_sigma = fitted.null_mu, fitted.null_sigma
    gmm_params, method = fitted.gmm_params, fitted.method
    n_cand = fitted.n_candidates
    log_LR, log_posterior, _, mu_H0 = _make_log_statistic_functions(
        null_mu, null_sigma, gmm_params, method,
    )

    # --- Find cutoff (same grid and boundary rule for both callers) --------
    # Walk x_range in the right tail of the null
    x_range = np.arange(mu_H0, x_range_max, x_range_step)
    if x_range.size == 0:
        return MatchStatisticsResult(
            null_mu=null_mu, null_sigma=null_sigma,
            gmm_params=gmm_params,
            method=method, lr_cut=lr_cut,
            n_candidates=n_cand, fit_ok=False,
            error_message="x_range empty (mu_H0 > x_range_max)",
        )

    statistic, threshold = ((log_posterior, posterior_cut) if use_posterior_for_final
                            else (log_LR, lr_cut))
    # log is monotone: this preserves both the strict comparison and the
    # leftmost-cutoff rule, without constructing tiny density ratios.
    with np.errstate(divide="ignore", invalid="ignore"):
        log_threshold = np.log(threshold)
    # Most crossings are near the start. Slice the *same* arange (restarting
    # it changes rounding), and stop only once the leftmost crossing is known.
    # A late or absent crossing still checks every point, even on a U curve.
    block = 8192
    for start in range(0, len(x_range), block):
        grid = x_range[start:start + block]
        cutoff = _find_cutoff_from_statistic(grid, statistic(grid), log_threshold)
        if np.isfinite(cutoff):
            break

    if not np.isfinite(cutoff):
        return MatchStatisticsResult(
            null_mu=null_mu, null_sigma=null_sigma,
            gmm_params=gmm_params,
            method=method, lr_cut=lr_cut,
            n_candidates=n_cand,
            fit_ok=False,
            error_message="no cutoff found (statistic never below threshold)",
        )

    # --- Step 7: Build per-pair table and accept ---------------------------
    table = fitted.per_pair_table.copy()
    accepted_mask = table["score"].to_numpy() > cutoff
    table["accepted"] = accepted_mask

    return MatchStatisticsResult(
        id_accepted_1=table["id1"].to_numpy()[accepted_mask],
        id_accepted_2=table["id2"].to_numpy()[accepted_mask],
        cutoff=cutoff,
        per_pair_table=table,
        null_mu=null_mu,
        null_sigma=null_sigma,
        gmm_params=gmm_params,
        method=method,
        lr_cut=lr_cut,
        n_accepted=int(accepted_mask.sum()),
        n_candidates=n_cand,
        fit_ok=True,
    )
