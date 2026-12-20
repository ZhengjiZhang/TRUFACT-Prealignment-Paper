"""SomaPrint uses the first qualifying score as a one-sided cutoff."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from scipy.stats import norm

from somaprint import statistics
from somaprint.statistics import (
    MatchStatisticsResult,
    _accept_from_fitted_statistics,
    _find_cutoff_from_statistic,
)


def _fitted(scores, *, means=(10., 30.), sigmas=(10., 2.), method=1):
    scores = np.asarray(scores, dtype=float)
    log_ratio = (norm.logpdf(scores, means[0], sigmas[0])
                 - norm.logpdf(scores, means[1], sigmas[1]))
    return MatchStatisticsResult(
        fit_ok=True, method=method, n_candidates=len(scores),
        null_mu=means[0], null_sigma=sigmas[0],
        gmm_params=dict(mu1=means[0], sigma1=sigmas[0], p1=.5,
                        mu2=means[1], sigma2=sigmas[1], p2=.5),
        per_pair_table=pd.DataFrame({
            "id1": np.arange(len(scores)), "id2": np.arange(len(scores)) + 10,
            "score": scores, "LR": np.exp(log_ratio),
            "posterior": expit(log_ratio),
            "pvalue": norm.sf(scores, means[0], sigmas[0]),
            "accepted": False,
        }),
    )


@pytest.mark.parametrize("method", [1, 2])
@pytest.mark.parametrize("posterior", [False, True], ids=["lr", "posterior"])
def test_rebounding_statistic_keeps_all_scores_above_lower_cutoff(method, posterior):
    fitted = _fitted([25., 28., 30., 32., 36., 40., 95.], method=method)
    original = fitted.per_pair_table.copy(deep=True)
    result = _accept_from_fitted_statistics(
        fitted, use_posterior_for_final=posterior,
    )

    assert result.fit_ok
    assert 28. < result.cutoff < 29.
    np.testing.assert_array_equal(result.id_accepted_1, [2, 3, 4, 5, 6])
    np.testing.assert_array_equal(result.id_accepted_2, [12, 13, 14, 15, 16])
    assert result.n_accepted == 5
    # High-score tail values remain diagnostic; they do not veto acceptance.
    statistic = "posterior" if posterior else "LR"
    assert result.per_pair_table.loc[5, statistic] > .05
    assert result.per_pair_table.loc[5, "accepted"]
    # Final curation must not overwrite the last iteration's pair table.
    pd.testing.assert_frame_equal(fitted.per_pair_table, original)


@pytest.mark.parametrize("posterior", [False, True], ids=["lr", "posterior"])
def test_monotone_curve_preserves_single_crossing_cutoff(posterior):
    fitted = _fitted([20., 24., 30., 40.], sigmas=(5., 5.))
    result = _accept_from_fitted_statistics(
        fitted, use_posterior_for_final=posterior,
    )
    # Equal variances give log(LR) = 16 - 0.8 * score. Equal priors give
    # posterior = LR / (1 + LR); solve each crossing independently.
    ratio_threshold = .05 / .95 if posterior else .05
    crossing = (16. - np.log(ratio_threshold)) / .8
    assert result.fit_ok
    assert crossing < result.cutoff <= crossing + .001
    np.testing.assert_array_equal(result.id_accepted_1, [1, 2, 3])


@pytest.mark.parametrize("posterior", [False, True], ids=["lr", "posterior"])
def test_no_qualifying_cutoff_preserves_failure_status(posterior):
    fitted = _fitted([21., 24., 30., 40.], means=(20., 22.), sigmas=(10., 8.))
    result = _accept_from_fitted_statistics(
        fitted, use_posterior_for_final=posterior,
    )
    assert not result.fit_ok
    assert "no cutoff found" in result.error_message
    assert np.isnan(result.cutoff)
    assert result.n_accepted == 0


@pytest.mark.parametrize("values,expected", [
    ([.06, .04, .01, .049, .06], 1.),  # Two crossings: use the lower score.
    ([.01, .02, .04, .049, .06], 0.),  # Search starts inside the valid region.
    ([.06, .05, .04, .03, .02], 2.),  # Statistic comparison remains strict.
])
def test_first_qualifying_grid_position(values, expected):
    assert _find_cutoff_from_statistic(
        np.arange(len(values), dtype=float), np.asarray(values), .05,
    ) == expected


@pytest.mark.parametrize("posterior", [False, True], ids=["lr", "posterior"])
def test_score_equal_to_cutoff_is_not_accepted(posterior):
    fitted = _fitted([20., 30.], sigmas=(5., 5.))
    cutoff = _accept_from_fitted_statistics(
        fitted, use_posterior_for_final=posterior,
    ).cutoff
    boundary = _fitted([cutoff, cutoff + .01], sigmas=(5., 5.))
    result = _accept_from_fitted_statistics(
        boundary, use_posterior_for_final=posterior,
    )
    np.testing.assert_array_equal(result.per_pair_table["accepted"], [False, True])


@pytest.mark.parametrize("method", [1, 2])
@pytest.mark.parametrize("posterior", [False, True], ids=["lr", "posterior"])
def test_nearly_constant_scores_do_not_create_a_tail_cutoff(method, posterior):
    # Public-entry regression: ordinary PDFs underflow on the search grid.
    # The fitted distributions never meet the default 0.05 threshold.
    scores = np.ones((20, 20))
    scores[0, 1] = 0.
    result = statistics.match_statistics_and_accept(
        scores, method=method, use_posterior_for_final=posterior,
    )
    assert result.gmm_params is not None  # Fitting itself completed.
    assert not result.fit_ok
    assert result.error_message == "no cutoff found (statistic never below threshold)"
    assert np.isnan(result.cutoff)
    assert result.n_accepted == 0


@pytest.mark.parametrize("method", [1, 2])
@pytest.mark.parametrize("posterior", [False, True], ids=["lr", "posterior"])
def test_identical_narrow_gaussians_have_no_qualifying_tail(method, posterior):
    fitted = _fitted([1., 2., 40., 90.], means=(1., 1.),
                     sigmas=(.03, .03), method=method)
    fitted.gmm_params.update(p1=.2, p2=.8)
    # Identical densities give LR = 1 and posterior = 0.2 at EVERY score,
    # including scores where both ordinary PDFs have rounded down to zero.
    assert norm.pdf(40., 1., .03) == 0.
    result = _accept_from_fitted_statistics(
        fitted, use_posterior_for_final=posterior,
    )
    assert not result.fit_ok
    assert "no cutoff found" in result.error_message
    assert np.isnan(result.cutoff)


@pytest.mark.parametrize("method", [1, 2])
@pytest.mark.parametrize("posterior", [False, True], ids=["lr", "posterior"])
def test_pair_statistics_preserve_finite_ratios_when_both_pdfs_underflow(
    monkeypatch, method, posterior,
):
    # Fix fits to give independent closed-form answers; exercise matching,
    # public statistics, cutoff selection and the returned pair table.
    monkeypatch.setattr(statistics, "_fit_null_gaussian", lambda _: (-1., 1.))
    monkeypatch.setattr(statistics, "_fit_gmm_two_component",
                        lambda *args: (object(), None))
    monkeypatch.setattr(statistics, "_extract_gmm_params", lambda _: dict(
        mu1=0., sigma1=1., p1=.25, mu2=1., sigma2=1., p2=.75,
    ))
    result = statistics.match_statistics_and_accept(
        np.diag([3., 4., 40., 41.]), method=method,
        use_posterior_for_final=posterior,
    )
    assert result.fit_ok
    table = result.per_pair_table
    scores = table["score"].to_numpy()
    expected_lr = np.exp(-2. * scores if method == 1 else .5 - scores)
    expected_posterior = expit(.5 - scores + np.log(.25 / .75))
    np.testing.assert_allclose(table["LR"], expected_lr, rtol=1e-12, atol=0.)
    np.testing.assert_allclose(table["posterior"], expected_posterior,
                               rtol=1e-12, atol=0.)
    assert np.all(norm.pdf(scores[scores >= 40.], 1., 1.) == 0.)
    assert table.loc[table["score"] >= 40., "accepted"].all()


@pytest.mark.parametrize("method", [1, 2])
def test_pair_pvalues_preserve_representable_right_tails(monkeypatch, method):
    from math import erfc, sqrt
    import json

    monkeypatch.setattr(statistics, "_fit_null_gaussian", lambda _: (-1., 1.))
    monkeypatch.setattr(statistics, "_fit_gmm_two_component", lambda *args: (object(), None))
    monkeypatch.setattr(statistics, "_extract_gmm_params", lambda _: dict(
        mu1=0., sigma1=1., p1=.25, mu2=1., sigma2=1., p2=.75,
    ))
    result = statistics.match_statistics_and_accept(np.diag([4., 5., 12., 17.]), method=method)
    assert result.fit_ok
    table = result.per_pair_table
    mu = -1. if method == 1 else 0.
    expected = [.5 * erfc((s - mu) / sqrt(2.)) for s in table["score"]]
    assert np.all(1. - norm.cdf(table.loc[table["score"] >= 12., "score"], mu, 1.) == 0.)
    np.testing.assert_allclose(table["pvalue"], expected, rtol=1e-12, atol=0.)
    assert table["pvalue"].gt(0.).all()
    assert table["accepted"].all()
    exported = json.loads(json.dumps(table.to_dict(orient="list")))
    np.testing.assert_array_equal(exported["pvalue"], table["pvalue"])
