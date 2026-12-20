"""Candidate storage must preserve dense scores, matching and statistical decisions."""
from dataclasses import fields
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from somaprint import SomaprintOptions, run_somaprint
from somaprint._scores import CandidateScores
from somaprint import matching, scoring, statistics


def _candidates(n, m, k, kind="continuous"):
    rng = np.random.default_rng(620)
    k = min(k, m)
    columns = np.asarray([rng.permutation(m)[:k] for _ in range(n)],
                         dtype=np.int64).reshape(n, k)
    values = rng.uniform(0, 100, (n, k))
    if kind == "ties":
        values = rng.choice([0., 0., 1e-300, 1., 2., 2.], (n, k))
    elif kind == "zeros":
        values[:] = 0.
    elif kind == "signed":
        values -= 60.
    elif kind == "nonfinite" and values.size:
        values.flat[0], values.flat[-1] = np.nan, np.inf
    return CandidateScores(columns, values, (n, m))


@pytest.mark.parametrize("shape", [(0, 9), (5, 0), (1, 1), (5, 2), (5, 31), (31, 5)])
@pytest.mark.parametrize("k", [1, 3, 40])
@pytest.mark.parametrize("kind", ["continuous", "ties", "zeros", "signed", "nonfinite"])
@pytest.mark.parametrize("positive_only", [True, False])
def test_sparse_matching_equals_dense(shape, k, kind, positive_only):
    scores = _candidates(*shape, k, kind)
    before_values, before_columns = scores.values.copy(), scores.columns.copy()
    expected = matching.greedy_one_to_one_match(scores.to_dense(), positive_only)
    actual = matching.greedy_one_to_one_match(scores, positive_only)
    for field in fields(expected):
        np.testing.assert_array_equal(getattr(actual, field.name), getattr(expected, field.name))
    np.testing.assert_array_equal(scores.values, before_values)
    np.testing.assert_array_equal(scores.columns, before_columns)


@pytest.mark.parametrize("k", [0, 1, 3, 31])
@pytest.mark.parametrize("kind", ["continuous", "ties", "zeros", "nonfinite"])
def test_full_matrix_moments_include_implicit_zeros(k, kind):
    scores = _candidates(17, 31, k, kind)
    dense = scores.to_dense()
    finite = dense[np.isfinite(dense)]
    np.testing.assert_allclose(scores.finite_mean_std(), (finite.mean(), finite.std()),
                               rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("k", [1, 9, 100])
@pytest.mark.parametrize("p_sum", [.5, 1.])
def test_compact_scoring_and_public_dense_outputs(k, p_sum):
    rng = np.random.default_rng(97)
    a, b = rng.normal(size=(23, 2)), rng.normal(size=(31, 2))
    geometry = scoring._ScoringGeometry(a, b, k, (2., 3.))
    first = dict(n_vec=6, n_vec_ex=8, p_sum=p_sum, sigma_px=2., num_comparisons=k)
    dense = scoring.compute_somaprint_round1(a, b, **first)
    compact = scoring.compute_somaprint_round1(a, b, **first, _compact=True, _geometry=geometry)
    for expected, actual in zip(dense, compact):
        assert actual.values.shape == (23, min(k, 31))
        np.testing.assert_array_equal(actual.to_dense(), expected)
    anchors = np.arange(12)
    later = dict(n_vec=7, p_sum=p_sum, sigma_px=3., anchor_sigma_px=4., num_comparisons=k)
    dense = scoring.compute_somaprint_round2plus(a, b, anchors, anchors, **later)
    compact = scoring.compute_somaprint_round2plus(
        a, b, anchors, anchors, **later, _compact=True, _geometry=geometry)
    for expected, actual in zip(dense, compact):
        np.testing.assert_array_equal(actual.to_dense(), expected)
    assert geometry.spatial_weight(2.).shape == (23, min(k, 31))
    assert geometry.spatial_weight(3.).shape == (23, min(k, 31))


@pytest.mark.parametrize("method", [1, 2])
@pytest.mark.parametrize("gmm_filter", [-1., 0., 1., 100.])
def test_sparse_statistics_equal_dense(method, gmm_filter):
    scores = _candidates(80, 300, 10)
    kwargs = dict(method=method, gmm_filter=gmm_filter)
    dense = statistics.match_statistics_and_accept(scores.to_dense(), **kwargs)
    compact = statistics.match_statistics_and_accept(scores, **kwargs)
    for field in fields(dense):
        expected, actual = getattr(dense, field.name), getattr(compact, field.name)
        if isinstance(expected, pd.DataFrame):
            pd.testing.assert_frame_equal(actual, expected, check_exact=True)
        elif isinstance(expected, np.ndarray):
            np.testing.assert_array_equal(actual, expected)
        elif isinstance(expected, float) and np.isnan(expected):
            assert np.isnan(actual)
        else:
            assert actual == expected


def test_typical_lightweight_run_never_materializes_full_score_matrix(monkeypatch):
    fixture = json.loads((Path(__file__).parent / "fixtures/somaprint_baseline.json").read_text())
    def forbid_dense(self):
        pytest.fail("Lightweight scoring/statistics must not materialize a full score matrix")
    monkeypatch.setattr(CandidateScores, "to_dense", forbid_dense)
    for case in fixture["cases"]:
        result = run_somaprint(np.asarray(fixture["A"]), np.asarray(fixture["B"]),
                               SomaprintOptions(**case["options"]), retain_score_matrices=False)
        exported = result.to_dict()
        exported.pop("total_runtime_sec")
        assert exported == case["result"]


def test_gmm_prefilter_preserves_strict_boundary(monkeypatch):
    # A real rounding-order counterexample: sparse moments can put a score
    # one ULP above a threshold that equals it under the old dense reduction.
    rng = np.random.default_rng(74)
    for _ in range(4):
        columns = np.stack([rng.permutation(31)[:7] for _ in range(17)])
        compact = CandidateScores(columns, rng.random((17, 7)) * 100., (17, 31))
    dense = compact.to_dense()
    best = matching.greedy_one_to_one_match(dense).best_scores
    seed = dict(low_mu=1., high_mu=80., low_var=1., high_var=1., p_low=.5, p_high=.5)
    captured = []
    def fit(self, samples):
        captured.append(samples.copy())
        return self
    monkeypatch.setattr(statistics.GaussianMixture, "fit", fit)
    # Also test either side of the equality, not just the equality itself.
    for score in best:
        factor = (score - dense.mean()) / dense.std()
        if factor < 0:
            continue
        for value in [np.nextafter(factor, -np.inf), factor, np.nextafter(factor, np.inf)]:
            captured.clear()
            _, old_error = statistics._fit_gmm_two_component(best, seed, .001, value, dense)
            old_samples = captured[0] if captured else None
            captured.clear()
            _, new_error = statistics._fit_gmm_two_component(best, seed, .001, value, compact)
            assert old_error == new_error
            if old_samples is not None:
                np.testing.assert_array_equal(captured[0], old_samples)


@pytest.mark.parametrize("n,m", [(0, 5), (5, 0)])
def test_empty_compact_scores(n, m):
    for value in scoring.compute_somaprint_round1(np.zeros((n, 2)), np.zeros((m, 2)),
                                                 _compact=True):
        assert value.shape == (n, m)
        np.testing.assert_array_equal(value.to_dense(), np.zeros((n, m)))
