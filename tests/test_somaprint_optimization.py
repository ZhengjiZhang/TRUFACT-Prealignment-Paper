"""Performance refactor: preserve matching, scores, statistics and exported results.

The fixture's inputs, scores, fits and iteration decisions come from da88c6a.
Final acceptance incorporates the documented leftmost-cutoff correction;
LR/posterior diagnostics incorporate the stable log-probability calculation;
p-values use the direct right tail of the same saved null distributions.
The dense matching oracle intentionally follows the original mutation order.
"""
from dataclasses import fields
import json
from pathlib import Path
import pickle
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from somaprint import SomaprintOptions, run_somaprint
from somaprint import matching, scoring, statistics


def _dense_reference(matrix, positive_only=True):
    original = np.asarray(matrix, dtype=np.float64)
    work = original.copy()
    n, m = work.shape
    if m >= 2:
        columns = np.argsort(-original, axis=1)[:, 1]
        global_second = original[np.arange(n), columns]
    else:
        columns = np.full(n, -1)
        global_second = np.full(n, np.nan)
    output = [[] for _ in range(7)]
    for _ in range(min(n, m)):
        i, j = np.unravel_index(np.argmax(work), work.shape)
        top = work[i, j]
        if (positive_only and top <= 0) or (not positive_only and not np.isfinite(top)):
            break
        row = np.sort(work[i])[::-1]
        values = (i, j, row[0], row[1] if m >= 2 else np.nan,
                  row[2] if m >= 3 else np.nan, global_second[i], columns[i])
        for dest, value in zip(output, values):
            dest.append(value)
        work[i, :] = 0
        work[:, j] = 0
    return matching.MatchingResult(*[
        np.asarray(values, dtype=np.int64 if i in (0, 1, 6) else np.float64)
        for i, values in enumerate(output)
    ])


@pytest.mark.parametrize("shape", [(0, 4), (4, 0), (1, 1), (7, 1), (1, 7),
                                   (5, 7), (7, 5), (18, 129)])
@pytest.mark.parametrize("kind", ["continuous", "ties", "zeros", "signed", "nonfinite"])
@pytest.mark.parametrize("positive_only", [True, False])
def test_matching_matches_dense_reference(shape, kind, positive_only):
    rng = np.random.default_rng(91)
    matrix = rng.random(shape)
    if kind == "ties":
        matrix = rng.integers(0, 4, shape).astype(float)
    elif kind == "zeros":
        matrix[:] = 0
    elif kind == "signed":
        matrix -= .6
    elif kind == "nonfinite" and matrix.size:
        matrix.flat[0] = np.nan
        matrix.flat[-1] = np.inf
    before = matrix.copy()
    expected = _dense_reference(matrix, positive_only)
    actual = matching.greedy_one_to_one_match(matrix, positive_only=positive_only)
    for field in fields(expected):
        np.testing.assert_array_equal(getattr(actual, field.name), getattr(expected, field.name))
    np.testing.assert_array_equal(matrix, before)


@pytest.mark.parametrize("candidates", [None, 1, 13, 100])
def test_geometry_cache_preserves_both_round_scores(candidates):
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(23, 2)), rng.normal(size=(31, 2))
    geometry = scoring._ScoringGeometry(a, b, candidates, (2., 3.))
    first = dict(n_vec=6, n_vec_ex=8, p_sum=.66, sigma_px=2., num_comparisons=candidates)
    expected = scoring.compute_somaprint_round1(a, b, **first)
    actual = scoring.compute_somaprint_round1(a, b, **first, _geometry=geometry)
    for x, y in zip(actual, expected):
        np.testing.assert_array_equal(x, y)
    for anchors in (np.arange(12), np.arange(3, 20)):
        later = dict(n_vec=5, sigma_px=3., anchor_sigma_px=4., num_comparisons=candidates)
        expected = scoring.compute_somaprint_round2plus(a, b, anchors, anchors, **later)
        actual = scoring.compute_somaprint_round2plus(
            a, b, anchors, anchors, **later, _geometry=geometry,
        )
        for x, y in zip(actual, expected):
            np.testing.assert_array_equal(x, y)
    assert geometry.spatial_weight(2.) is geometry.spatial_weight(2.)


def _round1_full_greedy_reference(vec1, vec2, cand_idx, cand_cnt, n_sum, out_raw):
    """Original behavior: select every vector pair, then average only the prefix."""
    for i in range(len(vec1)):
        for c, j in enumerate(cand_idx[i, :cand_cnt[i]]):
            delta = vec1[i, :, None, :] - vec2[j, None, :, :]
            distances = np.sqrt(np.sum(delta * delta, axis=2))
            picked = []
            for _ in range(vec1.shape[1]):
                row, col = np.unravel_index(np.argmin(distances), distances.shape)
                picked.append(distances[row, col])
                distances[row, :] = np.inf
                distances[:, col] = np.inf
            out_raw[i, c] = 100. / (sum(picked[:n_sum]) / n_sum + 1.)


@pytest.mark.parametrize("n_vec,n_vec_ex", [(2, 2), (5, 8), (15, 15), (23, 28)])
@pytest.mark.parametrize("p_sum", [.01, .5, .66, 1.])
@pytest.mark.parametrize("candidates", [None, 3])
@pytest.mark.parametrize("ties", [False, True])
def test_round1_prefix_matches_full_greedy(n_vec, n_vec_ex, p_sum,
                                         candidates, ties, monkeypatch):
    rng = np.random.default_rng(619)
    a = rng.normal(size=(n_vec + 3, 2))
    b = rng.normal(size=(n_vec_ex + 4, 2))
    if ties:
        a, b = np.round(a), np.round(b)
    kwargs = dict(n_vec=n_vec, n_vec_ex=n_vec_ex, p_sum=p_sum,
                  sigma_px=2., num_comparisons=candidates)
    actual = scoring.compute_somaprint_round1(a, b, **kwargs)
    monkeypatch.setattr(scoring, "_round1_kernel", _round1_full_greedy_reference)
    expected = scoring.compute_somaprint_round1(a, b, **kwargs)
    for optimized, original in zip(actual, expected):
        np.testing.assert_allclose(optimized, original, rtol=1e-14, atol=1e-14)


@pytest.fixture(scope="module")
def baseline():
    return json.loads((Path(__file__).parent / "fixtures/somaprint_baseline.json").read_text())


def _export(result):
    exported = result.to_dict()
    exported.pop("total_runtime_sec")
    return exported


@pytest.mark.parametrize("case_index", [0, 1])
def test_full_run_matches_preoptimization_fixture(baseline, case_index, monkeypatch):
    case = baseline["cases"][case_index]
    a, b = np.asarray(baseline["A"]), np.asarray(baseline["B"])
    opts = SomaprintOptions(**case["options"])
    # These calls are expensive operations, not merely helper entry counts.
    fit_calls = 0
    original_fit = statistics.GaussianMixture.fit
    def counted_fit(self, *args, **kwargs):
        nonlocal fit_calls
        fit_calls += 1
        return original_fit(self, *args, **kwargs)
    monkeypatch.setattr(statistics.GaussianMixture, "fit", counted_fit)
    greedy = Mock(wraps=statistics.greedy_one_to_one_match)
    candidates = Mock(wraps=scoring._build_candidates)
    monkeypatch.setattr(statistics, "greedy_one_to_one_match", greedy)
    monkeypatch.setattr(scoring, "_build_candidates", candidates)

    light = run_somaprint(a, b, opts, retain_score_matrices=False)
    assert light.aborted_reason is None
    assert _export(light) == case["result"]
    assert fit_calls == greedy.call_count == light.n_iterations
    assert candidates.call_count == 1
    assert all(it.score_raw is None and it.score_weighted is None for it in light.iterations)
    full = run_somaprint(a, b, opts)  # retain matrices by default for existing callers
    assert _export(full) == case["result"]
    assert candidates.call_count == 2  # each run owns its own geometry
    assert all(it.score_raw.shape == (len(a), len(b)) for it in full.iterations)
    assert len(pickle.dumps(light)) < len(pickle.dumps(full)) / 4

    last = full.last_iteration()
    before = last.per_pair_table.copy(deep=True)
    # Final curation must equal the old public entry point's independent rerun.
    final = statistics.match_statistics_and_accept(
        last.score_weighted, method=opts.method, lr_cut=opts.lr_rest,
        lambda_reg=opts.lambda_reg, gmm_filter=opts.gmm_filter,
        use_posterior_for_final=True, posterior_cut=opts.posterior_cut_final,
    )
    np.testing.assert_array_equal(full.final_id1, final.id_accepted_1)
    np.testing.assert_array_equal(full.final_id2, final.id_accepted_2)
    pd.testing.assert_frame_equal(full.final_stats_table, final.per_pair_table, check_exact=True)
    pd.testing.assert_frame_equal(last.per_pair_table, before, check_exact=True)


def test_pipeline_evidence_uses_lightweight_results(baseline):
    from trufact_alignment.decision import evidence, SomaPrintParams
    from trufact_alignment.verify_select import AlignParams, SimilarityTransform
    a, b = np.asarray(baseline["A"]), np.asarray(baseline["B"])
    ev = evidence(a, b, SimilarityTransform(1., np.eye(2), np.zeros(2)),
                  AlignParams(scale_prior=1., scale_band_abs=.2, inlier_radius=3.),
                  sp=SomaPrintParams(nitermax=3), n_null=0)
    assert ev.sp_status == "done"
    assert ev.sp_result.iterations
    assert all(it.score_raw is None and it.score_weighted is None
               for it in ev.sp_result.iterations)
    assert ev.sp_result.final_stats_table is not None
