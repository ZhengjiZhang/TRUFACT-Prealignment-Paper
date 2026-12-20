# -*- coding: utf-8 -*-
"""Issue 2: one candidate generator + njit inlier counting, identical to the cKDTree code.

* count_inliers vs reference -- the pre-refactor expression
      np.unique(j2[d2 < radius]).size,  d2, j2 = cKDTree(B).query(TA, k=1)
  on real candidates (subsampled and all-points), integer-exact.
* generate_candidates is deterministic and reusing precomputed B triangles (tri_b) changes
  nothing.
* grid edge cases: queries outside the B bounding box, radius larger than the cloud,
  duplicated B points.
"""
from __future__ import annotations
import numpy as np
import pytest
from scipy.spatial import cKDTree

from trufact_alignment import asterism
from _synth import make_pair, mirror, FIXTURE_SPECS
from make_golden import GUI, PRIOR_ERR, band_for


def _ref_counts(cand, Asub, B, radius):
    tree = cKDTree(B)
    out = np.empty(len(cand["s"]), np.int64)
    for c in range(len(cand["s"])):
        TA = cand["s"][c] * (Asub @ cand["R"][c].T) + cand["t"][c]
        d2, j2 = tree.query(TA, k=1)
        out[c] = np.unique(j2[d2 < radius]).size
    return out


def _cands(synthetic_pairs, seed, max_hyp=1500):
    A = synthetic_pairs[f"A{seed}"]; B = synthetic_pairs[f"B{seed}"]
    A_src = mirror(A) if bool(synthetic_pairs[f"flip{seed}"]) else A
    prior = float(synthetic_pairs[f"s{seed}"]) * (1.0 + PRIOR_ERR)
    cand, meta = asterism.generate_candidates(
        A_src, B, prior, band_for(prior), k=GUI["k"], k_b=GUI["k_b"], n_neighbors=GUI["n_neighbors"],
        code_tol=GUI["code_tol"], max_hypotheses=max_hyp, seed=GUI["seed"])
    return A_src, B, cand, meta


@pytest.mark.parametrize("seed", [0, 1])
def test_count_inliers_matches_ckdtree_reference(synthetic_pairs, seed):
    A, B, cand, _ = _cands(synthetic_pairs, seed)
    radius = GUI["inlier_thr"]
    # every in-vivo point (Issue 7c: no subsample)
    got_all = asterism.count_inliers(cand, A, B, radius)
    assert np.array_equal(got_all, _ref_counts(cand, A, B, radius))
    assert got_all.max() <= min(len(A), len(B))
    # a different radius exercises other grid geometry
    got_r = asterism.count_inliers(cand, A, B, 4.5)
    assert np.array_equal(got_r, _ref_counts(cand, A, B, 4.5))


def test_generate_candidates_is_deterministic_and_tri_b_reusable(synthetic_pairs):
    seed = FIXTURE_SPECS[0][0]
    A, B, cand, meta = _cands(synthetic_pairs, seed)
    A2, B2, cand2, meta2 = _cands(synthetic_pairs, seed)
    for key in cand:
        assert np.array_equal(cand[key], cand2[key]), key
    assert meta == meta2
    prior = float(synthetic_pairs[f"s{seed}"]) * (1.0 + PRIOR_ERR)
    tri_b = asterism.build_triangles(B, GUI["k_b"], None, 0.08, 0.12, seed=GUI["seed"] + 1)
    cand3, meta3 = asterism.generate_candidates(
        A, B, prior, band_for(prior), k=GUI["k"], k_b=GUI["k_b"], n_neighbors=GUI["n_neighbors"],
        code_tol=GUI["code_tol"], max_hypotheses=1500, seed=GUI["seed"], tri_b=tri_b)
    for key in cand:
        assert np.array_equal(cand[key], cand3[key]), key
    assert meta3 == meta
    # shape-distance order, scale gate respected
    assert np.all(np.diff(cand["dv"]) >= 0)
    lo, hi = prior - band_for(prior), prior + band_for(prior)
    assert np.all((cand["s"] >= lo) & (cand["s"] <= hi))
    assert meta["n_verified"] == len(cand["s"]) <= meta["n_candidates"]


def test_topk_equals_generate_plus_count(synthetic_pairs):
    seed = FIXTURE_SPECS[0][0]
    A, B, cand, meta = _cands(synthetic_pairs, seed)
    inl = asterism.count_inliers(cand, A, B, GUI["inlier_thr"])
    prior = float(synthetic_pairs[f"s{seed}"]) * (1.0 + PRIOR_ERR)
    cands, m = asterism.align_gh_topk(
        A, B, prior, band_for(prior), k=GUI["k"], k_b=GUI["k_b"], n_neighbors=GUI["n_neighbors"],
        code_tol=GUI["code_tol"], inlier_radius=GUI["inlier_thr"], max_hypotheses=1500, seed=GUI["seed"])
    assert len(cands["s"]) == len(inl)
    assert cands["inliers"].tolist() == sorted(inl.tolist(), reverse=True)
    assert m["n_verified"] == meta["n_verified"] and m["n_candidates"] == meta["n_candidates"]


def test_grid_edge_cases():
    rng = np.random.default_rng(7)
    B = rng.random((200, 2)) * 100.0
    A = rng.random((50, 2)) * 100.0
    ident = dict(s=np.array([1.0, 1.0, 1.0]), R=np.array([np.eye(2)] * 3),
                 t=np.array([[0.0, 0.0], [500.0, 500.0], [-3.0, 101.0]]))   # inside / far outside / straddling
    for radius in (2.0, 7.5, 1000.0):
        got = asterism.count_inliers(ident, A, B, radius)
        assert np.array_equal(got, _ref_counts(ident, A, B, radius)), radius
    # duplicated B points: a count never exceeds the number of distinct positions
    Bd = np.vstack([B, B[:20]])
    got = asterism.count_inliers(ident, A, Bd, 5.0)
    assert got.max() <= len(B)


def test_unique_rows_is_np_unique_axis0():
    """The triangle de-duplication (one int64 key per (i, j, l) row instead of numpy's
    structured-row unique, ~25x faster) returns exactly np.unique(tri, axis=0): the same
    rows, the same lexicographic order, int64 -- so every candidate downstream is unchanged
    (the golden tests say the same on the fixtures)."""
    rng = np.random.default_rng(0)
    for n, m in ((3, 10), (7, 200), (300, 40_000), (2176, 198_016), (5000, 1000)):
        tri = np.sort(rng.integers(0, n, (m, 3)), axis=1)
        tri = np.vstack([tri, tri[: m // 3]])                       # real duplicates too
        ref = np.unique(tri, axis=0)
        got = asterism._unique_rows(tri, n)
        assert got.dtype == np.int64 and np.array_equal(got, ref), (n, m)
    # the triangles of a fixture cloud, built by build_triangles, are duplicate-free and sorted
    B = np.random.default_rng(1).random((400, 2)) * 300
    tri, rat, size = asterism.build_triangles(B, 14)
    assert np.array_equal(asterism._unique_rows(tri, len(B)), np.unique(tri, axis=0))
    assert len(np.unique(np.sort(tri, axis=1), axis=0)) == len(tri)
    # beyond the int64 key range the slow path is used (same answer)
    assert np.array_equal(asterism._unique_rows(np.array([[0, 1, 2], [0, 1, 2]]), 3_000_000), np.array([[0, 1, 2]]))



def test_shape_distance_ties_keep_generation_order_at_budget_cutoff(monkeypatch):
    triangles = np.arange(120).reshape(40, 3)
    A = np.concatenate([np.array([[0., 0.], [1., 0.], [0., 1.]]) + i * 3 for i in range(40)])
    shapes = np.zeros((40, 2))
    monkeypatch.setattr(asterism, "build_triangles", lambda *a, **k: (triangles, shapes, np.ones(40)))
    monkeypatch.setattr(asterism, "median_nn", lambda *a: 1.)
    class Tree:
        def __init__(self, *a):
            pass
        def query(self, *a, **k):
            return np.tile([1., 0.], 20), np.arange(40)
    monkeypatch.setattr(asterism, "cKDTree", Tree)
    cand, _ = asterism.generate_candidates(A, A, 1., .1, n_neighbors=1, code_tol=2., max_hypotheses=10)
    np.testing.assert_array_equal(cand["a3"], triangles[1::2][:10])
