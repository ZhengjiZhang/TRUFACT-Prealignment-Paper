# -*- coding: utf-8 -*-
"""Issue 7c (step 1): the array pipeline after candidate scoring equals the pre-7c one.

* cluster_consensus (one ball query per unassigned seed) == the original pure-Python greedy
  (per-seed KD-tree query, list bookkeeping), member for member, on random features and
  on real candidate features; votes, seeds and cluster order too.
* probe_features (one batched matmul) is bit-identical to the per-pose expression.
* the verify context built once per plane from the unmirrored cloud equals the one built
  from the mirrored cloud (both the core's x -> -x and the GUI's (W-1)-col mirror), and
  select_pose with the shared context gives the pre-7c result (the golden tests cover the
  values; this covers the sharing itself).
"""
from __future__ import annotations
import numpy as np
import pytest
from scipy.spatial import cKDTree

from trufact_alignment import asterism
from trufact_alignment import neighbor_verify as nv
from trufact_alignment.verify_select import (probe_features, cluster_consensus, make_verify_context, default_flip,
                           AlignParams, select_pose)
from trufact_alignment.align_planes import flip_fn_for
from _synth import FIXTURE_SPECS
from make_golden import GUI, PRIOR_ERR, band_for

SEEDS = [s for s, _ in FIXTURE_SPECS]


def _greedy_reference(feats, radius):
    """The pre-7c cluster_consensus, verbatim (list of dict(members, votes, best_idx))."""
    n = len(feats); used = np.zeros(n, bool); clusters = []
    tree = cKDTree(feats)
    for i in range(n):
        if used[i]:
            continue
        near = [j for j in tree.query_ball_point(feats[i], radius) if not used[j]]
        for j in near:
            used[j] = True
        clusters.append(dict(members=near, votes=len(near), best_idx=i))
    return clusters


def _same_clustering(feats, radius):
    ref = _greedy_reference(feats, radius)
    label, seeds, votes = cluster_consensus(feats, radius)
    assert len(ref) == len(seeds) == len(votes)
    assert [c["best_idx"] for c in ref] == seeds.tolist()
    assert [c["votes"] for c in ref] == votes.tolist()
    for k, c in enumerate(ref):
        assert sorted(c["members"]) == np.flatnonzero(label == k).tolist()
    assert votes.sum() == len(feats) and label.min() >= 0


@pytest.mark.parametrize("n,radius", [(1, 1.0), (50, 0.3), (2000, 0.05), (5000, 0.15)])
def test_cluster_consensus_equals_reference_random(n, radius):
    rng = np.random.default_rng(n)
    feats = rng.random((n, 4))
    feats[: n // 3] = feats[0] + rng.normal(0, radius / 4, (n // 3, 4))    # one dense cluster
    _same_clustering(feats, radius)


def test_cluster_consensus_empty():
    label, seeds, votes = cluster_consensus(np.empty((0, 4)), 1.0)
    assert len(label) == len(seeds) == len(votes) == 0


def test_dense_cluster_queries_only_its_seed(monkeypatch):
    """50k agreeing poses must not materialize 2.5 billion neighbour entries."""
    from trufact_alignment import verify_select as vs
    queries = []

    class ObservedTree:
        def __init__(self, points):
            self.tree = cKDTree(points)

        def query_ball_point(self, point, radius):
            assert np.asarray(point).ndim == 1, "all-candidate neighbourhood allocation"
            queries.append(np.asarray(point).copy())
            return self.tree.query_ball_point(point, radius)

    monkeypatch.setattr(vs, "cKDTree", ObservedTree)
    label, seeds, votes = cluster_consensus(np.zeros((50000, 4)), 1.0)
    assert len(queries) == 1
    assert seeds.tolist() == [0] and votes.tolist() == [50000]
    assert (label == 0).all()


def _params(prior, **over):
    kw = dict(scale_prior=prior, scale_band_abs=band_for(prior), inlier_radius=GUI["inlier_thr"],
              k=GUI["k"], k_b=GUI["k_b"], n_neighbors=GUI["n_neighbors"], code_tol=GUI["code_tol"],
              max_hyp=GUI["max_hyp"], check_flip=True, refine_max_iters=GUI["refine_max_iters"], seed=GUI["seed"])
    kw.update(over)
    return AlignParams(**kw)


def _topk(A, B, prior, p):
    return asterism.align_gh_topk(A, B, scale_prior=prior, scale_band=p.scale_band_abs, k=p.k, k_b=p.k_b,
                            n_neighbors=p.n_neighbors, code_tol=p.code_tol, inlier_radius=p.inlier_radius,
                            max_hypotheses=p.max_hyp, seed=p.seed)


@pytest.mark.parametrize("seed", SEEDS[:3])
def test_cluster_and_features_on_real_candidates(synthetic_pairs, seed):
    A = synthetic_pairs[f"A{seed}"]; B = synthetic_pairs[f"B{seed}"]
    prior = float(synthetic_pairs[f"s{seed}"]) * (1.0 + PRIOR_ERR)
    p = _params(prior)
    cands, m = _topk(A, B, prior, p)
    s, R, t = cands["s"], cands["R"], cands["t"]
    assert np.all(np.diff(cands["inliers"]) <= 0)                       # inlier-descending
    feats = probe_features(s, R, t, A)
    # the per-pose expression the pre-7c loop evaluated
    c = A.mean(0); ext = (A.max(0) - A.min(0)).mean(); r = 0.3 * ext + 1e-9
    P = np.array([c + [r, 0.0], c + [0.0, r]])
    loop = np.stack([(s[i] * (P @ R[i].T) + t[i]).ravel() for i in range(len(s))])
    assert np.array_equal(feats, loop)
    _same_clustering(feats, p.cluster_frac * m["medB"])
    label, seeds, votes = cluster_consensus(feats, p.cluster_frac * m["medB"])
    assert votes.max() >= 5 and seeds[0] == 0                           # the true pose's consensus


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("width", [None, 1024.0])
def test_verify_context_is_orientation_independent(synthetic_pairs, seed, width):
    A = synthetic_pairs[f"A{seed}"]; B = synthetic_pairs[f"B{seed}"]
    prior = float(synthetic_pairs[f"s{seed}"]) * (1.0 + PRIOR_ERR)
    p = _params(prior)
    s_top = prior + p.scale_band_abs
    flip = flip_fn_for(width) if width is not None else default_flip
    c_n = make_verify_context(A, B, s_top, ka=p.ka)
    c_f = make_verify_context(flip(A), B, s_top, ka=p.ka)
    # the context is the ONLY thing select_pose used to rebuild per orientation, so equal
    # contexts == equal selection (the golden select tests pin the values themselves)
    assert c_n.medB == c_f.medB and c_n.s == c_f.s
    assert np.array_equal(c_n.exn[0], c_f.exn[0]) and np.array_equal(c_n.exn[1], c_f.exn[1])
    # ... and select_pose builds it exactly once per plane, from the unmirrored cloud
    from trufact_alignment import verify_select as vs
    calls = []
    orig = make_verify_context

    def counting(A_o, B_, s, ka=10):
        calls.append(A_o)
        return orig(A_o, B_, s, ka=ka)
    vs.make_verify_context = counting
    try:
        r = select_pose(A, B, p, flip_fn=(flip_fn_for(width) if width is not None else None))
    finally:
        vs.make_verify_context = orig
    assert r.ok and len(calls) == 1 and np.array_equal(calls[0], np.asarray(A, float))
    assert {c.orient for c in r.shortlist} == {"normal", "flipped"}     # both orientations used it
