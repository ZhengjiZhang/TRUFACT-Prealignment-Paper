# -*- coding: utf-8 -*-
"""Issue 3a: the select_pose entry point, its parameter / result objects, and the legacy
wrapper.

* select_pose is deterministic (two independent calls agree bit for bit) -- the golden
  tests in test_baseline.py pin it to the pre-refactor output.
* select="verify" and select="inlier" both recover the truth on the synthetic pairs;
  the shortlist carries the losers (H0 evidence) and runner_up is outside the winner.
* refine="nn" works and also recovers the truth.
* failures return a reason instead of raising / None.
* AlignParams / SimilarityTransform / SelectResult round-trip through plain dicts (JSON export).
"""
from __future__ import annotations
import json
import numpy as np
import pytest

from trufact_alignment.verify_select import select_pose, AlignParams, SimilarityTransform, SelectResult, default_flip
from _synth import mirror, pose_error, correspondence_residual, FIXTURE_SPECS
from make_golden import GUI, PRIOR_ERR, band_for

SEEDS = [s for s, _ in FIXTURE_SPECS]
_CACHE = {}


def _pair(sp, seed):
    truth = dict(s=float(sp[f"s{seed}"]), R=sp[f"R{seed}"], t=sp[f"t{seed}"], flip=bool(sp[f"flip{seed}"]),
                 keep_idx=sp[f"keep{seed}"], b_idx_of_a=sp[f"bidx{seed}"])
    return sp[f"A{seed}"], sp[f"B{seed}"], truth


def _params(truth, **over):
    prior = truth["s"] * (1.0 + PRIOR_ERR)
    kw = dict(scale_prior=prior, scale_band_abs=band_for(prior), inlier_radius=GUI["inlier_thr"],
              k=GUI["k"], k_b=GUI["k_b"], n_neighbors=GUI["n_neighbors"], code_tol=GUI["code_tol"],
              max_hyp=GUI["max_hyp"], check_flip=True, refine_max_iters=GUI["refine_max_iters"], seed=GUI["seed"])
    kw.update(over)
    return AlignParams(**kw)


def _run(sp, seed, **over):
    key = (seed, tuple(sorted(over.items())))
    if key not in _CACHE:
        A, B, truth = _pair(sp, seed)
        _CACHE[key] = select_pose(A, B, _params(truth, **over))
    return _CACHE[key]


# ------------------------------------------------------------------ deterministic entry point
@pytest.mark.parametrize("seed", SEEDS[:3])
def test_select_pose_is_deterministic(synthetic_pairs, seed):
    A, B, truth = _pair(synthetic_pairs, seed)
    r = _run(synthetic_pairs, seed)
    w = select_pose(A, B, _params(truth))                    # a fresh, uncached call
    assert r.ok and w.ok
    assert w.used_flip == r.used_flip and w.final_verify == r.final_verify and w.coarse_inliers == r.coarse_inliers
    assert np.array_equal(w.final_transform.R, r.final_transform.R) and np.array_equal(w.final_transform.t, r.final_transform.t) and w.final_transform.s == r.final_transform.s
    assert [c.to_dict() for c in w.shortlist] == [c.to_dict() for c in r.shortlist]


# ------------------------------------------------------------------ both selection keys recover truth
def test_coarse_and_final_fields_describe_their_own_transforms(synthetic_pairs):
    from scipy.spatial import cKDTree
    from trufact_alignment.neighbor_verify import verification_score
    A, B, truth = _pair(synthetic_pairs, SEEDS[0])
    p = _params(truth)
    result = _run(synthetic_pairs, SEEDS[0])
    assert not np.array_equal(result.coarse_transform.t, result.final_transform.t)
    for stage in ("coarse", "final"):
        transform = getattr(result, stage + "_transform")
        dist, nearest = cKDTree(B).query(transform.apply(result.invivo_used))
        assert getattr(result, stage + "_inliers") == len(set(nearest[dist < p.inlier_radius]))
        score = verification_score(result.invivo_used, B, transform.R, transform.t, transform.s,
                                   ka=p.ka, n0=p.n0, search_frac=p.search_frac, constell_frac=p.constell_frac)
        assert getattr(result, stage + "_verify") == score["confirmed"]
    exported = result.to_dict()
    assert {"pose", "verify", "inliers"}.isdisjoint(exported)
    assert {"coarse_transform", "coarse_verify", "coarse_inliers",
            "final_transform", "final_verify", "final_inliers"} <= exported.keys()


@pytest.mark.parametrize("seed,select", [(s, "verify") for s in SEEDS] + [(s, "inlier") for s in SEEDS[:2]])
def test_select_recovers_truth(synthetic_pairs, seed, select):
    A, B, truth = _pair(synthetic_pairs, seed)
    r = _run(synthetic_pairs, seed, select=select)
    assert r.ok, r.failure
    assert r.used_flip == truth["flip"]
    ds, dtheta = pose_error(r.final_transform.s, r.final_transform.R, truth)
    assert ds < 0.01 and dtheta < 0.5
    A_src = mirror(A) if truth["flip"] else A
    assert np.array_equal(r.invivo_used, A_src)
    assert correspondence_residual(r.final_transform.s, r.final_transform.R, r.final_transform.t, A_src, B, truth) < 1.5


def test_shortlist_carries_losers_and_runner_up(synthetic_pairs):
    r = _run(synthetic_pairs, SEEDS[1])
    assert r.ok
    assert len(r.shortlist) >= 2
    assert 0 <= r.winner_index < len(r.shortlist)
    win = r.shortlist[r.winner_index]
    assert win.orient == ("flipped" if r.used_flip else "normal")
    assert win.coarse_verify == max(c.coarse_verify for c in r.shortlist)            # select="verify"
    assert r.runner_up is not None and r.runner_up is not win
    assert r.runner_up.coarse_verify == max(c.coarse_verify for i, c in enumerate(r.shortlist) if i != r.winner_index)
    # the winner is far above the field: the H0 sample is meaningful
    losers = [c.coarse_verify for i, c in enumerate(r.shortlist) if i != r.winner_index]
    assert win.coarse_verify > 3 * max(losers)
    orients = {c.orient for c in r.shortlist}
    assert orients == {"normal", "flipped"}
    for c in r.shortlist:
        assert c.votes >= 1 and len(c.members) == c.votes and c.coarse_inliers >= 0
    assert set(r.timings) >= {"candidates", "cluster", "verify", "refine", "total"}
    assert r.meta["n_candidates"]["normal"] > 0 and r.meta["n_clusters"]["normal"] > 0


def test_inlier_selection_uses_inlier_key(synthetic_pairs):
    r = _run(synthetic_pairs, SEEDS[0], select="inlier")
    assert r.ok
    win = r.shortlist[r.winner_index]
    assert win.coarse_inliers == max(c.coarse_inliers for c in r.shortlist)


def test_nn_refine_recovers_truth(synthetic_pairs):
    A, B, truth = _pair(synthetic_pairs, SEEDS[0])
    r = _run(synthetic_pairs, SEEDS[0], refine="nn")
    assert r.ok and r.used_flip == truth["flip"]
    ds, dtheta = pose_error(r.final_transform.s, r.final_transform.R, truth)
    assert ds < 0.01 and dtheta < 0.5


def test_no_flip_check_on_mirrored_pair_still_reports_orientation(synthetic_pairs):
    A, B, truth = _pair(synthetic_pairs, SEEDS[1])         # mirrored pair
    assert truth["flip"]
    r = _run(synthetic_pairs, SEEDS[1], check_flip=False)
    # without the flip check the true chirality is never tried: either fails or a worse pose
    if r.ok:
        assert not r.used_flip
        rv = _run(synthetic_pairs, SEEDS[1])
        assert r.final_verify < rv.final_verify
    else:
        assert r.failure


# ------------------------------------------------------------------ failure model
def test_failure_returns_reason_not_exception():
    rng = np.random.default_rng(0)
    A = rng.random((8, 2)) * 100; B = rng.random((8, 2)) * 5000 + 10000
    p = AlignParams(scale_prior=1.0, scale_band_abs=0.1, inlier_radius=5.0, max_hyp=100, check_flip=True)
    r = select_pose(A, B, p)
    assert isinstance(r, SelectResult)
    assert not r.ok and r.final_transform is None and r.failure
    assert r.invivo_used is None and r.final_verify == 0


def test_params_validation():
    with pytest.raises(ValueError):
        AlignParams(scale_prior=1.0, scale_band_abs=0.1, inlier_radius=5.0, select="best")
    with pytest.raises(ValueError):
        AlignParams(scale_prior=1.0, scale_band_abs=0.1, inlier_radius=5.0, refine="icp")
    with pytest.raises(ValueError):
        AlignParams(scale_prior=1.0, scale_band_abs=0.0, inlier_radius=5.0)


# ------------------------------------------------------------------ serialisation
def test_params_and_result_round_trip(synthetic_pairs):
    A, B, truth = _pair(synthetic_pairs, SEEDS[0])
    p = _params(truth, ka=12, select="inlier")
    p2 = AlignParams.from_dict(json.loads(json.dumps(p.to_dict())))
    assert p2 == p
    lo, hi = p.scale_band
    assert lo < p.scale_prior < hi
    r = _run(synthetic_pairs, SEEDS[0])
    d = json.loads(json.dumps(r.to_dict()))
    assert d["ok"] and d["final_verify"] == r.final_verify and len(d["shortlist"]) == len(r.shortlist)
    pose = SimilarityTransform.from_dict(d["final_transform"])
    assert np.allclose(pose.apply(r.invivo_used), r.final_transform.apply(r.invivo_used))
    assert abs(pose.theta_deg - r.final_transform.theta_deg) < 1e-9
    assert np.array_equal(default_flip(default_flip(A)), A)


# ------------------------------------------------------------------ Issue 7c: cluster_top
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("K", [500, 2000])
def test_cluster_top_keeps_the_winner(synthetic_pairs, seed, K):
    """Clustering only the top-K candidates by inliers: the same pose (bit for bit) and
    verify on every fixture; the by-inlier half of the shortlist is unchanged; the by-votes
    half may lose weak clusters seeded far down the ranking; votes never grow."""
    full = _run(synthetic_pairs, seed)
    top = _run(synthetic_pairs, seed, cluster_top=K)
    assert full.ok and top.ok
    assert top.final_transform.s == full.final_transform.s and np.array_equal(top.final_transform.R, full.final_transform.R)
    assert np.array_equal(top.final_transform.t, full.final_transform.t) and top.final_verify == full.final_verify
    assert top.used_flip == full.used_flip
    for o in ("normal", "flipped"):
        assert top.meta["n_clustered"][o] == min(K, top.meta["n_candidates"][o])
        assert top.meta["n_candidates"][o] == full.meta["n_candidates"][o]
    for c in top.shortlist:
        assert c.members.max() < K and c.votes == len(c.members)
    # every cluster kept by the top-K run has a counterpart in the full run with the same
    # representative pose and at least as many votes
    full_by_pose = {(c.orient, c.coarse_transform.s, c.coarse_transform.t.tobytes()): c for c in full.shortlist}
    matched = 0
    for c in top.shortlist:
        f = full_by_pose.get((c.orient, c.coarse_transform.s, c.coarse_transform.t.tobytes()))
        if f is not None:
            matched += 1
            assert f.votes >= c.votes and f.coarse_inliers == c.coarse_inliers and f.coarse_verify == c.coarse_verify
    assert matched >= 2 * min(AlignParams(scale_prior=1, scale_band_abs=0.1, inlier_radius=5).verify_top, 10)
    # the winner's cluster is the same cluster (same seed), with at most fewer votes
    w_full = full.shortlist[full.winner_index]; w_top = top.shortlist[top.winner_index]
    assert w_top.coarse_transform.s == w_full.coarse_transform.s and w_top.coarse_inliers == w_full.coarse_inliers
    assert w_top.members.min() == w_full.members.min() and w_top.votes <= w_full.votes


def test_cluster_top_validation_and_default(synthetic_pairs):
    with pytest.raises(ValueError):
        AlignParams(scale_prior=1.0, scale_band_abs=0.1, inlier_radius=5.0, cluster_top=0)
    p = AlignParams(scale_prior=1.0, scale_band_abs=0.1, inlier_radius=5.0)
    assert p.cluster_top is None and AlignParams.from_dict(p.to_dict()).cluster_top is None
    assert AlignParams.from_dict(dict(p.to_dict(), cluster_top=50000)).cluster_top == 50000
    assert AlignParams.from_dict(dict(p.to_dict(), cluster_top=None)).cluster_top is None
    # a K above the candidate count changes nothing at all
    full = _run(synthetic_pairs, SEEDS[0])
    same = _run(synthetic_pairs, SEEDS[0], cluster_top=10 ** 6)
    assert [c.to_dict() for c in same.shortlist] == [c.to_dict() for c in full.shortlist]
    assert same.meta["n_clustered"] == same.meta["n_candidates"]


def test_triangle_filters_reach_both_sides(synthetic_pairs, monkeypatch):
    """Review R7: AlignParams.min_shape / min_sep used to reach only the ex-vivo triangle
    build (B); the in-vivo side (A, inside align_gh_topk) silently used the defaults. With
    non-default values every build_triangles call must receive them -- and the candidate
    set must actually change, which the defaults would not show."""
    from trufact_alignment import asterism
    calls = []
    real = asterism.build_triangles

    def spy(pts, k=10, max_per_point=None, min_shape=0.08, min_sep=0.12, seed=0):
        calls.append((len(pts), float(min_shape), float(min_sep)))
        return real(pts, k, max_per_point, min_shape, min_sep, seed=seed)

    monkeypatch.setattr(asterism, "build_triangles", spy)
    A, B, truth = _pair(synthetic_pairs, SEEDS[0])
    r = select_pose(A, B, _params(truth, min_shape=0.21, min_sep=0.25))
    assert r.ok
    assert calls and all(ms == 0.21 and sp == 0.25 for _, ms, sp in calls), calls
    assert {n for n, _, _ in calls} == {len(A), len(B)}               # both clouds were built
    default = _run(synthetic_pairs, SEEDS[0])
    assert r.meta["n_candidates"] != default.meta["n_candidates"]     # the filter did something
