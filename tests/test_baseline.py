# -*- coding: utf-8 -*-
"""Baseline tests for the core alignment path (Issue 0 of the refactor plan).

Two kinds of test live here:

* GOLDEN tests  -- the core functions must reproduce tests/fixtures/golden_*.npz, which were
                   frozen from the pre-refactor code (tag `pre-refactor`).  A refactor issue
                   is accepted only if these stay green.  Integer outputs (counts, indices,
                   flags) must match EXACTLY; poses are compared with a tight tolerance.
* BEHAVIOUR tests -- properties that must hold regardless of implementation: identity /
                   known-transform recovery, verify separating correct from wrong poses,
                   bijective correspondences.

Parameters mirror the demo GUI defaults; see tests/make_golden.py (GUI dict).
"""
from __future__ import annotations
import numpy as np
import pytest

from trufact_alignment import asterism
from trufact_alignment.neighbor_verify import verification_score, confirmed_pairs, refine, make_verify_context
from _synth import make_pair, mirror, pose_error, correspondence_residual, FIXTURE_SPECS
from make_golden import GUI, PRIOR_ERR, band_for, select_dict

POSE_RTOL = 1e-9          # same algorithm, same inputs -> only last-bit BLAS noise allowed
SEEDS = [s for s, _ in FIXTURE_SPECS]
_SELECT_CACHE = {}        # seed -> select_pose result as a flat dict (computed once per session)


def _select(synthetic_pairs, seed):
    if seed not in _SELECT_CACHE:
        A, B, truth = _pair(synthetic_pairs, seed)
        prior = truth["s"] * (1.0 + PRIOR_ERR)
        _SELECT_CACHE[seed] = select_dict(A, B, prior)
    return _SELECT_CACHE[seed]


def _pair(synthetic_pairs, seed):
    A = synthetic_pairs[f"A{seed}"]; B = synthetic_pairs[f"B{seed}"]
    truth = dict(s=float(synthetic_pairs[f"s{seed}"]), theta_deg=float(synthetic_pairs[f"theta{seed}"]),
                 R=synthetic_pairs[f"R{seed}"], t=synthetic_pairs[f"t{seed}"],
                 flip=bool(synthetic_pairs[f"flip{seed}"]), keep_idx=synthetic_pairs[f"keep{seed}"],
                 b_idx_of_a=synthetic_pairs[f"bidx{seed}"])
    return A, B, truth


# --------------------------------------------------------------------------------------
# 0. the synthetic generator itself must be reproducible across machines
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed,n_a", FIXTURE_SPECS)
def test_synthetic_generator_is_deterministic(synthetic_pairs, seed, n_a):
    """Guards against accidental edits to _synth.py. The stored npz is the canonical data;
    regeneration may differ in the last floating-point bit across platforms (libm cos/sin,
    BLAS matmul), so compare with a tight tolerance rather than bit-for-bit."""
    A, B, truth = make_pair(seed, n_a=n_a)
    assert np.allclose(A, synthetic_pairs[f"A{seed}"], rtol=0, atol=1e-9)
    assert np.allclose(B, synthetic_pairs[f"B{seed}"], rtol=0, atol=1e-9)
    assert truth["flip"] == bool(synthetic_pairs[f"flip{seed}"])
    assert np.array_equal(truth["keep_idx"], synthetic_pairs[f"keep{seed}"])
    assert np.array_equal(truth["b_idx_of_a"], synthetic_pairs[f"bidx{seed}"])


# --------------------------------------------------------------------------------------
# 1. GOLDEN: verify counts / confirmed pairs (integer-exact)
# --------------------------------------------------------------------------------------
def test_golden_verify_counts_and_pairs(synthetic_pairs, golden_confirmed):
    seed, _ = FIXTURE_SPECS[0]
    A, B, truth = _pair(synthetic_pairs, seed)
    A_src = mirror(A) if truth["flip"] else A
    g = golden_confirmed
    ctx = make_verify_context(A_src, B, truth["s"] + band_for(truth["s"]))
    off = g["pairs_offsets"]
    mismatches = []
    for i in range(len(g["pose_s"])):
        s, R, t = float(g["pose_s"][i]), g["pose_R"][i], g["pose_t"][i]
        v = verification_score(A_src, B, R, t, s)
        vc = verification_score(A_src, B, R, t, s, ctx=ctx)["confirmed"]
        ia, jb = confirmed_pairs(A_src, B, R, t, s)
        ok = (v["confirmed"] == g["confirmed"][i] and v["n_candidate"] == g["n_candidate"][i]
              and vc == g["confirmed_ctx"][i]
              and np.array_equal(np.asarray(ia, int), g["pairs_ia"][off[i]:off[i + 1]])
              and np.array_equal(np.asarray(jb, int), g["pairs_jb"][off[i]:off[i + 1]]))
        if not ok:
            mismatches.append((i, v["confirmed"], int(g["confirmed"][i])))
    assert not mismatches, f"pose index, got, golden: {mismatches}"


def test_golden_verify_null_stats(synthetic_pairs, golden_confirmed):
    seed, _ = FIXTURE_SPECS[0]
    A, B, truth = _pair(synthetic_pairs, seed)
    A_src = mirror(A) if truth["flip"] else A
    v = verification_score(A_src, B, truth["R"], truth["t"], truth["s"],
                           n_null=GUI["n_null"], seed=GUI["seed"])
    assert v["null_max"] == int(golden_confirmed["null_max"])
    assert np.isclose(v["null_mean"], float(golden_confirmed["null_mean"]))
    assert np.isclose(v["null_p95"], float(golden_confirmed["null_p95"]))


# --------------------------------------------------------------------------------------
# 2. GOLDEN: candidate generation (align_gh_topk)
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", SEEDS)
def test_golden_topk(synthetic_pairs, golden_topk, seed):
    A, B, truth = _pair(synthetic_pairs, seed)
    A_src = mirror(A) if truth["flip"] else A
    prior = truth["s"] * (1.0 + PRIOR_ERR)
    cands, m = asterism.align_gh_topk(
        A_src, B, scale_prior=prior, scale_band=band_for(prior), k=GUI["k"], k_b=GUI["k_b"],
        n_neighbors=GUI["n_neighbors"], code_tol=GUI["code_tol"],
        inlier_radius=GUI["inlier_thr"], max_hypotheses=GUI["max_hyp"], seed=GUI["seed"])
    g = golden_topk
    assert len(cands["s"]) == len(g[f"s{seed}"]), "number of candidates changed"
    assert np.array_equal(cands["a3"], g[f"a3_{seed}"]), "triangle pairing / order changed"
    assert np.array_equal(cands["b3"], g[f"b3_{seed}"])
    assert np.array_equal(cands["inliers"], g[f"inliers{seed}"]), "inlier counts changed"
    assert np.allclose(cands["s"], g[f"s{seed}"], rtol=POSE_RTOL, atol=0)
    assert np.allclose(cands["R"], g[f"R{seed}"], rtol=0, atol=1e-9)
    assert np.allclose(cands["t"], g[f"t{seed}"], rtol=0, atol=1e-6)
    meta = g[f"meta{seed}"]
    assert np.isclose(m["medB"], meta[0]) and np.isclose(m["radius"], meta[1])
    assert (m["n_candidates"], m["n_verified"], m["n_tri_a"], m["n_tri_b"]) == tuple(int(x) for x in meta[2:])


# --------------------------------------------------------------------------------------
# 3. GOLDEN: selection (cluster + verify) and refinement
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", SEEDS)
def test_golden_select(synthetic_pairs, golden_select, seed):
    r = _select(synthetic_pairs, seed)
    g = golden_select
    assert r is not None
    assert bool(r["used_flip"]) == bool(g[f"flip{seed}"])
    assert int(r["verify"]) == int(g[f"verify{seed}"])
    assert int(r["inliers"]) == int(g[f"inliers{seed}"])
    assert np.isclose(r["s"], float(g[f"s{seed}"]), rtol=POSE_RTOL, atol=0)
    assert np.allclose(r["R"], g[f"R{seed}"], rtol=0, atol=1e-9)
    assert np.allclose(r["t"], g[f"t{seed}"], rtol=0, atol=1e-6)


@pytest.mark.parametrize("seed", SEEDS)
def test_golden_refine(synthetic_pairs, golden_refine, seed):
    A, B, truth = _pair(synthetic_pairs, seed)
    A_src = mirror(A) if truth["flip"] else A
    st = golden_refine[f"start{seed}"]
    ps, pR, pt = float(st[0]), st[1:5].reshape(2, 2), st[5:7]
    s_v, R_v, t_v, hist = refine(A_src, B, ps, pR, pt, pairing="verify", max_iters=GUI["refine_max_iters"])
    got_v = np.r_[s_v, np.asarray(R_v).ravel(), t_v]
    assert np.allclose(got_v[:5], golden_refine[f"verify{seed}"][:5], rtol=0, atol=1e-9)
    assert np.allclose(got_v[5:], golden_refine[f"verify{seed}"][5:], rtol=0, atol=1e-6)
    gh_hist = golden_refine[f"verify_hist{seed}"]
    assert len(hist) == len(gh_hist)
    assert np.array_equal(np.array([h["n_pairs"] for h in hist]), gh_hist[:, 0].astype(int))
    s_n, R_n, t_n = refine(A_src, B, ps, pR, pt, pairing="nn", radius=GUI["inlier_thr"], max_iters=6,
                           tol_scale=0.0, tol_deg=0.0, tol_trans_frac=0.0)[:3]       # the pre-Issue-4 ICP polish
    got_n = np.r_[s_n, np.asarray(R_n).ravel(), t_n]
    assert np.allclose(got_n[:5], golden_refine[f"nn{seed}"][:5], rtol=0, atol=1e-9)
    assert np.allclose(got_n[5:], golden_refine[f"nn{seed}"][5:], rtol=0, atol=1e-6)


# --------------------------------------------------------------------------------------
# 4. BEHAVIOUR: recovery, separation, bijectivity (implementation-independent)
# --------------------------------------------------------------------------------------
def test_identity_recovery(synthetic_pairs):
    A, _, _ = _pair(synthetic_pairs, SEEDS[0])
    r = select_dict(A, A, 1.0, check_flip=True)
    assert r is not None and not r["used_flip"]
    assert abs(r["s"] - 1.0) < 5e-3
    assert abs(np.degrees(np.arctan2(r["R"][1, 0], r["R"][0, 0]))) < 0.1
    assert np.linalg.norm(r["t"]) < 0.5


@pytest.mark.parametrize("seed", SEEDS)
def test_known_transform_recovery(synthetic_pairs, seed):
    A, B, truth = _pair(synthetic_pairs, seed)
    r = _select(synthetic_pairs, seed)
    assert r is not None
    assert bool(r["used_flip"]) == truth["flip"], "wrong chirality chosen"
    ds, dtheta = pose_error(r["s"], r["R"], truth)
    assert ds < 0.01, f"scale error {ds:.4f}"
    assert dtheta < 0.5, f"rotation error {dtheta:.3f} deg"
    A_src = mirror(A) if truth["flip"] else A
    res = correspondence_residual(r["s"], r["R"], r["t"], A_src, B, truth)
    assert res < 1.5, f"median residual {res:.2f} px"


def test_verify_separates_truth_from_wrong(golden_confirmed):
    c = golden_confirmed["confirmed"]
    truth, wrong = int(c[0]), c[10:]
    assert truth >= 3 * int(wrong.max()), f"truth {truth} vs wrong max {wrong.max()}"
    assert truth > 10 * float(wrong.mean())


def test_confirmed_pairs_are_bijective(synthetic_pairs):
    A, B, truth = _pair(synthetic_pairs, SEEDS[0])
    A_src = mirror(A) if truth["flip"] else A
    ia, jb = confirmed_pairs(A_src, B, truth["R"], truth["t"], truth["s"])
    assert len(ia) == len(jb) > 0
    assert len(np.unique(ia)) == len(ia) and len(np.unique(jb)) == len(jb)
    # the confirmed correspondences must be the TRUE ones
    correct = truth["b_idx_of_a"][ia] == jb
    assert correct.mean() > 0.95, f"only {correct.mean():.2%} of confirmed pairs are true"
