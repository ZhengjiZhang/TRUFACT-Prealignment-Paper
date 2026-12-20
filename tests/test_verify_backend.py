# -*- coding: utf-8 -*-
"""Issue 1: the njit verify kernel must reproduce the original pure-numpy semantics exactly.

* reference check  -- a 10-line transcription of the ORIGINAL _match_dist / claiming loop
                      (pre-refactor somaprint_verify.py, now neighbor_verify.py) run on random clouds and poses;
                      counts and pairs must be identical to the kernel's.
* boundary margin  -- on the golden poses, no constellation distance may sit within 1e-6 of
                      the confirmation threshold (a flip there would be a float artefact,
                      not a bug); reported so future backends (CUDA) can rely on it.
* invariants       -- confirmed <= min(N_in, N_ex); pairs bijective; empty inputs safe.
"""
from __future__ import annotations
import numpy as np
import pytest
from scipy.spatial import cKDTree

from trufact_alignment import neighbor_verify as nv
from _synth import make_pair, mirror, random_wrong_pose, perturb_pose, FIXTURE_SPECS
from make_golden import band_for


# ------------------------------------------------------------------ reference (old code)
def _ref_match_dist(inv_vecs, ex_vecs, n0):
    if len(ex_vecs) == 0:
        return np.inf
    d = np.sqrt(((inv_vecs[:, None, :] - ex_vecs[None, :, :]) ** 2).sum(-1)).min(1)
    d.sort()
    return float(d[:max(1, min(n0, len(d)))].mean())


def _ref_confirmed(Ap, treeB, spA, ex_off, ex_vec, medB, n0, search_frac, constell_frac):
    """The pre-refactor loop, verbatim except that exn is read from CSR and candidates are
    taken in ascending index order (the kernel's documented tie rule)."""
    window = search_frac * medB; thr = constell_frac * medB
    best = []; n_candidate = 0
    for i in range(len(Ap)):
        cand = sorted(treeB.query_ball_point(Ap[i], window))
        if not cand:
            continue
        n_candidate += 1
        bd, bj = np.inf, -1
        for j in cand:
            ev = ex_vec[ex_off[j]:ex_off[j + 1]]
            if len(ev) == 0:
                continue
            d = _ref_match_dist(spA[i], ev, n0)
            if d < bd:
                bd, bj = d, j
        if bd < thr:
            best.append((bd, i, bj))
    best.sort()
    used = set(); ia = []; jb = []
    for bd, i, bj in best:
        if bj not in used:
            used.add(bj); ia.append(i); jb.append(bj)
    return np.asarray(ia, int), np.asarray(jb, int), n_candidate


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_kernel_matches_reference_on_random_poses(seed):
    A, B, truth = make_pair(seed, n_a=250, clutter=2.0)
    A_src = mirror(A) if truth["flip"] else A
    s, R, t = truth["s"], truth["R"], truth["t"]
    rng = np.random.default_rng(seed)
    poses = [(s, R, t)] + [perturb_pose(rng, s, R, t, 4.0, 0.05, 10.0) for _ in range(6)]
    poses += [(s,) + random_wrong_pose(rng, A_src, B, s) for _ in range(6)]
    ctx = nv.make_verify_context(A_src, B, s * 1.2)
    ex_off, ex_vec = ctx.exn
    for ps, pR, pt in poses:
        Ap = ps * (A_src @ pR.T) + pt
        spA, _ = nv._knn_vectors(Ap, 10)
        ia, jb, nc = nv._confirmed(Ap, ctx.treeB, spA, ctx.exn, ctx.medB, 4, 1.5, 0.2, len(B))
        ia_r, jb_r, nc_r = _ref_confirmed(Ap, ctx.treeB, spA, ex_off, ex_vec, ctx.medB, 4, 1.5, 0.2)
        assert nc == nc_r
        assert np.array_equal(ia, ia_r) and np.array_equal(jb, jb_r)


# ------------------------------------------------------------------ boundary margin
def test_golden_poses_have_no_boundary_cases(synthetic_pairs, golden_confirmed):
    seed, _ = FIXTURE_SPECS[0]
    A = synthetic_pairs[f"A{seed}"]; B = synthetic_pairs[f"B{seed}"]
    A_src = mirror(A) if bool(synthetic_pairs[f"flip{seed}"]) else A
    s_true = float(synthetic_pairs[f"s{seed}"])
    ctx = nv.make_verify_context(A_src, B, s_true + band_for(s_true))
    thr = 0.2 * ctx.medB
    margin = np.inf
    g = golden_confirmed
    for i in range(len(g["pose_s"])):
        Ap = float(g["pose_s"][i]) * (A_src @ g["pose_R"][i].T) + g["pose_t"][i]
        spA, _ = nv._knn_vectors(Ap, 10)
        cand_off, cand_idx = nv._candidates_csr(ctx.treeB, Ap, 1.5 * ctx.medB)
        bd, _, _ = nv._best_match_kernel(spA, cand_off, cand_idx, ctx.exn[0], ctx.exn[1], 4)
        finite = bd[np.isfinite(bd)]
        if len(finite):
            margin = min(margin, float(np.min(np.abs(finite - thr))))
    assert margin > 1e-6, f"a golden pose has a distance within {margin:.2e} of the threshold"


# ------------------------------------------------------------------ invariants
def test_confirmed_bounded_and_bijective(synthetic_pairs):
    for seed, _ in FIXTURE_SPECS[:3]:
        A = synthetic_pairs[f"A{seed}"]; B = synthetic_pairs[f"B{seed}"]
        A_src = mirror(A) if bool(synthetic_pairs[f"flip{seed}"]) else A
        R, t, s = synthetic_pairs[f"R{seed}"], synthetic_pairs[f"t{seed}"], float(synthetic_pairs[f"s{seed}"])
        v = nv.verification_score(A_src, B, R, t, s)
        assert 0 < v["confirmed"] <= min(len(A), len(B))
        assert v["n_candidate"] <= len(A)
        ia, jb = nv.confirmed_pairs(A_src, B, R, t, s)
        assert len(ia) == v["confirmed"]
        assert len(np.unique(jb)) == len(jb) and len(np.unique(ia)) == len(ia)


def test_degenerate_inputs_are_safe():
    A = np.random.default_rng(0).random((5, 2)) * 100      # < 6 points -> early return
    B = np.random.default_rng(1).random((50, 2)) * 100
    assert nv.verification_score(A, B, np.eye(2), np.zeros(2), 1.0)["confirmed"] == 0
    ia, jb = nv.confirmed_pairs(A, B, np.eye(2), np.zeros(2), 1.0)
    assert len(ia) == 0 and len(jb) == 0
    # pose that lands far away from B: candidates empty everywhere
    A = np.random.default_rng(2).random((40, 2)) * 100
    v = nv.verification_score(A, B, np.eye(2), np.array([5000.0, 5000.0]), 1.0)
    assert v["confirmed"] == 0 and v["n_candidate"] == 0
