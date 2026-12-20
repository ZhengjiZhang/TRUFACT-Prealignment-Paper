# -*- coding: utf-8 -*-
"""Issue 4: ONE refinement loop (neighbor_verify.refine) with two pairing rules.

* both pairings ("verify" = SomaPrint-confirmed pairs, "nn" = mutual-NN ICP) pull a
  perturbed pose back to the truth when the start is within the pairing radius; from a
  worse start only the verify pairing converges (the reason the method uses it);
* refine(pairing="nn") with zero tolerances runs exactly max_iters iterations -- the
  pre-Issue-4 ICP polish (asterism_gh.refine_transform, deleted in Issue 10; the golden
  tests in test_baseline.py pin both refiners to the pre-refactor numbers);
* a precomputed verify context gives identical results to the context-free call;
* the stop rules: max_iters=0 is a no-op, tolerances stop the loop early, < 3 pairs stops
  with a NaN history row and leaves the pose untouched;
* the history rows carry n_pairs / dscale / ddeg / dtrans and the step sizes shrink.
"""
from __future__ import annotations
import numpy as np
import pytest

from trufact_alignment.neighbor_verify import refine, make_verify_context
from _synth import mirror, perturb_pose, pose_error, correspondence_residual, FIXTURE_SPECS
from make_golden import GUI

SEEDS = [s for s, _ in FIXTURE_SPECS]


def _pair(sp, seed):
    truth = dict(s=float(sp[f"s{seed}"]), R=sp[f"R{seed}"], t=sp[f"t{seed}"], flip=bool(sp[f"flip{seed}"]),
                 keep_idx=sp[f"keep{seed}"], b_idx_of_a=sp[f"bidx{seed}"])
    A = sp[f"A{seed}"]
    return (mirror(A) if truth["flip"] else A), sp[f"B{seed}"], truth


def _start(truth, seed):
    rng = np.random.default_rng(1000 + seed)
    return perturb_pose(rng, truth["s"], truth["R"], truth["t"], dtheta_deg=2.0, ds_frac=0.03, dt_px=5.0)


# ------------------------------------------------------------------ both pairings recover truth
# verify-pairing on every fixture; NN-ICP only where the start residual is below the pairing
# radius (seeds 0 and 2: ~7 and ~11 px vs radius 12) -- see the next test for the others.
@pytest.mark.parametrize("seed,pairing", [(s, "verify") for s in SEEDS] + [(0, "nn"), (2, "nn")])
def test_refine_recovers_truth(synthetic_pairs, seed, pairing):
    A, B, truth = _pair(synthetic_pairs, seed)
    ps, pR, pt = _start(truth, seed)
    res0 = correspondence_residual(ps, pR, pt, A, B, truth)
    s, R, t, hist = refine(A, B, ps, pR, pt, pairing=pairing, radius=GUI["inlier_thr"], max_iters=8)
    ds, dtheta = pose_error(s, R, truth)
    res = correspondence_residual(s, R, t, A, B, truth)
    assert ds < 0.005 and dtheta < 0.2, (ds, dtheta)
    assert res < 1.0 and res < 0.5 * res0, (res0, res)
    assert 1 <= len(hist) <= 8
    assert set(hist[0]) == {"n_pairs", "dscale", "ddeg", "dtrans"}
    assert all(h["n_pairs"] >= 3 for h in hist)
    assert not any(np.isnan(h["dscale"]) for h in hist)


@pytest.mark.parametrize("seed", [1, 3])
def test_verify_pairing_converges_where_nn_icp_stalls(synthetic_pairs, seed):
    """The reason the method refines by confirmed pairs: from a start whose residual (~20 px)
    exceeds the cell spacing, mutual-NN pairs are mostly wrong and ICP drifts without
    converging, while constellation-confirmed pairs pull the pose to < 1 px in 2-3 steps."""
    A, B, truth = _pair(synthetic_pairs, seed)
    ps, pR, pt = _start(truth, seed)
    res0 = correspondence_residual(ps, pR, pt, A, B, truth)
    assert res0 > GUI["inlier_thr"]
    v = refine(A, B, ps, pR, pt, pairing="verify", max_iters=8)
    n = refine(A, B, ps, pR, pt, pairing="nn", radius=GUI["inlier_thr"], max_iters=8)
    assert correspondence_residual(v[0], v[1], v[2], A, B, truth) < 1.0
    assert correspondence_residual(n[0], n[1], n[2], A, B, truth) > 5.0
    assert len(v[3]) <= 4 and len(n[3]) == 8          # verify converges, ICP does not


# ------------------------------------------------------------------ zero tolerances: no early stop
@pytest.mark.parametrize("seed", SEEDS[:3])
def test_nn_pairing_with_zero_tolerances_runs_every_iteration(synthetic_pairs, seed):
    A, B, truth = _pair(synthetic_pairs, seed)
    ps, pR, pt = _start(truth, seed)
    s_u, R_u, t_u, hist = refine(A, B, ps, pR, pt, pairing="nn", radius=GUI["inlier_thr"], max_iters=6,
                                 tol_scale=0.0, tol_deg=0.0, tol_trans_frac=0.0)
    assert len(hist) == 6                      # tolerances 0 -> never stops early
    assert np.isfinite(s_u) and np.asarray(R_u).shape == (2, 2) and np.asarray(t_u).shape == (2,)


def test_context_matches_context_free(synthetic_pairs):
    A, B, truth = _pair(synthetic_pairs, SEEDS[0])
    ps, pR, pt = _start(truth, SEEDS[0])
    ctx = make_verify_context(A, B, ps * 1.05)                # band-top context (a superset)
    a = refine(A, B, ps, pR, pt, pairing="verify", max_iters=5)
    b = refine(A, B, ps, pR, pt, pairing="verify", max_iters=5, ctx=ctx)
    assert a[0] == b[0] and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2]) and a[3] == b[3]


# ------------------------------------------------------------------ stop rules
@pytest.mark.parametrize("pairing", ["verify", "nn"])
def test_max_iters_zero_is_noop(synthetic_pairs, pairing):
    A, B, truth = _pair(synthetic_pairs, SEEDS[0])
    ps, pR, pt = _start(truth, SEEDS[0])
    s, R, t, hist = refine(A, B, ps, pR, pt, pairing=pairing, radius=GUI["inlier_thr"], max_iters=0)
    assert s == ps and np.array_equal(R, pR) and np.array_equal(t, pt) and hist == []


@pytest.mark.parametrize("pairing", ["verify", "nn"])
def test_tolerances_stop_early_and_steps_shrink(synthetic_pairs, pairing):
    A, B, truth = _pair(synthetic_pairs, SEEDS[2])
    ps, pR, pt = _start(truth, SEEDS[2])
    loose = refine(A, B, ps, pR, pt, pairing=pairing, radius=GUI["inlier_thr"], max_iters=20,
                   tol_scale=1e-2, tol_deg=0.5, tol_trans_frac=0.1)
    strict = refine(A, B, ps, pR, pt, pairing=pairing, radius=GUI["inlier_thr"], max_iters=20,
                    tol_scale=0.0, tol_deg=0.0, tol_trans_frac=0.0)
    assert len(loose[3]) < 20 and len(strict[3]) == 20
    last = loose[3][-1]
    assert last["dscale"] < 1e-2 and last["ddeg"] < 0.5 and last["dtrans"] < 0.1
    # the first step is the big correction; the converged tail is tiny
    assert strict[3][0]["ddeg"] > 5 * strict[3][-1]["ddeg"]
    assert strict[3][-1]["ddeg"] < 1e-3 and strict[3][-1]["dscale"] < 1e-5


@pytest.mark.parametrize("pairing", ["verify", "nn"])
def test_too_few_pairs_leaves_pose_untouched(synthetic_pairs, pairing):
    A, B, truth = _pair(synthetic_pairs, SEEDS[0])
    # a pose that lands the in-vivo cloud far outside the ex-vivo field: no pairs at all
    ps, pR, pt = truth["s"], truth["R"], truth["t"] + 1e5
    s, R, t, hist = refine(A, B, ps, pR, pt, pairing=pairing, radius=GUI["inlier_thr"], max_iters=5)
    assert s == ps and np.array_equal(R, pR) and np.array_equal(t, pt)
    assert len(hist) == 1 and hist[0]["n_pairs"] < 3 and np.isnan(hist[0]["ddeg"])


def test_bad_pairing_raises(synthetic_pairs):
    A, B, truth = _pair(synthetic_pairs, SEEDS[0])
    with pytest.raises(ValueError):
        refine(A, B, truth["s"], truth["R"], truth["t"], pairing="hungarian")
