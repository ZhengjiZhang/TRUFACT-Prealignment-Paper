# -*- coding: utf-8 -*-
"""Historical Issue 5 / 9c rules (explicit opt-in): evidence() + decide() -- the per-plane evidence object and the pure verdict rule.

* the 9c rule ("excess"), table-driven: the winner against its best losing cluster,
  excess = (w - m) / sqrt(m) >= excess_min, the absolute floor, SomaPrint's veto only from
  a real peak, wrong below excess_wrong, composite = excess x weight; the legacy rule
  ("null"): verify_ok x sp_ok, the null-disabled fallback (fraction of the batch's best
  verify); an Evidence without a shortlist falls back to the legacy rule;
* decide() is pure (no mutation, deterministic) and the objects round-trip through JSON;
* on the synthetic pairs: the selected pose is judged "correct" (with SomaPrint), a random
  wrong pose fails the verify test; evidence agrees with select_pose (verify), with an
  independent inlier count, and carries the shortlist / runner-up / refine history;
* the exported AlignParams reproduce the same pose when fed back to select_pose;
* review R1 / R3: a shortlist with the winner alone is at most 'uncertain' (the legacy
  method is untouched); the ranking key has one shape per method, so a single-candidate
  plane no longer outranks a plane with 100 confirmed matches; SomaPrint enabled but not
  completed (an exception, or its own abort after a good-looking curve) caps 'correct' at
  'uncertain', a stop for lack of anchors does not; old exports without sp_status load.
"""
from __future__ import annotations
import json
import numpy as np
import pytest
from scipy.spatial import cKDTree

from trufact_alignment.verify_select import select_pose, AlignParams, SimilarityTransform
from trufact_alignment.decision import (Evidence, evidence, decide, decide_batch, rank_order, rank_key,
                      DecisionRule, Verdict, SomaPrintParams, SINGLE_CANDIDATE, sp_status_of)
from _synth import random_wrong_pose, FIXTURE_SPECS
from make_golden import GUI, PRIOR_ERR, band_for

SEEDS = [s for s, _ in FIXTURE_SPECS]
_CACHE = {}


def _pair(sp, seed):
    truth = dict(s=float(sp[f"s{seed}"]), R=sp[f"R{seed}"], t=sp[f"t{seed}"], flip=bool(sp[f"flip{seed}"]),
                 keep_idx=sp[f"keep{seed}"], b_idx_of_a=sp[f"bidx{seed}"])
    return sp[f"A{seed}"], sp[f"B{seed}"], truth


def _params(truth):
    prior = truth["s"] * (1.0 + PRIOR_ERR)
    return AlignParams(scale_prior=prior, scale_band_abs=band_for(prior), inlier_radius=GUI["inlier_thr"],
                       k=GUI["k"], k_b=GUI["k_b"], n_neighbors=GUI["n_neighbors"], code_tol=GUI["code_tol"],
                       max_hyp=GUI["max_hyp"], check_flip=True, refine_max_iters=GUI["refine_max_iters"],
                       seed=GUI["seed"])


def _selected(sp, seed):
    if seed not in _CACHE:
        A, B, truth = _pair(sp, seed)
        p = _params(truth)
        _CACHE[seed] = (A, B, truth, p, select_pose(A, B, p))
    return _CACHE[seed]


def _stub(verify=50, null=5.0, sp="correct", sp_n=40, w=-1, m=-1, curve=(), sp_status=None, sp_error=None):
    """An Evidence with only the fields the rules read. w / m = the winner's coarse verify
    and the best loser's (w = -1: no shortlist -> the legacy rule; m = -1 with a winner: a
    single-candidate shortlist). sp_status defaults to "done" (SomaPrint ran)."""
    from trufact_alignment.decision import excess_of
    return Evidence(final_transform=SimilarityTransform(1.0, np.eye(2), np.zeros(2)), used_flip=False, n_in_cells=100, n_ex_cells=200,
                    final_inliers=60, final_verify=verify, verify_n_candidate=90, verify_frac=verify / 90,
                    n_null=6, null_mean=null * 0.6, null_max=int(null), null_p95=null, target_pixel_um=1.3,
                    coarse_verify=w, runner_up_coarse_verify=m, excess=excess_of(w, m),
                    sp_verdict=sp, sp_n_final=sp_n, sp_curve=list(curve), sp_enabled=True,
                    sp_status=(sp_status or "done"), sp_error=sp_error)


LEGACY = DecisionRule(method="null")


def test_existing_evidence_exports_read_into_explicit_stage_fields():
    old = _stub(w=40, m=5).to_dict()
    for new, legacy in (("final_transform", "pose"), ("final_verify", "verify_confirmed"),
                        ("final_inliers", "n_inliers"), ("coarse_verify", "winner_verify_coarse"),
                        ("runner_up_coarse_verify", "second_verify")):
        old[legacy] = old.pop(new)
    old.pop("coarse_transform")
    old.pop("coarse_inliers")
    old["shortlist"] = [dict(pose=old["pose"], verify=40, inliers=45, orient="normal", votes=2, n_members=2)]
    old["winner_index"] = 0
    restored = Evidence.from_dict(old)
    assert restored.final_verify == 50 and restored.final_inliers == 60
    assert restored.coarse_verify == 40 and restored.coarse_inliers == 45
    assert restored.coarse_transform.s == restored.final_transform.s == 1.
    assert restored.shortlist[0]["coarse_verify"] == 40
    assert "pose" not in restored.to_dict()


# ------------------------------------------------------------------ the 9c rule
@pytest.mark.parametrize("verify,w,m,sp,curve,label,verify_ok,sp_veto", [
    (121, 121, 25, "correct",   [40, 150, 162], "correct",   True,  False),   # a true plane
    (44,  44,  21, "wrong",     [11, 0],        "correct",   True,  False),   # SomaPrint starved: no veto
    (15,  20,  20, "wrong",     [17, 26, 0],    "wrong",     False, True),    # a real collapse: veto
    (50,  50,  16, "wrong",     [25, 40, 0],    "wrong",     True,  True),    # veto beats verify_ok
    (25,  19,  12, "uncertain", [6],            "uncertain", False, False),   # excess 2.02: leads, not enough
    (14,  14,  13, "uncertain", [0],            "wrong",     False, False),   # excess 0.28 < 1: no pose stands out
    (8,   30,  4,  "correct",   [5, 20],        "uncertain", False, False),   # excess 13 but verify < floor 10
    (10,  30,  4,  "correct",   [5, 20],        "correct",   True,  False),   # floor is inclusive
    (40,  40,  0,  "n/a",       [],             "correct",   True,  False),   # no losing matches at all: sqrt(1)
])
def test_rule_table_excess(verify, w, m, sp, curve, label, verify_ok, sp_veto):
    ev = _stub(verify, 5.0, sp, w=w, m=m, curve=curve)
    v = decide(ev, DecisionRule(method="excess"))
    assert (v.label, v.verify_ok, v.sp_veto, v.sp_ok) == (label, verify_ok, sp_veto, not sp_veto)
    assert v.thr == 4.0 and v.excess == pytest.approx((w - m) / np.sqrt(max(m, 1)))
    assert v.composite == pytest.approx(v.excess * dict(correct=1.0, uncertain=0.5, wrong=0.0)[label])


def test_excess_rule_parameters_and_fallback():
    ev = _stub(30, 5.0, "correct", w=30, m=16, curve=[20, 30])          # excess 3.5
    assert decide(ev, DecisionRule(method="excess")).label == "uncertain"
    assert decide(ev, DecisionRule(method="excess", excess_min=3.0)).label == "correct"
    assert decide(ev, DecisionRule(method="excess", excess_wrong=3.6)).label == "wrong"
    veto = _stub(30, 5.0, "wrong", w=30, m=16, curve=[12, 0])
    assert decide(veto, DecisionRule(method="excess")).label == "uncertain" and not decide(veto, DecisionRule(method="excess")).sp_veto
    assert decide(veto, DecisionRule(method="excess", sp_min_peak=12)).label == "wrong"
    # no shortlist: the legacy rule decides, whatever the method says
    legacy = decide(_stub(50, 5.0, "correct"), DecisionRule(method="excess"))
    assert legacy.label == "correct" and not np.isfinite(legacy.excess) and legacy.thr == 10.0
    assert legacy == decide(_stub(50, 5.0, "correct"), LEGACY)
    with pytest.raises(ValueError):
        DecisionRule(method="gap")


# ------------------------------------------------------------------ the legacy rule
@pytest.mark.parametrize("verify,null,sp,label,verify_ok,sp_ok", [
    (50, 5.0, "correct",   "correct",   True,  True),
    (50, 5.0, "uncertain", "correct",   True,  True),     # SomaPrint only vetoes with 'wrong'
    (50, 5.0, "n/a",       "correct",   True,  True),     # SomaPrint disabled: not a rejection
    (50, 5.0, "wrong",     "uncertain", True,  False),
    (8,  5.0, "correct",   "uncertain", False, True),     # below the absolute floor (10)
    (12, 15.0, "correct",  "uncertain", False, True),     # below this plane's own chance level
    (8,  5.0, "wrong",     "wrong",     False, False),
    (10, 5.0, "correct",   "uncertain", False, True),     # strictly greater than the floor
])
def test_rule_table_legacy(verify, null, sp, label, verify_ok, sp_ok):
    v = decide(_stub(verify, null, sp), LEGACY)
    assert (v.label, v.verify_ok, v.sp_ok) == (label, verify_ok, sp_ok)
    assert v.thr == max(10.0, null)
    weight = dict(correct=1.0, uncertain=0.5, wrong=0.0)[label]
    assert v.composite == pytest.approx((verify - null) * weight)


def test_null_disabled_uses_fraction_of_batch_best():
    rule = DecisionRule(method="null", use_null=False, verify_rel_frac=0.2, verify_min_abs=10)
    evs = [_stub(200, 0.0), _stub(30, 0.0), _stub(45, 0.0)]
    vs = decide_batch(evs, rule)
    assert [v.thr for v in vs] == [40.0, 40.0, 40.0]           # 0.2 x best(200)
    assert [v.label for v in vs] == ["correct", "uncertain", "correct"]
    assert decide(evs[1], rule).thr == 10.0                    # alone: its own verify x 0.2 < floor
    assert decide(evs[1], rule, batch_max_verify=200).thr == 40.0


def test_decide_is_pure_and_deterministic():
    ev = _stub(50, 5.0, "correct")
    before = ev.to_dict()
    a = decide(ev, DecisionRule(method="excess")); b = decide(ev, DecisionRule(method="excess"))
    assert a == b and ev.to_dict() == before
    with pytest.raises(Exception):
        a.label = "wrong"                                      # Verdict is frozen


def test_rank_order_is_descending_and_stable():
    evs = [_stub(50, 5.0, "correct", 10), _stub(80, 5.0, "wrong", 99), _stub(50, 5.0, "correct", 10),
           _stub(60, 5.0, "uncertain", 5)]
    vs = decide_batch(evs, LEGACY)
    order = rank_order(evs, vs, "null")
    keys = [rank_key(evs[i], vs[i], "null") for i in order]
    assert keys == sorted(keys, reverse=True)
    assert order.index(0) < order.index(2)                     # equal keys keep input order
    assert order[-1] == 1                                      # 'wrong' -> composite 0 -> last
    # 9c: verdict tier first, then verify (not excess: a clearer runner-up is not a better match)
    evs = [_stub(110, 5.0, "correct", w=111, m=14, curve=[36, 134]),      # excess 25.9
           _stub(121, 5.0, "correct", w=121, m=25, curve=[40, 150]),      # excess 19.2, more matches
           _stub(19, 5.0, "uncertain", w=19, m=12, curve=[6]),            # uncertain
           _stub(14, 5.0, "uncertain", w=14, m=13, curve=[0])]            # wrong
    vs = decide_batch(evs, DecisionRule(method="excess"))
    assert [v.label for v in vs] == ["correct", "correct", "uncertain", "wrong"]
    assert rank_order(evs, vs, "excess") == [1, 0, 2, 3]


# ------------------------------------------------------------------ review R1: single candidate + one key shape
def test_single_candidate_is_at_most_uncertain():
    """A shortlist holding the winner alone: no losing cluster, no relative evidence. The
    absolute evidence decides between uncertain and wrong only; the legacy method (which
    never used the shortlist) is unchanged."""
    v = decide(_stub(34, 5.0, "correct", w=34, m=-1, curve=[20, 40]), DecisionRule(method="excess"))
    assert v.label == "uncertain" and v.note == SINGLE_CANDIDATE and not v.verify_ok
    assert not np.isfinite(v.excess) and v.composite == 0.0 and v.to_dict()["excess"] is None
    assert decide(_stub(8, 5.0, "correct", w=8, m=-1), DecisionRule(method="excess")).label == "wrong"        # below the floor
    veto = decide(_stub(34, 5.0, "wrong", w=34, m=-1, curve=[25, 40, 0]), DecisionRule(method="excess"))
    assert veto.label == "wrong" and veto.sp_veto                                              # SomaPrint's veto counts
    starved = decide(_stub(34, 5.0, "wrong", w=34, m=-1, curve=[11, 0]), DecisionRule(method="excess"))
    assert starved.label == "uncertain" and not starved.sp_veto                                # ... only from a real peak
    assert decide(_stub(34, 5.0, "correct", w=34, m=-1), LEGACY).label == "correct"           # legacy: untouched
    # no shortlist at all (a pose from elsewhere): still the legacy fallback
    assert decide(_stub(34, 5.0, "correct"), DecisionRule(method="excess")).label == "correct"


def test_ranking_key_has_one_shape_per_method():
    """The review's reproduction: plane 0 verify 34 with a single candidate, plane 1 verify
    100 with a runner-up at 1. The legacy composite (34.0) used to be compared with the
    excess tier (2) and plane 0 came first. Now: tier, then verify -> plane 1 first."""
    evs = [_stub(34, 0.0, "n/a", w=34, m=-1), _stub(100, 0.0, "n/a", w=100, m=1)]
    vs = decide_batch(evs, DecisionRule(method="excess"))
    assert [v.label for v in vs] == ["uncertain", "correct"]
    assert rank_order(evs, vs, "excess") == [1, 0]
    assert len({len(rank_key(e, v, "excess")) for e, v in zip(evs, vs)}) == 1
    # same tier, same verify: the plane with a runner-up (finite excess) precedes the lone one
    evs = [_stub(30, 0.0, "n/a", w=30, m=-1), _stub(30, 0.0, "n/a", w=30, m=20)]
    vs = decide_batch(evs, DecisionRule(method="excess"))
    assert [v.label for v in vs] == ["uncertain", "uncertain"] and rank_order(evs, vs, "excess") == [1, 0]


def test_legacy_ranking_is_unchanged():
    """The legacy method keeps its own key: composite = (verify - null_p95) x weight. Two
    'correct' planes: A verify 100 over a chance level of 90, B verify 50 over 5 -> B first
    (a larger lead over chance), exactly as before the review."""
    evs = [_stub(100, 90.0, "correct"), _stub(50, 5.0, "correct")]
    vs = decide_batch(evs, LEGACY)
    assert [v.label for v in vs] == ["correct", "correct"] and [v.composite for v in vs] == [10.0, 45.0]
    assert rank_order(evs, vs, "null") == [1, 0]
    assert rank_order(evs, vs, "excess") == [0, 1]             # the excess key would rank by verify


# ------------------------------------------------------------------ review R3: SomaPrint did not complete
def test_somaprint_failure_caps_correct_at_uncertain():
    good = _stub(121, 5.0, "correct", w=121, m=25, curve=[40, 150, 162])
    assert decide(good, DecisionRule(method="excess")).label == "correct"
    failed = _stub(121, 5.0, "correct", w=121, m=25, curve=[40, 150, 162], sp_status="failed",
                   sp_error="SomaPrint aborted: statistics failed at iter 3: singular covariance")
    v = decide(failed, DecisionRule(method="excess"))
    assert v.label == "uncertain" and v.verify_ok and not v.sp_veto and v.sp_status == "failed"
    assert "SomaPrint did not complete" in v.note and "statistics failed" in v.note
    # a wrong stays wrong; a stop for lack of anchors is no evidence either way
    assert decide(_stub(14, 5.0, "uncertain", w=14, m=13, sp_status="failed", sp_error="x"), DecisionRule(method="excess")).label == "wrong"
    stopped = _stub(121, 5.0, "uncertain", w=121, m=25, curve=[36], sp_status="stopped")
    assert decide(stopped, DecisionRule(method="excess")).label == "correct" and decide(stopped, DecisionRule(method="excess")).note == ""
    # the legacy method applies the same cap
    assert decide(_stub(50, 5.0, "correct", sp_status="failed", sp_error="x"), LEGACY).label == "uncertain"
    assert decide(_stub(50, 5.0, "correct", sp_status="done"), LEGACY).label == "correct"


def test_sp_status_of_and_old_exports():
    assert sp_status_of(None) == "done" and sp_status_of("") == "done"
    assert sp_status_of("insufficient anchors at iter 2: have 36, need > 100") == "stopped"
    assert sp_status_of("user_stop") == "stopped"
    for r in ("round-1 scoring failed at iter 1: n_vec (1000000) must be < N_in",
              "round-2+ scoring failed at iter 3: x", "statistics failed at iter 2: y"):
        assert sp_status_of(r) == "failed"
    # an export written before R3 has no sp_status: derived from sp_enabled / sp_error
    d = _stub(50, 5.0, "correct").to_dict()
    assert d["sp_status"] == "done" and "sp_abort" in d
    for k in ("sp_status", "sp_abort"):
        d.pop(k)
    assert Evidence.from_dict(d).sp_status == "done"
    d["sp_error"] = "RuntimeError: boom"
    assert Evidence.from_dict(d).sp_status == "failed"
    d["sp_enabled"] = False; d["sp_error"] = None
    assert Evidence.from_dict(d).sp_status == "off"


def test_evidence_records_how_somaprint_ended(synthetic_pairs, monkeypatch):
    """evidence() with the real SomaPrint: a normal run ('done'); a run SomaPrint aborts
    internally after returning normally ('failed', its own reason in sp_error / sp_abort,
    the verdict capped); an anchor-starved stop ('stopped'); an exception ('failed')."""
    A, B, truth, p, sel = _selected(synthetic_pairs, SEEDS[0])
    def ev_with(**kw):
        return evidence(sel.invivo_used, B, sel.final_transform, p, sel=sel, sp=SomaPrintParams(**kw), n_null=0)
    done = ev_with()
    assert done.sp_status == "done" and done.sp_abort is None and done.sp_error is None
    assert decide(done, DecisionRule(method="excess")).label == "correct"
    failed = ev_with(n_vec1=10 ** 6)                            # round-1 scoring raises inside SomaPrint
    assert failed.sp_status == "failed" and failed.sp_abort.startswith("round-1 scoring failed")
    assert failed.sp_error == f"SomaPrint aborted: {failed.sp_abort}"
    assert decide(failed, DecisionRule(method="excess")).label == "uncertain"
    stopped = ev_with(n_vec2=10 ** 6)                           # too few anchors for round 2
    assert stopped.sp_status == "stopped" and stopped.sp_abort.startswith("insufficient anchors")
    assert stopped.sp_error is None and decide(stopped, DecisionRule(method="excess")).label == "correct"
    raised = ev_with(sigma_um=0.0)                              # invalid options: an exception
    assert raised.sp_status == "failed" and raised.sp_error.startswith("ValueError") and raised.sp_abort is None
    assert decide(raised, DecisionRule(method="excess")).label == "uncertain"
    off = evidence(sel.invivo_used, B, sel.final_transform, p, sel=sel, sp=None, n_null=0)
    assert off.sp_status == "off" and decide(off, DecisionRule(method="excess")).label == "correct"
    # the round trip keeps the status
    assert Evidence.from_dict(failed.to_dict()).sp_status == "failed"


# ------------------------------------------------------------------ serialisation
def test_objects_round_trip():
    r = DecisionRule(method="excess", verify_min_abs=12, use_null=False, excess_min=3.5)
    assert DecisionRule.from_dict(json.loads(json.dumps(r.to_dict()))) == r
    v = decide(_stub(30, 5.0, "correct", w=30, m=16, curve=[20, 30]), r)
    assert json.loads(json.dumps(v.to_dict()))["excess"] == pytest.approx(3.5)
    assert json.loads(json.dumps(decide(_stub(), r).to_dict()))["excess"] is None      # nan -> null
    ev9 = _stub(30, 5.0, w=30, m=16)
    d9 = json.loads(json.dumps(ev9.to_dict()))
    assert d9["coarse_verify"] == 30 and d9["runner_up_coarse_verify"] == 16 and d9["excess"] == pytest.approx(3.5)
    assert Evidence.from_dict(d9).to_dict() == d9
    old = {k: v for k, v in _stub().to_dict().items() if k not in ("coarse_verify", "runner_up_coarse_verify", "excess")}
    assert not np.isfinite(Evidence.from_dict(old).excess)          # a pre-9c export still loads
    s = SomaPrintParams(in_pixel_um=1.2, n_vec1=12)
    assert SomaPrintParams.from_dict(json.loads(json.dumps(s.to_dict()))) == s
    assert s.target_pixel_um(2.0) == pytest.approx(0.6)
    ev = _stub()
    d = json.loads(json.dumps(ev.to_dict()))
    ev2 = Evidence.from_dict(d)
    assert ev2.to_dict() == d and ev2.sp_result is None
    assert "sp_result" not in d


# ------------------------------------------------------------------ on real selections
def test_evidence_agrees_with_selection(synthetic_pairs):
    A, B, truth, p, sel = _selected(synthetic_pairs, SEEDS[0])
    assert sel.ok
    ev = evidence(sel.invivo_used, B, sel.final_transform, p, sel=sel, in_pixel_um=1.31, n_null=6)
    # the verify count select_pose reported (with its precomputed context) == a fresh one
    assert ev.final_verify == sel.final_verify
    # final_inliers is THE inlier definition (count_inliers) at the final pose: distinct ex-vivo
    # cells that are the nearest neighbour within the radius of a transformed in-vivo cell
    X = ev.final_transform.apply(sel.invivo_used)
    d, j = cKDTree(B).query(X, k=1)
    assert ev.final_inliers == len(set(j[d < p.inlier_radius].tolist()))
    assert ev.final_inliers <= int((d < p.inlier_radius).sum())
    assert ev.n_in_cells == len(A) and ev.n_ex_cells == len(B)
    assert ev.used_flip == sel.used_flip
    assert len(ev.shortlist) == len(sel.shortlist) and ev.winner_index == sel.winner_index
    assert ev.shortlist[ev.winner_index]["coarse_verify"] == sel.shortlist[sel.winner_index].coarse_verify
    assert ev.runner_up == sel.runner_up.to_dict()
    assert ev.refine_history == sel.refine_history
    assert ev.n_null == 6 and 0 <= ev.null_mean <= ev.null_max and ev.null_p95 <= ev.null_max
    assert ev.null_p95 < 0.2 * ev.final_verify
    assert ev.target_pixel_um == pytest.approx(1.31 / ev.final_transform.s)
    assert not ev.sp_enabled and ev.sp_verdict == "n/a" and ev.sp_curve == []
    assert set(ev.timings) == {"inliers", "verify", "somaprint", "pair_diagnostics"}
    # no null -> chance level 0
    ev0 = evidence(sel.invivo_used, B, sel.final_transform, p, n_null=0)
    assert ev0.null_p95 == 0.0 and ev0.n_null == 0 and ev0.shortlist == [] and ev0.winner_index == -1
    assert ev0.final_verify == ev.final_verify
    # a JSON round trip of a real one
    d = json.loads(json.dumps(ev.to_dict()))
    assert Evidence.from_dict(d).to_dict() == d


def test_truth_is_correct_and_wrong_pose_fails_verify(synthetic_pairs):
    A, B, truth, p, sel = _selected(synthetic_pairs, SEEDS[0])
    sp = SomaPrintParams()
    ev = evidence(sel.invivo_used, B, sel.final_transform, p, sel=sel, sp=sp, n_null=6)
    assert ev.sp_enabled and ev.sp_error is None and ev.sp_result is not None
    assert ev.sp_verdict == "correct" and ev.sp_n_final > 150 and len(ev.sp_curve) >= 2
    assert ev.sp_curve == [int(c) for c in ev.sp_result.matched_counts_curve()]
    # 9c: the statistic comes from the shortlist -- the winner's coarse verify vs the best loser
    assert ev.coarse_verify == ev.shortlist[ev.winner_index]["coarse_verify"]
    assert ev.runner_up_coarse_verify == max(c["coarse_verify"] for i, c in enumerate(ev.shortlist) if i != ev.winner_index)
    assert ev.excess == pytest.approx((ev.coarse_verify - ev.runner_up_coarse_verify) / np.sqrt(max(ev.runner_up_coarse_verify, 1)))
    assert ev.excess > 4.0
    v = decide(ev, DecisionRule(method="excess"))
    assert v.label == "correct" and v.verify_ok and v.sp_ok and not v.sp_veto
    assert v.composite == pytest.approx(ev.excess)
    v_old = decide(ev, LEGACY)
    assert v_old.label == "correct" and v_old.composite == pytest.approx(ev.final_verify - ev.null_p95)

    rng = np.random.default_rng(3)
    Rw, tw = random_wrong_pose(rng, sel.invivo_used, B, sel.final_transform.s)
    evw = evidence(sel.invivo_used, B, SimilarityTransform(sel.final_transform.s, Rw, tw), p, sp=sp, n_null=6)
    vw = decide(evw, LEGACY)                    # a pose from outside: no shortlist -> legacy rule
    assert not vw.verify_ok and vw.label != "correct"
    assert evw.final_verify < 0.1 * ev.final_verify
    assert evw.runner_up_coarse_verify < 0 and not np.isfinite(evw.excess)
    assert decide(evw, DecisionRule(method="excess")) == vw                    # the fallback is the legacy verdict
    assert vw.label == ("wrong" if evw.sp_verdict == "wrong" else "uncertain")
    assert vw.composite <= 0.5 * max(evw.final_verify - evw.null_p95, 0.0)


def test_exported_params_reproduce_the_pose(synthetic_pairs):
    A, B, truth, p, sel = _selected(synthetic_pairs, SEEDS[1])
    p2 = AlignParams.from_dict(json.loads(json.dumps(p.to_dict())))
    sel2 = select_pose(A, B, p2)
    assert sel2.ok and sel2.used_flip == sel.used_flip and sel2.final_verify == sel.final_verify
    assert sel2.final_transform.s == sel.final_transform.s
    assert np.array_equal(sel2.final_transform.R, sel.final_transform.R) and np.array_equal(sel2.final_transform.t, sel.final_transform.t)
