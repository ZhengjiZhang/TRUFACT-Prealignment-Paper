"""Default assessment uses completed SomaPrint only; geometry ranks, never vetoes."""
import json
from dataclasses import replace

import pytest

from test_decision import _stub
from trufact_alignment.decision import DecisionRule, decide, decide_batch, rank_order
from trufact_alignment.pipeline import PipelineConfig


@pytest.mark.parametrize("sp", ["correct", "uncertain", "wrong"])
@pytest.mark.parametrize("verify", [0, 8, 413])
@pytest.mark.parametrize("w,m", [(348, 342), (100, 1), (30, -1), (-1, -1)])
def test_completed_assessment_ignores_geometry(sp, verify, w, m):
    ev = _stub(verify=verify, sp=sp, w=w, m=m, curve=[1, 0])
    before = ev.to_dict()
    verdict = decide(ev)
    assert verdict.label == sp
    assert ev.to_dict() == before
    assert verdict.verify_ok is None and verdict.thr is None and verdict.composite is None
    assert verdict.sp_ok == (sp == "correct")
    assert verdict.sp_veto == (sp == "wrong")
    assert verdict.note == ""
    exported = json.loads(json.dumps(verdict.to_dict(), allow_nan=False))
    assert exported["verify_ok"] is None and exported["composite"] is None
    # Historical thresholds and batch best have no effect on the default rule.
    assert decide(ev, DecisionRule(verify_min_abs=9999, excess_min=9999, sp_min_peak=9999),
                  batch_max_verify=99999).to_dict() == verdict.to_dict()


@pytest.mark.parametrize("status", ["failed", "stopped", "off"])
@pytest.mark.parametrize("sp", ["correct", "uncertain", "wrong"])
def test_incomplete_or_disabled_is_uncertain_even_after_negative_curve(status, sp):
    ev = _stub(sp=sp, w=1, m=100, curve=[100, 0], sp_status=status)
    ev.sp_enabled = status != "off"
    ev.sp_abort = "insufficient anchors" if status == "stopped" else None
    ev.sp_error = "statistics failed: no cutoff" if status == "failed" else None
    verdict = decide(ev)
    assert verdict.label == "uncertain" and not verdict.sp_veto and not verdict.sp_ok
    assert verdict.sp_status == status and verdict.note
    if status == "failed":
        assert ev.sp_error in verdict.note
    elif status == "stopped":
        assert ev.sp_abort in verdict.note
    else:
        assert "disabled" in verdict.note
    assert ev.sp_curve == [100, 0]  # failed evidence is retained for diagnostics


def test_missing_assessment_and_disabled_flag_do_not_accept():
    assert decide(_stub(sp="n/a")).label == "uncertain"
    assert decide(replace(_stub(), sp_enabled=False)).label == "uncertain"


def test_default_ranking_uses_tier_then_somaprint_pairs_then_verify():
    evs = [
        _stub(verify=413, sp="correct", sp_n=444, w=348, m=342),
        _stub(verify=214, sp="correct", sp_n=428, w=189, m=120),
        _stub(verify=413, sp="correct", sp_n=445, w=20, m=-1),
        _stub(verify=999, sp="uncertain", sp_n=999),
        _stub(verify=1000, sp="wrong", sp_n=1000),
        _stub(verify=413, sp="correct", sp_n=444, w=100, m=1),
        _stub(verify=10, sp="correct", sp_n=446),
        _stub(verify=414, sp="correct", sp_n=444),
    ]
    verdicts = decide_batch(evs)
    assert rank_order(evs, verdicts) == [6, 2, 7, 0, 5, 1, 4, 3]
    assert rank_order([], []) == []


def test_config_defaults_and_explicit_historical_replay():
    cfg = PipelineConfig()
    assert cfg.rule.method == "somaprint"
    assert PipelineConfig.from_dict({}).rule.method == "somaprint"
    assert PipelineConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))).rule == cfg.rule
    ev = _stub(verify=413, sp="correct", w=348, m=342)
    assert decide(ev).label == "correct"
    old = PipelineConfig.from_dict({"rule": {"method": "excess"}})
    assert decide(ev, old.rule).label == "wrong"
    for method in ("excess", "null"):
        rule = DecisionRule(method=method)
        assert DecisionRule.from_dict(rule.to_dict()).method == method


@pytest.mark.parametrize("status", ["stopped", "failed", "off"])
def test_partial_pair_counts_cannot_outrank_completed_assessment(status):
    evs = [_stub(verify=500, sp="uncertain", sp_n=999, sp_status=status),
           _stub(verify=10, sp="uncertain", sp_n=1, sp_status="done"),
           _stub(verify=600, sp="uncertain", sp_n=0, sp_status="done")]
    assert rank_order(evs, decide_batch(evs)) == [1, 2, 0]
    assert evs[0].sp_n_final == 999  # partial evidence is retained, not relabelled final
