"""Batch completion is independent of SomaPrint's correctness label."""
import pytest

from trufact_alignment.pipeline import PipelineConfig, PipelineResult, rank
from test_decision import _stub


@pytest.mark.parametrize("statuses,enabled,completed,no_completed,failed_all", [
    (["stopped"], True, 0, True, False),
    (["stopped", "failed"], True, 0, True, False),
    (["failed"], True, 0, True, True),
    (["done", "failed"], True, 1, False, False),
    (["done"], True, 1, False, False),
    (["off"], False, 0, False, False),
    ([], True, 0, False, False),
])
def test_batch_completion(statuses, enabled, completed, no_completed, failed_all):
    cfg = PipelineConfig() if enabled else PipelineConfig(somaprint=None)
    rows = [dict(ok=True, evidence=_stub(sp_status=s, sp="wrong")) for s in statuses]
    res = PipelineResult(cfg=cfg, inputs=None, planes=rows)
    rank(res)
    assert res.somaprint_completed == completed
    assert res.somaprint_no_completed is no_completed
    assert res.somaprint_failed_all is failed_all
    assert res.somaprint_failures == statuses.count("failed")
    # A completed wrong verdict is still a completed assessment, never an execution failure.
    assert all(r["assessment_final"] == ("wrong" if r["evidence"].sp_status == "done" else "uncertain")
               for r in rows)


@pytest.mark.parametrize("reason", ["insufficient anchors at iter 2: have 3, need > 10", "user_stop"])
def test_stopped_reason_is_retained(reason):
    ev = _stub(sp_status="stopped")
    ev.sp_abort = reason
    res = PipelineResult(cfg=PipelineConfig(), inputs=None, planes=[dict(ok=True, evidence=ev)])
    rank(res)
    assert res.somaprint_no_completed
    assert reason in res.ok[0]["note"]
    assert ev.to_dict()["sp_abort"] == reason
