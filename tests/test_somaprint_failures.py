"""A3/A4: failed statistics are missing evidence, never measured zero matches."""
import numpy as np
import pandas as pd
import pytest

from somaprint import iterative, MatchStatisticsResult, SomaprintOptions
from somaprint._scores import CandidateScores
from trufact_alignment.decision import evidence, decide, SomaPrintParams
from trufact_alignment.verify_select import AlignParams, SimilarityTransform


def _statistics(monkeypatch, counts, *, final_failed=False):
    steps = iter(counts)
    def stats(*args, **kwargs):
        final = kwargs.get("use_posterior_for_final", False)
        n = (None if final_failed else 0) if final else next(steps)
        if n is None:
            return MatchStatisticsResult(fit_ok=False, error_message="no cutoff found")
        return MatchStatisticsResult(
            fit_ok=True, n_accepted=n, id_accepted_1=np.arange(n), id_accepted_2=np.arange(n),
            per_pair_table=pd.DataFrame({"accepted": [True] * n, "score": [1.] * n}))
    def scores(*args, **kwargs):
        columns = np.tile(np.arange(64), (64, 1))
        return tuple(CandidateScores(columns, np.ones((64, 64)), (64, 64))
                     for _ in range(2))
    monkeypatch.setattr(iterative, "match_statistics_and_accept", stats)
    monkeypatch.setattr(iterative, "_accept_from_fitted_statistics", stats)
    monkeypatch.setattr(iterative, "compute_somaprint_round1", scores)
    monkeypatch.setattr(iterative, "compute_somaprint_round2plus", scores)


@pytest.mark.parametrize("counts,final_failed,curve,status,label", [
    ([30, 40, 40], True, [30, 40, 40], "failed", "uncertain"),
    ([30, 40, None], False, [30, 40], "failed", "uncertain"),
    ([30, 10, None], False, [30, 10], "failed", "uncertain"),  # unfinished run: keep curve, withhold assessment
    ([30, 40, 0], False, [30, 40, 0], "done", "wrong"),  # genuinely measured collapse
    ([30, 40, 40], False, [30, 40, 40], "done", "correct"),  # final zero is not a failure
])
def test_statistics_outcome_reaches_decision(monkeypatch, counts, final_failed, curve, status, label):
    _statistics(monkeypatch, counts, final_failed=final_failed)
    xy = np.array([(x * 10., y * 10.) for x in range(8) for y in range(8)])
    ev = evidence(xy, xy, SimilarityTransform(1., np.eye(2), np.zeros(2)),
                  AlignParams(scale_prior=1., scale_band_abs=.2, inlier_radius=3.),
                  sp=SomaPrintParams(nitermax=3, n_vec2=2), n_null=0)
    ev.coarse_verify = 40
    ev.runner_up_coarse_verify = 5
    assert ev.sp_status == status and ev.sp_curve == curve
    assert decide(ev).label == label
    exported = ev.sp_result.to_dict()
    if status == "failed":
        assert "no cutoff found" in ev.sp_error and exported["aborted_reason"]
    if counts[-1] is None:
        assert not exported["iterations"][-1]["statistics_ok"]
        assert exported["matched_counts_curve"] == counts[:-1]
        from somaprint.visualization import plot_matched_count_curve, plot_iteration_convergence
        import matplotlib.pyplot as plt
        fig = plot_matched_count_curve(ev.sp_result)
        assert list(fig.axes[0].lines[0].get_ydata()) == curve
        plt.close(fig)
        fig = plot_iteration_convergence(ev.sp_result)
        assert np.isnan(fig.axes[0].lines[0].get_ydata()[-1])
        plt.close(fig)


def test_user_stop_keeps_valid_statistics(monkeypatch):
    _statistics(monkeypatch, [30])
    xy = np.zeros((64, 2))
    result = iterative.run_somaprint(xy, xy, SomaprintOptions(), stop_flag=lambda: True)
    assert result.aborted_reason == "user_stop"
    assert result.iterations[-1].statistics_ok
    assert result.matched_counts_curve() == [30]
