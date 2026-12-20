"""Final-pose diagnostics reuse the real verifier and remain export-only evidence."""
import json
from dataclasses import replace

import numpy as np
import pytest

from trufact_alignment.neighbor_verify import verification_score, confirmed_pairs
from trufact_alignment.decision import evidence, Evidence, decide, rank_key
from trufact_alignment.verify_select import AlignParams, SimilarityTransform


@pytest.mark.parametrize("n", [0, 4, 80])
def test_optional_verification_pairs_preserve_existing_score(n):
    rng = np.random.default_rng(3)
    A = rng.uniform(0, 150, (n, 2))
    B = A + rng.normal(0, .2, A.shape)
    args = (A, B, np.eye(2), np.zeros(2), 1.)
    plain = verification_score(*args, n_null=3)
    with_pairs = verification_score(*args, n_null=3, return_pairs=True)
    ia, jb = with_pairs.pop("pair_indices")
    assert plain == with_pairs
    expected = confirmed_pairs(*args)
    np.testing.assert_array_equal(ia, expected[0])
    np.testing.assert_array_equal(jb, expected[1])
    assert len(ia) == plain["confirmed"]


def test_evidence_diagnostics_export_and_legacy_reading():
    rng = np.random.default_rng(6)
    A = np.column_stack(np.unravel_index(np.arange(60), (6, 10))) * 10.
    A += rng.uniform(0, 2, A.shape)
    # Already mirrored input: the diagnostic must not mirror it a second time.
    A[:, 1] = 120 - A[:, 1]
    transform = SimilarityTransform(1.5, np.array([[0., -1.], [1., 0.]]), np.array([200., 10.]))
    X = transform.s * (A @ transform.R.T) + transform.t
    B = X + [.2, -.3]
    params = AlignParams(scale_prior=1.5, scale_band_abs=.1, inlier_radius=3.)
    ev = evidence(A, B, transform, params, sp=None, n_null=0, in_pixel_um=1.5)
    groups = ev.pair_diagnostics["groups"]
    assert groups["inliers"]["n_pairs"] == ev.final_inliers == 60
    assert groups["verify"]["n_pairs"] == ev.final_verify == 60
    np.testing.assert_allclose(groups["verify"]["residual_rc"], np.tile([-.2, .3], (60, 1)))
    assert groups["somaprint"]["status"] == "off" and groups["somaprint"]["median_px"] is None
    assert ev.pair_diagnostics["target_pixel_um"] == 1.
    exported = json.loads(json.dumps(ev.to_dict()))
    assert Evidence.from_dict(exported).pair_diagnostics == ev.pair_diagnostics
    exported.pop("pair_diagnostics")
    assert Evidence.from_dict(exported).pair_diagnostics is None
    without = replace(ev, pair_diagnostics=None)
    assert decide(ev).to_dict() == decide(without).to_dict()
    assert rank_key(ev, decide(ev)) == rank_key(without, decide(without))
