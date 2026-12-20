"""Fixed-pose pair diagnostics preserve acceptance, identity and physical units."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from trufact_alignment.asterism import count_inliers
from trufact_alignment.pair_diagnostics import (build_pair_diagnostics,
                                                pair_rows, summary_rows)


def _build(X, B, **kwargs):
    return build_pair_diagnostics(X, B, inlier_radius=kwargs.pop("inlier_radius", 6),
                                  verify_pairs=kwargs.pop("verify_pairs", ([], [])),
                                  **kwargs)


def test_known_residuals_and_pair_identity_are_not_reassigned():
    # X already includes the chosen mirror and transform; diagnostics must not
    # mirror again, refit, or replace verify/SP pair IDs by nearest neighbours.
    X = np.array([[3., 4.], [11., 10.], [20., 20.], [30., 29.]])
    B = np.array([[0., 0.], [10., 10.], [20., 20.], [30., 30.]])
    saved_X, saved_B = X.copy(), B.copy()
    sp = SimpleNamespace(final_id1=np.array([1, 0]), final_id2=np.array([0, 1]))
    data = _build(X, B, verify_pairs=(np.array([3, 2, 0, 1]), np.array([3, 2, 0, 1])),
                  sp_result=sp, sp_status="done")
    group = data["groups"]["verify"]
    assert group["id_in"] == [3, 2, 0, 1]
    assert group["id_ex"] == [3, 2, 0, 1]
    np.testing.assert_allclose(group["distance_px"], [1, 0, 5, 1])
    np.testing.assert_allclose([group["angle_deg"][i] for i in [0, 2, 3]],
                               [180, np.degrees(np.arctan2(3, 4)), 90])
    assert group["angle_deg"][1] is None
    assert group["median_px"] == 1
    assert group["p90_px"] == pytest.approx(3.8)
    assert data["groups"]["somaprint"]["id_in"] == [1, 0]
    assert data["groups"]["somaprint"]["id_ex"] == [0, 1]
    np.testing.assert_allclose(data["groups"]["somaprint"]["distance_px"],
                               [np.hypot(11, 10), np.hypot(-7, -6)])
    np.testing.assert_array_equal(X, saved_X)
    np.testing.assert_array_equal(B, saved_B)
    json.dumps(data, allow_nan=False)


def _existing_count(X, B, radius):
    identity = dict(s=np.array([1.]), R=np.eye(2)[None], t=np.zeros((1, 2)))
    return int(count_inliers(identity, X, B, radius, backend="numba")[0])


def test_inliers_match_existing_count_with_duplicates_ties_and_strict_radius():
    X = np.array([[0., 2.], [0., 1.], [0., -1.], [10., 11.], [20., 23.]])
    B = np.array([[0., 0.], [0., 0.], [10., 10.], [20., 20.]])
    group = _build(X, B, inlier_radius=3)["groups"]["inliers"]
    assert group["n_pairs"] == _existing_count(X, B, 3) == 2
    assert group["id_in"] == [1, 3]  # closest claimant; equal-distance tie uses A1
    assert group["id_ex"] == [0, 2]  # duplicated B location uses lowest B index
    assert group["duplicates_discarded"] == 2
    assert group["distance_px"] == [1., 1.]


def test_equidistant_distinct_targets_use_lowest_index():
    X = np.array([[0., 0.], [0., 1.]])
    B = np.array([[0., -1.], [0., 1.]])
    group = _build(X, B, inlier_radius=2)["groups"]["inliers"]
    assert group["n_pairs"] == _existing_count(X, B, 2) == 2
    assert group["id_in"] == [0, 1]
    assert group["id_ex"] == [0, 1]


@pytest.mark.parametrize("radius", [0.3, 2., 12.])
def test_inlier_count_matches_scorer_for_irregular_point_clouds(radius):
    rng = np.random.default_rng(814)
    X = rng.normal(size=(200, 2)) * 30
    B = rng.normal(size=(300, 2)) * 30
    group = _build(X, B, inlier_radius=radius)["groups"]["inliers"]
    assert group["n_pairs"] == _existing_count(X, B, radius)
    assert len(set(group["id_ex"])) == group["n_pairs"]


@pytest.mark.parametrize("status", ["off", "stopped", "failed"])
def test_incomplete_somaprint_never_exports_provisional_pairs(status):
    sp = SimpleNamespace(final_id1=np.array([0]), final_id2=np.array([0]))
    data = _build([[0, 0]], [[1, 0]], sp_result=sp, sp_status=status)
    group = data["groups"]["somaprint"]
    assert group["status"] == status
    assert group["n_pairs"] == 0
    assert group["id_in"] == group["distance_px"] == []
    assert group["median_px"] is None and group["p90_px"] is None
    assert not any(row["group"] == "somaprint" for row in pair_rows(data))
    assert summary_rows(data)[-1]["status"] == status


@pytest.mark.parametrize("X,B", [([], []), ([[1, 2]], []), ([], [[1, 2]])])
def test_empty_clouds_are_json_ready(X, B):
    data = _build(X, B)
    assert all(group["n_pairs"] == 0 for group in data["groups"].values())
    assert pair_rows(data) == []
    assert all(row["median_distance"] is None for row in summary_rows(data))
    json.dumps(data, allow_nan=False)


def test_unit_conversion_preserves_pair_ids_and_swaps_rc_to_xy():
    data = _build([[13, 24]], [[10, 20]], verify_pairs=([0], [0]), target_pixel_um=2.5)
    px = pair_rows(data)[0]
    um = pair_rows(data, unit="um")[0]
    assert px["aligned_x"] == 24 and px["aligned_y"] == 13
    assert px["dx"] == 4 and px["dy"] == 3
    for field in ("aligned_x", "aligned_y", "target_x", "target_y", "dx", "dy", "distance"):
        assert um[field] == px[field] * 2.5
    assert um["id_in"] == px["id_in"] == 0
    assert um["id_ex"] == px["id_ex"] == 0
    assert um["angle_deg"] == px["angle_deg"]
    assert summary_rows(data, unit="um")[0]["median_distance"] == 12.5
    assert data["groups"]["inliers"]["distance_px"] == [5.]


@pytest.mark.parametrize("calibration", [None, 0, -1, np.nan, np.inf])
def test_missing_or_invalid_calibration_never_claims_micrometres(calibration):
    data = _build([[0, 0]], [[0, 0]], target_pixel_um=calibration)
    assert data["target_pixel_um"] is None
    with pytest.raises(ValueError, match="target_pixel_um"):
        summary_rows(data, unit="um")
    with pytest.raises(ValueError, match="target_pixel_um"):
        pair_rows(data, unit="um")
    json.dumps(data, allow_nan=False)


def test_completed_serialized_somaprint_keeps_exact_pairs():
    data = _build([[0, 0], [10, 10]], [[0, 1], [11, 10]],
                  sp_result={"final_id1": [1, 0], "final_id2": [1, 0]}, sp_status="done")
    rows = [row for row in pair_rows(data) if row["group"] == "somaprint"]
    assert [(row["id_in"], row["id_ex"]) for row in rows] == [(1, 1), (0, 0)]
    assert [row["angle_deg"] for row in rows] == [-90., 180.]


def test_rejects_invalid_coordinates_and_pair_ids():
    with pytest.raises(ValueError, match="finite"):
        _build([[np.nan, 0]], [[0, 0]])
    with pytest.raises(ValueError, match="out-of-range"):
        _build([[0, 0]], [[0, 0]], verify_pairs=([1], [0]))
    with pytest.raises(ValueError, match="integer"):
        _build([[0, 0]], [[0, 0]], verify_pairs=([0.5], [0]))
    with pytest.raises(ValueError, match="same number"):
        _build([[0, 0]], [[0, 0]], verify_pairs=([0], []))
