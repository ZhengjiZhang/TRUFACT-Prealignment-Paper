"""Pair diagnostic plots preserve coordinates, calibration, and missing results."""
from copy import deepcopy

import matplotlib.pyplot as plt
from matplotlib.quiver import Quiver
import numpy as np
import pytest

from trufact_alignment.pair_figures import residual_distributions, residual_vectors


def _diagnostics():
    groups = {}
    for name, offset in (("inliers", 0), ("verify", 20), ("somaprint", 40)):
        target = np.array([[10, 30], [20, 40]], dtype=float) + offset
        residual = np.array([[3, 4], [-6, 8]], dtype=float)
        groups[name] = {
            "status": "done", "n_pairs": 2, "id_in": [0, 1], "id_ex": [0, 1],
            "target_rc": target.tolist(), "aligned_rc": (target + residual).tolist(),
            "residual_rc": residual.tolist(), "distance_px": [5., 10.],
            "angle_deg": [36.87, -36.87], "median_px": 7.5, "p90_px": 9.5,
        }
    return {"coordinate_order": "row,col", "residual_definition": "aligned_in_vivo - ex_vivo",
            "inlier_radius_px": 12., "target_pixel_um": .5, "groups": groups}


def test_ecdf_and_components_use_same_units_and_leave_payload_unchanged():
    diagnostics = _diagnostics()
    before = deepcopy(diagnostics)
    fig = residual_distributions(diagnostics, unit="um")
    try:
        distance_ax, component_ax = fig.axes
        curves = [line for line in distance_ax.lines if "n=" in line.get_label()]
        assert len(curves) == 3
        for curve in curves:
            np.testing.assert_allclose(curve.get_xdata(), [2.5, 5.])
            np.testing.assert_allclose(curve.get_ydata(), [.5, 1.])
        np.testing.assert_allclose(distance_ax.lines[-1].get_xdata(), [6., 6.])
        for scatter in component_ax.collections:
            np.testing.assert_allclose(scatter.get_offsets(), [[2., 1.5], [4., -3.]])
        assert component_ax.yaxis_inverted()
        assert component_ax.get_aspect() == 1
        assert "µm" in component_ax.get_xlabel()
        assert diagnostics == before
    finally:
        plt.close(fig)


@pytest.mark.parametrize("status", ["off", "stopped", "failed"])
def test_incomplete_groups_do_not_plot_stale_pairs_or_fake_zero_ecdf(status):
    diagnostics = _diagnostics()
    diagnostics["groups"]["somaprint"]["status"] = status
    diagnostics["groups"]["verify"].update(n_pairs=0)
    fig = residual_distributions(diagnostics)
    vector_fig = residual_vectors(diagnostics)
    try:
        curves = [line for line in fig.axes[0].lines if "n=" in line.get_label()]
        assert len(curves) == 1
        assert len(fig.axes[1].collections) == 1
        text = "\n".join(item.get_text() for item in fig.axes[0].texts)
        assert f"Unavailable ({status})" in text
        assert "No pairs" in text
        assert not vector_fig.axes[1].collections
        assert not vector_fig.axes[2].collections
    finally:
        plt.close(fig)
        plt.close(vector_fig)


def test_vector_origins_directions_scale_and_shared_axes():
    diagnostics = _diagnostics()
    before = deepcopy(diagnostics)
    fig = residual_vectors(diagnostics, unit="um")
    try:
        for ax, offset in zip(fig.axes, (0, 20, 40)):
            quiver = next(item for item in ax.collections if isinstance(item, Quiver))
            np.testing.assert_allclose(quiver.X, (np.array([30, 40]) + offset) * .5)
            np.testing.assert_allclose(quiver.Y, (np.array([10, 20]) + offset) * .5)
            np.testing.assert_allclose(quiver.U, [2., 4.])
            np.testing.assert_allclose(quiver.V, [1.5, -3.])
            assert quiver.scale == 1 and quiver.scale_units == "xy" and quiver.angles == "xy"
            assert ax.yaxis_inverted() and ax.get_aspect() == 1
            np.testing.assert_allclose(ax.get_xlim(), fig.axes[0].get_xlim())
            np.testing.assert_allclose(ax.get_ylim(), fig.axes[0].get_ylim())
        fig.canvas.draw()
        assert diagnostics == before
    finally:
        plt.close(fig)


@pytest.mark.parametrize("plotter", [residual_distributions, residual_vectors])
def test_empty_completed_groups_are_labelled_without_measured_points(plotter):
    diagnostics = _diagnostics()
    for group in diagnostics["groups"].values():
        group.update(n_pairs=0)
    fig = plotter(diagnostics)
    try:
        assert all(not ax.collections for ax in fig.axes)
        assert any("No pairs" in text.get_text() for ax in fig.axes for text in ax.texts)
        fig.canvas.draw()
    finally:
        plt.close(fig)


def test_micrometre_units_require_real_calibration():
    diagnostics = _diagnostics()
    diagnostics["target_pixel_um"] = None
    with pytest.raises(ValueError, match="target_pixel_um"):
        residual_distributions(diagnostics, unit="um")
