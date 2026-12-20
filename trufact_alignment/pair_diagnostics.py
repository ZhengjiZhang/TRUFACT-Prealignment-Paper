"""Pair residuals at a fixed final transform, shared by scripts and front ends.

These measurements describe the accepted pairs; they do not refit a transform,
rerun SomaPrint, or change an assessment. Coordinates and distances in the saved
record are always in ex-vivo pixels, in (row, col) order.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy.spatial import cKDTree


GROUP_LABELS = {"inliers": "Final inliers", "verify": "Final verify",
                "somaprint": "SomaPrint final pairs"}


def _points(value, name):
    points = np.asarray(value, dtype=float)
    if points.size == 0:
        points = points.reshape(0, 2)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError(f"{name} must contain finite (row, col) coordinates")
    return points


def _indices(value, size, name):
    ids = np.asarray(value)
    if ids.size == 0:
        return np.empty(0, dtype=np.int64)
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError(f"{name} must be a one-dimensional integer index array")
    if np.any(ids < 0) or np.any(ids >= size):
        raise ValueError(f"{name} contains an out-of-range cell index")
    return ids.astype(np.int64, copy=False)


def _group(X, B, id_in=(), id_ex=(), *, status="done"):
    ia = _indices(id_in, len(X), "id_in")
    jb = _indices(id_ex, len(B), "id_ex")
    if len(ia) != len(jb):
        raise ValueError("id_in and id_ex must identify the same number of pairs")
    aligned, target = X[ia], B[jb]
    residual = aligned - target
    distance = np.hypot(residual[:, 0], residual[:, 1])
    angles = np.degrees(np.arctan2(residual[:, 0], residual[:, 1]))
    return {
        "status": status, "n_pairs": int(len(ia)),
        "id_in": ia.tolist(), "id_ex": jb.tolist(),
        "aligned_rc": aligned.tolist(), "target_rc": target.tolist(),
        "residual_rc": residual.tolist(), "distance_px": distance.tolist(),
        "angle_deg": [float(a) if d > 0 else None for a, d in zip(angles, distance)],
        "median_px": float(np.median(distance)) if len(distance) else None,
        "p90_px": float(np.percentile(distance, 90)) if len(distance) else None,
    }


def _inlier_pairs(X, B, radius):
    """Distinct B hits as in count_inliers; retain each hit's closest A claimant."""
    if not len(X) or not len(B):
        return [], [], 0
    neighbors = cKDTree(B).query_ball_point(X, np.nextafter(radius, np.inf),
                                          return_sorted=True)
    representatives = {}
    n_hits = 0
    for ia, candidates in enumerate(neighbors):
        if not candidates:
            continue
        delta = X[ia] - B[candidates]
        # Match the scorer's sqrt/dr*dr arithmetic and strict radius boundary.
        distances = np.sqrt(delta[:, 0] * delta[:, 0] + delta[:, 1] * delta[:, 1])
        nearest = int(np.argmin(distances))
        distance = float(distances[nearest])
        if distance >= radius:
            continue
        jb = candidates[nearest]  # sorted B indices break nearest-neighbour ties
        n_hits += 1
        previous = representatives.get(jb)
        if previous is None or distance < previous[0]:
            representatives[jb] = (distance, ia)
    # Iterating A in index order also breaks equal-distance claimant ties by A ID.
    id_ex = sorted(representatives)
    id_in = [representatives[jb][1] for jb in id_ex]
    return id_in, id_ex, n_hits - len(id_ex)


def build_pair_diagnostics(X, B, *, inlier_radius, verify_pairs,
                           sp_result=None, sp_status="off", target_pixel_um=None):
    """Measure inlier, verify and completed SomaPrint pairs at the same final pose.

    X is already transformed into B's (row, col) coordinates, including the
    selected mirror operation. verify_pairs is the exact (id_in, id_ex) tuple
    accepted by the final verification pass. SomaPrint IDs refer to these same
    arrays. Their order and identity are preserved; incomplete SomaPrint runs
    have empty diagnostics, even when they contain provisional final IDs.

    Pixel calibration is optional. Invalid/missing calibration is stored as None
    so callers cannot accidentally label pixel distances as micrometres. Angles
    are clockwise from +column in image coordinates; zero residual has no angle.
    Cell IDs are zero-based indices into X and B, not segmentation label values.
    """
    X, B = _points(X, "X"), _points(B, "B")
    radius = float(inlier_radius)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("inlier_radius must be finite and positive")
    if sp_status not in ("done", "off", "stopped", "failed"):
        raise ValueError("sp_status must be done, off, stopped or failed")
    pixel_um = None if target_pixel_um is None else float(target_pixel_um)
    if pixel_um is not None and (not np.isfinite(pixel_um) or pixel_um <= 0):
        pixel_um = None

    id_in, id_ex, discarded = _inlier_pairs(X, B, radius)
    inliers = _group(X, B, id_in, id_ex)
    inliers.update(representative_policy="closest_in_vivo_per_ex_vivo; ties=lowest_index",
                   duplicates_discarded=discarded)
    verify = _group(X, B, *verify_pairs)
    sp_ids = ((), ())
    if sp_status == "done":
        if sp_result is None:
            raise ValueError("a completed SomaPrint run requires sp_result")
        if isinstance(sp_result, Mapping):
            sp_ids = (sp_result.get("final_id1"), sp_result.get("final_id2"))
        else:
            sp_ids = (sp_result.final_id1, sp_result.final_id2)
        if sp_ids[0] is None and sp_ids[1] is None:
            sp_ids = ((), ())
    somaprint = _group(X, B, *sp_ids, status=sp_status)
    return {
        "coordinate_order": "row,col",
        "residual_definition": "aligned_in_vivo - ex_vivo",
        "angle_convention": "clockwise from +column; null for zero residual",
        "inlier_radius_px": radius, "target_pixel_um": pixel_um,
        "groups": {"inliers": inliers, "verify": verify, "somaprint": somaprint},
    }


def _unit_factor(diagnostics, unit):
    if unit == "px":
        return 1.0
    if unit != "um":
        raise ValueError("unit must be 'px' or 'um'")
    pixel_um = diagnostics.get("target_pixel_um")
    if pixel_um is None or not np.isfinite(pixel_um) or pixel_um <= 0:
        raise ValueError("micrometre distances require a valid target_pixel_um")
    return float(pixel_um)


def summary_rows(diagnostics, unit="px"):
    """Three summary records for a table or CSV; distance fields use `unit`."""
    factor = _unit_factor(diagnostics, unit)
    rows = []
    for name, group in diagnostics["groups"].items():
        rows.append({"group": name, "status": group["status"],
                     "n_pairs": group["n_pairs"],
                     "median_distance": (None if group["median_px"] is None
                                         else group["median_px"] * factor),
                     "p90_distance": (None if group["p90_px"] is None
                                      else group["p90_px"] * factor),
                     "unit": unit})
    return rows


def pair_rows(diagnostics, unit="px"):
    """One record per pair, with x=column and y=row, suitable for CSV export.

    All coordinates, dx, dy and distance use `unit`; angle_deg and cell IDs do
    not change. Empty or incomplete groups have no pair records (summary_rows
    still includes their status).
    """
    factor = _unit_factor(diagnostics, unit)
    rows = []
    for name, group in diagnostics["groups"].items():
        for i in range(group["n_pairs"]):
            aligned, target, residual = (group[key][i] for key in
                                         ("aligned_rc", "target_rc", "residual_rc"))
            rows.append({
                "group": name, "status": group["status"],
                "id_in": group["id_in"][i], "id_ex": group["id_ex"][i],
                "aligned_x": aligned[1] * factor, "aligned_y": aligned[0] * factor,
                "target_x": target[1] * factor, "target_y": target[0] * factor,
                "dx": residual[1] * factor, "dy": residual[0] * factor,
                "distance": group["distance_px"][i] * factor,
                "angle_deg": group["angle_deg"][i], "unit": unit,
            })
    return rows
