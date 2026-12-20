# -*- coding: utf-8 -*-
"""Deterministic synthetic in-vivo / ex-vivo point-cloud pairs with known ground truth.

Used by make_golden.py (to freeze the CURRENT behaviour of the core functions) and by
the baseline tests (identity / known-transform recovery). Everything is seeded, so the
same seed always yields the same pair on any machine.

Coordinate convention follows the GUI: points are (row, col) = (y, x) in pixels.
Transform convention follows the core: B = s * (A @ R.T) + t.
"""
from __future__ import annotations
import numpy as np


def _poisson_disc(rng, n, width, height, min_sep, max_tries=200000):
    """Rejection-sample n points with pairwise separation >= min_sep."""
    pts = np.empty((0, 2), float)
    tries = 0
    while len(pts) < n and tries < max_tries:
        tries += 1
        cand = rng.random(2) * [height, width]
        if len(pts) == 0 or np.min(np.hypot(*(pts - cand).T)) >= min_sep:
            pts = np.vstack([pts, cand])
    if len(pts) < n:
        raise RuntimeError(f"could only place {len(pts)}/{n} points at min_sep={min_sep}")
    return pts


def rot2d(theta_deg):
    a = np.deg2rad(theta_deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], float)


def mirror(P):
    """Mirror that matches verify_select.default_flip (negate column 0)."""
    Q = np.asarray(P, float).copy()
    Q[:, 0] = -Q[:, 0]
    return Q


def make_pair(seed, n_a=600, field=(1024, 1024), min_sep=8.0, noise_px=0.5,
              dropout=0.30, clutter=3.0, flip=None):
    """Build one (A, B, truth) triple.

    A       : n_a in-vivo points in a field of (height, width) px.
    B       : the retained A points mapped by a random similarity (s in [0.8, 1.25],
              theta in [0, 360), optional mirror) + Gaussian noise, with `dropout`
              fraction of A removed and `clutter` x n_a extra random points added.
    truth   : dict(s, theta_deg, R, t, flip, keep_idx, b_idx_of_a) where b_idx_of_a[i]
              is the index in B of A[i] (or -1 if dropped).
    """
    rng = np.random.default_rng(seed)
    H, W = field
    A = _poisson_disc(rng, n_a, W, H, min_sep)

    s = float(rng.uniform(0.8, 1.25))
    theta = float(rng.uniform(0.0, 360.0))
    R = rot2d(theta)
    if flip is None:
        flip = bool(seed % 2 == 1)
    A_src = mirror(A) if flip else A

    keep = rng.random(n_a) >= dropout
    keep_idx = np.where(keep)[0]
    # translation chosen so the mapped cloud lands in a positive field
    mapped = s * (A_src @ R.T)
    t = -mapped.min(0) + 50.0 + rng.random(2) * 20.0
    B_true = mapped[keep] + t + rng.normal(0.0, noise_px, (len(keep_idx), 2))

    # clutter: extra ex-vivo cells never seen in-vivo (density mismatch)
    n_clutter = int(round(clutter * n_a))
    lo, hi = B_true.min(0) - 30.0, B_true.max(0) + 30.0
    clut = lo + rng.random((n_clutter, 2)) * (hi - lo)
    # drop clutter points that fall too close to a true cell (keeps min separation)
    from scipy.spatial import cKDTree
    d, _ = cKDTree(B_true).query(clut, k=1)
    clut = clut[d >= min_sep * 0.6]

    B = np.vstack([B_true, clut])
    perm = rng.permutation(len(B))
    B = B[perm]
    inv = np.empty(len(B), int); inv[perm] = np.arange(len(B))
    b_idx_of_a = np.full(n_a, -1, int)
    b_idx_of_a[keep_idx] = inv[np.arange(len(keep_idx))]

    truth = dict(s=s, theta_deg=theta, R=R, t=t, flip=flip,
                 keep_idx=keep_idx, b_idx_of_a=b_idx_of_a)
    return A, B, truth


def perturb_pose(rng, s, R, t, dtheta_deg=2.0, ds_frac=0.03, dt_px=5.0):
    """A slightly wrong pose near the truth (for refinement fixtures)."""
    Rp = R @ rot2d(rng.uniform(-dtheta_deg, dtheta_deg))
    sp = s * (1.0 + rng.uniform(-ds_frac, ds_frac))
    tp = t + rng.uniform(-dt_px, dt_px, 2)
    return sp, Rp, tp


def random_wrong_pose(rng, A, B, s):
    """A plausible-but-wrong pose: same scale, random rotation, lands on the B cloud."""
    R = rot2d(rng.uniform(0.0, 360.0))
    Ap0 = s * (A @ R.T)
    lo, hi = B.min(0), B.max(0)
    target = lo + rng.random(2) * (hi - lo)
    return R, target - Ap0.mean(0)


def pose_error(s_est, R_est, truth):
    """(scale error fraction, rotation error deg) vs. truth."""
    ds = abs(s_est - truth["s"]) / truth["s"]
    Rd = np.asarray(R_est, float) @ truth["R"].T
    dtheta = abs(np.degrees(np.arctan2(Rd[1, 0], Rd[0, 0])))
    return ds, dtheta


def correspondence_residual(s, R, t, A_src, B, truth):
    """Median distance (px) between pose(A_i) and its TRUE partner B_j over retained cells.
    `A_src` must be the cloud the pose was estimated on (mirrored if truth['flip'])."""
    keep = truth["keep_idx"]
    P = s * (np.asarray(A_src, float)[keep] @ np.asarray(R, float).T) + np.asarray(t, float)
    Q = np.asarray(B, float)[truth["b_idx_of_a"][keep]]
    return float(np.median(np.hypot(*(P - Q).T)))


# The five fixture pairs used throughout the test-suite (seed, n_a).
FIXTURE_SPECS = [(0, 300), (1, 600), (2, 1000), (3, 600), (4, 300)]
