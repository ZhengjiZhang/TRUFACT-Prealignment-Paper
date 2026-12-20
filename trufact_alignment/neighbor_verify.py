# -*- coding: utf-8 -*-
"""
neighbor_verify.py -- the neighbour-constellation verify: the correctness check for a 2D
alignment (somaprint_verify.py until Issue 10; it is not SomaPrint, that is the somaprint package).

Given an alignment (transform s*(A@R.T)+t mapping in-vivo A onto ex-vivo B), count
the matches that are BOTH a spatial inlier AND a local-constellation (neighbour-vector)
shape match. Structureless coincidences in dense tissue pass the spatial test but FAIL
the shape test, so a wrong alignment collapses to ~0 confirmed matches while a correct
one keeps many -- separating correct from wrong far more sharply than a raw match count.

Thresholds are scale-adaptive (expressed as fractions of the ex-vivo median cell
spacing), so it works across datasets without hand-tuned pixel values.

Implementation note (Issue 1 of the refactor): the per-cell constellation matching runs in
one numba ``@njit`` kernel (``_best_match_kernel``) shared by ``verification_score`` and
``confirmed_pairs``. It reproduces the original pure-numpy float32 arithmetic exactly, so
counts and pairs are integer-identical to the pre-refactor code (tests/test_verify_backend.py).
Ex-vivo neighbourhoods are cached in CSR form by ``make_verify_context``; reuse the context
across candidate poses -- that is where the ~10x speed-up lives.
"""
from __future__ import annotations
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree
from numba import njit
from trufact_alignment.asterism import umeyama, _build_grid, _mutual_nn


def _knn_vectors(P, k):
    """Per point: the k nearest-neighbour VECTORS (N,k,2) AND the radius to the k-th
    neighbour (N,). The radius sets each cell's own local length scale."""
    d, idx = cKDTree(P).query(P, k=k + 1)
    vecs = (P[idx[:, 1:]] - P[:, None]).astype(np.float32)
    return vecs, d[:, -1].astype(float)


@lru_cache(maxsize=2)
def _source_neighbours(raw, k):
    """Cache indices and the minimum gap, including one beyond the cut."""
    A = np.frombuffer(raw, dtype=np.float64).reshape(-1, 2)
    d, idx = cKDTree(A).query(A, k=k + 2)
    return idx[:, 1:-1].copy(), np.diff(d, axis=1).min(), np.abs(A).max()


def _pose_vectors(A, Ap, R, t, s, k):
    """Reuse only an unambiguous neighbour order under a 2D similarity.

    For a nearly orthogonal R the relative change in length before scaling
    is bounded by the norm of R.T @ R - I. In 2D its spectral norm is at
    most twice its largest entry. The gap guard also covers rounding the
    transformed coordinates, including cancellation from translation. On
    ties or ill-conditioned transforms query the transformed points as usual.
    Always difference the actual transformed float64 positions before casting.
    """
    if (len(A) >= 256 and A.shape[1] == 2 and 0 < k < len(A) - 1
            and len(A) * (k + 2) <= 500_000 and Ap.dtype == np.float64
            and R.shape == (2, 2) and t.shape == (2,) and np.ndim(s) == 0
            and 1.e-60 < abs(s) < 1.e60 and np.isfinite(t).all()
            and np.max(np.abs(R)) < 2.
            and np.max(np.abs(R.T @ R - np.eye(2))) < 1.e-12):
        idx, gap, extent = _source_neighbours(A.tobytes(), k)
        magnitude = max(1., extent, np.max(np.abs(t)) / abs(s))
        if magnitude < 1.e60 and gap > magnitude * 1.e-9:
            return (Ap[idx] - Ap[:, None]).astype(np.float32)
    return _knn_vectors(Ap, k)[0]


_EX_MARGIN = 1.3     # ex-vivo radius = margin * in-vivo k-NN radius (jitter headroom)


@njit(cache=True, nogil=True)
def _ball_csr(points, targets, radius, cell, xmin, ymin, nx, ny, off, idx):
    """Sorted closed-ball queries against the expanded inlier grid."""
    cells = np.empty(len(points), np.int64)
    capacity = 0
    for i in range(len(points)):
        gx = int((points[i, 0] - xmin) / cell)
        gy = int((points[i, 1] - ymin) / cell)
        if -1 <= gx <= nx and -1 <= gy <= ny:
            cc = (gx + 1) * (ny + 2) + gy + 1
            capacity += off[cc + 1] - off[cc]
            cells[i] = cc
        else:
            cells[i] = -1
    offsets = np.zeros(len(points) + 1, np.int64)
    if capacity > 16_000_000:  # bound the conservative scratch allocation
        return offsets, np.empty(0, np.int64), False
    matches = np.empty(capacity, np.int64)
    r2 = radius * radius
    n = 0
    for i in range(len(points)):
        cc = cells[i]
        if cc >= 0:
            for q in range(off[cc], off[cc + 1]):
                j = idx[q]
                dx = points[i, 0] - targets[j, 0]
                dy = points[i, 1] - targets[j, 1]
                d2 = dx * dx + dy * dy
                if abs(d2 - r2) <= r2 * 1.e-12:
                    return offsets, matches[:n], False
                if d2 < r2:
                    matches[n] = j
                    n += 1
        offsets[i + 1] = n
    return offsets, matches[:n], True


def _grid_query(tree, points, radius):
    """Use the exact SciPy path for unusual geometries and boundary cases."""
    if (tree.m == 2 and len(points) >= 100 and tree.n >= 32
            and 1.e-140 < radius < 1.e140 and np.isfinite(points).all()):
        extent = (tree.maxes - tree.mins) / radius
        if (max(extent) <= 1.e8
                and (extent[0] + 3) * (extent[1] + 3) <= max(4096, 32 * tree.n)):
            # A distance rounding to exactly radius can straddle two cell
            # edges (e.g. nextafter(1, 0) and 2). Widen the search cells
            # only, so even these pairs reach the closed-ball boundary test.
            cell = float(radius) * (1. + 1.e-6)
            result = _ball_csr(points, tree.data, float(radius), cell, *_build_grid(tree.data, cell))
            if result[2]:
                return result[:2]
    return None


@njit(cache=True, nogil=True)
def _pack_vectors(B, off, idx):
    offsets = np.zeros(len(B) + 1, np.int64)
    vectors = np.empty((len(idx), 2), np.float32)
    n = 0
    for i in range(len(B)):
        for q in range(off[i], off[i + 1]):
            j = idx[q]
            dx = np.float32(B[j, 0] - B[i, 0])
            dy = np.float32(B[j, 1] - B[i, 1])
            if dx != 0 or dy != 0:
                vectors[n, 0], vectors[n, 1] = dx, dy
                n += 1
        offsets[i + 1] = n
    return offsets, vectors[:n]


def _precompute_ex_neighbors(B, treeB, radius):
    """For EACH ex-vivo cell, its neighbour VECTORS within `radius` (self / coincident
    zero vectors dropped), packed as CSR: (offsets int64 (nB+1,), vectors float32
    (total, D)). Cell j's vectors are vectors[offsets[j]:offsets[j+1]]. Depends only on
    the fixed B + radius (NOT on the pose), so it is built ONCE and reused across the real
    pose and every null pose."""
    B = np.asarray(B, float)
    packed = _grid_query(treeB, B, radius)
    if packed is not None:
        return _pack_vectors(B, *packed)
    nbrs = treeB.query_ball_point(B, radius)     # one vectorised call -> list of idx lists
    counts = np.fromiter((len(x) for x in nbrs), np.int64, len(nbrs))
    if counts.sum() == 0:
        return np.zeros(len(B) + 1, np.int64), np.empty((0, B.shape[1]), np.float32)
    flat = np.concatenate([np.asarray(x, np.int64) for x in nbrs])
    rows = np.repeat(np.arange(len(B)), counts)
    v = (B[flat] - B[rows]).astype(np.float32)
    keep = np.any(v != 0.0, axis=1)               # drop the self (0) vector
    counts = counts - np.bincount(rows[~keep], minlength=len(B))
    offsets = np.zeros(len(B) + 1, np.int64); np.cumsum(counts, out=offsets[1:])
    return offsets, np.ascontiguousarray(v[keep])


def _candidates_csr(treeB, Ap, window):
    """Ex-vivo cells within `window` of each transformed in-vivo cell, as CSR (offsets,
    idx). Candidates are listed in ASCENDING index order, which makes tie-breaking (two
    ex-vivo cells with bit-identical constellation distance) deterministic: the lower
    index wins. Ties are practically impossible with real centroids."""
    packed = _grid_query(treeB, Ap, window)
    if packed is not None:
        return packed
    nb = treeB.query_ball_point(Ap, window, return_sorted=True)
    counts = np.fromiter((len(x) for x in nb), np.int64, len(nb))
    offsets = np.zeros(len(nb) + 1, np.int64); np.cumsum(counts, out=offsets[1:])
    idx = (np.concatenate([np.asarray(x, np.int64) for x in nb]) if offsets[-1]
           else np.empty(0, np.int64))
    return offsets, idx


@njit(cache=True, nogil=True)
def _best_match_kernel(spA, cand_off, cand_idx, ex_off, ex_vec, n0):
    """Per in-vivo cell i: the ex-vivo candidate j whose neighbour vectors best match i's
    k-NN constellation, and that best distance.

    Distance = for each of i's k neighbour VECTORS take its nearest ex-vivo neighbour
    vector, then average the n0 smallest (best-subset match; density-robust). All
    arithmetic is float32, in the same order as the original numpy expression, so the
    result is identical to it.

    Returns (best_d float64 (N,), best_j int64 (N,), n_candidate): best_j = -1 and
    best_d = inf where no candidate scored."""
    N = spA.shape[0]; k = spA.shape[1]; D = spA.shape[2]
    n_use = max(1, min(n0, k))
    best_d = np.full(N, np.inf, np.float64)
    best_j = np.full(N, -1, np.int64)
    dmin = np.empty(n_use, np.float32)
    n_candidate = 0
    for i in range(N):
        c0 = cand_off[i]; c1 = cand_off[i + 1]
        if c1 <= c0:
            continue
        n_candidate += 1
        bd = np.inf; bj = -1
        for c in range(c0, c1):
            j = cand_idx[c]
            e0 = ex_off[j]; e1 = ex_off[j + 1]
            if e1 <= e0:
                continue
            for q in range(n_use):
                dmin[q] = np.float32(np.inf)
            for a in range(k):
                m = np.float32(np.inf)
                if D == 2:
                    x, y = spA[i, a, 0], spA[i, a, 1]
                    for b in range(e0, e1):
                        dx, dy = x - ex_vec[b, 0], y - ex_vec[b, 1]
                        acc = dx * dx + dy * dy
                        if acc < m:
                            m = acc
                else:
                    for b in range(e0, e1):
                        acc = np.float32(0.0)
                        for q in range(D):
                            dq = spA[i, a, q] - ex_vec[b, q]
                            acc = acc + dq * dq
                        if acc < m:
                            m = acc
                # sqrt is monotone. Select the same smallest distances before
                # taking roots, and sum the rounded float32 roots in order.
                if m < dmin[n_use - 1]:
                    pos = n_use - 1
                    while pos > 0 and m < dmin[pos - 1]:
                        dmin[pos] = dmin[pos - 1]
                        pos -= 1
                    dmin[pos] = m
            tot = np.float32(0.0)
            for q in range(n_use):
                tot = tot + np.sqrt(dmin[q])
            d = np.float64(tot / np.float32(n_use))
            if d < bd:
                bd = d; bj = j
        best_d[i] = bd; best_j[i] = bj
    return best_d, best_j, n_candidate


@njit(cache=True, nogil=True)
def _best_ten(spA, off, candidates, ex_off, ex_vec):
    """Specialization for the ten-vector, four-smallest 2D Verify.

    Scan the target vectors once per pair, updating ten independent minima.
    The four compare/exchanges keep the minimum four in increasing order.
    Sum the four float32 square roots in that order, as in _best_match_kernel.
    """
    distances = np.full(len(spA), np.inf)
    targets = np.full(len(spA), -1, np.int64)
    count = 0
    minima = np.empty(10, np.float32)
    for x in range(len(spA)):
        if off[x] == off[x+1]:
            continue
        count += 1
        best = np.float32(np.inf)
        winner = -1
        for q in range(off[x], off[x+1]):
            j = candidates[q]
            for u in range(10):
                minima[u] = np.float32(np.inf)
            for k in range(ex_off[j], ex_off[j+1]):
                vx, vy = ex_vec[k, 0], ex_vec[k, 1]
                for u in range(10):
                    dx, dy = spA[x, u, 0]-vx, spA[x, u, 1]-vy
                    minima[u] = min(minima[u], dx*dx+dy*dy)
            z0 = z1 = z2 = z3 = np.float32(np.inf)
            for u in range(10):
                v = minima[u]
                z0, v = min(z0, v), max(z0, v)
                z1, v = min(z1, v), max(z1, v)
                z2, v = min(z2, v), max(z2, v)
                z3 = min(z3, v)
            d = (np.sqrt(z0)+np.sqrt(z1)+np.sqrt(z2)+np.sqrt(z3))*np.float32(.25)
            if d < best:
                best, winner = d, j
        distances[x], targets[x] = best, winner
    return distances, targets, count


@njit(cache=True, nogil=True)
def _fast_best(spA, cand_off, cand_idx, ex_off, ex_vec, n0):
    if spA.shape[1] == 10 and spA.shape[2] == 2 and n0 == 4:
        return _best_ten(spA, cand_off, cand_idx, ex_off, ex_vec)
    return _best_match_kernel(spA, cand_off, cand_idx, ex_off, ex_vec, n0)


@njit(cache=True, nogil=True)
def _claim_bijective(order, best_j, n_ex):
    """Greedy one-to-one claiming in the given order: each ex-vivo cell is taken by the
    first in-vivo cell (in `order`) that wants it. Returns the kept positions of `order`."""
    used = np.zeros(n_ex, np.bool_)
    keep = np.empty(len(order), np.int64); n = 0
    for p in range(len(order)):
        i = order[p]; j = best_j[i]
        if not used[j]:
            used[j] = True; keep[n] = p; n += 1
    return keep[:n]


def _confirmed(Ap, treeB, spA, exn, medB, n0, search_frac, constell_frac, n_ex):
    """Shared core of verification_score / confirmed_pairs.

    For each in-vivo cell i: among ex-vivo cells in the spatial window, find the one whose
    local neighbourhood best matches i's constellation; confirm if that best distance is
    < constell_frac*medB; then make the confirmed set bijective (best distances first).

    DENSITY-ROBUST: neighbourhood extent is set by the SPARSE (in-vivo) side; the ex-vivo
    neighbour vectors (precomputed within that extent, superset incl. in-vivo-invisible
    cells) are matched one-directionally + best-subset, so a 3-4x density gap or missing
    cells don't collapse a correct alignment.

    Returns (ia, jb, n_candidate): the bijective confirmed pairs (sorted by distance) and
    the number of in-vivo cells that had any spatial candidate."""
    window = search_frac * medB
    thr = constell_frac * medB
    cand_off, cand_idx = _candidates_csr(treeB, np.ascontiguousarray(Ap, float), window)
    ex_off, ex_vec = exn
    best_d, best_j, n_candidate = _fast_best(
        np.ascontiguousarray(spA, np.float32), cand_off, cand_idx, ex_off, ex_vec, int(n0))
    ok = np.where(best_d < thr)[0]
    if len(ok) == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64), int(n_candidate)
    # same order as the original sorted (distance, i, j) tuples
    order = ok[np.lexsort((best_j[ok], ok, best_d[ok]))]
    keep = _claim_bijective(order, best_j, int(n_ex))
    ia = order[keep]
    return ia, best_j[ia], int(n_candidate)


def _confirmed_count(Ap, treeB, spA, exn, medB, n0, search_frac, constell_frac):
    """Number of bijective confirmed matches and number of in-vivo cells with any spatial
    candidate (see _confirmed)."""
    ia, _, n_candidate = _confirmed(Ap, treeB, spA, exn, medB, n0, search_frac,
                                    constell_frac, treeB.n)
    return int(len(ia)), int(n_candidate)


def _random_pose(A, B, s, rng):
    """A wrong-but-plausible pose: SAME scale s, random rotation, and a translation that
    drops the transformed A cloud at a random spot over B (so it lands on tissue). Used
    to estimate the chance level of `confirmed` for THIS ex-vivo cloud's density."""
    a = rng.uniform(0, 2 * np.pi)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    Ap0 = s * (A @ R.T)
    lo, hi = B.min(0), B.max(0)
    target = lo + rng.random(2) * (hi - lo)
    return R, target - Ap0.mean(0)


class _VerifyCtx:
    """Cached, POSE-INDEPENDENT ex-vivo-side data shared across many candidate poses."""
    __slots__ = ("treeB", "medB", "exn", "s")

    def __init__(self, treeB, medB, exn, s):
        self.treeB = treeB; self.medB = medB; self.exn = exn; self.s = float(s)


def make_verify_context(A, B, s, ka=10):
    """Precompute the parts that verification_score / confirmed_pairs otherwise REBUILD on
    every call: the ex-vivo KDTree, its median spacing, and every ex-vivo cell's neighbourhood
    vectors (exn). These depend only on B and the scale s -- the exn radius uses the transformed
    in-vivo k-NN radii, which are INVARIANT to rotation and translation, so a single context is
    valid for every candidate pose. Candidates do NOT share an exact scale (only a common
    prior +/- band), and the exn RADIUS grows with scale -- so build the context at the LARGEST
    scale you will query (e.g. s_prior + scale_band). An over-large exn radius is harmless: the
    extra far neighbours never win the nearest-vector or n0-smallest match, so a band-top exn is
    a SUPERSET that gives results identical to per-candidate exn for every scale in the band.
    Building at too SMALL a scale would drop true neighbours for larger-scale candidates.

    Pass the result as ``ctx=`` to verification_score / confirmed_pairs / refine to
    skip the rebuild across dozens of candidates (the in-vivo side ``spA`` is still recomputed
    per pose, which is cheap)."""
    A = np.ascontiguousarray(A, float); B = np.ascontiguousarray(B, float)
    treeB = cKDTree(B)
    medB = float(np.median(treeB.query(B, k=2)[0][:, 1])) if len(B) > 1 else 1.0
    ka = min(ka, max(len(A) - 1, 1))
    _, radA = _knn_vectors(s * A, ka)      # R=I, t=0; radA is rotation/translation-invariant
    Rstar = _EX_MARGIN * float(np.percentile(radA, 95))
    exn = _precompute_ex_neighbors(B, treeB, Rstar)
    return _VerifyCtx(treeB, medB, exn, s)


def verification_score(A, B, R, t, s, search_frac=1.5, ka=10, n0=4,
                       constell_frac=0.2, n_null=0, seed=0, ctx=None, return_pairs=False):
    """Confirm an alignment by, FOR EACH in-vivo cell, searching ex-vivo cells within a
    spatial window and keeping the one whose local neighbourhood best matches the in-vivo
    cell's k-NN constellation; confirmed only if that best match is good enough; each
    ex-vivo cell claimed once (bijective).

    DENSITY-ROBUST (asymmetric neighbourhoods): the in-vivo (sparse) side fixes k=`ka`
    neighbours and thereby the local radius; the ex-vivo (dense) side takes EVERY cell in
    that radius. So a 3-4x in-vivo/ex-vivo density gap or missing cells no longer collapse
    a correct alignment (the old fixed-k-on-both version did).

    If ``n_null > 0`` also estimate the CHANCE level of `confirmed` for THIS ex-vivo cloud
    by scoring n_null random (wrong) poses at the same scale -> a density-adaptive null.

    Returns dict: confirmed, n_candidate, frac, and (if n_null>0) null_mean, null_max,
    null_p95, excess (= confirmed - null_p95). With return_pairs=True, also returns
    pair_indices=(idx_A, idx_B) from the same verification pass, for diagnostics.
    Transform convention: s * (A @ R.T) + t."""
    A = np.ascontiguousarray(A, float); B = np.ascontiguousarray(B, float)
    R = np.asarray(R, float); t = np.asarray(t, float)
    if len(A) < 6 or len(B) < 6:
        out = dict(confirmed=0, n_candidate=0, frac=0.0,
                   null_mean=0.0, null_max=0, null_p95=0.0, excess=0)
        if return_pairs:
            out["pair_indices"] = (np.empty(0, int), np.empty(0, int))
        return out
    ka = min(ka, len(A) - 1)
    if ctx is not None:                        # cross-call cache: reuse prebuilt B-side data
        treeB, medB, exn = ctx.treeB, ctx.medB, ctx.exn
        Ap = s * (A @ R.T) + t
        spA = _pose_vectors(A, Ap, R, t, s, ka)
    else:
        treeB = cKDTree(B)
        medB = float(np.median(treeB.query(B, k=2)[0][:, 1]))
        Ap = s * (A @ R.T) + t
        spA, radA = _knn_vectors(Ap, ka)
        # Precompute each ex-vivo cell's neighbourhood ONCE, at a GENEROUS global radius (p95
        # of the per-cell k-NN radii). It reaches even the SPARSEST in-vivo cells' partners;
        # for denser cells the extra far neighbours are harmless because the best-subset match
        # (n0 smallest) self-selects the nearby true partners -> recovers per-cell adaptivity
        # while keeping a single precompute (reused across real & null poses at the same s).
        Rstar = _EX_MARGIN * float(np.percentile(radA, 95))
        exn = _precompute_ex_neighbors(B, treeB, Rstar)
    ia, jb, n_candidate = _confirmed(Ap, treeB, spA, exn, medB, n0,
                                    search_frac, constell_frac, len(B))
    conf = len(ia)
    out = dict(confirmed=int(conf), n_candidate=int(n_candidate),
               frac=conf / max(n_candidate, 1))
    if return_pairs:
        out["pair_indices"] = (ia, jb)
    if n_null and int(n_null) > 0:
        rng = np.random.default_rng(seed)
        nulls = np.empty(int(n_null), float)
        for k in range(int(n_null)):
            Rn, tn = _random_pose(A, B, s, rng)
            Apn = s * (A @ Rn.T) + tn
            spAn = _pose_vectors(A, Apn, Rn, tn, s, ka)
            nulls[k], _ = _confirmed_count(Apn, treeB, spAn, exn, medB, n0,
                                           search_frac, constell_frac)
        p95 = float(np.percentile(nulls, 95))
        out.update(null_mean=float(nulls.mean()), null_max=int(nulls.max()),
                   null_p95=p95, excess=int(conf - round(p95)))
    return out


# ---------------------------------------------------------------------------- #
# SimilarityTransform refinement: ONE loop [pair -> Umeyama refit], two pairing rules (verify | nn)
# ---------------------------------------------------------------------------- #
def _rot_angle_between(Ra, Rb):
    """Geodesic angle (deg) between two rotation matrices (2D or 3D)."""
    Ra = np.asarray(Ra, float); Rb = np.asarray(Rb, float)
    Rrel = Ra.T @ Rb
    tr = np.trace(Rrel); dim = Rrel.shape[0]
    c = tr / 2.0 if dim == 2 else (tr - (dim - 2)) / 2.0   # 2D: tr/2 ; 3D: (tr-1)/2
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def confirmed_pairs(A, B, R, t, s, search_frac=1.5, ka=10, n0=4, constell_frac=0.2, ctx=None):
    """Return the BIJECTIVE SomaPrint-confirmed correspondences (idx_A, idx_B) for the pose
    s*(A@R.T)+t. Same density-robust logic as ``verification_score`` (asymmetric
    neighbourhoods + best-subset match), but returns the actual (i, j) index pairs instead of
    a count -- so a refiner can fit a transform to them. Dimension-general (2D/3D).
    Pass ``ctx`` (from make_verify_context) to reuse the cached B-side data across calls."""
    A = np.ascontiguousarray(A, float); B = np.ascontiguousarray(B, float)
    R = np.asarray(R, float); t = np.asarray(t, float)
    if len(A) < 6 or len(B) < 6:
        return np.empty(0, int), np.empty(0, int)
    ka = min(ka, len(A) - 1)
    Ap = s * (A @ R.T) + t
    if ctx is not None:
        spA = _pose_vectors(A, Ap, R, t, s, ka)
        treeB, medB, exn = ctx.treeB, ctx.medB, ctx.exn
    else:
        spA, radA = _knn_vectors(Ap, ka)
        treeB = cKDTree(B)
        medB = float(np.median(treeB.query(B, k=2)[0][:, 1]))
        Rstar = _EX_MARGIN * float(np.percentile(radA, 95))
        exn = _precompute_ex_neighbors(B, treeB, Rstar)
    ia, jb, _ = _confirmed(Ap, treeB, spA, exn, medB, n0, search_frac, constell_frac, len(B))
    return np.asarray(ia, int), np.asarray(jb, int)


def refine(A, B, s, R, t, pairing="verify", radius=None, max_iters=5, ctx=None,
           tol_scale=1e-3, tol_deg=0.05, tol_trans_frac=0.01,
           ka=10, n0=4, search_frac=1.5, constell_frac=0.2, verbose=False):
    """Refine a coarse pose s*(A@R.T)+t by iterating  [pair points -> Umeyama refit].

    ONE loop, two pairing rules (the only difference between the two refiners):
      pairing="verify" : SomaPrint-confirmed correspondences (confirmed_pairs) -- points whose
                         local constellation matches; density-robust, the method's default.
      pairing="nn"     : mutual nearest neighbours within `radius` (classic ICP) -- kept as
                         the comparison option. `radius` defaults to 0.5 * median ex-vivo
                         spacing.

    Stops when ANY of: the pose barely changes (|dscale| < tol_scale AND drot < tol_deg AND
    dtrans < tol_trans_frac * medB), fewer than 3 pairs (cannot fit), or max_iters reached.
    max_iters=0 returns the input pose unchanged.

    Returns (s, R, t, history); history = per-iteration dicts {n_pairs, dscale, ddeg, dtrans}
    (dscale/ddeg/dtrans are NaN on an iteration that found < 3 pairs)."""
    if pairing not in ("verify", "nn"):
        raise ValueError(f"pairing must be 'verify' or 'nn', got {pairing!r}")
    A = np.ascontiguousarray(A, float); B = np.ascontiguousarray(B, float)
    if ctx is not None:
        treeB, medB = ctx.treeB, ctx.medB
    else:
        treeB = cKDTree(B)
        medB = float(np.median(treeB.query(B, k=2)[0][:, 1])) if len(B) > 1 else 1.0
    if pairing == "nn" and radius is None:
        radius = 0.5 * medB
    s = float(s); R = np.asarray(R, float); t = np.asarray(t, float)
    history = []
    for it in range(int(max_iters)):
        if pairing == "verify":
            ia, jb = confirmed_pairs(A, B, R, t, s, search_frac=search_frac, ka=ka, n0=n0,
                                     constell_frac=constell_frac, ctx=ctx)
        else:
            ia, jb = _mutual_nn(s * (A @ R.T) + t, treeB, float(radius))
        if len(ia) < 3:
            history.append(dict(n_pairs=int(len(ia)), dscale=np.nan, ddeg=np.nan,
                                dtrans=np.nan))
            break
        s_new, R_new, t_new = umeyama(A[ia], B[jb])
        dscale = abs(s_new / s - 1.0) if s > 0 else abs(s_new - s)
        ddeg = _rot_angle_between(R, R_new)
        dtrans = float(np.linalg.norm(np.asarray(t_new) - t)) / max(medB, 1e-9)
        history.append(dict(n_pairs=int(len(ia)), dscale=float(dscale),
                            ddeg=float(ddeg), dtrans=float(dtrans)))
        s, R, t = s_new, R_new, t_new
        if verbose:
            print(f"  [refine/{pairing}] it{it+1}: pairs={len(ia)} "
                  f"dscale={dscale:.2e} drot={ddeg:.3f}deg dtrans={dtrans:.2e}")
        if dscale < tol_scale and ddeg < tol_deg and dtrans < tol_trans_frac:
            break
    return float(s), np.asarray(R, float), np.asarray(t, float), history
