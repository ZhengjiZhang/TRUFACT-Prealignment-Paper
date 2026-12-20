# -*- coding: utf-8 -*-
"""
asterism.py  — shape-only, scale-RANGE-gated triangle geometric-hashing aligner (asterism_gh.py until Issue 10)
==================================================================================
A fresh, self-contained CPU implementation (kept SEPARATE from asterism_align/,
so it can be iterated as an experiment).  It applies the classic GEOMETRIC-HASHING
idea to triangles, the way the user framed it:

  * describe each triangle by its SHAPE only (two side-length ratios) — a
    similarity-INVARIANT code (translation/rotation/SCALE independent);
  * for each in-vivo (A) triangle, look up MULTIPLE (n_neighbors) most
    shape-similar ex-vivo (B) triangles — not just the single nearest, because
    triangles are shape-noisy (jitter);
  * DO NOT run a 5-point scale grid. Instead the scale prior is used as a RANGE:
    a candidate (A-tri, B-tri) is kept only if the two triangles' SIZE ratio
    (|B|/|A|) falls inside [scale_prior - band, scale_prior + band]. So the
    matching is "shape-similar AND size-ratio in range";
  * each surviving candidate -> a similarity via Umeyama on its 3 points ->
    verified by inlier count; keep the best.

Why this is the right shape: the shape code is scale-free (so ONE pass matches
any scale), and the scale RANGE prunes the spurious matches that a pure shape
match would drown in — recovering the discrimination without pinning an exact
scale or gridding it.

Dimension-general: the shape descriptor (3 side lengths -> 2 ratios) and Umeyama
are identical in 2D and 3D, so this extends to in-vivo-2D <-> ex-vivo-3D triangle
matching later (the 3D transform fit is the only piece that then needs care).

Structure (Issue 2 of the refactor):
  generate_candidates  -- the ONE candidate generator (triangles -> shape hash -> scale
                          gate -> Umeyama per pair); every entry point builds on it.
  count_inliers        -- numba grid-hash inlier scoring, integer-identical to the
                          cKDTree(k=1) count it replaces (tests/test_candidates.py).
  align_gh_topk        -- generate_candidates + count_inliers, packaged for the
                          cluster + verify selection.
The legacy single-best entry align_gh lives in ctier/legacy_align.py (Issue 10); the
nearest-neighbour refine is neighbor_verify.refine(pairing="nn").
"""

from __future__ import annotations
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from typing import Callable
import numpy as np
from scipy.spatial import cKDTree
from numba import get_num_threads, njit
from .backend_errors import ScoringBackendError
from ._inlier_grid import ScoreGrid, make_point_counter, packed_cells, scoring_grid

_count_points = njit(inline="always")(make_point_counter())
_packed_points = njit(inline="always")(make_point_counter(packed=True))


@dataclass
class AsterismResult:
    s: float
    R: np.ndarray
    t: np.ndarray
    matches_a: np.ndarray
    matches_b: np.ndarray
    n_inliers: int
    score: float
    method: str = "asterism_gh"
    n_tri_a: int = 0
    n_tri_b: int = 0
    n_candidates: int = 0
    n_verified: int = 0

    def transform(self, pts):
        pts = np.asarray(pts, float)
        return self.s * (pts @ self.R.T) + self.t


class NoCandidates(RuntimeError):
    """generate_candidates found nothing to score (too few points, no triangles, no shape +
    scale-range match). A legitimate outcome, not a fault -- select_pose reports it as a
    failed orientation. Any other exception from candidate generation or scoring (e.g. a
    CUDA error) is a fault and propagates."""


def umeyama(src, dst, with_scale=True):
    """Least-squares similarity dst ~= s*R@src + t (proper rotation only)."""
    src = np.asarray(src, float); dst = np.asarray(dst, float)
    n, d = src.shape
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    cov = D.T @ S / n
    U, sig, Vt = np.linalg.svd(cov)
    E = np.eye(d)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        E[-1, -1] = -1.0
    R = U @ E @ Vt
    if with_scale:
        var_s = (S ** 2).sum() / n
        s = float((sig * np.diag(E)).sum() / max(var_s, 1e-300))
    else:
        s = 1.0
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def umeyama_batch_2d(P, Q):
    """Vectorised 2D similarity fits Q[m] ~= s*R@P[m] + t, one per row, via the CLOSED-FORM
    complex solution (no SVD). P, Q: (M, n, 2) -> s (M,), R (M,2,2), t (M,2).

    Points as complex numbers: the least-squares similarity is q ~= a*p + b with
    a = s*e^{i theta} = <pc, qc> / |pc|^2 (a proper rotation + scale, never a reflection),
    b = mean(q) - a*mean(p). Agrees with umeyama() to ~1e-15 (same optimum), ~25x faster
    than a Python loop of SVDs. Used by generate_candidates (one fit per triangle pair)."""
    P = np.asarray(P, float); Q = np.asarray(Q, float)
    p = P[..., 0] + 1j * P[..., 1]                  # (M, n) complex
    q = Q[..., 0] + 1j * Q[..., 1]
    pm = p.mean(1, keepdims=True); qm = q.mean(1, keepdims=True)
    pc = p - pm; qc = q - qm
    denom = np.maximum((pc.conj() * pc).sum(1).real, 1e-300)
    a = (pc.conj() * qc).sum(1) / denom             # complex: s * e^{i theta}
    return _similarity_parameters(a, pm[:, 0], qm[:, 0])


def _similarity_parameters(a, pm, qm):
    s = np.abs(a)
    co = a.real / np.maximum(s, 1e-300); si = a.imag / np.maximum(s, 1e-300)
    R = np.empty((len(a), 2, 2))
    R[:, 0, 0] = co; R[:, 0, 1] = -si
    R[:, 1, 0] = si; R[:, 1, 1] = co
    b = qm - a * pm                                 # complex translation
    t = np.column_stack([b.real, b.imag])
    return s, R, t


def _fit_triangle_pairs(A, B, tri_a, tri_b, ai, bj):
    """Reuse centered triangles on large searches, retaining NumPy complex
    operations and the original three-term reductions. Disjoint output
    slices bound temporary memory independently of the number of pairs.
    """
    n = len(ai)
    if n < 32768 or n * 2 < len(tri_a) + len(tri_b):
        return umeyama_batch_2d(A[tri_a[ai]], B[tri_b[bj]])

    def centered(points, triangles):
        z = (points[:, 0] + 1j * points[:, 1])[triangles]
        mean = z.mean(1)
        return mean, z - mean[:, None]

    pm, pc = centered(A, tri_a)
    qm, qc = centered(B, tri_b)
    conjugate = pc.conj()
    denom = np.maximum((conjugate * pc).sum(1).real, 1e-300)
    s, R, t = np.empty(n), np.empty((n, 2, 2)), np.empty((n, 2))
    chunk = 16384

    def fit(start):
        sl = slice(start, start + chunk)
        i, j = ai[sl], bj[sl]
        a = (conjugate[i] * qc[j]).sum(1) / denom[i]
        s[sl], R[sl], t[sl] = _similarity_parameters(a, pm[i], qm[j])

    starts = range(0, n, chunk)
    workers = min(get_num_threads(), 6, len(starts))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(fit, starts))
    else:
        for start in starts:
            fit(start)
    return s, R, t


def median_nn(pts):
    d, _ = cKDTree(pts).query(pts, k=2)
    return float(np.median(d[:, 1]))


def _unique_rows(tri, n):
    """np.unique(tri, axis=0) for int rows (i, j, l) with 0 <= i, j, l < n -- the same rows
    in the same (lexicographic) order, ~10x faster: each row becomes ONE int64, its
    base-n digits (a perfect hash of the triple: injective while n**3 < 2**63, i.e.
    n < 2.1 million points), np.unique sorts that 1-D array, the digits are decoded
    back. numpy's axis=0 unique sorts structured rows, which is what made it slow."""
    n = int(n)
    if n ** 3 >= 2 ** 63:
        return np.unique(tri, axis=0)
    t = np.asarray(tri, np.int64)
    key = np.sort((t[:, 0] * n + t[:, 1]) * n + t[:, 2])
    key = key[np.concatenate(([True], key[1:] != key[:-1]))]   # unique, hand-rolled (np.unique is slower)
    l = key % n
    key //= n
    return np.stack([key // n, key % n, l], axis=1)


@njit(cache=True, nogil=True)
def _triangle_keys(nn, pairs):
    """Canonical triples directly into the same base-n order as _unique_rows."""
    n = len(nn)
    keys = np.empty(n * len(pairs), np.int64)
    for anchor in range(n):
        for j in range(len(pairs)):
            a = anchor
            b, c = nn[anchor, pairs[j, 0]], nn[anchor, pairs[j, 1]]
            if a > b:
                a, b = b, a
            if b > c:
                b, c = c, b
            if a > b:
                a, b = b, a
            keys[anchor * len(pairs) + j] = (a * n + b) * n + c
    return keys


@njit(inline="always")
def _edge(pts, i, j):
    x = pts[i, 0] - pts[j, 0]
    y = pts[i, 1] - pts[j, 1]
    return np.sqrt(x * x + y * y)


@njit(cache=True, nogil=True)
def _describe_triangles_2d(pts, keys, min_shape, min_sep):
    """Decode sorted keys and filter in one pass without a (M, 3, 2) gather."""
    n = len(pts)
    tri = np.empty((len(keys), 3), np.int64)
    rat = np.empty((len(keys), 2))
    size = np.empty(len(keys))
    count = 0
    for key in keys:
        a, b, c = key // (n * n), (key // n) % n, key % n
        x, y, z = _edge(pts, b, c), _edge(pts, a, c), _edge(pts, a, b)
        # Stable sort by opposite length. Always retain the original vertex
        # order on equal sides, including equilateral and isosceles inputs.
        if x > y:
            x, y, a, b = y, x, b, a
        if y > z:
            y, z, b, c = z, y, c, b
        if x > y:
            x, y, a, b = y, x, b, a
        if z > 1.e-9:
            r1, r2 = x / z, y / z
            if r1 >= min_shape and abs(r2 - r1) >= min_sep:
                tri[count, 0], tri[count, 1], tri[count, 2] = a, b, c
                rat[count, 0], rat[count, 1] = r1, r2
                size[count] = z
                count += 1
    return tri[:count], rat[:count], size[:count]


def build_triangles(pts, k=10, max_per_point=None, min_shape=0.08,
                    min_sep=0.12, seed=0):
    """Triangles from each point + pairs of its k nearest neighbours.

    Returns tri (M,3 canonical vertex order), rat (M,2 shape descriptor:
    Lmin/Lmax, Lmid/Lmax), size (M,) = Lmax (absolute size, for the scale gate).
    Dimension-general (works for 2D and 3D points).
    """
    pts = np.asarray(pts, float)
    n = len(pts); k = min(k, n - 1)
    if n < 3 or k < 2:
        return (np.empty((0, 3), np.int64), np.empty((0, 2)), np.empty(0))
    rng = np.random.default_rng(seed)
    _, nn = cKDTree(pts).query(pts, k=k + 1)
    nn = nn[:, 1:]
    pairs = np.array(list(combinations(range(k), 2)))
    if max_per_point is not None and len(pairs) > max_per_point:
        pairs = pairs[rng.choice(len(pairs), max_per_point, replace=False)]
    if pts.shape[1] == 2 and n ** 3 < 2 ** 63 and len(pairs):
        keys = _triangle_keys(nn, pairs)
        keys.sort()
        keys = keys[np.concatenate(([True], keys[1:] != keys[:-1]))]
        return _describe_triangles_2d(pts, keys, min_shape, min_sep)
    P = len(pairs)
    anchors = np.repeat(np.arange(n), P)
    v1 = nn[:, pairs[:, 0]].reshape(-1)
    v2 = nn[:, pairs[:, 1]].reshape(-1)
    tri = np.sort(np.stack([anchors, v1, v2], 1), axis=1)
    tri = _unique_rows(tri, n)                      # one triangle once (it is built from each of
                                                    # its vertices whose k-NN hold the other two)

    Pk = pts[tri]                                   # (M,3,D)
    opp = np.stack([
        np.linalg.norm(Pk[:, 1] - Pk[:, 2], axis=1),
        np.linalg.norm(Pk[:, 0] - Pk[:, 2], axis=1),
        np.linalg.norm(Pk[:, 0] - Pk[:, 1], axis=1),
    ], axis=1)
    order = np.argsort(opp, axis=1)
    tri = np.take_along_axis(tri, order, axis=1)
    Ls = np.take_along_axis(opp, order, axis=1)     # Lmin, Lmid, Lmax
    Lmax = Ls[:, 2]
    r1 = Ls[:, 0] / np.where(Lmax > 0, Lmax, 1.0)
    r2 = Ls[:, 1] / np.where(Lmax > 0, Lmax, 1.0)
    good = (Lmax > 1e-9) & (r1 >= min_shape) & (np.abs(r2 - r1) >= min_sep)
    tri = tri[good]
    rat = np.stack([r1[good], r2[good]], axis=1)
    size = Lmax[good]
    return tri, rat, size


def _mutual_nn(TA, treeB, radius):
    d, j = treeB.query(TA, k=1)
    ok = d < radius
    ia = np.nonzero(ok)[0]; jb, dd = j[ok], d[ok]
    order = np.argsort(dd)
    _, first = np.unique(jb[order], return_index=True)
    keep = order[first]
    return ia[keep], jb[keep]


# ---------------------------------------------------------------------------- #
# Candidate generation (the ONE copy) and inlier scoring
# ---------------------------------------------------------------------------- #
@dataclass
class _SelectionSearch:
    """Private state of one select_pose call. Both orientations share B."""
    cluster_limit: Callable[[int], int]
    reuse_shapes: bool
    tree: object = None
    med_b: float | None = None
    previous: tuple | None = None
    grid: ScoreGrid | None = None
    next_source: np.ndarray | None = None
    prepared: Future | None = None


def _cacheable_source(A, k):
    return (A.ndim == 2 and A.shape[1] == 2 and len(A) >= 64 and k >= 2
            and len(A) * k * (k - 1) // 2 <= 500_000)


@lru_cache(maxsize=2)
def _source_triangles(raw, k, min_shape, min_sep, seed):
    """Reuse the two source orientations across planes in a worker.

    Exact float64 bytes include all input coordinates in row order. Build
    on a private writable copy to match the usual Numba specialization.
    The returned arrays are internal to selection and are never mutated.
    """
    points = np.frombuffer(raw, dtype=np.float64).reshape(-1, 2).copy()
    return build_triangles(points, k, None, min_shape, min_sep, seed=seed)


def _shape_neighbors(rat_a, rat_b, nq, search):
    """Share only exactly equal queries across orientations.

    A reflection about an image width can round coordinates. Even a tiny
    difference can change the order of neighbours at a tie or cutoff.
    """
    if search is not None and search.tree is not None:
        tree = search.tree
    else:
        if len(rat_a) >= 32768 and len(rat_b) >= 4096 and 2 <= nq <= 64:
            from ._shape_index import ShapeIndex
            tree = ShapeIndex(rat_b)
        else:
            tree = cKDTree(rat_b)
        if search is not None:
            search.tree = tree
    workers = min(get_num_threads(), 8) if len(rat_a) >= 4096 else 1
    if search is not None and search.previous is not None:
        prev, dd, jj = search.previous
        search.previous = None
        if prev.shape == rat_a.shape:
            changed = np.any(prev != rat_a, axis=1)
            if changed.any():
                d, j = tree.query(rat_a[changed], k=nq, workers=workers)
                dd[changed] = d.reshape(-1, nq)
                jj[changed] = j.reshape(-1, nq)
            return dd, jj
    dd, jj = tree.query(rat_a, k=nq, workers=workers)
    dd = dd.reshape(len(rat_a), nq)
    jj = jj.reshape(len(rat_a), nq)
    if search is not None and search.reuse_shapes:
        search.previous = rat_a, dd, jj
    return dd, jj


@njit(cache=True, nogil=True)
def _gated_pairs(dd, jj, sz_a, sz_b, code_tol, lo, hi):
    """Apply both gates in query order without materializing repeated sizes."""
    ai = np.empty(dd.size, np.int64)
    bj = np.empty(dd.size, np.int64)
    dv = np.empty(dd.size)
    count = 0
    for i in range(len(dd)):
        for k in range(dd.shape[1]):
            if dd[i, k] < code_tol:
                j = jj[i, k]
                if j < 0 or j >= len(sz_b):
                    raise IndexError("triangle neighbour index outside target sizes")
                ratio = sz_b[j] / sz_a[i]
                # Write the next slot speculatively. Rejected pairs leave
                # the cursor in place and are overwritten or sliced away.
                ai[count], bj[count], dv[count] = i, j, dd[i, k]
                count += int((lo <= ratio) & (ratio <= hi))
    return ai[:count], bj[:count], dv[:count]


def _stable_prefix(values, limit):
    """Indices of a stable argsort prefix, taking earliest ties at the cut."""
    if limit is None or limit < 1 or limit * 2 >= len(values):
        return np.argsort(values, kind="stable")[:limit]
    boundary = np.partition(values, limit - 1)[limit - 1]
    lower = np.flatnonzero(values < boundary)
    tied = np.flatnonzero(values == boundary)[:limit - len(lower)]
    return np.concatenate((lower[np.argsort(values[lower], kind="stable")], tied))


def generate_candidates(A, B, scale_prior, scale_band=0.20,
                        k=10, k_b=14, n_neighbors=10, code_tol=0.06,
                        min_shape=0.08, min_sep=0.12, max_hypotheses=None, seed=0,
                        tri_b=None, *, _selection=None):
    """Shape-hash + scale-range candidate poses -- the single candidate generator that
    every entry point (CPU / GPU scoring, single-best, top-K) builds on.

    1. triangles from each point's k (A) / k_b (B) nearest neighbours, described by two
       side-length ratios (a similarity-invariant shape code);
    2. for every A triangle the n_neighbors shape-nearest B triangles in code
       space; keep pairs with code distance < code_tol whose size ratio |B|/|A| lies in
       [scale_prior - scale_band, scale_prior + scale_band];
    3. order by shape distance, truncate to max_hypotheses, fit one Umeyama similarity
       per pair and keep those whose fitted scale is still inside the band.

    tri_b : optional (tri, rat, size) from build_triangles(B, k_b, ...) to reuse across
            calls that share B (e.g. the normal / mirrored in-vivo orientations).

    Returns (cand, meta).
      cand : dict of arrays over the surviving candidates, in shape-distance order:
             s (n,), R (n,D,D), t (n,D), a3 (n,3), b3 (n,3), dv (n,) shape distance
      meta : dict(medB, n_candidates [after the shape+range gate], n_verified [after the
             fitted-scale gate], n_tri_a, n_tri_b)
    """
    A = np.ascontiguousarray(A, float)
    B = np.ascontiguousarray(B, float)
    if len(A) < 3 or len(B) < 3:
        raise NoCandidates("need >= 3 points in each cloud")
    if _selection is None:
        medB = median_nn(B)
    else:
        if _selection.med_b is None:
            _selection.med_b = median_nn(B)
        medB = _selection.med_b
    lo, hi = scale_prior - scale_band, scale_prior + scale_band

    # Bound the two entries by the maximum number of triples before filtering.
    if _selection is not None and _cacheable_source(A, k):
        triA, ratA, szA = _source_triangles(A.tobytes(), k, min_shape, min_sep, seed)
    else:
        triA, ratA, szA = build_triangles(A, k, None, min_shape, min_sep, seed=seed)
    if tri_b is None:
        triB, ratB, szB = build_triangles(B, k_b, None, min_shape, min_sep, seed=seed + 1)
    else:
        triB, ratB, szB = tri_b
    if len(triA) == 0 or len(triB) == 0:
        raise NoCandidates("could not build triangles")

    # ---- geometric-hash lookup: n_neighbors shape-nearest B-triangles per A ----
    nq = min(n_neighbors, len(ratB))
    dd, jj = _shape_neighbors(ratA, ratB, nq, _selection)
    ai, bj, dv = _gated_pairs(dd, jj, szA, szB, code_tol, lo, hi)
    del dd, jj
    if len(ai) == 0:
        raise NoCandidates("no shape+scale-range candidate matches "
                           "(raise n_neighbors / code_tol / scale_band)")
    n_cand = len(ai)
    # Public callers need the full shape order. Selection needs it before
    # scoring only where a CPU budget limits which transforms are fitted.
    if _selection is None or max_hypotheses is not None:
        order = _stable_prefix(dv, max_hypotheses)
        ai, bj, dv = ai[order], bj[order], dv[order]

    # ---- one similarity per pair; recovered scale must stay in range ----
    D = A.shape[1]
    if D == 2:                                   # the whole batch in closed form (Issue 7b)
        s_all, R_all, t_all = _fit_triangle_pairs(A, B, triA, triB, ai, bj)
    else:                                        # 3D (C-tier): per-pair SVD
        s_all = np.empty(len(ai)); R_all = np.empty((len(ai), D, D)); t_all = np.empty((len(ai), D))
        for idx in range(len(ai)):
            s_all[idx], R_all[idx], t_all[idx] = umeyama(A[triA[ai[idx]]], B[triB[bj[idx]]])
    keep = np.flatnonzero((s_all >= lo) & (s_all <= hi))
    cand = dict(s=s_all.take(keep), R=R_all.take(keep, axis=0),
                t=t_all.take(keep, axis=0), dv=dv.take(keep))
    if _selection is None:
        cand.update(a3=triA[ai[keep]], b3=triB[bj[keep]])
    meta = dict(medB=float(medB), n_candidates=int(n_cand), n_verified=len(keep),
                n_tri_a=int(len(triA)), n_tri_b=int(len(triB)))
    return cand, meta


@njit(cache=True)
def _build_grid(B, cell):
    """Store each query cell's complete 3x3 neighbourhood as one CSR span.

    Each B appears nine times. The one-cell border covers queries just
    outside the target extent, including the original truncation at zero.
    Within each span indices are ascending for deterministic ties.
    """
    xmin = B[:, 0].min(); ymin = B[:, 1].min()
    nx = int((B[:, 0].max() - xmin) / cell) + 1
    ny = int((B[:, 1].max() - ymin) / cell) + 1
    cid = np.empty(len(B), np.int64)
    stride = ny + 2
    counts = np.zeros((nx + 2) * stride, np.int64)
    for j in range(len(B)):
        cid[j] = int((B[j, 0] - xmin) / cell) * stride + int((B[j, 1] - ymin) / cell)
        for x in range(3):
            for y in range(3):
                counts[cid[j] + x * stride + y] += 1
    off = np.zeros(len(counts) + 1, np.int64)
    for c in range(len(counts)):
        off[c + 1] = off[c] + counts[c]
        counts[c] = off[c]
    idx = np.empty(9 * len(B), np.int64)
    for j in range(len(B)):
        for x in range(3):
            for y in range(3):
                c = cid[j] + x * stride + y
                idx[counts[c]] = j
                counts[c] += 1
    return xmin, ymin, nx, ny, off, idx


@njit(cache=True, nogil=True)
def _count_inliers_kernel(A, cs, cR, ct, B, radius, xmin, ymin, nx, ny,
                          off, idx, stride, inv, cutoff):
    """For each candidate c (pose cs[c], cR[c], ct[c]): the number of DISTINCT B points
    that are the nearest neighbour (within `radius`) of some transformed point
    s*R@A[i]+t. Identical to ``np.unique(j2[d2 < radius]).size`` with
    j2, d2 = cKDTree(B).query(TA, k=1): the grid cell size equals `radius`, so the true
    nearest neighbour, if it is within `radius`, lies in the 3x3 cell block around the
    query. Equidistant B points resolve to the lower index. The transform is
    evaluated per point, in the same float expression NumPy used before
    Issue 7b (s * (a @ R.T) + t, term by term)."""
    n_cand = cs.shape[0]
    out = np.zeros(n_cand, np.int64)
    stamp = np.full(len(B) + 1, -1, np.int64)
    for c in range(n_cand):
        out[c] = _count_points(A, cs, cR, ct, B, radius, xmin, ymin, nx, ny, off, idx,
                               stride, inv, cutoff, stamp, c, 0, 1)
    return out


@njit(cache=True, nogil=True)
def _count_packed(A, cs, cR, ct, B, radius, xmin, ymin, nx, ny, off, idx, stride, inv, cutoff):
    out = np.empty(len(cs), np.int64)
    stamp = np.full(len(B)+1, -1, np.int32)
    for c in range(len(cs)):
        out[c] = _packed_points(A, cs, cR, ct, B, radius, xmin, ymin, nx, ny, off, idx,
                                stride, inv, cutoff, stamp, c, 0, 1)
    return out


BACKENDS = ("auto", "numba", "cuda")


def resolve_backend(backend="auto"):
    """'auto' -> 'cuda' when a CUDA device is usable, else 'numba'. An explicit 'cuda'
    without a device raises (the caller asked for it); 'numba' is always available."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    if backend == "numba":
        return "numba"
    from trufact_alignment import backend_cuda
    if backend_cuda.is_available():
        return "cuda"
    if backend == "cuda":
        raise ScoringBackendError("backend='cuda' requested but no CUDA device is available")
    return "numba"


CUDA_SCORE_BATCH_SIZE = 100000  # limit device bitsets without dropping hypotheses


def count_inliers(cand, A, B, radius, backend="numba", *, _grid=None):
    """THE inlier count of a pose, for every candidate pose at once: transform ALL of A by
    the candidate and count the distinct B points that are the nearest neighbour within
    `radius` of some transformed A point (a B point claimed by two A points counts once).
    This one definition is used everywhere an "inlier" number appears -- candidate
    ranking, the shortlist, and Evidence.final_inliers at the final transform.

    (Before Issue 7c the count used a seeded random subsample of 400 A points -- a cost cap
    from the KD-tree-per-candidate era; the kernels make it unnecessary, and it made
    "inliers" mean different things in different places.)

    backend : 'numba' (CPU, njit) | 'cuda' (GPU, backend_cuda) | 'auto'. Both give the same
              integers (float64 kernels; see backend_cuda for the one caveat).
    Returns int64 array (n_cand,)."""
    A = np.ascontiguousarray(A, float); B = np.ascontiguousarray(B, float)
    n = len(cand["s"])
    if n == 0:
        return np.empty(0, np.int64)
    cs = np.ascontiguousarray(cand["s"], float)
    cR = np.ascontiguousarray(cand["R"], float); ct = np.ascontiguousarray(cand["t"], float)
    resolved = resolve_backend(backend)
    grid = _grid
    if grid is None:
        grid = scoring_grid(B, float(radius), _build_grid(B, float(radius)),
                            work=n * len(A), backend=resolved, compact_cpu=True)
    if len(A) >= 256 and n >= 4096:
        # Nearby points tend to follow the same branches. Only the set of
        # hit targets matters, so traversal order is free.
        tile = 16. if resolved == "cuda" else 8.
        tiles = np.floor(A / (tile * radius))
        A = A[np.lexsort((tiles[:, 1], tiles[:, 0]))]
    if resolved == "cuda":
        from trufact_alignment import backend_cuda
        counts = np.empty(n, np.int64)
        for lo in range(0, n, CUDA_SCORE_BATCH_SIZE):
            hi = min(lo + CUDA_SCORE_BATCH_SIZE, n)
            counts[lo:hi] = backend_cuda.count_inliers_cuda(
                A, cs[lo:hi], cR[lo:hi], ct[lo:hi], B, float(radius), grid)
        return counts
    kernel = _count_inliers_kernel
    if grid.refined and len(B) <= 16384 and n < 2**31:
        grid = grid._replace(cells=packed_cells(grid.cells, grid.targets))
        kernel = _count_packed
    # Independent candidate ranges have independent stamp arrays. Keep small
    # calls (notably the final single pose) serial and free of pool startup.
    if n * len(A) >= 500_000:
        workers = min(get_num_threads(), 8, n)
        if workers > 1:
            step = (n + workers - 1) // workers

            def score(lo):
                sl = slice(lo, lo + step)
                return kernel(A, cs[sl], cR[sl], ct[sl], B, float(radius), *grid)

            with ThreadPoolExecutor(max_workers=workers) as pool:
                return np.concatenate(list(pool.map(score, range(0, n, step))))
    return kernel(A, cs, cR, ct, B, float(radius), *grid)


@njit(cache=True, nogil=True)
def _by_score(inliers, dv, order, highest):
    """Stable counting pass, preserving generation order at equal distances.

    An unstable vectorized argsort can reorder exact shape ties. Restore
    short runs locally and let lexsort handle pathological duplicate sets.
    """
    counts = np.zeros(highest + 1, np.int64)
    for i in range(len(inliers)):
        counts[inliers[i]] += 1
    start = 0
    for j in range(highest, -1, -1):
        count = counts[j]
        counts[j] = start
        start += count
    out = np.empty_like(order)
    first = 0
    for i in range(len(order)):
        if i and dv[order[i]] == dv[order[i-1]]:
            if i - first >= 32:
                return None
            cur = order[i]
            j = i
            while j > first and cur < order[j-1]:
                order[j] = order[j-1]
                j -= 1
            order[j] = cur
        else:
            first = i
    for i in order:
        score = inliers[i]
        out[counts[score]] = i
        counts[score] += 1
    return out


def _full_order(inliers, dv):
    if (len(inliers) >= 16_384 and inliers.dtype == np.int64 and dv.dtype == np.float64
            and 0 <= inliers.min() and (highest := inliers.max()) <= 65536 and np.isfinite(dv).all()):
        order = _by_score(inliers, dv, np.argsort(dv), highest)
        if order is not None:
            return order
    return np.lexsort((dv, -inliers))


def _selection_order(inliers, dv, limit):
    """Stable top inlier scores, then shape distance, then generation order."""
    if limit == 0:
        return np.empty(0, dtype=np.int64)
    if limit >= len(inliers):
        return _full_order(inliers, dv)
    hist = np.bincount(inliers)
    boundary = len(hist) - 1 - np.searchsorted(np.cumsum(hist[::-1]), limit)
    above = np.flatnonzero(inliers > boundary)
    tied = np.flatnonzero(inliers == boundary)
    order = np.lexsort((dv[above], -inliers[above]))
    return np.concatenate((above[order], tied[_stable_prefix(dv[tied], limit - len(above))]))


def align_gh_topk(A, B, scale_prior, scale_band=0.20,
                  k=10, k_b=14, n_neighbors=10, code_tol=0.06,
                  min_shape=0.08, min_sep=0.12,
                  inlier_radius=None, max_hypotheses=None,
                  seed=0, tri_b=None, backend="numba", *, _selection=None):
    """EVERY scored candidate transform (no early stop, no single-best pick), so a caller
    can study the DISTRIBUTION of hypotheses -- which pose many independent triangle matches
    AGREE on (consensus), instead of only the single highest-inlier pose.

    = generate_candidates + count_inliers, sorted by inlier count.
    CUDA scores all generated candidates in batches; max_hypotheses applies only
    to the CPU backend. Post-score truncation belongs to select_pose.cluster_top.

    Returns (cands, meta):
      cands : dict of ARRAYS, all in inlier-count-descending order (ties keep the
              shape-distance order): s (n,), R (n,D,D), t (n,D), inliers int64 (n,),
              a3 int (n,3) A-vertex indices, b3 int (n,3) B-vertex indices of the triangle
              match each pose was fitted from. Candidate i is cands["s"][i], cands["R"][i]...
              (arrays, not a list of dicts: thousands of small dicts cost more than the
              scoring itself and the selection code works on whole columns).
      meta  : dict(medB, radius, n_candidates, n_verified, n_tri_a, n_tri_b,
              t_generate, t_score)
    """
    import time
    t0 = time.perf_counter()
    backend = resolve_backend(backend)
    candidate_limit = None if backend == "cuda" else max_hypotheses

    def generate(source):
        return generate_candidates(
            source, B, scale_prior, scale_band=scale_band, k=k, k_b=k_b, n_neighbors=n_neighbors,
            code_tol=code_tol, min_shape=min_shape, min_sep=min_sep,
            max_hypotheses=candidate_limit, seed=seed, tri_b=tri_b, _selection=_selection)

    following = None
    if _selection is not None:
        following, _selection.next_source = _selection.next_source, None
    if _selection is not None and _selection.prepared is not None:
        pending, _selection.prepared = _selection.prepared, None
        # Propagate generation errors in the original orientation's turn.
        cand, meta = pending.result()
    else:
        cand, meta = generate(A)
    t1 = time.perf_counter()
    radius = inlier_radius if inlier_radius is not None else 0.5 * meta["medB"]
    work = len(cand["s"]) * len(A)
    kwargs = {}
    if _selection is not None and _selection.reuse_shapes and len(B) >= 512 and work >= 20_000_000:
        if _selection.grid is None:
            b = np.ascontiguousarray(B, float)
            _selection.grid = scoring_grid(b, float(radius), _build_grid(b, float(radius)),
                                           work, backend=backend, compact_cpu=True)
        kwargs["_grid"] = _selection.grid
    # Prepare the second orientation on the CPU while scoring the first
    # on CUDA. No CUDA context crosses threads. Avoid a second live batch
    # on very large searches and always join the thread before a retry.
    overlap = (following is not None and backend == "cuda" and work >= 20_000_000
               and get_num_threads() > 1 and sum(v.nbytes for v in cand.values()) <= 64 * 2 ** 20)
    with (ThreadPoolExecutor(max_workers=1) if overlap else nullcontext()) as loader:
        if loader is not None:
            _selection.prepared = loader.submit(generate, following)
        inl = count_inliers(cand, A, B, radius, backend=backend, **kwargs)
        t2 = time.perf_counter()
    if _selection is None:
        order = np.argsort(-inl, kind="stable")
    else:
        order = _selection_order(inl, cand["dv"], _selection.cluster_limit(len(inl)))
    cands = dict(s=np.ascontiguousarray(cand["s"][order], float),
                 R=np.ascontiguousarray(cand["R"][order], float),
                 t=np.ascontiguousarray(cand["t"][order], float),
                 inliers=np.ascontiguousarray(inl[order], np.int64))
    if _selection is None:
        cands.update(a3=np.ascontiguousarray(cand["a3"][order], np.int64),
                     b3=np.ascontiguousarray(cand["b3"][order], np.int64))
    meta = dict(medB=meta["medB"], radius=float(radius), n_candidates=meta["n_candidates"],
                n_verified=meta["n_verified"], n_tri_a=meta["n_tri_a"], n_tri_b=meta["n_tri_b"],
                t_generate=t1 - t0, t_score=t2 - t1)
    if _selection is not None:
        meta["n_scored"] = len(inl)
    return cands, meta
