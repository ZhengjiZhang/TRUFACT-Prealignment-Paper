# -*- coding: utf-8 -*-
"""
verify_select.py -- the ONE pose-selection entry point for 2D pre-alignment.

    select_pose(A, B, params) -> SelectResult

Pipeline (per in-vivo orientation, normal + optional mirror):
  1. generate_candidates + count_inliers: score every accepted pose on CPU or CUDA.
     Explicit historical CPU and clustering budgets are for replay only.
     Stable sort by descending inliers.
  2. Keep cluster_top transforms, then probe_features + cluster_consensus.
  3. shortlist = top clusters by inlier UNION top clusters by votes, each scored by ONE
     verify at its COARSE pose (no per-candidate refine)
  4. pick the winner across both orientations by `params.select` ("verify": most
     constellation-confirmed matches; "inlier": most spatial inliers -- same shortlist,
     different key, for ablation), then refine ONLY that winner (`params.refine`).

The whole shortlist (winner AND losers, both orientations) is returned as evidence: the
losing clusters' verify counts are the natural H0 sample for a best-vs-second-best
acceptance test (SomaPrint's "second-best" idea at the alignment level).

Per-plane precomputation, shared by both orientations: the ex-vivo triangles (tri_b) and
the verify context (make_verify_context: ex-vivo KDTree + neighbourhoods, reused across all
candidate verifies + the winner refine). The context depends on the in-vivo cloud only
through its k-NN radii, which a mirror leaves unchanged, so one context serves both
orientations (Issue 7c; before, it was rebuilt per orientation).

Candidates are handled as ARRAYS (one column per field, inlier-descending) from scoring to
the shortlist; only the <= 2*verify_top shortlisted clusters become objects (Issue 7c: the
list-of-dicts form cost more than the scoring itself).

Every entry point (demo GUI, candidate explorer, scripts, tests) calls select_pose; the
pre-refactor positional wrapper was removed in Issue 6.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, asdict
from typing import NamedTuple, Optional, List, Callable, Dict, Any
import time
import math
import numpy as np
from numba import get_num_threads, njit
from scipy.spatial import cKDTree
from trufact_alignment import asterism, paper
from trufact_alignment.neighbor_verify import verification_score, refine, make_verify_context


def resolve_cluster_top(cluster_top: int | str | None, n_candidates: int) -> int:
    """Number to cluster AFTER scoring, independently for each orientation.

    auto = min(M, max(50_000, ceil(M * 5%))); None = all; integer = fixed cap.
    Integer division makes the 5% ceiling exact at threshold boundaries.
    """
    if cluster_top is None:
        return n_candidates
    if cluster_top == "auto":
        return min(n_candidates, max(50000, (n_candidates + 19) // 20))
    if int(cluster_top) < 1:
        raise ValueError(f"cluster_top must be 'auto', None or >= 1, got {cluster_top!r}")
    return min(n_candidates, int(cluster_top))


# ---------------------------------------------------------------------------- #
# Types: the entry point's input and output (this IS candidate 5 of the plan)
# ---------------------------------------------------------------------------- #
class SimilarityTransform(NamedTuple):
    """2D scale/rotation/translation: B ~= s * (A @ R.T) + t.

    s is the scale, R the rotation matrix, t the translation vector. Coarse/final
    describes WHEN a transform was measured, never whether it is ground truth.
    The input may be mirrored first, as recorded by SelectResult.used_flip.
    """
    s: float
    R: np.ndarray
    t: np.ndarray

    def apply(self, pts):
        return self.s * (np.asarray(pts, float) @ self.R.T) + self.t

    @property
    def theta_deg(self):
        return float(np.degrees(np.arctan2(self.R[1, 0], self.R[0, 0])))

    def to_dict(self):
        return dict(s=float(self.s), R=np.asarray(self.R, float).tolist(),
                    t=np.asarray(self.t, float).tolist())

    @classmethod
    def from_dict(cls, d):
        return cls(float(d["s"]), np.asarray(d["R"], float), np.asarray(d["t"], float))


@dataclass
class AlignParams:
    """Everything select_pose needs besides the two point clouds. Pass by keyword.

    Search parameters: scale_prior / scale_band_abs (absolute +/- band; the
    relative->absolute conversion happens ONCE where the params are built), inlier_radius,
    k / k_b / n_neighbors / code_tol (candidate generation), max_hyp (CPU only), select, refine,
    check_flip. Advanced: the verify definition (ka, n0, search_frac, constell_frac),
    refine_max_iters, seed, cluster_top (Issue 7c: cluster only the top-K candidates by
    inlier count; 'auto' = at least 50,000 or 5% of the scored pool, capped by pool size;
    None = all. Truncation also changes votes and can change the shortlist).
    Code constants (scripts may sweep them,
    the GUI does not show them): cluster_frac, min_shape, min_sep, verify_top.
    """
    scale_prior: float
    scale_band_abs: float
    inlier_radius: float
    k: int = paper.K_IN
    k_b: int = paper.K_EX
    n_neighbors: int = paper.NEAREST_SHAPES
    code_tol: float = paper.SHAPE_TOLERANCE
    max_hyp: Optional[int] = None     # legacy CPU budget, disabled by default
    select: str = "verify"            # "verify" | "inlier"
    refine: str = "verify"            # "verify" | "nn"  (pairing rule of the ONE refine loop)
    refine_max_iters: int = paper.MAX_REFITS         # 0 = keep the coarse winner pose
    check_flip: bool = True
    seed: int = 0
    backend: str = "auto"             # candidate scoring: "auto" | "numba" | "cuda" (Issue 7)
    cluster_top: int | str | None = None # post-score dynamic / fixed top-K / all
    ka: int = paper.NEIGHBORS
    n0: int = paper.BEST_VECTORS
    search_frac: float = paper.SEARCH_DISTANCE
    constell_frac: float = paper.VECTOR_ERROR
    cluster_frac: float = paper.GROUP_DISTANCE
    min_shape: float = paper.MIN_SHAPE
    min_sep: float = paper.MIN_SEPARATION
    verify_top: int = paper.GROUPS_PER_KEY  # per ranking key and orientation
    max_hyp_reference_points: int = 1000  # combined A+B points at the base CPU budget

    def __post_init__(self):
        if self.select not in ("verify", "inlier"):
            raise ValueError(f"select must be 'verify' or 'inlier', got {self.select!r}")
        if self.refine not in ("verify", "nn"):
            raise ValueError(f"refine must be 'verify' or 'nn', got {self.refine!r}")
        if self.backend not in asterism.BACKENDS:
            raise ValueError(f"backend must be one of {asterism.BACKENDS}, got {self.backend!r}")
        if self.scale_band_abs <= 0 or self.scale_prior <= 0:
            raise ValueError("scale_prior and scale_band_abs must be positive")
        resolve_cluster_top(self.cluster_top, 0)
        if (self.max_hyp is not None and int(self.max_hyp) < 1) or int(self.max_hyp_reference_points) < 1:
            raise ValueError("max_hyp and max_hyp_reference_points must be >= 1")

    def cpu_candidate_budget(self, n_a: int, n_b: int) -> Optional[int]:
        """Linear budget in total points, rounded up; computed anew for each plane."""
        if self.max_hyp is None:
            return None
        ref = int(self.max_hyp_reference_points)
        return max(1, (int(self.max_hyp) * (int(n_a) + int(n_b)) + ref - 1) // ref)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)

    @property
    def scale_band(self):
        """(lo, hi) of the accepted scale range."""
        return self.scale_prior - self.scale_band_abs, self.scale_prior + self.scale_band_abs


@dataclass
class ClusterEvidence:
    """One shortlisted cluster of candidate poses (its representative = highest-inlier
    member), with the numbers the decision step needs."""
    coarse_transform: SimilarityTransform
    orient: str                      # "normal" | "flipped"
    coarse_verify: int               # constellation-confirmed cell pairs before refinement
    votes: int                       # cluster size = independent triangle matches agreeing
    coarse_inliers: int              # inliers of the representative (coarse) transform -- the one
                                     # definition, asterism.count_inliers, all in-vivo cells
    members: np.ndarray              # candidate indices (within its orientation) in the cluster

    def to_dict(self):
        return dict(coarse_transform=self.coarse_transform.to_dict(), orient=self.orient,
                    coarse_verify=int(self.coarse_verify), votes=int(self.votes),
                    coarse_inliers=int(self.coarse_inliers), n_members=int(len(self.members)))


@dataclass
class SelectResult:
    """Selected coarse hypothesis and the output after refinement.

    final_transform is None on failure. final_* always describe the output of the
    refinement stage (even with zero iterations); they do not imply improvement or
    correctness. coarse_* describe the selected shortlist representative.
    Inlier counts use count_inliers at BOTH stages; verify counts use verification_score.
    """
    final_transform: Optional[SimilarityTransform]
    used_flip: bool
    invivo_used: Optional[np.ndarray]           # the in-vivo cloud the pose maps (mirrored if used_flip)
    final_verify: int                           # confirmed pairs at final_transform
    final_inliers: int                          # spatial inliers at final_transform
    shortlist: List[ClusterEvidence] = field(default_factory=list)   # all scored clusters, both orientations
    winner_index: int = -1                      # index into shortlist
    runner_up: Optional[ClusterEvidence] = None # best-by-verify cluster outside the winner
    refine_history: list = field(default_factory=list)
    backend_used: str = "numba"
    timings: Dict[str, float] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)   # medB, n_candidates per orientation, ...
    failure: Optional[str] = None

    @property
    def ok(self):
        return self.final_transform is not None

    @property
    def coarse_transform(self):
        return self.shortlist[self.winner_index].coarse_transform if self.ok else None

    @property
    def coarse_verify(self):
        return self.shortlist[self.winner_index].coarse_verify if self.ok else 0

    @property
    def coarse_inliers(self):
        return self.shortlist[self.winner_index].coarse_inliers if self.ok else 0

    def to_dict(self):
        return dict(ok=self.ok,
                    coarse_transform=(self.coarse_transform.to_dict() if self.ok else None),
                    coarse_verify=int(self.coarse_verify), coarse_inliers=int(self.coarse_inliers),
                    final_transform=(self.final_transform.to_dict() if self.ok else None),
                    used_flip=bool(self.used_flip), final_verify=int(self.final_verify), final_inliers=int(self.final_inliers),
                    shortlist=[c.to_dict() for c in self.shortlist], winner_index=int(self.winner_index),
                    runner_up=(self.runner_up.to_dict() if self.runner_up is not None else None),
                    refine_history=self.refine_history, backend_used=self.backend_used,
                    timings=dict(self.timings), meta=dict(self.meta), failure=self.failure)


# ---------------------------------------------------------------------------- #
# Building blocks (unchanged logic)
# ---------------------------------------------------------------------------- #
def default_flip(P):
    """Reflect the first coordinate about zero (row/y for image centroids).

    The pipeline supplies its own width-based column/x reflection. These mirrors
    differ by a rotation and translation, which the similarity solver can absorb;
    their reported angles/translations are therefore not interchangeable.
    """
    P = np.asarray(P, float).copy()
    P[:, 0] = -P[:, 0]
    return P


def probe_features(s, R, t, A):
    """Represent each candidate pose (s (n,), R (n,2,2), t (n,2)) by where it sends two
    fixed probe points (A's centre + 0.3*extent along each axis) -> (n, 4). Poses that act
    alike land nearby -> clusterable. One batched matmul; bit-identical to the per-pose
    expression s * (P @ R.T) + t."""
    A = np.asarray(A, float)
    s = np.asarray(s, float); R = np.asarray(R, float); t = np.asarray(t, float)
    c = A.mean(0); ext = (A.max(0) - A.min(0)).mean(); r = 0.3 * ext + 1e-9
    P = np.array([c + [r, 0.0], c + [0.0, r]])
    return (s[:, None, None] * (P[None] @ R.transpose(0, 2, 1)) + t[:, None, :]).reshape(len(s), 4)


def _cluster_seeds(feats, radius):
    n = len(feats)
    # Heads and tails together take the space of the original 2n heads.
    # For ordinary runs, trade up to 64 MiB for fewer probes and compact
    # seed coordinates. Very large jobs retain the single-link layout.
    capacity = 1 << (n - 1).bit_length()
    shift = 3 if 4096 <= n <= 1_048_576 else 0
    dtype = np.int32 if shift else np.int64
    heads = np.full(capacity, -1, dtype)
    links = np.empty(n << shift, dtype)
    return _assign_clusters(feats, radius, heads, links, shift)


@njit(cache=True, nogil=True)
def _assign_clusters(feats, radius, heads, links, shift):
    """Assign each point to the earliest seed in its closed 4D ball.

    This is the same greedy partition viewed from the incoming point. Only
    seeds enter the hash table. Collisions merely add distance checks.
    """
    n = len(feats)
    capacity = len(heads)
    tails = np.empty_like(heads)
    copies = 1 << shift
    coords = np.empty((n, 4), np.float64) if shift else feats
    labels = np.empty(n, np.int64)
    seeds = np.empty(n, np.int64)
    votes = np.zeros(n, np.int64)
    # In units slightly wider than a diameter, each axis of a query spans
    # at most two adjacent bins. The caller bounds the coordinates so that
    # rounding the bin number cannot consume this guard margin.
    factor = 1.0 / (2.0001 * radius)
    r2 = radius * radius
    weights = (73856093, 19349663, 83492791, 15485863)
    steps = np.zeros(16, np.int64)
    for mask in range(16):
        for axis in range(4):
            if (mask >> axis) & 1:
                steps[mask] += weights[axis]
    count = 0
    for i in range(n):
        base = 0
        for axis in range(4):
            scaled = feats[i, axis] * factor
            base += math.floor(scaled - 0.5) * weights[axis]
        winner = count
        # Every possible seed has cell = base + low + high. In the
        # expanded table store it under eight values of cell - low,
        # then probe the two complementary offsets of base. Without
        # expansion query the original 16 offsets.
        for offset in range(0, 16, copies):
            slot = heads[(base + steps[offset]) & (capacity - 1)]
            while slot >= 0:
                j = slot >> shift
                # Append in seed order. Neither the rest of this chain nor
                # a hash collision can replace a lower-numbered winner.
                if j >= winner:
                    break
                at = j if shift else seeds[j]
                d2 = 0.
                for axis in range(4):
                    delta = feats[i, axis] - coords[at, axis]
                    d2 += delta * delta
                if abs(d2 - r2) <= r2 * 1.e-12:
                    # Leave floating-point boundary decisions to SciPy.
                    return labels, seeds, votes, False
                if d2 < r2:
                    winner = j
                    break
                slot = links[slot]
        if winner == count:
            seeds[count] = i
            cell = 0
            for axis in range(4):
                if shift:
                    coords[count, axis] = feats[i, axis]
                cell += math.floor(feats[i, axis] * factor) * weights[axis]
            for offset in range(copies):
                bucket = (cell - steps[offset]) & (capacity - 1)
                slot = (count << shift) + offset
                links[slot] = -1
                if heads[bucket] == -1:
                    heads[bucket] = slot
                else:
                    links[tails[bucket]] = slot
                tails[bucket] = slot
            count += 1
        labels[i] = winner
        votes[winner] += 1
    return labels, seeds[:count], votes[:count], True


def cluster_consensus(feats, radius):
    """Greedy consensus clustering of candidate poses given in inlier-descending order:
    the highest-inlier unclustered pose seeds a cluster and absorbs every unclustered pose
    whose probe-feature lies within `radius` of it; repeat. Sequential by nature (what a
    seed absorbs depends on what earlier seeds took). For large 4D sets, look up previous
    seeds instead of querying all points around each seed. Working memory stays O(n), even when
    all candidates describe the same pose; no all-candidate adjacency table is built.

    Returns (label int64 (n,) cluster of each pose, seeds int64 (n_clusters,) the seed =
    highest-inlier member = representative of each cluster, votes int64 (n_clusters,) =
    cluster size = how many independent triangle matches agree on that pose). Clusters
    are numbered in seed order, so seed inliers are non-increasing with the cluster id."""
    feats = np.asarray(feats, float)
    n = len(feats)
    if n == 0:
        z = np.empty(0, np.int64)
        return z, z, z
    if (n >= 512 and feats.ndim == 2 and feats.shape[1] == 4
            and 1.e-140 < radius < 1.e140
            and np.max(np.abs(feats)) <= 1.e8 * radius
            and np.max(np.abs(feats - feats[0])) > radius * 0.5):
        label, seeds, votes, safe = _cluster_seeds(feats, float(radius))
        if safe:
            return label, seeds, votes
    tree = cKDTree(feats)
    label = np.full(n, -1, np.int64)
    seeds, votes = [], []
    for i in range(n):
        if label[i] >= 0:
            continue
        near = np.asarray(tree.query_ball_point(feats[i], radius), dtype=np.int64)
        near = near[label[near] < 0]
        label[near] = len(seeds)
        seeds.append(i)
        votes.append(len(near))
    return label, np.asarray(seeds, np.int64), np.asarray(votes, np.int64)


# ---------------------------------------------------------------------------- #
# The entry point
# ---------------------------------------------------------------------------- #
def select_pose(A, B, params: AlignParams, *, progress: Optional[Callable[[str], None]] = None,
                flip_fn: Optional[Callable] = None) -> SelectResult:
    """Find the pose mapping in-vivo cloud A onto ex-vivo cloud B (see module docstring).

    A, B     : (N,2) / (M,2) centroids, same units (pixels of the ex-vivo frame after s).
    params   : AlignParams.
    progress : optional callable(str) told about stage boundaries.
    flip_fn  : how to mirror A when check_flip (default: negate x). The returned pose maps
               `result.invivo_used`, which is flip_fn(A) when `used_flip`.
    Never raises for a failed alignment: returns SelectResult(final_transform=None, failure=reason).
    """
    p = params
    A = np.asarray(A, float); B = np.asarray(B, float)
    flip = flip_fn if flip_fn is not None else default_flip
    say = progress if progress is not None else (lambda msg: None)
    t_all = time.perf_counter()
    tim = dict(candidates=0.0, score=0.0, cluster=0.0, verify=0.0, refine=0.0)   # score is part of candidates
    lo, hi = p.scale_band

    orients = [(A, False, "normal")]
    if p.check_flip:
        orients.append((np.asarray(flip(A), float), True, "flipped"))

    shortlist: List[ClusterEvidence] = []
    best_i = -1; best_key = None
    best_A = None
    errors = []
    meta: Dict[str, Any] = dict(n_candidates={}, n_clusters={})
    tri_b = None            # per-plane precomputation, shared by both orientations
    search = asterism._SelectionSearch(lambda n: resolve_cluster_top(p.cluster_top, n), p.check_flip)
    ctx = None
    backend = asterism.resolve_backend(p.backend)          # "numba" | "cuda", decided once per call
    if backend == "cuda" and p.check_flip and progress is None:
        search.next_source = orients[1][0]
    candidate_budget = p.cpu_candidate_budget(len(A), len(B)) if backend == "numba" else None
    meta["candidate_budget"] = candidate_budget  # None = every candidate
    for A_o, is_flip, oname in orients:
        say(f"candidates ({oname})")
        t0 = time.perf_counter()
        try:
            if tri_b is None:
                tri_b = asterism.build_triangles(B, p.k_b, None, p.min_shape, p.min_sep, seed=p.seed + 1)
            cands, m = asterism.align_gh_topk(
                A_o, B, scale_prior=float(p.scale_prior), scale_band=float(p.scale_band_abs),
                k=int(p.k), k_b=int(p.k_b), n_neighbors=int(p.n_neighbors),
                code_tol=float(p.code_tol), inlier_radius=float(p.inlier_radius),
                min_shape=float(p.min_shape), min_sep=float(p.min_sep),   # both sides (review R7)
                max_hypotheses=candidate_budget, seed=int(p.seed), tri_b=tri_b, backend=backend,
                _selection=search)
        except asterism.NoCandidates as e:               # a legitimate "nothing to score" outcome;
            errors.append(f"{oname}: {e}")          # anything else (a CUDA error...) propagates
            tim["candidates"] += time.perf_counter() - t0
            continue
        tim["candidates"] += time.perf_counter() - t0
        tim["score"] += float(m.get("t_score", 0.0))          # the count_inliers part (CPU or GPU)
        cs, cR, ct, cinl = cands["s"], cands["R"], cands["t"], cands["inliers"]
        n_cand = m.get("n_scored", len(cs))
        meta["n_candidates"][oname] = n_cand
        meta["medB"] = m["medB"]
        if n_cand == 0:
            errors.append(f"{oname}: no candidates")
            continue
        K = resolve_cluster_top(p.cluster_top, n_cand)
        if len(cs) > K:
            # only the top-K by inliers take part in clustering (seeds AND members); the
            # arrays are already in inlier order, so this is a slice
            cs, cR, ct, cinl = cs[:K], cR[:K], ct[:K], cinl[:K]
        meta.setdefault("n_clustered", {})[oname] = int(len(cs))

        t0 = time.perf_counter()
        if ctx is None:
            # ex-vivo cache built ONCE per plane, at the TOP of the scale band so exn is a
            # superset valid for every candidate scale in the band (over-large radius is
            # harmless). Built from the unmirrored A: it enters only through A's k-NN radii,
            # which a mirror leaves unchanged, so the same context serves both orientations.
            ctx = make_verify_context(A, B, float(p.scale_prior) + float(p.scale_band_abs), ka=int(p.ka))
        feats = probe_features(cs, cR, ct, A_o)
        label, seeds, votes = cluster_consensus(feats, p.cluster_frac * m["medB"])
        seed_inl = cinl[seeds]
        by_inl = np.argsort(-seed_inl, kind="stable")[:p.verify_top]     # ties: lower cluster id first,
        by_vot = np.argsort(-votes, kind="stable")[:p.verify_top]        # as the stable sorts before
        pick = list(dict.fromkeys(int(i) for i in np.concatenate([by_inl, by_vot])))
        meta["n_clusters"][oname] = int(len(seeds))
        tim["cluster"] += time.perf_counter() - t0

        say(f"verify shortlist ({oname}, {len(pick)} clusters)")
        t0 = time.perf_counter()
        def verify_candidate(cid):
            j = int(seeds[cid])                    # the cluster's representative candidate
            Rj = np.array(cR[j], float); tj = np.array(ct[j], float); sj = float(cs[j])
            # FAST RANKING: one verify at the COARSE pose (no per-candidate refine).
            vscore = int(verification_score(A_o, B, Rj, tj, sj, ka=int(p.ka), n0=int(p.n0),
                                            search_frac=float(p.search_frac),
                                            constell_frac=float(p.constell_frac), ctx=ctx)["confirmed"])
            return ClusterEvidence(coarse_transform=SimilarityTransform(sj, Rj, tj), orient=oname,
                                   coarse_verify=vscore, votes=int(votes[cid]), coarse_inliers=int(cinl[j]),
                                   members=np.flatnonzero(label == cid).astype(np.int64))

        # Independent representatives share read-only geometry. map yields
        # in shortlist order, so completion order cannot break a score tie.
        workers = min(get_num_threads(), 8, len(pick)) if len(A_o) >= 512 else 1
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                verified = list(pool.map(verify_candidate, pick))
        else:
            verified = [verify_candidate(cid) for cid in pick]
        for ev in verified:
            shortlist.append(ev)
            key = ev.coarse_verify if p.select == "verify" else ev.coarse_inliers
            if best_key is None or key > best_key:          # strict: earlier orientation wins ties
                best_key = key; best_i = len(shortlist) - 1; best_A = A_o
        tim["verify"] += time.perf_counter() - t0

    if best_i < 0:
        return SelectResult(final_transform=None, used_flip=False, invivo_used=None, final_verify=0, final_inliers=0,
                            shortlist=shortlist, backend_used=backend, timings=tim, meta=meta,
                            failure="no candidate pose in any orientation: " + "; ".join(errors))

    win = shortlist[best_i]
    say("refine winner")
    t0 = time.perf_counter()
    s, R, t = win.coarse_transform
    # ONE refinement loop, two pairing rules ("verify" = the method, "nn" = ICP comparison)
    s, R, t, hist = refine(best_A, B, s, R, t, pairing=p.refine, radius=float(p.inlier_radius),
                           max_iters=int(p.refine_max_iters), ctx=ctx,
                           ka=int(p.ka), n0=int(p.n0), search_frac=float(p.search_frac),
                           constell_frac=float(p.constell_frac))
    final_transform = SimilarityTransform(float(s), np.asarray(R, float), np.asarray(t, float))
    vf = verification_score(best_A, B, final_transform.R, final_transform.t, final_transform.s, ka=int(p.ka), n0=int(p.n0),
                            search_frac=float(p.search_frac), constell_frac=float(p.constell_frac), ctx=ctx)
    final_inliers = int(asterism.count_inliers(
        dict(s=np.array([s]), R=np.asarray(R)[None], t=np.asarray(t)[None]),
        best_A, B, float(p.inlier_radius), backend="numba")[0])
    tim["refine"] += time.perf_counter() - t0
    tim["total"] = time.perf_counter() - t_all

    others = [c for i, c in enumerate(shortlist) if i != best_i]
    runner_up = max(others, key=lambda c: c.coarse_verify) if others else None
    return SelectResult(final_transform=final_transform, used_flip=(win.orient == "flipped"), invivo_used=best_A,
                        final_verify=int(vf["confirmed"]), final_inliers=final_inliers, shortlist=shortlist,
                        winner_index=best_i, runner_up=runner_up, refine_history=hist,
                        backend_used=backend, timings=tim, meta=meta, failure=None)
