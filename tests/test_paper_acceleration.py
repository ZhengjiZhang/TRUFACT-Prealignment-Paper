"""Equivalence at the optimized paths' boundaries, beyond the small goldens."""
from dataclasses import replace
import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

from trufact_alignment import asterism as ast, backend_cuda, neighbor_verify as nv
from trufact_alignment import _inlier_grid
from trufact_alignment.verify_select import cluster_consensus


@pytest.mark.parametrize("cpus, workers, expected", [(None, 1, 1), (2, 3, 1), (12, 3, 4), (24, 2, 8)])
def test_alignment_worker_threads_remain_bounded(monkeypatch, cpus, workers, expected):
    from trufact_alignment import align_planes

    monkeypatch.setattr(align_planes.os, "process_cpu_count", lambda: cpus, raising=False)
    assert align_planes._worker_threads(workers) == expected


@pytest.mark.parametrize("limit", [0, 1, 47, 500, 2000, 3000])
def test_stable_budget_and_cluster_prefix(limit):
    rng = np.random.default_rng(151)
    dv = rng.integers(0, 40, 2000) / 100
    counts = rng.integers(0, 12, len(dv))
    shape_order = np.argsort(dv, kind="stable")
    np.testing.assert_array_equal(ast._stable_prefix(dv, limit), shape_order[:limit])
    old = shape_order[np.argsort(-counts[shape_order], kind="stable")]
    np.testing.assert_array_equal(ast._selection_order(counts, dv, min(limit, len(dv))), old[:limit])
    np.testing.assert_array_equal(ast._selection_order(counts * 0, dv, limit), shape_order[:limit])


def test_gated_pairs_skip_rejected_slots_and_keep_exact_boundaries():
    dd = np.array([[.1, .2, .3, .4], [.15, .22, .2, .29]])
    jj = np.array([[0, 2, 1, 3], [2, 1, 3, 0]])
    sa = np.array([1., 2.])
    sb = np.array([.75, 2.5, 3., 1.5])
    ai, bj, dv = ast._gated_pairs(dd, jj, sa, sb, .30, .75, 1.25)
    np.testing.assert_array_equal(ai, [0, 1, 1])
    np.testing.assert_array_equal(bj, [0, 1, 3])
    np.testing.assert_array_equal(dv, [.1, .22, .2])


@pytest.mark.parametrize("failure", [False, True])
def test_cuda_overlap_scores_both_orientations_in_order(monkeypatch, failure):
    import threading

    a = np.zeros((512, 2))
    mirrored = np.ones_like(a)
    b = np.ones((40, 2))
    search = ast._SelectionSearch(lambda n: 3, True, next_source=mirrored)
    n = 40_000
    jobs, scores = [], []
    main = threading.get_ident()

    def generate(source, *args, **kwargs):
        jobs.append((source is a, threading.get_ident() == main))
        if failure and source is mirrored:
            raise ast.NoCandidates("second orientation")
        return (dict(s=np.ones(n), R=np.zeros((n, 2, 2)), t=np.zeros((n, 2)), dv=np.zeros(n)),
                dict(medB=10., n_candidates=n, n_verified=n, n_tri_a=6000, n_tri_b=2000))

    def score(cand, source, b, radius, backend):
        scores.append((source is a, threading.get_ident() == main, len(cand["s"])))
        return np.zeros(n, np.int64)

    monkeypatch.setattr(ast, "resolve_backend", lambda backend: "cuda")
    monkeypatch.setattr(ast, "get_num_threads", lambda: 2)
    monkeypatch.setattr(ast, "generate_candidates", generate)
    monkeypatch.setattr(ast, "count_inliers", score)
    _, meta = ast.align_gh_topk(a, b, 1., backend="cuda", _selection=search)
    assert meta["n_scored"] == n and scores == [(True, True, n)]
    assert jobs == [(True, True), (False, False)]
    if failure:
        with pytest.raises(ast.NoCandidates, match="second orientation"):
            ast.align_gh_topk(mirrored, b, 1., backend="cuda", _selection=search)
    else:
        ast.align_gh_topk(mirrored, b, 1., backend="cuda", _selection=search)
        assert scores == [(True, True, n), (False, True, n)]
    assert len(jobs) == 2 and search.prepared is None


def test_2d_triangle_descriptors_match_general_path():
    # Enumerate every neighbour for tied distances. The general path still
    # uses lexicographic unique rows and NumPy's three-side argsort.
    grid = np.indices((5, 5)).reshape(2, -1).T.copy()
    for points in (grid, np.random.default_rng(74).normal(size=(36, 2))):
        both = np.column_stack((points, np.zeros(len(points))))
        options = dict(k=len(points) - 1, min_shape=0., min_sep=0.)
        for x, y in zip(ast.build_triangles(points, **options), ast.build_triangles(both, **options)):
            np.testing.assert_array_equal(x, y)


def test_chunked_triangle_fits_equal_original_bulk_arithmetic():
    rng = np.random.default_rng(27)
    a, b = rng.normal(size=(2, 900, 2))
    ta, tb = rng.integers(0, len(a), (2, 3000, 3))
    ai, bj = rng.integers(0, len(ta), (2, 49157))
    actual = ast._fit_triangle_pairs(a, b, ta, tb, ai, bj)
    expected = ast.umeyama_batch_2d(a[ta[ai]], b[tb[bj]])
    for got, want in zip(actual, expected):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("kind", ["continuous", "tied", "concentrated", "outside"])
def test_shape_queries_are_exact_at_bin_edges_and_fall_back_on_ties(kind):
    from trufact_alignment._shape_index import ShapeIndex
    rng = np.random.default_rng(62)
    points = rng.random((5600, 2))
    queries = rng.random((4217, 2))
    queries[:3] = [[0., 0.], [1., 1.], [.5, .5]]
    if kind == "tied":
        points = points.round(2)
        queries = queries.round(2)
    elif kind == "concentrated":
        points[:2000] = .5
    elif kind == "outside":
        queries[-1] = [2., -2.]
    index = ShapeIndex(points)
    for k in (2, 30):
        actual = index.query(queries, k, workers=2)
        expected = cKDTree(points).query(queries, k=k)
        for got, want in zip(actual, expected):
            np.testing.assert_array_equal(got, want)
    if kind != "continuous":
        assert index.tree is not None


@pytest.mark.parametrize("r", [1.e-170, .01, 1., 1.3, 5., 12., math.sqrt(2), 1.e140])
def test_gpu_grid_and_squared_distance_boundaries(r):
    # Test the preceding and following floats, both signs, and outer cells.
    inv = _inlier_grid._grid_reciprocal(r, 65, 31)
    if inv:
        grid = np.arange(-66, 67, dtype=float) * r
        for x in (np.nextafter(grid, -np.inf), grid, np.nextafter(grid, np.inf)):
            np.testing.assert_array_equal(np.trunc(x * inv), np.trunc(x / r))
    cut = _inlier_grid._squared_cutoff(r)
    assert math.sqrt(cut) >= r
    assert math.sqrt(math.nextafter(cut, 0.)) < r


@pytest.mark.parametrize("backend", ["numba", "cuda"])
def test_distinct_target_count_rounded_root_tie_and_strict_radius(backend):
    if backend == "cuda" and not backend_cuda.is_available():
        pytest.skip("CUDA device unavailable")
    cand = dict(s=np.ones(1), R=np.eye(2)[None], t=np.zeros((1, 2)))
    # Target 1 has the smaller squared distance, but sqrt rounds both to 1.
    # Both queries must claim target 0, so their distinct count is one.
    b = np.array([[1., 2. ** -26], [1., 0.]])
    a = np.array([[0., 0.], b[0]])
    assert ast.count_inliers(cand, a, b, 2., backend).tolist() == [1]
    assert ast.count_inliers(cand, a[:1], b, 1., backend).tolist() == [0]
    assert ast.count_inliers(cand, a[:1], b, math.nextafter(1., 2.), backend).tolist() == [1]
    # More than one warp concurrently setting the same bit and adjacent bits.
    b = np.column_stack((np.arange(130) * 4., np.zeros(130)))
    a = np.tile(b, (21, 1))
    assert ast.count_inliers(cand, a, b, 1., backend).tolist() == [130]


@pytest.mark.parametrize("radius", [5., 12., 1.e-28, 2.e35])
def test_refined_grid_target_ids_match_full_distance_scan(radius):
    rng = np.random.default_rng(114)
    b = rng.uniform(0., 50., (960, 2))
    b[:6] = [[0., 0.], [50., 50.], [1., 0.], [1., 2. ** -26], [10., 1.], [10., 1.]]
    b = np.ascontiguousarray(b * radius)
    grid = _inlier_grid.scoring_grid(b, radius, ast._build_grid(b, radius), work=30_000_000)
    assert grid.refined
    assert np.any(grid.cells > 0) and np.any(grid.cells < 0) and np.any(grid.cells == 0)
    # Probe both sides of subdivision and coarse cell edges, and the
    # strict radius at actual target locations, including the padded border.
    xy = np.vstack((rng.uniform(-2., 52., (1000, 2)) * radius,
                    rng.integers(-8, 209, (1000, 2)) * (.25 * radius),
                    b + [radius, 0.], b - [0., radius]))
    for points in (xy, np.nextafter(xy, np.inf), np.nextafter(xy, -np.inf)):
        for batch in np.array_split(points, 24):
            delta = batch[:, None] - b[None]
            d = np.sqrt(np.sum(delta * delta, axis=2))
            expected = np.where(d.min(axis=1) < radius, d.argmin(axis=1), -1)
            # Capture the winning id of each query, including misses.
            counter = _inlier_grid.make_point_counter(lambda ids, j: ids.append(j))
            pose = (np.ones(1), np.eye(2)[None], np.zeros((1, 2)))
            actual = []
            for point in batch:
                ids = [-1]
                counter(point[None], *pose, b, radius, *grid, ids, 0, 0, 1)
                actual.append(ids[-1])
            np.testing.assert_array_equal(actual, expected)


def test_refined_grid_compiled_cpu_and_gpu_capture_the_same_targets():
    rng = np.random.default_rng(812)
    b = rng.uniform(0., 800., (1234, 2))
    a = np.vstack((b, b[::4], rng.uniform(-20., 820., (1800, 2))))
    radius = 12.
    grid = _inlier_grid.scoring_grid(b, radius, ast._build_grid(b, radius), work=50_000_000)
    assert grid.refined
    scales = np.ones(100)
    rotations = np.tile(np.eye(2), (100, 1, 1))
    translations = rng.integers(-100, 100, (100, 2)).astype(float)
    tree = cKDTree(b)
    expected = []
    for t in translations:
        d, j = tree.query(a + t, k=1)
        expected.append(len(np.unique(j[d < radius])))
    args = (a, scales, rotations, translations, b, radius)
    np.testing.assert_array_equal(ast._count_inliers_kernel(*args, *grid), expected)
    if backend_cuda.is_available():
        np.testing.assert_array_equal(backend_cuda.count_inliers_cuda(*args, grid), expected)


def test_cuda_spill_keeps_last_word_and_separate_candidate_marks():
    if not backend_cuda.is_available():
        pytest.skip("CUDA device unavailable")
    # One target beyond the 8192-word shared-memory case. Several candidates
    # hit the same bits, including the final bit of a word and the next one.
    ids = np.arange(8192 * 32 + 1)
    b = np.column_stack((ids // 512, ids % 512)).astype(float)
    a = np.tile(b[[0, 31, 32, -2, -1]], (4, 1))
    cand = dict(s=np.ones(3), R=np.tile(np.eye(2), (3, 1, 1)),
                t=np.array([[0., 0.], [2000., 0.], [0., 0.]]))
    np.testing.assert_array_equal(ast.count_inliers(cand, a, b, 1., "cuda"), [5, 0, 5])


@pytest.mark.parametrize("n, boundary", [(2048, True), (4095, False), (4096, False),
                                         (8193, True), (16384, False)])
def test_seed_order_overlapping_balls_and_float_boundary(n, boundary):
    from trufact_alignment.verify_select import _cluster_seeds

    rng = np.random.default_rng(230)
    points = rng.normal(size=(n, 4))
    points[:5] = 0.
    # The third point is inside both balls. Whichever bucket is visited
    # first, it must go to the first seed. Test the expanded table both
    # with and without an ambiguous floating-point boundary.
    points[:3, 0] = [0., 1.5, .9]
    if boundary:
        points[3:5, 0] = [-1., math.nextafter(-1., -2.)]
    else:
        points[3:5, 0] = [-.75, -1.01]
        assert _cluster_seeds(points, 1.)[-1]
    original = points.copy()
    labels, seeds, votes = cluster_consensus(points, 1.)
    assert labels[0] == labels[2] and labels[1] != labels[2]
    np.testing.assert_array_equal(points, original)
    tree = cKDTree(points)
    expected = np.full(len(points), -1)
    selected = []
    for i, pt in enumerate(points):
        if expected[i] < 0:
            near = np.asarray(tree.query_ball_point(pt, 1.))
            expected[near[expected[near] < 0]] = len(selected)
            selected.append(i)
    np.testing.assert_array_equal(labels, expected)
    np.testing.assert_array_equal(seeds, selected)
    np.testing.assert_array_equal(votes, np.bincount(expected))


@pytest.mark.parametrize("kind", ["plain", "mirror", "tie", "shear", "large_translation"])
def test_verify_neighbour_order_only_reused_for_safe_similarities(kind, monkeypatch):
    rng = np.random.default_rng(406)
    a = rng.normal(size=(721, 2)) * 128.
    r = np.array([[.8, -.6], [.6, .8]])
    t = np.array([-31.75, 52.3])
    s, k = 1.25, 10
    if kind == "mirror":
        a[:, 1] = 2047. - a[:, 1]
    elif kind == "tie":
        a[0] = a[1]
    elif kind == "shear":
        r[0, 1] += 1.e-5
    elif kind == "large_translation":
        t += 1.e14
    transformed = s * (a @ r.T) + t
    original = nv._knn_vectors
    expected, _ = original(transformed, k)
    calls = []

    def traced(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(nv, "_knn_vectors", traced)
    got = nv._pose_vectors(a, transformed, r, t, s, k)
    np.testing.assert_array_equal(got, expected)
    assert bool(calls) == (kind in {"tie", "shear", "large_translation"})


def test_source_triangle_cache_key_includes_order_and_parameters():
    rng = np.random.default_rng(238)
    points = rng.normal(size=(400, 2))
    ast._source_triangles.cache_clear()
    for a, k, shape, sep in [(points, 8, .08, .12), (points, 8, .08, .12),
                              (points[::-1], 8, .08, .12), (points, 10, .08, .12),
                              (points, 10, .2, .08)]:
        cached = ast._source_triangles(a.tobytes(), k, shape, sep, 0)
        expected = ast.build_triangles(a, k, None, shape, sep)
        for x, y in zip(cached, expected):
            np.testing.assert_array_equal(x, y)
    info = ast._source_triangles.cache_info()
    assert info.hits == 1 and info.currsize == 2
    ast._source_triangles.cache_clear()


def test_closed_ball_boundary_across_two_bins():
    b = np.array([[0., 10.], [2., 0.]] + [[8., 9.]] * 40)
    a = np.tile([np.nextafter(1., 0.), 0.], (100, 1))
    tree = cKDTree(b)
    off, idx = nv._candidates_csr(tree, a, 1.)
    expected = tree.query_ball_point(a, 1., return_sorted=True)
    assert len(expected[0]) == 1
    for i, row in enumerate(expected):
        np.testing.assert_array_equal(idx[off[i]:off[i + 1]], row)


def test_verify_grid_keeps_order_duplicates_and_closed_boundary():
    rng = np.random.default_rng(729)
    b = rng.uniform(-30, 30, (800, 2))
    b[1:4] = b[0]
    a = rng.uniform(-40, 40, (200, 2))
    tree = cKDTree(b)
    for exact in (False, True):
        if exact:
            a[0] = b[0] + [1., 0.]
        off, idx = nv._candidates_csr(tree, a, 1.)
        want = tree.query_ball_point(a, 1., return_sorted=True)
        for i, row in enumerate(want):
            np.testing.assert_array_equal(idx[off[i]:off[i + 1]], row)


@pytest.mark.parametrize("k", [None, 71])
def test_candidate_weights_keep_the_original_distance_and_both_inputs(k):
    from somaprint.scoring import _ScoringGeometry
    rng = np.random.default_rng(769)
    x, y = rng.normal(size=(523, 2)), rng.normal(size=(282, 2))
    inputs = (x.copy(), y.copy())
    sigmas = (.5, 1.3)
    geom = _ScoringGeometry(x, y, k, sigmas)
    cols, _ = geom.candidates()
    diff = x[:, None, :] - y[cols]
    distances = np.sqrt(np.sum(diff * diff, axis=2))
    for sigma in sigmas:
        expected = np.exp(-.5 * (distances / sigma) ** 2)
        np.testing.assert_array_equal(geom.spatial_weight(sigma), expected)
    np.testing.assert_array_equal(x, inputs[0])
    np.testing.assert_array_equal(y, inputs[1])


def test_anchor_prefix_includes_both_tie_boundaries():
    from somaprint.scoring import _nearest_anchors
    anchors = np.indices((20, 20)).reshape(2, -1).T.astype(float)
    centers = np.vstack(([0., 0.], [6.5, 4.5], [6., 6.], [1.42, 9.43]))
    diff = centers[:, None] - anchors
    d = np.sqrt(np.sum(diff * diff, axis=2))
    for k in (1, 9, 15):
        sel, mean = _nearest_anchors(centers, anchors, k)
        order = np.argsort(d, axis=1)[:, 1:1 + k]
        np.testing.assert_array_equal(sel, order)
        np.testing.assert_array_equal(mean, np.take_along_axis(d, order, axis=1).mean(1))


def test_greedy_heap_refreshes_multiple_rows_and_preserves_original_runner_up():
    from somaprint._scores import CandidateScores
    from somaprint.matching import greedy_one_to_one_match

    # All first choices point to column 4. After two column removals, row 2
    # must be refreshed again. Row 3 has an exact tie in the original row.
    columns = np.array([[4, 5, 2], [2, 0, 4], [1, 4, 2], [5, 4, 3]])
    values = np.array([[10., 2., 1.], [8., 1., 9.], [6., 9., 8.], [6., 7., 6.]])
    sparse = CandidateScores(columns, values, (4, 6))
    expected = greedy_one_to_one_match(sparse.to_dense())
    result = greedy_one_to_one_match(sparse)
    for field, array in vars(expected).items():
        np.testing.assert_array_equal(getattr(result, field), array)
    np.testing.assert_array_equal(result.id_cell2, [4, 2, 1, 3])
    np.testing.assert_array_equal(result.secondbest_scores, [2., 1., 0., 6.])
    np.testing.assert_array_equal(result.secondbest_scores_global, [2., 8., 8., 6.])


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32])
def test_filtered_regions_nonconsecutive_labels_and_inclusive_limits(dtype):
    from trufact_alignment.segmentation import filtered_regions
    mask = np.zeros((22, 19), dtype=dtype)
    mask[1:3, 7:10] = 65537
    mask[4, 5:9] = 13
    mask[6, 0] = mask[8, 12] = 13
    mask[9:11, 7:11] = 59
    mask[0, 0] = 6
    for arr in (mask, mask[::-1, ::-1]):
        c, a, labels, removed = filtered_regions(arr, 6, 8)
        np.testing.assert_array_equal(labels, [13, 59, 65537])
        np.testing.assert_array_equal(c, [np.argwhere(arr == j).mean(0) for j in labels])
        np.testing.assert_array_equal(a, [6., 8., 6.])
        assert removed == 1


def test_large_mask_measurements_include_disjoint_pieces():
    from trufact_alignment.segmentation import filtered_regions
    # Exercise the large-image loop on a non-contiguous view.
    mask = np.zeros((1025, 1024), np.int32)
    mask[100, 100:180] = 1
    mask[-1, -1] = 1
    mask[4:6, 12:32] = 917
    mask[0, 0] = -1
    mask = mask[::-1, :]
    c, a, labels, removed = filtered_regions(mask, 1, None)
    np.testing.assert_array_equal(labels, [1, 917])
    np.testing.assert_array_equal(c, [np.argwhere(mask == j).mean(0) for j in labels])
    np.testing.assert_array_equal(a, [81., 40.])
    assert removed == 0


def test_compact_cpu_short_lists_preserve_full_range_and_long_offsets():
    codes = np.array([0, 16384, -1, -(256+2), -(3*256+32)], np.int32)
    ids = np.array([16383, 0, 16383, *range(32)], np.int32)
    original = codes.copy()
    packed = _inlier_grid.packed_cells(codes, ids)
    expected = [0, 16384, -16384, -(1 + (16384 << 15)), -((1 << 30) + (3 << 6) + 32)]
    np.testing.assert_array_equal(packed, expected)
    np.testing.assert_array_equal(codes, original)


@pytest.mark.parametrize("radius", [1., math.nextafter(1., 2.), 2.])
@pytest.mark.parametrize("long", [True, False])
def test_compact_cpu_rounded_root_tie_before_marking(radius, long):
    b = np.array([[1., 2. ** -26], [1., 0.]])
    if long:
        b = np.vstack([b, b[1:].repeat(6, axis=0)])
    geo = _inlier_grid.scoring_grid(b, radius, ast._build_grid(b, radius), 2_000_000, compact_cpu=True)
    assert geo.refined
    packed = geo._replace(cells=_inlier_grid.packed_cells(geo.cells, geo.targets))
    args = (np.array([[0., 0.], b[0]]), np.ones(1), np.eye(2)[None], np.zeros((1, 2)), b, radius)
    assert ast._count_packed(*args, *packed).tolist() == [1]
    assert ast._count_packed(args[0][:1], *args[1:], *packed).tolist() == [int(radius > 1.)]


@pytest.mark.parametrize("r", [1.e-15, .3, 1., 12., 2.e15])
def test_packed_claims_match_the_reference_near_borders(r):
    rng = np.random.default_rng(522)
    b = rng.uniform(0., 32., (296, 2))
    b[0] = [0., 0.]
    b[:12:2] = b[1:12:2]
    b[12:16] = 0.
    b[16:18] = [[1., 2. ** -26], [1., 0.]]
    b *= r
    raw = ast._build_grid(b, r)
    ref = _inlier_grid.scoring_grid(b, r, raw, 3_000_000)
    source = _inlier_grid.scoring_grid(b, r, raw, 3_000_000, compact_cpu=True)
    assert source.refined and not ref.refined
    opt = source._replace(cells=_inlier_grid.packed_cells(source.cells, source.targets))
    assert np.any(opt.cells <= -(1 << 30))
    assert np.any((opt.cells > -(1 << 30)) & (opt.cells < -32767))
    queries = np.vstack([b, b[:100] + [r, 0.], rng.integers(-12, 148, (128, 2)) * (.25*r)])
    pose = (np.ones(1), np.eye(2)[None], np.zeros((1, 2)))
    for x in (queries, np.nextafter(queries, np.inf), np.nextafter(queries, -np.inf)):
        for pt in x:
            args = (pt[None], *pose, b, r)
            marks = np.full(len(b)+1, -1, np.int32)
            wanted = marks.copy()
            a = ast._count_points(*args, *ref, wanted, 0, 0, 1)
            c = ast._packed_points(*args, *opt, marks, 0, 0, 1)
            assert a == c
            np.testing.assert_array_equal(marks, wanted)
    transforms = dict(s=np.ones(5000), R=np.tile(np.eye(2), (5000, 1, 1)),
                      t=rng.uniform(-2., 2., (5000, 2))*r)
    original = ast.count_inliers(transforms, queries, b, r, "numba", _grid=ref)
    fast = ast.count_inliers(transforms, queries, b, r, "numba")
    np.testing.assert_array_equal(fast, original)


def test_packed_grid_declines_a_dense_target():
    b = np.zeros((40, 2))
    g = _inlier_grid.scoring_grid(b, 1., ast._build_grid(b, 1.), 200_000_000, compact_cpu=True)
    assert not g.refined


@pytest.mark.parametrize("distribution", ["continuous", "ties", "identical", "nonfinite", "signed"])
def test_order_preserves_shape_and_generation_ties(distribution):
    rng = np.random.default_rng(4983)
    n = 45000
    distances = rng.random(n)
    inliers = rng.integers(0, 26, size=n, dtype=np.int64)
    if distribution == "ties":
        distances = np.round(distances, 4)
    elif distribution == "identical":
        distances.fill(0.)
    elif distribution == "nonfinite":
        distances[55:60] = np.nan
    elif distribution == "signed":
        inliers -= 5
    copy = distances.copy()
    expected = np.lexsort((distances, -inliers))
    np.testing.assert_array_equal(ast._selection_order(inliers, distances, n), expected)
    np.testing.assert_array_equal(distances, copy)
