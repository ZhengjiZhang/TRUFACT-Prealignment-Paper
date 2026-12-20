"""Contracts for the figure workflow, with an independent pixel-coordinate truth."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.check_paper_registration import check
from scripts.reproduce_paper_example import MASKS, crop_coordinates, load_images
from somaprint.result import SomaprintResult
from trufact_alignment import asterism, neighbor_verify, paper
from trufact_alignment.pipeline import PipelineConfig


def test_paper_defaults_and_replay_provenance():
    cfg = PipelineConfig()
    assert paper.method_record(cfg)["registration_defaults"]
    assert cfg.seg_invivo.diameter is None and cfg.seg_exvivo.diameter is None
    p = cfg.align_params(0.12)
    assert p.scale_band == pytest.approx((0.096, 0.144))
    assert p.check_flip and (p.k, p.k_b, p.n_neighbors) == (15, 20, 30)
    assert (p.min_shape, p.min_sep, p.code_tol, p.inlier_radius) == (0.08, 0.12, 0.10, 12)
    assert (p.ka, p.n0, p.search_frac, p.constell_frac) == (10, 4, 1.5, 0.2)
    assert p.select == p.refine == "verify"
    assert p.refine_max_iters == 5 and p.verify_top * 2 == 20
    assert p.cpu_candidate_budget(100, 300) is None and p.cluster_top is None
    assert cfg.rule.method == "somaprint" and cfg.somaprint is not None
    legacy = replace(cfg, max_hyp=10000, cluster_top="auto", check_flip=False)
    assert set(paper.method_record(legacy)["changed_settings"]) == {"max_hyp", "cluster_top", "check_flip"}
    assert not paper.method_record(replace(cfg, somaprint=None))["registration_defaults"]


def test_equal_short_sides_are_ambiguous_and_unique_triangles_are_counted_once():
    equilateral = np.array([[0., 0.], [0., 1.], [np.sqrt(3) / 2, 0.5]])
    assert not len(asterism.build_triangles(equilateral, k=2)[0])
    assert len(asterism.build_triangles(equilateral, k=2, min_sep=0)[0]) == 1
    tri = np.array([[0., 0.], [0., 3.], [4., 0.]])
    ids, shape, size = asterism.build_triangles(tri, k=2)
    assert len(ids) == 1 and size.tolist() == [5.]
    np.testing.assert_allclose(shape[0][::-1], [4/5, 3/5])  # internal order is shortest first
    ii, _, _ = asterism._gated_pairs(np.array([[.10, .099]]), np.array([[0, 0]]),
                                     size, size, .10, .8, 1.2)
    assert ii.tolist() == [0]


def test_best_four_mean_and_strict_verification_cutoff():
    from scipy.spatial import cKDTree
    # Each in-vivo vector has one possible ex-vivo vector. The six poorest
    # matches must have no influence. Distances 0,1,3,4 give a mean of 2.
    xy = np.zeros((1, 2))
    vectors = np.zeros((1, 10, 2))
    vectors[0, :, 0] = np.array([0, 1, 3, 4, 20, 30, 40, 50, 60, 70]) + 1
    ex = (np.array([0, 1]), np.array([[1, 0]], np.float32))
    def confirmed(d):
        return neighbor_verify._confirmed(xy, cKDTree(xy), vectors, ex, d, 4, 1.5, .2, 1)[0].tolist()
    assert confirmed(10.) == []
    assert confirmed(10.001) == [0]


@pytest.mark.parametrize("counts,expected", [
    ([10], False), ([10, 9], True), ([100, 90, 81], True), ([100, 89, 120], False),
])
def test_support_requires_two_rounds_and_every_transition(counts, expected):
    result = SimpleNamespace(matched_counts_curve=lambda: counts)
    assert SomaprintResult.is_alignment_correct_heuristic(result) == expected


def test_dataset2_masks_reproduce_the_published_example_without_a_model(tmp_path):
    from scipy.ndimage import map_coordinates
    from trufact_alignment.align_planes import run_plane
    from trufact_alignment.segmentation import SegParams, centroids_from_masks

    with pytest.raises(ValueError, match="--examples"):
        load_images(tmp_path)
    with np.load(MASKS, allow_pickle=False) as masks:
        cropped = map_coordinates(masks["in_vivo"], crop_coordinates(), order=0)
        a, aa = centroids_from_masks(cropped, SegParams(min_area=0))
        b, bb = centroids_from_masks(masks["ex_vivo"], SegParams())
    assert (len(a), len(b)) == (245, 1038)
    assert np.count_nonzero(aa < 15) == 10
    cfg = PipelineConfig(backend="numba")
    fit = run_plane(0, a, b, cfg.align_params(np.sqrt(np.median(bb) / np.median(aa))),
                    n_null=0, flip_width=cropped.shape[1])
    assert fit.ok and not fit.sel.used_flip
    selected = fit.sel.coarse_transform
    assert selected.s == pytest.approx(2.25837, abs=1e-4)
    np.testing.assert_allclose(selected.t, (112.628, 390.175), atol=0.01)
    assert fit.sel.final_transform.s == pytest.approx(2.24428, abs=1e-4)
    assert (fit.sel.coarse_inliers, fit.sel.coarse_verify) == (198, 169)


@pytest.mark.parametrize("mirror", [False, True])
def test_paper_truth_on_unpaired_clouds(mirror):
    report = check(mirror)
    assert report["ok"], report
    assert report["backend"] == "numba"
    assert 1 <= report["search"]["refits"] <= 5
    assert all(0 < n <= 20 for n in report["search"]["verified"].values())
