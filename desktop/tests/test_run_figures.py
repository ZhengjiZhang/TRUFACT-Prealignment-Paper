"""Whole-run outputs from live and reopened results on sparse, partially failed data."""
import csv

import numpy as np
from PIL import Image
import pytest
import tifffile
from PyQt6.QtWidgets import QFileDialog, QToolBar

from test_alignment import prepare
from trufact_desktop.result_archive import capture_archive
from trufact_desktop.result_review import ReviewWindow
from trufact_desktop.run_figures import write_run_figures


def test_full_run_folder_and_review(window, wait_until, tmp_path, monkeypatch):
    prepare(window, wait_until, tmp_path)
    assert not window.all_figures_action.isEnabled()
    actions = window.findChild(QToolBar).actions()
    assert actions.index(window.all_figures_action) == actions.index(window.export_action) + 1
    window.run_action.trigger()
    wait_until(lambda: not window.busy, timeout=90)
    assert window.all_figures_action.isEnabled()
    window.set_plane("exvivo", 3)
    tab = window.tabs.currentIndex()
    root = write_run_figures(window, tmp_path / "whole_run")
    assert window.tabs.currentIndex() == tab and window.panels["exvivo"].plane.value() == 3
    with (root / "plane_summary.csv").open(encoding="utf-8-sig") as f:
        states = [r["execution_status"] for r in csv.DictReader(f)]
    assert states == ["completed", "failed", "completed"]
    with (root / "cell_pairs.csv").open(encoding="utf-8-sig") as f:
        assert len(list(csv.DictReader(f))) == 130
    assert (root / "results.json").is_file()
    assert len(list((root / "across_planes").glob("*.png"))) == 2
    assert not (root / "planes/plane_002").exists() and not list(root.rglob("*.tif"))
    for plane in (1, 3):
        path = root / f"planes/plane_{plane:03d}"
        assert len(list(path.rglob("*.png"))) == 7
        for file, size in (("overlay_in_ex-vivo_frame.png", (700, 700)),
                           ("alignment_comparison_in_in-vivo_frame.png", (960, 320)),
                           ("cell_matches.png", (700, 700))):
            with Image.open(path / file) as image:
                assert image.size == size
    manifest, arrays = capture_archive(window.aligner)
    review = ReviewWindow(tmp_path / "results.trufact", manifest, arrays, window.seg_panel.settings)
    try:
        review.show_plane(3)
        rich = write_run_figures(review, tmp_path / "with_tiffs", analysis_tiffs=True)
        assert review.current_plane == 3 and (rich / "planes/plane_002/ex_vivo_original.tif").is_file()
        assert not (rich / "planes/plane_002/cell_matches.png").exists()
        np.testing.assert_array_equal(tifffile.imread(rich / "inputs/in_vivo_original.tif"),
                                      arrays["images/invivo-1.npy"])
        assert tifffile.imread(rich / "planes/plane_003/ex-vivo_aligned-to_in-vivo.tif").dtype == np.float32
        with pytest.raises(FileExistsError):
            write_run_figures(review, rich)
        with pytest.raises(InterruptedError):
            write_run_figures(review, tmp_path / "cancelled", progress=lambda i, msg: i < 2)
        assert not (tmp_path / "cancelled").exists() and not list(tmp_path.glob(".trufact-figures-*"))
    finally:
        review.close()


def test_images_png_before_analysis(window, wait_until, tmp_path, monkeypatch):
    prepare(window, wait_until, tmp_path)
    assert not window.all_figures_action.isEnabled()
    viewer = window.viewers["invivo"]
    viewer.set_masks(window.segment_results["invivo", 1]["masks"], area_range=(15, 800))
    path = tmp_path / "preview.png"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(path), "PNG"))
    viewer.save_png.click()
    with Image.open(path) as saved:
        assert saved.size == (320, 320)
        pixels = np.asarray(saved.convert("RGB"))
        assert np.any(pixels[:, :, 0] != pixels[:, :, 1])
    viewer.outlines_on.setChecked(False)
    np.testing.assert_array_equal(viewer.display_pixels()[:, :, 0], viewer.display_pixels()[:, :, 1])
