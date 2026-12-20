from dataclasses import replace
import json

import numpy as np
from PIL import Image
import pytest
import tifffile

from trufact_desktop.cell_map_image import CellMapImage
from trufact_desktop.palette import CANVAS
from test_review_controls import record


def ready(window, *, candidate=False):
    cells = window.aligner.cells
    rec = record("failed" if candidate else "done")
    soma = rec["soma"]
    soma.update(xy_in=[[10, 15], [53, 20], [18, 50]], xy_ex=[[10, 15], [70, 20], [30, 50]])
    if candidate:
        for key in ("id1", "id2", "pairs"):
            soma["candidate_" + key] = soma.pop(key)
        soma["candidate_iteration"] = 4
    cells.show_record(rec, (67, 89))
    cells.point_size.setValue(7)
    cells.adapt_size.setChecked(False)
    return cells


def test_stack_acceptance_distinguishes_final_candidate_and_empty_views(window):
    from trufact_desktop._align_smoke import AlignmentCheck
    cells = ready(window)
    AlignmentCheck.check_plane_pairs(cells, cells.record)
    previous = cells.record
    cells = ready(window, candidate=True)
    AlignmentCheck.check_plane_pairs(cells, cells.record)
    # Identical IDs and counts from another plane must not mask a stale pair view.
    with pytest.raises(AssertionError):
        AlignmentCheck.check_plane_pairs(cells, previous)
    cells.show_record(dict(plane=3, ok=True, sp_status="failed", assessment="uncertain", soma={}), (67, 89))
    AlignmentCheck.check_plane_pairs(cells, cells.record)


def rgb(image):
    return np.asarray(Image.fromqimage(image).convert("RGB"))


def test_native_centroid_map_marker_colors_and_crop(window):
    cells = ready(window)
    frozen = CellMapImage.from_view(cells)
    bg = Image.new("RGB", (1, 1), CANVAS).getpixel((0, 0))
    full = rgb(frozen.render())
    assert full.shape == (67, 89, 3)
    np.testing.assert_array_equal(full[15, 10], [255, 220, 69])
    np.testing.assert_array_equal(full[20, 70], full[15, 10])
    assert (full[0] == bg).all() and (full[:, 0] == bg).all()
    assert tuple(full[20, 61]) != bg  # the pair's connector
    assert tuple(rgb(frozen.render(lines=False))[20, 61]) == bg
    # The unpaired green/magenta dots have different dominant channels.
    assert full[50, 18, 1] > full[50, 18, 0] and full[50, 30, 0] > full[50, 30, 1]
    cells.matched_on.setChecked(False)
    cells.unmatched_on.setChecked(False)
    split = CellMapImage.from_view(cells)
    visible = rgb(split.render())
    np.testing.assert_array_equal(visible[15, 10], [255, 255, 255])
    np.testing.assert_array_equal(visible[20, 53], [85, 255, 102])
    np.testing.assert_array_equal(visible[20, 70], [255, 102, 255])
    np.testing.assert_array_equal(visible[50, 18], bg)
    cells.clear()
    np.testing.assert_array_equal(rgb(frozen.render()), full)
    crop = replace(frozen, view_range=((-2.8, 54.3), (12., 54.6)))
    assert crop.dimensions("crop") == (55, 43)
    np.testing.assert_array_equal(rgb(crop.render("crop")), full[12:55, :55])
    with pytest.raises(ValueError, match="outside"):
        replace(frozen, view_range=((100, 200), (100, 200))).render("crop")


@pytest.mark.parametrize("fmt", ["tif", "png", "jpg"])
def test_map_files_keep_candidate_provenance_without_burning_text(window, tmp_path, fmt):
    cells = ready(window, candidate=True)
    cells.pair.setValue(2)
    data = replace(CellMapImage.from_view(cells), view_range=((3, 52), (7, 48)))
    path = tmp_path / data.filename("crop", fmt)
    data.write("crop", False, fmt, path,
               calibration=dict(x_um=.625, y_um=.625, source="user_confirmed"))
    with Image.open(path) as saved:
        assert saved.mode == "RGB" and saved.size == (49, 41)
        if fmt != "jpg":
            np.testing.assert_array_equal(np.asarray(saved), rgb(data.render("crop", lines=False)))
        if fmt == "png":
            meta = json.loads(saved.info["Registration"])
        elif fmt == "jpg":
            meta = json.loads(saved.info["comment"])
        else:
            with tifffile.TiffFile(path) as tf:
                page = tf.pages[0]
                assert page.tags["ResolutionUnit"].value.name == "CENTIMETER"
                assert np.divide(*page.tags["XResolution"].value) == pytest.approx(16000)
                meta = json.loads(page.description)
        assert (meta["pair_kind"], meta["candidate_iteration"], meta["pair_count"]) == ("candidate", 4, 2)
        assert meta["grid"] == "ex-vivo" and meta["origin_row_col"] == [7, 3]
        assert meta["physical_calibration"]["x_um"] == .625 and not meta["pair_lines"]


def test_absent_and_zero_pairs_are_distinct(window):
    cells = window.aligner.cells
    cells.show_record(record("failed"), (67, 89))
    with pytest.raises(ValueError, match="No SomaPrint"):
        CellMapImage.from_view(cells)
    measured = record()
    measured.update(sp_n_final=0)
    measured["soma"].update(pairs=[], id1=[], id2=[])
    cells.show_record(measured, (67, 89))
    mapped = CellMapImage.from_view(cells)
    assert mapped.pair_kind == "final" and mapped.pair_count == 0
    assert mapped.render().size().width() == 89
