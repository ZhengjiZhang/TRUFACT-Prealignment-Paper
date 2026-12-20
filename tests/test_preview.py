"""Display metadata and outlines must not change the inputs used for matching."""
import io
import subprocess
import sys

import numpy as np
import pytest
import tifffile

from trufact_alignment.planes import load_stack, load_plane
from trufact_alignment.preview import (render_preview, display_lut, outline_color,
                                       mask_boundaries, mask_counts, filtered_mask_for_preview)
from trufact_alignment.segmentation import SegParams, centroids_from_masks
from trufact_alignment.figures import normalize_for_display


def test_imagej_selected_channel_lut_and_unmodified_pixels():
    data = np.arange(4 * 2 * 12 * 14, dtype=np.uint16).reshape(4, 2, 12, 14)
    red, green = display_lut("Red").T, display_lut("Green").T
    buf = io.BytesIO()
    tifffile.imwrite(buf, data, imagej=True, metadata={"axes": "ZCYX", "LUTs": [red, green]})
    stack = load_stack(buf.getvalue(), name="stack.tif", channel=1)
    np.testing.assert_array_equal(stack[2].arr, data[2, 1])
    np.testing.assert_array_equal(display_lut("Auto", stack[2].display), green.T)
    meta = {}
    arr = load_plane(buf.getvalue(), name="stack.tif", channel=0, plane=3, meta=meta)
    np.testing.assert_array_equal(arr, data[3, 0])
    assert meta["display"]["source"] == "ImageJ LUT"
    assert outline_color(display_lut("Auto", meta["display"])) == (0, 255, 0)


def test_ome_explicit_colour_and_missing_colour(tmp_path):
    path = tmp_path / "stack.ome.tif"
    data = np.zeros((2, 4, 12, 14), np.uint16)
    tifffile.imwrite(path, data, ome=True, metadata={"axes": "CZYX", "Channel": {"Color": [-16776961, 16711935]}})
    assert load_stack(path, channel=1)[0].display["rgb"] == [0, 255, 0]
    assert load_stack(path, channel=0)[0].display["rgb"] == [255, 0, 0]
    plain = tmp_path / "ch02.tif"
    tifffile.imwrite(plain, data[0], photometric="minisblack")
    assert load_stack(plain)[0].display == {}  # filename/channel number does not imply a colour


@pytest.mark.parametrize("color", ["Auto", "Grayscale", "Red", "Green", "Blue", "Cyan", "Magenta", "Yellow"])
def test_outline_colour_and_input_arrays_are_unchanged(color):
    arr = np.arange(100, dtype=np.float32).reshape(10, 10)
    masks = np.zeros((10, 10), np.int32)
    masks[2:6, 2:5] = 1
    masks[2:6, 5:8] = 2  # touching cells must still have a visible boundary
    original, original_masks = arr.copy(), masks.copy()
    rgb = render_preview(arr, color, masks=masks)
    expected = (0, 255, 0) if color == "Red" else (255, 0, 0)
    assert tuple(rgb[2, 3]) == expected
    assert tuple(rgb[3, 4]) == expected and tuple(rgb[3, 5]) == expected
    assert not mask_boundaries(masks)[3, 3]
    np.testing.assert_array_equal(arr, original)
    np.testing.assert_array_equal(masks, original_masks)


def test_display_resize_keeps_outlines_and_counts_match_core():
    arr = np.arange(400, dtype=np.float32).reshape(20, 20)
    masks = np.zeros((20, 20), np.int32)
    masks[1:3, 1:3] = 7
    masks[5:9, 5:9] = 100
    masks[10:18, 10:18] = 200
    params = SegParams(min_area=5, max_area=30)
    assert mask_counts(masks, params) == (3, len(centroids_from_masks(masks, params)[0])) == (3, 1)
    rgb = render_preview(arr, "Green", masks=masks, max_side=10)
    assert rgb.shape == (10, 10, 3) and (rgb[..., 0] == 255).any()


def test_area_filtered_display_preserves_sparse_labels_and_overlay_pixels(tmp_path):
    masks = np.zeros((32, 40), np.int32)
    masks[0, :10] = 3                  # below min
    masks[2:5, :5] = 100003           # exactly min
    masks[6:10, :5] = 17              # exactly max
    masks[12:17, :5] = 22             # above max
    original = masks.copy()
    arr = np.arange(masks.size, dtype=np.float32).reshape(masks.shape)
    params = SegParams(min_area=15, max_area=20)
    display, counts = filtered_mask_for_preview(masks, params)
    assert counts == mask_counts(masks, params) == (4, 2)
    assert set(np.unique(display)) == {0, 17, 100003}
    assert display.dtype == masks.dtype and not np.shares_memory(display, masks)
    np.testing.assert_array_equal(masks, original)

    base = render_preview(arr)
    outlined = render_preview(arr, masks=display)
    filled = render_preview(arr, masks=display, fill=True, outlines=False)
    both = render_preview(arr, masks=display, fill=True)
    assert tuple(outlined[2, 2]) == (255, 0, 0)
    assert tuple(both[2, 2]) == (255, 0, 0)
    assert not np.array_equal(filled[3, 2], base[3, 2])
    np.testing.assert_array_equal(outlined[13, 2], base[13, 2])
    np.testing.assert_array_equal(filled[13, 2], base[13, 2])
    np.testing.assert_array_equal(both[13, 2], base[13, 2])
    assert render_preview(arr, masks=display, max_side=16)[1:3, :3, 0].max() == 255

    # The scientific centroid implementation imports skimage; compare in a child
    # process so GUI isolation checks in this pytest process remain meaningful.
    path = tmp_path / "sparse.npy"
    np.save(path, masks)
    count = subprocess.check_output([sys.executable, "-c",
        "import sys,numpy as np; from trufact_alignment.segmentation import "
        "SegParams,centroids_from_masks; print(len(centroids_from_masks("
        "np.load(sys.argv[1]),SegParams(min_area=15,max_area=20))[0]))",
        str(path)], text=True)
    assert int(count.strip()) == counts[1]


def test_display_filter_unlimited_empty_and_all_excluded():
    masks = np.zeros((8, 9), np.uint16)
    masks[1:3, 1:3] = 8
    masks[4:7, 4:7] = 500
    kept, counts = filtered_mask_for_preview(masks, SegParams(min_area=4, max_area=None))
    assert counts == (2, 2)
    np.testing.assert_array_equal(kept, masks)
    excluded, counts = filtered_mask_for_preview(masks, SegParams(min_area=10, max_area=None))
    assert counts == (2, 0) and not excluded.any()
    assert mask_counts(masks, SegParams(min_area=0, max_area=None)) == (2, 2)
    empty, counts = filtered_mask_for_preview(np.zeros_like(masks), SegParams())
    assert not empty.any() and counts == (0, 0)
    np.testing.assert_array_equal(masks[1:3, 1:3], np.full((2, 2), 8))


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_invalid_pixels_do_not_break_preview_or_change_input(invalid):
    arr = np.arange(144, dtype=np.float32).reshape(12, 12)
    arr[2, 3] = invalid
    original = arr.copy()
    finite = np.isfinite(arr)
    with np.errstate(invalid="raise"):
        normalized = normalize_for_display(arr)
        rgb = render_preview(arr)
        # A palette's first colour may be non-black; missing data is still black.
        palette_rgb = render_preview(arr, metadata={"lut": np.full((256, 3), 255).tolist()})
    assert np.isfinite(normalized).all() and normalized[2, 3] == 0
    lo, hi = np.percentile(arr[finite], [1, 99])
    np.testing.assert_allclose(normalized[finite], np.clip((arr[finite].astype(float) - lo) / (hi - lo), 0, 1))
    assert (rgb[2, 3] == 0).all() and (palette_rgb[2, 3] == 0).all()
    np.testing.assert_array_equal(arr, original)


def test_all_invalid_image_is_black_and_finite_display_is_unchanged():
    arr = np.array([[np.nan, np.inf], [-np.inf, np.nan]], dtype=np.float32)
    assert not render_preview(arr).any()
    assert not normalize_for_display(arr).any()
    normal = np.arange(400, dtype=np.uint16).reshape(20, 20)
    lo, hi = np.percentile(normal, [1, 99])
    np.testing.assert_array_equal(normalize_for_display(normal), np.clip((normal.astype(float)-lo)/(hi-lo), 0, 1))


def test_invalid_ome_colour_degrades_equally_for_single_and_multiple_files():
    xml = '''<?xml version="1.0" encoding="UTF-8"?>
<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06"><Image ID="Image:0">
<Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" SizeX="14" SizeY="12" SizeZ="1" SizeC="1" SizeT="1">
<Channel ID="Channel:0:0" SamplesPerPixel="1" Color="broken"/><TiffData IFD="0" PlaneCount="1"/>
</Pixels></Image></OME>'''
    pixels = np.arange(168, dtype=np.uint16).reshape(12, 14)
    bad, good = io.BytesIO(), io.BytesIO()
    tifffile.imwrite(bad, pixels, description=xml, metadata=None)
    tifffile.imwrite(good, pixels + 1, ome=True, metadata={"axes": "YX", "Channel": {"Color": 16711935}})
    item = ("plane1.tif", bad.getvalue())
    for source in (item, [item, ("plane2.tif", good.getvalue())]):
        log = []
        stack = load_stack(source, log=log.append)
        np.testing.assert_array_equal(stack[0].arr, pixels)
        assert stack[0].display == {}
        assert any("plane1.tif" in w and "grayscale" in w for w in stack.meta["warnings"])
        assert any("colour metadata unavailable" in w for w in log)
        if len(stack) == 2:
            np.testing.assert_array_equal(stack[1].arr, pixels + 1)
            assert stack[1].display["rgb"] == [0, 255, 0]
