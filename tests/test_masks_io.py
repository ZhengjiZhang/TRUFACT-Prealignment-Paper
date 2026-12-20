# -*- coding: utf-8 -*-
"""Issue 8c: existing masks as input (masks_io) -- pairing by explicit index only.

* one Cellpose _seg.npy (dict or bare array): 2D = one plane; (Z, H, W) = the stack,
  plane z = masks[z], Z must equal the stack's plane count;
* several files: the plane number from the name (z + digits at the start or after _ / -,
  1-based), every file must carry exactly one (two is ambiguous -> refused), no
  duplicates, none beyond the stack; a plane without a file is 'not has';
* ImageJ ROI zips rasterise to the plane's shape, one label per ROI, like
  segmentation.roi_zip_to_mask;
* every mask is shape-checked on use with the plane named in the error;
* save_masks_npy round-trips through load_mask_source (2D and 3D) and keeps the smallest
  dtype that holds the labels;
* sources: paths, (name, bytes) tuples, upload-like objects.
"""
from __future__ import annotations
import io
import zipfile
import numpy as np
import pytest

from trufact_alignment.masks_io import (load_mask_source, save_masks_npy, MaskSet, rasterize_rois, rois_from_zip,
                      _z_index)


def _lab(z, h=20, w=24):
    m = np.zeros((h, w), np.int32)
    m[2:6, 2:6] = 1 + z; m[10:15, 12:20] = 2 + z
    return m


def _npy_bytes(obj):
    b = io.BytesIO(); np.save(b, obj, allow_pickle=True); return b.getvalue()


class _Up:
    def __init__(self, name, data):
        self.name, self._d = name, data
    def getvalue(self):
        return self._d


def test_one_2d_seg_npy_dict_and_bare(tmp_path):
    m = _lab(0)
    p = tmp_path / "invivo_seg.npy"; np.save(p, dict(masks=m, outlines=None), allow_pickle=True)
    ms = load_mask_source(p)
    assert ms.kind == "planes" and ms.indices == [0] and ms.has(0) and not ms.has(1)
    assert np.array_equal(ms.for_plane(0, (20, 24)), m) and ms.source_of(0) == "invivo_seg.npy"
    ms2 = load_mask_source(("bare.npy", _npy_bytes(m.astype(np.uint16))))
    assert np.array_equal(ms2.for_plane(0, m.shape), m) and ms2.for_plane(0, m.shape).dtype == np.uint16
    with pytest.raises(ValueError, match="plane 1 is 24x20 px but the image is 25x20"):
        ms.for_plane(0, (20, 25))
    with pytest.raises(ValueError, match="no mask for plane 2"):
        ms.for_plane(1, (20, 24))
    with pytest.raises(ValueError, match="one 2D mask for a 3-plane stack"):
        load_mask_source(p, n_planes=3)
    assert load_mask_source(p, n_planes=1).has(0)


def test_one_3d_seg_npy_is_the_stack(tmp_path):
    vol = np.stack([_lab(z) for z in range(4)])
    up = _Up("stack_seg.npy", _npy_bytes(dict(masks=vol)))
    ms = load_mask_source(up, n_planes=4)
    assert ms.kind == "volume" and len(ms) == 4 and ms.indices == [0, 1, 2, 3]
    for z in range(4):
        assert np.array_equal(ms.for_plane(z, (20, 24)), vol[z]) and ms.source_of(z) == "stack_seg.npy"
    with pytest.raises(ValueError, match="mask volume has 4 planes, the stack has 5"):
        load_mask_source(up, n_planes=5)
    with pytest.raises(ValueError, match="no mask for plane 5"):
        ms.for_plane(4, (20, 24))
    with pytest.raises(ValueError, match="plane 3 is"):
        ms.for_plane(2, (21, 24))


def test_per_plane_files_by_z_number(tmp_path):
    files = []
    for z in (0, 2):                                            # planes z=001 and z=003 of 4
        p = tmp_path / f"stack_z{z + 1:03d}_seg.npy"; np.save(p, _lab(z)); files.append(p)
    ms = load_mask_source(files, n_planes=4)
    assert ms.kind == "planes" and ms.indices == [0, 2] and ms.has(2) and not ms.has(1)
    assert np.array_equal(ms.for_plane(2, (20, 24)), _lab(2)) and "z003" in ms.source_of(2)
    with pytest.raises(ValueError, match="no mask for plane 2 .*planes \\[1, 3\\]"):
        ms.for_plane(1, (20, 24))
    # names must carry the number; duplicates and out-of-range numbers are refused
    with pytest.raises(ValueError, match="_z###"):
        load_mask_source([files[0], ("other_seg.npy", _npy_bytes(_lab(1)))])
    with pytest.raises(ValueError, match="both claim plane z=001"):
        load_mask_source([files[0], ("b_z1_seg.npy", _npy_bytes(_lab(0)))])
    with pytest.raises(ValueError, match="outside the stack"):
        load_mask_source([files[0], ("b_z009.npy", _npy_bytes(_lab(0)))], n_planes=4)
    with pytest.raises(ValueError, match="must be 2D"):
        load_mask_source([files[0], ("b_z002.npy", _npy_bytes(np.stack([_lab(1)] * 2)))])
    # One 2D file named _z### for a multi-plane stack: a per-plane set of one.
    # A single 3D file is a volume, even when its original filename contains _z###.
    one = load_mask_source(files[1], n_planes=4)
    assert one.kind == "planes" and one.indices == [2] and not one.has(0)
    vol = np.stack([_lab(0)] * 4)
    assert load_mask_source(("vol_z001_seg.npy", _npy_bytes(vol)), n_planes=4).kind == "volume"
    assert load_mask_source(files[1]).indices == [0] and load_mask_source(files[1], n_planes=1).indices == [0]
    assert _z_index("a_Z012_seg") == 11 and _z_index("plain") is None and _z_index("x_z1") == 0
    # the token may follow _ or -, or open the name; "zoom2" / "_zstack" / "-zproj" are not tokens
    assert _z_index("stack-z004") == 3 and _z_index("z003_stack") == 2 and _z_index("Z7-a.npy") == 6
    assert _z_index("zstack_z005") == 4 and _z_index("zoom2-z3") == 2 and _z_index("a-zproj_seg") is None
    assert _z_index("mouse_zoom2_seg") is None and _z_index("stack.z004") is None
    # two tokens = ambiguous, refused (never the first or the last one)
    with pytest.raises(ValueError, match="ambiguous plane number .*z2, z010"):
        _z_index("mouse_z2_region_z010_seg.npy")
    with pytest.raises(ValueError, match="ambiguous"):
        load_mask_source([files[0], ("b_z2_c-z004.npy", _npy_bytes(_lab(1)))], n_planes=4)
    with pytest.raises(ValueError, match="ambiguous"):
        load_mask_source(("b_z2_c_z003.npy", _npy_bytes(_lab(1))), n_planes=4)
    assert load_mask_source(("b_z2_c_z003.npy", _npy_bytes(_lab(1)))).indices == [0]   # one image: no rule
    with pytest.raises(ValueError, match="no mask file"):
        load_mask_source([])


def _roi_zip(polys):
    """An ImageJ ROI zip with one polygon ROI per entry (needs roifile)."""
    roifile = pytest.importorskip("roifile")
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as zf:
        for i, pts in enumerate(polys):
            roi = roifile.ImagejRoi.frompoints(np.asarray(pts, float), name=f"r{i}")
            zf.writestr(f"r{i}.roi", roi.tobytes())
    return b.getvalue()


def test_roi_zip_rasterises_like_roi_zip_to_mask(tmp_path):
    pytest.importorskip("skimage")
    z = _roi_zip([[(2, 2), (8, 2), (8, 8), (2, 8)], [(12, 10), (20, 10), (20, 16)]])    # (x, y)
    ms = load_mask_source(("cells.zip", z))
    assert ms.kind == "rois" and ms.indices == [0]
    m = ms.for_plane(0, (20, 24))
    assert m.shape == (20, 24) and set(np.unique(m)) == {0, 1, 2} and m[5, 5] == 1 and m[11, 18] == 2
    assert ms.for_plane(0, (20, 24)) is ms.planes[0]                  # rasterised once
    p = tmp_path / "cells.zip"; p.write_bytes(z)
    from trufact_alignment.segmentation import roi_zip_to_mask
    via_file, n_ok_f, n_failed_f = roi_zip_to_mask(p, (20, 24))
    assert np.array_equal(via_file, m) and (n_ok_f, n_failed_f) == (2, 0)
    masks, n_ok, n_failed = rasterize_rois(rois_from_zip(z), (20, 24))
    assert n_ok == 2 and n_failed == 0 and np.array_equal(masks, m)
    with pytest.raises(ValueError, match="one ROI zip for a 3-plane stack"):
        load_mask_source(("cells.zip", z), n_planes=3)
    # per-plane zips mix with per-plane npys
    ms2 = load_mask_source([("s_z002.zip", z), ("s_z001.npy", _npy_bytes(_lab(0)))], n_planes=2)
    assert ms2.kind == "mixed" and ms2.indices == [0, 1] and ms2.for_plane(1, (20, 24))[5, 5] == 1


def test_bad_contents_are_named():
    with pytest.raises(ValueError, match="without 'masks'"):
        load_mask_source(("x.npy", _npy_bytes(dict(outlines=1))))
    with pytest.raises(ValueError, match="integer labels"):
        load_mask_source(("x.npy", _npy_bytes(np.full((4, 4), 0.5))))
    with pytest.raises(ValueError, match="boolean"):
        load_mask_source(("x.npy", _npy_bytes(np.zeros((4, 4), bool))))
    with pytest.raises(ValueError, match="non-negative"):
        load_mask_source(("x.npy", _npy_bytes(np.full((4, 4), -1))))
    with pytest.raises(ValueError, match="2D .* or 3D"):
        load_mask_source(("x.npy", _npy_bytes(np.zeros(5, np.int32))))
    with pytest.raises(ValueError, match="_seg.npy or an ImageJ ROI"):
        load_mask_source(("x.tif", b"II*\x00"))
    assert np.array_equal(load_mask_source(("f.npy", _npy_bytes(np.full((3, 3), 2.0)))).for_plane(0, (3, 3)),
                          np.full((3, 3), 2))                            # integral floats are accepted


def test_save_masks_npy_round_trip():
    m = _lab(0)
    b = save_masks_npy(m, "invivo.tif")
    ms = load_mask_source(("invivo_seg.npy", b))
    got = ms.for_plane(0, m.shape)
    assert np.array_equal(got, m) and got.dtype == np.uint16
    d = np.load(io.BytesIO(b), allow_pickle=True).item()
    assert d["filename"] == "invivo.tif" and d["source"] == "trufact"
    vol = np.stack([_lab(z) for z in range(3)])
    vol[0, 0, 0] = 70000                                                 # needs int32
    ms3 = load_mask_source(("stack_seg.npy", save_masks_npy(vol)), n_planes=3)
    assert ms3.kind == "volume" and ms3.for_plane(0, (20, 24)).dtype == np.int32
    assert all(np.array_equal(ms3.for_plane(z, (20, 24)), vol[z]) for z in range(3))
    with pytest.raises(ValueError):
        save_masks_npy(np.zeros(4))
    with pytest.raises(ValueError, match="non-negative"):
        save_masks_npy(np.full((2, 2), -3))
    assert isinstance(MaskSet(), MaskSet) and len(MaskSet()) == 0
