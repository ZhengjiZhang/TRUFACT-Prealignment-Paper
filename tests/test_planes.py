# -*- coding: utf-8 -*-
"""Issue 8a: planes.load_stack / load_plane == the pre-8a GUI loader, byte for byte, on
TIFs generated here with tifffile: ImageJ ZYX stacks (with and without Fiji labels),
ZCYX and CZYX hyperstacks (channel de-interleaving), a TCZYX file (T collapsed), a
single-page RGB image (S axis), a 3-deep no-metadata file (one page of 3
samples), a ScanImage-like file whose series covers one page of several, stacks with no
Z axis (depth labelled I / Q), one PNG, several plane files with and without parseable depth
numbers; sources given as a path, bytes and an upload-like object; the metadata read
(axes, shape, channels, z spacing, unit, pixel size).

Review R2 / R4 (deliberate departures from the pre-8a loader, which read these wrongly):
a 2-channel single-depth CYX file is ONE plane (the old loader made its two channels two
depths); a single page holding a whole volume, and a ScanImage-like file read page by
page, honour the in-vivo plane index in load_plane (the old loader returned page 0)."""
from __future__ import annotations
import io
import numpy as np
import pytest
import tifffile as tiff

from trufact_alignment.planes import load_stack, load_plane, Stack, Plane
from trufact_alignment.tiff_pages import TiffLayoutError
import _loader_pre8a as old

rng = np.random.default_rng(8)


def _img(h, w, dtype=np.uint16):
    return (rng.random((h, w)) * 4000).astype(dtype)


def _write(path, arr, **kw):
    tiff.imwrite(str(path), arr, **kw)
    return path


class _Upload:
    def __init__(self, name, data):
        self.name = name; self._data = data

    def getvalue(self):
        return self._data


def _old_stack(paths, tmp_path, channel):
    ups = [_Upload(p.name, p.read_bytes()) for p in paths]
    d = tmp_path / "old"; d.mkdir(exist_ok=True)
    return old.load_ex_vivo_input(ups if len(ups) > 1 else ups[0], d, channel)


def _same(new: Stack, ref):
    assert len(new) == len(ref)
    for p, r in zip(new.planes, ref):
        assert isinstance(p, Plane)
        assert p.z_idx == r["z_idx"] and p.label == r["label"] and p.shape == tuple(r["shape"])
        assert p.arr.dtype == np.float32 and np.array_equal(p.arr, r["arr"])
        assert p.arr.tobytes() == np.asarray(r["arr"]).tobytes()


@pytest.fixture
def files(tmp_path):
    f = {}
    z = np.stack([_img(40, 50) for _ in range(5)])
    f["zyx"] = _write(tmp_path / "stack_zyx.tif", z, imagej=True, metadata={"axes": "ZYX", "spacing": 2.5, "unit": "um"},
                      resolution=(1 / 0.65, 1 / 0.65))
    f["zyx_labels"] = _write(tmp_path / "stack_labels.tif", z, imagej=True,
                             metadata={"axes": "ZYX", "Labels": [f"slice {i}" for i in range(5)]})
    zc = np.stack([np.stack([_img(30, 36), _img(30, 36)]) for _ in range(4)])       # (Z, C, Y, X)
    f["zcyx"] = _write(tmp_path / "hyper_zcyx.tif", zc, imagej=True, metadata={"axes": "ZCYX"})
    f["czyx"] = _write(tmp_path / "hyper_czyx.ome.tif", np.moveaxis(zc, 1, 0), metadata={"axes": "CZYX"})  # OME
    tczyx = np.stack([zc, zc + 7])                                                  # (T, Z, C, Y, X)
    f["tczyx"] = _write(tmp_path / "hyper_tczyx.tif", tczyx, imagej=True, metadata={"axes": "TZCYX"})
    f["rgb"] = _write(tmp_path / "rgb.tif", (rng.random((32, 40, 3)) * 255).astype(np.uint8), photometric="rgb")
    # a 3-deep stack without metadata is written as ONE page of 3 samples ('SYX')
    f["syx"] = _write(tmp_path / "three_samples.tif", np.stack([_img(24, 28) for _ in range(3)]), metadata=None)
    # stacks whose depth axis carries no Z label: tifffile reports 'I' (no metadata) / 'Q' (shaped)
    f["noz_i"] = _write(tmp_path / "noz_i.tif", np.stack([_img(20, 22) for _ in range(6)]), metadata=None)
    f["noz_q"] = _write(tmp_path / "noz_q.tif", np.stack([_img(20, 22) for _ in range(5)]))
    # ScanImage-like: every page its own series -> series[0] covers ONE page of several
    with tiff.TiffWriter(str(tmp_path / "pages_separate.tif")) as tw:
        for _ in range(3):
            tw.write(_img(24, 28), contiguous=False)
    f["pages"] = tmp_path / "pages_separate.tif"
    f["single"] = _write(tmp_path / "single.tif", _img(33, 31))
    f["single_zyx_onepage"] = _write(tmp_path / "onepage_vol.tif", np.stack([_img(12, 14) for _ in range(3)]),
                                     imagej=True, metadata={"axes": "ZYX"})
    # review R2: two channels, ONE depth, stored as two pages (a well-formed ImageJ file)
    f["cyx_onez"] = _write(tmp_path / "two_channels_one_z.tif",
                           np.stack([np.full((12, 14), 10, np.uint16), np.full((12, 14), 99, np.uint16)]),
                           imagej=True, metadata={"axes": "CYX"})
    # review R4: a volume in ONE physical page (SGI ImageDepth); plane z holds the value z
    f["volume_onepage"] = _write(tmp_path / "volume_in_one_page.tif",
                                 (np.arange(5, dtype=np.uint16)[:, None, None] * np.ones((5, 12, 14), np.uint16)),
                                 volumetric=True)
    from PIL import Image
    png = tmp_path / "plane.png"
    Image.fromarray((rng.random((26, 30, 3)) * 255).astype(np.uint8)).save(png)
    f["png"] = png
    for i, k in enumerate((3, 12, 7)):
        _write(tmp_path / f"plane_z{k:03d}.tif", _img(18, 20))
    f["set_numbered"] = [tmp_path / "plane_z003.tif", tmp_path / "plane_z012.tif", tmp_path / "plane_z007.tif"]
    _write(tmp_path / "alpha.tif", _img(18, 20)); _write(tmp_path / "beta.tif", _img(18, 20))
    f["set_names"] = [tmp_path / "alpha.tif", tmp_path / "beta.tif"]
    return f


@pytest.mark.parametrize("key", ["zyx", "zyx_labels", "zcyx", "czyx", "tczyx", "rgb", "syx", "noz_i", "noz_q",
                                 "single", "single_zyx_onepage", "png"])
@pytest.mark.parametrize("channel", [0, 1])
def test_one_file_equals_pre8a(files, tmp_path, key, channel):
    p = files[key]
    ref = _old_stack([p], tmp_path, channel)
    if key == "png":
        ref[0]["label"] = "z=001"
    for src in (p, p.read_bytes(), _Upload(p.name, p.read_bytes())):
        new = load_stack(src, channel, name=(p.name if isinstance(src, bytes) else None))
        _same(new, ref)
        assert new.kind == ("stack" if p.suffix == ".tif" else "images")
        assert new.name == p.name and new.meta["channel"] == channel


@pytest.mark.parametrize("key", ["set_numbered", "set_names"])
def test_file_sets_equal_pre8a(files, tmp_path, key):
    paths = files[key]
    ref = _old_stack(paths, tmp_path, 0)
    new = load_stack([_Upload(p.name, p.read_bytes()) for p in paths], 0)
    for i, row in enumerate(ref):
        row["label"] = f"z={i + 1:03d}"
    _same(new, ref)
    assert new.kind == "images" and new.name == f"{len(paths)} files"
    assert new.meta["depth_from_names"] == (key == "set_numbered")
    if key == "set_numbered":
        assert [p.label for p in new.planes] == ["z=001", "z=002", "z=003"]
        assert [p.src_name for p in new.planes] == ["plane_z003.tif", "plane_z007.tif", "plane_z012.tif"]
    else:
        assert [p.label for p in new.planes] == ["z=001", "z=002"]


def test_independent_series_requires_explicit_mapping(files):
    from trufact_alignment.tiff_pages import TiffLayoutError
    with pytest.raises(TiffLayoutError, match="independent series"):
        load_stack(files["pages"])
    stack = load_stack(files["pages"], page_layout="single")
    assert len(stack) == 3 and stack.meta["layout_source"] == "manual"


def test_load_plane_equals_pre8a(files, tmp_path):
    for key in ("zyx", "zcyx", "single", "png", "rgb", "noz_i", "noz_q", "syx"):
        p = files[key]
        for plane in (0, 2, 99):
            ref = old.load_invivo_2d(p, 1, plane)
            for src in (p, _Upload(p.name, p.read_bytes())):
                got = load_plane(src, 1, plane)
                assert got.dtype == np.float32 and np.array_equal(got, ref) and got.tobytes() == ref.tobytes()


def _pages_of(path):
    with tiff.TiffFile(str(path)) as tf:
        return [np.squeeze(pg.asarray()).astype(np.float32) for pg in tf.pages]


def test_two_channels_one_depth_is_one_plane(files, tmp_path):
    """Review R2: a CYX file (2 channels, 1 depth, 2 pages). The series covers both pages,
    so it is trusted although only one plane remains after the channel is taken out; the
    pre-8a loader mistook the two channels for two depths."""
    p = files["cyx_onez"]
    with tiff.TiffFile(str(p)) as tf:
        assert len(tf.pages) == 2 and tf.series[0].axes == "CYX"
    for channel, value in ((0, 10.0), (1, 99.0)):
        new = load_stack(p, channel)
        assert len(new) == 1 and new.meta["source"] == "series" and new.meta["n_channels"] == 2
        assert new[0].arr.shape == (12, 14) and float(new[0].arr.mean()) == value
        assert float(load_plane(p, channel, 0).mean()) == value
    assert len(_old_stack([p], tmp_path, 1)) == 2                  # the old reading, for the record


def test_volume_in_one_page_selects_the_plane(files):
    """Review R4: one physical page holding a (Z, Y, X) volume. load_stack sees the 5
    planes; load_plane must return the requested one, not page 0's first slice."""
    p = files["volume_onepage"]
    with tiff.TiffFile(str(p)) as tf:
        assert len(tf.pages) == 1 and tf.series[0].shape == (5, 12, 14)
    new = load_stack(p, 0)
    assert len(new) == 5 and [float(pl.arr.mean()) for pl in new] == [0.0, 1.0, 2.0, 3.0, 4.0]
    for plane, value in ((0, 0.0), (4, 4.0), (99, 4.0)):
        got = load_plane(p, 0, plane)
        assert got.shape == (12, 14) and got.dtype == np.float32 and float(got.mean()) == value
    assert float(old.load_invivo_2d(p, 0, 4).mean()) == 0.0        # the old reading, for the record


def test_multiple_volume_pages_preserve_channels_and_depth(tmp_path):
    """A1: two physical pages contain two channels, each holding five Z planes."""
    volume = np.broadcast_to((100 * np.arange(2)[:, None] + np.arange(5))[..., None, None],
                             (2, 5, 8, 9)).astype(np.uint16).copy()
    path = _write(tmp_path / "volume.tif", volume, volumetric=True,
                  photometric="minisblack", metadata={"axes": "CZYX"})
    with tiff.TiffFile(path) as tf:
        assert len(tf.pages) == 2 and tf.pages[0].shape == (5, 8, 9)
    for channel in (0, 1):
        for source in (path, path.read_bytes()):
            stack = load_stack(source, channel, name=path.name)
            assert stack.meta["source"] == "series" and len(stack) == 5
            np.testing.assert_array_equal(np.stack(stack.arrays()), volume[channel])
            np.testing.assert_array_equal(load_plane(source, channel, 4, name=path.name), volume[channel, 4])


def test_overclaimed_series_still_falls_back_to_pages(files, monkeypatch):
    """A series claiming unavailable data must still take the old ScanImage fallback."""
    from types import SimpleNamespace
    from trufact_alignment import planes
    real = planes._series_extent
    def overclaimed(tf):
        # Same physical pages; a malformed series declares twice their array size.
        series = SimpleNamespace(pages=list(tf.pages), shape=(10, 40, 50))
        return real(SimpleNamespace(series=[series], pages=tf.pages))
    monkeypatch.setattr(planes, "_series_extent", overclaimed)
    stack = load_stack(files["zyx"])
    assert len(stack) == 5 and stack.meta["source"] == "pages"
    np.testing.assert_array_equal(np.stack(stack.arrays()), np.stack(_pages_of(files["zyx"])))


def test_page_by_page_file_selects_the_plane(files):
    """Review R4, the ScanImage-like case: the file is read page by page, and load_plane
    returns page `plane` (clamped); the pre-8a loader returned page 0 whatever was asked."""
    p = files["pages"]
    pages = _pages_of(p)
    assert len(pages) == 3
    for plane, want in ((0, 0), (2, 2), (99, 2)):
        for src in (p, _Upload(p.name, p.read_bytes())):
            got = load_plane(src, 1, plane, page_layout="single")
            assert got.tobytes() == pages[want].tobytes()
    assert old.load_invivo_2d(p, 1, 2).tobytes() == pages[0].tobytes()


def test_unit_density_requires_a_physical_unit_for_square_pixel_hint(tmp_path):
    image = np.ones((12, 14), np.uint16)
    for unit, expected in (("um", 1.0), ("pixel", None)):
        path = tmp_path / (unit + ".tif")
        tiff.imwrite(path, image, imagej=True, resolution=(1, 1),
                     resolutionunit="NONE", metadata={"unit": unit})
        assert load_stack(path).meta.get("square_pixel_size_um") == expected


@pytest.mark.parametrize("unit", [r"\u00B5m", r"\u03bcm"])
def test_imagej_escaped_micrometers(tmp_path, unit):
    path = tmp_path / "calibrated.tif"
    tiff.imwrite(path, np.zeros((12, 14), np.uint16), imagej=True,
                 resolution=((1408001, 1000000), (1408001, 1000000)),
                 resolutionunit="NONE", metadata={"unit": unit})
    meta = load_stack(path).meta
    assert meta["unit"] == unit
    assert meta["pixel_size_um"] == pytest.approx(1 / 1.408001)
    assert meta["square_pixel_size_um"] == pytest.approx(1 / 1.408001)


def test_metadata(files):
    m = load_stack(files["zyx"], 0).meta
    assert m["axes"] == "ZYX" and m["shape"] == (5, 40, 50) and m["n_pages"] == 5
    assert m["imagej"] and m["z_spacing"] == 2.5 and m["unit"] == "um"
    assert abs(m["pixel_size_um"] - 0.65) < 1e-6
    assert m["source"] == "series" and isinstance(m["log"], list) and m["log"]
    m = load_stack(files["zcyx"], 1).meta
    assert m["n_channels"] == 2 and m["channel_used"] == 1 and m["axes"] == "ZCYX"
    with pytest.raises(TiffLayoutError, match="Channel 5 is outside 0..1"):
        load_stack(files["zcyx"], 5)
    m = load_stack(files["zyx_labels"], 0).meta
    assert m["fiji_labels"] is True
    m = load_stack(files["noz_i"], 0).meta
    assert m["depth_axis_from"] == "I" and len(load_stack(files["noz_i"], 0)) == 6
    m = load_stack(files["noz_q"], 0).meta
    assert m["depth_axis_from"] == "Q" and len(load_stack(files["noz_q"], 0)) == 5
    assert len(load_stack(files["syx"], 0)) == 1 and load_stack(files["syx"], 0).meta["n_channels"] == 3
    m = load_stack(files["set_names"], 0).meta
    assert m["source"] == "files" and m["n_files"] == 2


def test_sources_and_errors(files):
    assert len(load_stack([], 0)) == 0 and load_stack(None, 0).kind == "images"
    with pytest.raises(ValueError):
        load_stack(files["zyx"].read_bytes(), 0)             # bytes need a name
    with pytest.raises(TypeError):
        load_stack(3.5, 0)
    s = load_stack((files["zyx"].name, files["zyx"].read_bytes()), 0)     # (name, bytes) tuple
    assert len(s) == 5 and s.kind == "stack"
    s2 = load_stack([(files["zyx"].name, files["zyx"])], 0)              # (name, path) in a list
    assert len(s2) == 5 and np.array_equal(s2[0].arr, s[0].arr)
    assert list(s)[0] is s[0] and s.arrays()[0] is s[0].arr
