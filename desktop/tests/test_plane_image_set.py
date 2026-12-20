"""Current-pair set export uses the complete source frames and publishes together."""
import json

import numpy as np
from PIL import Image
import pytest
import tifffile

from trufact_desktop.alignment_image import AlignmentImage, IMAGES, ImageOptions
from trufact_desktop.cell_map_image import CellMapImage
from trufact_desktop.plane_image_set import ALIGNMENT_TYPES, PlaneImageSet
from test_review_controls import candidate_record, record


@pytest.fixture
def data():
    inv = np.arange(20, dtype=np.uint16).reshape(4, 5) * 1000
    ex = np.zeros((8, 9), dtype=np.uint16)
    ex[1:5, 2:7] = inv
    pose = dict(plane=9, R=np.eye(2), t=[1, 2], flip=False, scale=1., tx=2., ty=1., theta=0.)
    return AlignmentImage(inv, ex, pose, ((0, 20000), (0, 20000)), .8, (True, True),
                          ((2, 3), (3, 4)), 2, ("in_vivo_M1_2P.tif", "ex_vivo_M1_2P.tif"),
                          (1, 0), "Run snapshot")


@pytest.mark.parametrize("kind", ["final", "candidate"])
def test_two_formats_match_full_frame_single_exports(data, tmp_path, window, kind):
    data.calibrations = {
        "invivo": dict(x_um=1.2, y_um=1.2, source="user_confirmed"),
        "exvivo": dict(x_um=.4, y_um=.4, source="export_override"),
    }
    cells = window.aligner.cells
    result = record() if kind == "final" else candidate_record()
    result.update(plane=9)
    result["soma"].update(xy_in=[[1, 2], [4, 5]], xy_ex=[[2, 2], [6, 5]])
    cells.show_record(result, data.ex.shape)
    batch = PlaneImageSet(data, CellMapImage.from_view(cells))
    assert batch.folder_name == "M1_2P_in-z002_ex-z009"
    folder = tmp_path / batch.folder_name
    batch.write(folder)
    assert sorted(p.name for p in folder.iterdir()) == sorted(batch.filenames)
    assert len(batch.filenames) == 18
    assert batch.filenames == tuple(sorted(batch.filenames))
    assert batch.filenames[8::2] == (
        "05_overlay_in_ex-vivo_frame.png", "06_overlay_in_in-vivo_frame.png",
        "07_alignment_comparison_in_ex-vivo_frame.png", "08_alignment_comparison_in_in-vivo_frame.png",
        "09_cell_matches.png")
    assert {image for image, _ in ALIGNMENT_TYPES} == set(IMAGES)
    for image, stem in ALIGNMENT_TYPES:
        for fmt in ("png", "tif"):
            path = folder / f"{stem}.{fmt}"
            encoding = "tif_display" if fmt == "tif" and image in ("forward", "reverse") else fmt
            opt = ImageOptions(image, encoding)
            if fmt == "png":
                with Image.open(path) as png:
                    actual = np.array(png)
                    meta = json.loads(png.info["Registration"])
            else:
                with tifffile.TiffFile(path) as tif:
                    actual = tif.asarray()
                    meta = json.loads(tif.pages[0].description)
                    tags = tif.pages[0].tags
                    if image in ("comparison", "comparison_in"):
                        assert tags["ResolutionUnit"].value == tifffile.RESUNIT.NONE
                    else:
                        assert tags["ResolutionUnit"].value == tifffile.RESUNIT.CENTIMETER
                        num, den = tags["XResolution"].value
                        pitch = 1.2 if image in ("inv", "reverse", "overlay_in") else .4
                        assert 10000 * den / num == pytest.approx(pitch)
            expected = data.pixels(opt)
            assert actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual, expected)
            assert meta == data.metadata(opt)
    with Image.open(folder / "09_cell_matches.png") as png, tifffile.TiffFile(folder / "09_cell_matches.tif") as tif:
        assert png.size == data.ex.shape[::-1] and tif.pages[0].shape == (*data.ex.shape, 3)
        np.testing.assert_array_equal(np.asarray(png.convert("RGB")), tif.asarray())
        assert tif.pages[0].tags["ResolutionUnit"].value == tifffile.RESUNIT.CENTIMETER
        num, den = tif.pages[0].tags["XResolution"].value
        assert 10000 * den / num == pytest.approx(.4)
        assert json.loads(tif.pages[0].description)["pair_kind"] == kind


def test_registered_tiff_encoding_can_preserve_resampled_analysis_values(data, tmp_path):
    folder = tmp_path / "quantitative"
    PlaneImageSet(data, registered_tiff_format="tif").write(folder)
    for key, stem in ALIGNMENT_TYPES[2:4]:
        actual = tifffile.imread(folder / (stem + ".tif"))
        assert actual.dtype == np.float32
        np.testing.assert_array_equal(actual, data.pixels(ImageOptions(key, "tif")))


def test_cell_map_omission_and_no_overwrite(data, tmp_path):
    batch = PlaneImageSet(data)
    folder = tmp_path / "run" / batch.folder_name
    batch.write(folder)
    assert len(batch.filenames) == len(list(folder.iterdir())) == 16
    assert not any("cell_matches" in p for p in batch.filenames)
    keep = folder / batch.filenames[0]
    keep.write_bytes(b"keep")
    with pytest.raises(FileExistsError, match="Choose a new folder name"):
        batch.write(folder)
    assert keep.read_bytes() == b"keep"


def test_failed_batch_rolls_back_and_can_retry(data, tmp_path, monkeypatch):
    batch = PlaneImageSet(data)
    write = data.write

    def fail_after_first_image(opt, path):
        if opt.format == "tif":
            raise OSError("disk is full")
        write(opt, path)

    with monkeypatch.context() as patch:
        patch.setattr(data, "write", fail_after_first_image)
        with pytest.raises(OSError, match="disk is full"):
            batch.write(tmp_path / "pair")
    assert not list(tmp_path.iterdir())
    batch.write(tmp_path / "pair")
    assert len(list((tmp_path / "pair").iterdir())) == 16
