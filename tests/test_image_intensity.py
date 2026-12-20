"""Ordinary image pixels have the same meaning in loading and segmentation."""
import numpy as np
import pytest
from PIL import Image

from trufact_alignment.planes import load_plane, load_stack
from trufact_alignment.segmentation import load_as_2d


@pytest.mark.parametrize("case", ["palette", "palette_alpha", "rgba", "la", "rgb",
                                  "rgb_key", "gray_key", "gray16", "gray", "binary"])
def test_decoded_intensity_across_entry_points(tmp_path, case):
    options = {}
    if case.startswith("palette"):
        image = Image.fromarray(np.array([[1, 2, 3]], np.uint8)).convert("P")
        palette = [0] * 768
        palette[3:12] = [255, 255, 255, 0, 0, 0, 0, 180, 0]
        image.putpalette(palette)
        expected = [[255, 0, 180]]
        if case == "palette_alpha":
            options["transparency"] = bytes([255, 0, 255, 128])
            expected = [[0, 0, 180 * 128 / 255]]
    elif case == "rgba":
        image = Image.fromarray(np.array([[[255, 0, 0, 0], [0, 200, 0, 128],
                                           [180, 0, 180, 255]]], np.uint8))
        expected = [[0, 200 * 128 / 255, 180]]
    elif case == "la":
        image = Image.fromarray(np.array([[[200, 0], [180, 128], [40, 255]]], np.uint8))
        expected = [[0, 180 * 128 / 255, 40]]
    elif case in ("rgb", "rgb_key"):
        image = Image.fromarray(np.array([[[255, 0, 0], [0, 200, 0], [40, 0, 90]]], np.uint8))
        expected = [[255, 200, 90]]
        if case == "rgb_key":
            options["transparency"] = (255, 0, 0)
            expected[0][0] = 0
    else:
        values = {"gray16": np.array([[0, 4096, 65535]], np.uint16),
                  "gray": np.array([[0, 70, 255]], np.uint8),
                  "gray_key": np.array([[0, 70, 255]], np.uint8),
                  "binary": np.array([[False, True, False]])}[case]
        image = Image.fromarray(values)
        expected = values.astype(np.float32)
        if case == "gray_key":
            options["transparency"] = 70
            expected[0, 1] = 0
    path = tmp_path / f"{case}.png"
    image.save(path, **options)
    original_bytes = path.read_bytes()
    # Covers both in-vivo and ex-vivo; source uploads and multi-file loading.
    arrays = [load_plane(path), load_plane(original_bytes, name=path.name),
              load_stack(path)[0].arr, load_as_2d(path, 0)]
    arrays += load_stack([(path.name, original_bytes), ("copy.png", original_bytes)]).arrays()
    for arr in arrays:
        assert arr.dtype == np.float32
        np.testing.assert_allclose(arr, expected, rtol=1e-6)
    assert path.read_bytes() == original_bytes
