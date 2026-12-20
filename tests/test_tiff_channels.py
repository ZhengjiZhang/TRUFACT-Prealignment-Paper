"""An invalid channel must not silently change the analysis input."""
import io

import numpy as np
import pytest
import tifffile

from trufact_alignment import planes
from trufact_alignment.tiff_pages import TiffLayoutError


def _image(axes):
    shape = {"CYX": (2, 12, 14), "ZCYX": (3, 2, 12, 14),
             "YXS": (12, 14, 3), "SYX": (3, 12, 14)}[axes]
    arr = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    buf = io.BytesIO()
    tifffile.imwrite(buf, arr, photometric="rgb" if "S" in axes else "minisblack",
                     metadata={"axes": axes})
    return ("channels.tif", buf.getvalue()), arr


@pytest.mark.parametrize("axes", ["CYX", "ZCYX", "YXS", "SYX"])
@pytest.mark.parametrize("channel", [-1, 5])
@pytest.mark.parametrize("loader", [planes.load_stack, planes.load_plane])
def test_invalid_series_channel_reaches_caller(axes, channel, loader):
    source, _ = _image(axes)
    with pytest.raises(TiffLayoutError, match=f"Channel {channel}"):
        loader(source, channel=channel)


@pytest.mark.parametrize("axes", ["CYX", "YXS", "SYX"])
def test_multiple_files_validate_each_channel_and_preserve_valid_pixels(axes):
    source, arr = _image(axes)
    with pytest.raises(TiffLayoutError, match="Channel 5"):
        planes.load_stack([source, source], channel=5)
    stack = planes.load_stack([source, source], channel=1)
    expected = np.take(arr, 1, axis=axes.index("S" if "S" in axes else "C"))
    for plane in stack:
        np.testing.assert_array_equal(plane.arr, expected)
    single = planes.load_stack(source, channel=1)
    assert single.meta["channel_used"] == 1
    np.testing.assert_array_equal(single[0].arr, expected)


@pytest.mark.parametrize("axes", ["CYX", "YXS", "SYX"])
@pytest.mark.parametrize("loader", [planes.load_stack, planes.load_plane])
def test_series_read_failure_does_not_allow_invalid_fallback_channel(monkeypatch, axes, loader):
    source, _ = _image(axes)
    def unreadable_series(*args, **kwargs):
        raise ValueError("bulk read unavailable")
    monkeypatch.setattr(planes, "_load_slices_via_series", unreadable_series)
    with pytest.raises(TiffLayoutError, match="Channel 5"):
        loader(source, channel=5)


def test_known_channel_is_checked_before_bulk_decode(monkeypatch):
    buf = io.BytesIO()
    tifffile.imwrite(buf, np.zeros((5, 12, 14), np.uint16), volumetric=True,
                     photometric="minisblack", metadata={"axes": "CYX"})
    source = ("one_page_channels.tif", buf.getvalue())
    with tifffile.TiffFile(io.BytesIO(source[1])) as tf:
        assert len(tf.pages) == 1 and tf.series[0].axes == "CYX"
    def unreadable_bulk(*args, **kwargs):
        raise ValueError("bulk read unavailable")
    monkeypatch.setattr(tifffile.TiffPageSeries, "asarray", unreadable_bulk)
    for loader in (planes.load_stack, planes.load_plane):
        with pytest.raises(TiffLayoutError, match="Channel 5 is outside 0..4"):
            loader(source, channel=5)
