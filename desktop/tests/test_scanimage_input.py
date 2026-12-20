"""Partial ScanImage input uses the shared automatic reader in the Qt entry."""
import json
import numpy as np
import pytest
import tifffile
from trufact_desktop.export_data import input_metadata


@pytest.mark.parametrize("role", ["invivo", "exvivo"])
def test_partial_scanimage_preview_browsing_and_export(window, wait_until, tmp_path, monkeypatch, role):
    path = tmp_path / "partial.tif"
    data = np.arange(3 * 12 * 14, dtype=np.int16).reshape(3, 12, 14)
    with tifffile.TiffWriter(path) as writer:
        for i, plane in enumerate(data):
            description = (f"acquisitionNumbers = {i+1}\nframeNumbers = {(i+1)*200}\n"
                           "frameNumberAcquisition = 200\nendOfAcquisition = 1\n")
            writer.write(plane, description=description, photometric="minisblack", metadata=None)
    fd = {"SI.hChannels.channelSave": 1, "SI.hStackManager.numSlices": 5,
          "SI.hStackManager.framesPerSlice": 200, "SI.hScan2D.logAverageFactor": 200}
    monkeypatch.setattr(tifffile.TiffFile, "scanimage_metadata", property(lambda tf: {"FrameData": fd}))
    window.load_path(role, path, channel=5)
    wait_until(lambda: not window.busy)
    loaded = window.loaded[role]
    assert len(loaded.stack) == 3 and loaded.channel_used == 0
    assert "Loaded 3 planes" in window.panels[role].message.text()
    assert "specify 5" in window.panels[role].message.text()
    assert window.panels[role].plane.maximum() == 3
    for i in range(3):
        window.viewers[role].plane_slider.setValue(i+1)
        np.testing.assert_array_equal(window.viewers[role].image.image, data[i])
    exported = input_metadata(loaded, [1,3])
    decoded = json.loads(json.dumps(exported, allow_nan=False))
    meta = decoded["reader_metadata"]
    assert meta["n_slices_declared"] == 5 and meta["n_slices_saved"] == 3
    assert meta["channel_requested"] == 5 and meta["channel_used"] == 0
    assert meta["partial_stack"] and meta["warnings"] and meta["layout_recovery_reason"]
    assert meta["source_page_indices"] == [0,1,2]
    assert meta["source_acquisition_numbers"] == [1,2,3]
    loaded.stack.meta["source_page_indices"].clear()
    assert exported["reader_metadata"]["source_page_indices"] == [0,1,2]
