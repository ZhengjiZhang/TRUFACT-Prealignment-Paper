"""Example data integrity and relocatable, per-modality image-picker defaults."""
import hashlib
import json
from pathlib import Path
import sys

import pytest
import tifffile
from PyQt6.QtWidgets import QFileDialog
from trufact_desktop.loading import read_image
from trufact_desktop.resources import example_directory


def test_shipped_examples_are_single_channel_with_recorded_pixels():
    folder = example_directory()
    assert not list(folder.rglob("*.json"))
    record = Path(__file__).resolve().parents[1] / "packaging/sample_records/01_one_plane_to_plane.json"
    metadata = json.loads(record.read_text(encoding="utf-8"))
    assert metadata["dataset"] == "2_M1_2P_WangEtAl_Fig2"
    assert {p.name for p in folder.glob("*.tif")} == {"in_vivo_M1_2P.tif", "ex_vivo_M1_2P.tif"}
    assert {r["file"]: r["source_channel_zero_based"] for r in metadata["images"]} == {
        "in_vivo_M1_2P.tif": 0, "ex_vivo_M1_2P.tif": 1}
    for record in metadata["images"]:
        path = folder / record["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
        with tifffile.TiffFile(path) as tf:
            assert len(tf.pages) == 1 and tf.series[0].axes == "YX"
            a = tf.asarray()
        assert list(a.shape) == record["shape_yx"] and str(a.dtype) == record["dtype"]
        assert hashlib.sha256(a.tobytes()).hexdigest() == record["pixel_sha256"]
        loaded = read_image(path, 0)
        assert len(loaded.stack) == 1 and loaded.channel_count == 1
        assert (loaded.stack[0].arr == a).all()


@pytest.mark.parametrize("role", ["invivo", "exvivo"])
def test_first_picker_uses_samples_then_the_selected_input_folder(window, tmp_path, monkeypatch, role):
    method = "getOpenFileNames" if role == "exvivo" else "getOpenFileName"
    seen = []
    def choose(parent, title, directory, filters):
        seen.append(Path(directory))
        return ([] if role == "exvivo" else ""), ""
    monkeypatch.setattr(QFileDialog, method, choose)
    monkeypatch.chdir(tmp_path)
    window.panels[role].open_button.click()
    assert seen[-1] == example_directory()
    # A real input outside the example folder retains the existing dialog behavior.
    import numpy as np
    path = tmp_path / "my data.tif"
    tifffile.imwrite(path, np.ones((8, 9), dtype=np.uint16))
    window.loaded[role] = read_image(path, 0)
    window.panels[role].open_button.click()
    assert seen[-1] == tmp_path


def test_frozen_resource_location_follows_executable_not_cwd(tmp_path, monkeypatch):
    exe = tmp_path / "relocated app" / "TRUFACT-Prealignment.exe"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe))
    monkeypatch.chdir(tmp_path)
    assert example_directory() == exe.parent / "example_data"
