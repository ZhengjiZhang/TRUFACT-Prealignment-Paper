"""Saved runs round-trip real analysis, masks and review without original files."""
from copy import deepcopy
import json
from pathlib import Path
import zipfile
import numpy as np
import pytest
import tifffile
from test_alignment import fixture_module, prepare
from trufact_desktop.alignment_image import AlignmentImage, ImageOptions
from trufact_desktop.result_archive import capture_archive, write_archive, read_archive
from trufact_desktop.result_review import ReviewWindow
from trufact_desktop.export_data import write_export


def test_full_analysis_archive_reopens_without_sources_and_preserves_results(window, app, wait_until, tmp_path, monkeypatch):
    case = fixture_module.make_fixture(tmp_path)
    ex_stack = tifffile.imread(case["exvivo"])
    case["exvivo"] = []
    for number, pixels in enumerate(ex_stack, 1):
        source = tmp_path / f"slice-{number}.tif"
        tifffile.imwrite(source, pixels)
        case["exvivo"].append(source)
    prepare(window, wait_until, tmp_path, case=case)
    calibration = window.pixel_calibration
    calibration.fields["invivo"].setValue(1.31)
    calibration.confirm["invivo"].setChecked(True)
    for plane, pitch in ((1, .75), (3, .625)):
        window.set_plane("exvivo", plane)
        calibration.fields["exvivo"].setValue(pitch)
        calibration.confirm["exvivo"].setChecked(True)
    window.run_action.trigger()
    wait_until(lambda: not window.busy, timeout=90)
    ctrl = window.aligner
    assert ctrl.last_run, window.pipeline_flow.last_result
    assert ctrl.last_run["sp_completed"] == 2
    assert window.result_files.save_action.isEnabled()
    window.set_plane("exvivo", 3)
    original_payload = deepcopy(ctrl.export_payload)
    window.aligner.panel.lock_scale.setValue(2.5)  # Save analyzed settings, not current edits.
    calibration.confirm["invivo"].setChecked(False)
    calibration.fields["exvivo"].setValue(2.)
    manifest, arrays = capture_archive(ctrl, 3, 3)
    path = tmp_path / "saved ç»“æžœ.trufact"
    from PyQt6.QtWidgets import QFileDialog, QMessageBox
    window.tabs.setCurrentIndex(3)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(path), ""))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: QMessageBox.StandardButton.Ok)
    errors = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **kw: errors.append(a[-1]))
    window.result_files.save_action.trigger()
    assert path.exists() and not errors
    for source in {p for loaded in window.loaded.values() for p in loaded.sources}:
        source.rename(source.with_suffix(".moved"))
    restored, pixels = read_archive(path)
    assert restored["report"] == original_payload
    assert restored["selected_plane"] == 3
    for key in arrays:
        np.testing.assert_array_equal(arrays[key], pixels[key])
    window.seg_panel.python.setText(str(tmp_path / "no-compute-environment.exe"))
    review = window.result_files.open_path(path)
    assert review is not None and not errors
    assert ctrl.export_payload == original_payload
    broken = tmp_path / "broken.trufact"
    broken.write_bytes(b"not a result archive")
    assert window.result_files.open_path(broken) is None
    assert errors and ctrl.export_payload == original_payload
    app.processEvents()
    assert review.current_plane == 3 and review.tabs.currentIndex() == 3
    def fields(view):
        table = view.plane_details
        return {table.item(i, 0).text(): table.item(i, 1).text() for i in range(table.rowCount())}
    saved = fields(review.view)
    assert saved == fields(ctrl.view)
    assert saved["Search starting scale"] == "1.3 · manual entry"
    assert saved["Pixel-size ratio"] == "2.096 (1.31 ÷ 0.625)"
    fitted = ctrl.records[3]["scale"]
    assert saved["Final fitted scale"] == f"{fitted:.6g}"
    assert saved["SomaPrint distance reference"] == f"In-vivo · 1.31 ÷ {fitted:.6g} = {1.31 / fitted:.6g} µm per ex-vivo pixel"
    assert len(review.cells.matched_ex.points()) == 65
    assert review.cells.distribution.data == ctrl.cells.distribution.data
    assert review.view.ranks == ctrl.view.ranks
    assert review.viewers["exvivo"].mask_counts[1] > 0
    for plane, direction, pitch in ((3, "forward", .625), (1, "forward", .75), (1, "reverse", 1.31)):
        review.show_plane(plane)
        out = tmp_path / f"plane-{plane}-{direction}.tif"
        AlignmentImage.from_window(review).write(ImageOptions(direction, "tif"), out)
        with tifffile.TiffFile(out) as tf:
            tags = tf.pages[0].tags
            assert tags["ResolutionUnit"].value.name == "CENTIMETER"
            for key in ("XResolution", "YResolution"):
                numerator, denominator = tags[key].value
                assert 10000 * denominator / numerator == pytest.approx(pitch)
    review.show_plane(2)
    assert not review.view.record and not review.cells.record
    assert "not aligned" in review.view.result_header.plain_text.lower()
    review.navigations[0].slider.setValue(0)
    assert review.current_plane == 1
    assert all(n.number.value() == 1 for n in review.navigations)
    for kind in ("alignment", "cells", "scores", "iterations", "across"):
        image, name = review.figure_exports.capture(kind)
        assert not image.isNull(), name
    out = tmp_path / "reexport.json"
    write_export(review.payload, [out])
    assert json.loads(out.read_text()) == original_payload
    review.close()
    app.processEvents()
    # Older archives had a SomaPrint pixel-size setting, but no confirmed calibration.
    legacy = deepcopy(restored)
    del legacy["report"]["pixel_size_um"]
    del legacy["report"]["starting_scale_source"]
    for record in legacy["report"]["planes"]:
        record.pop("target_pixel_um", None)
    old_path = tmp_path / "legacy.trufact"
    write_archive(old_path, legacy, pixels)
    old_review = window.result_files.open_path(old_path)
    assert old_review is not None
    assert fields(old_review.view)["Search starting scale"] == "1.3 · source not recorded"
    assert fields(old_review.view)["Pixel-size ratio"] == "—"
    assert fields(old_review.view)["SomaPrint distance reference"] == saved["SomaPrint distance reference"]
    old_data = AlignmentImage.from_window(old_review)
    for direction in ("forward", "reverse"):
        out = tmp_path / f"legacy-{direction}.tif"
        old_data.write(ImageOptions(direction, "tif"), out)
        with tifffile.TiffFile(out) as tf:
            assert tf.pages[0].tags["ResolutionUnit"].value.name == "NONE"
    old_review.close()
    # Keep one small fixture for actual-EXE and scale-factor acceptance.
    dest = Path(__file__).parents[1] / "build/acceptance/saved-review"
    dest.mkdir(parents=True, exist_ok=True)
    write_archive(dest / "fixture.trufact", restored, pixels)


def mini():
    report = dict(schema="trufact-desktop-results", schema_version=1,
        planes=[dict(plane=7, ok=False, error="failed")],
        inputs=dict(invivo=dict(selected_planes=[dict(plane=4)])))
    images = [dict(role=role, plane=p, array=f"images/{role}-{p}.npy", mask=f"masks/{role}-{p}.npy")
              for role, p in (("invivo", 4), ("exvivo", 7))]
    arrays = {i[key]: np.ones((3, 5), dtype=np.uint16) for i in images for key in ("array", "mask")}
    return dict(schema="trufact-review", version=1, report=report, images=images), arrays


def test_sparse_original_planes_and_failed_results_roundtrip(tmp_path):
    manifest, arrays = mini()
    path = tmp_path / "sparse.trufact"
    write_archive(path, manifest, arrays)
    restored, pixels = read_archive(path)
    assert restored == manifest
    assert len(pixels) == 4


@pytest.mark.parametrize("damage", ["version", "missing", "mask_shape", "pickle", "reference"])
def test_invalid_archives_rejected(tmp_path, damage):
    manifest, arrays = mini()
    if damage == "version":
        manifest["version"] = 999
    elif damage == "missing":
        del arrays["images/exvivo-7.npy"]
    elif damage == "mask_shape":
        arrays["masks/exvivo-7.npy"] = np.ones((2, 5), dtype=np.uint16)
    elif damage == "pickle":
        arrays["images/exvivo-7.npy"] = np.array([object()])
    else:
        manifest["images"][0]["array"] = "../outside.npy"
    path = tmp_path / "bad.trufact"
    with pytest.raises((ValueError, KeyError)):
        write_archive(path, manifest, arrays)
        read_archive(path)


def test_failed_save_preserves_existing_archive(tmp_path):
    manifest, arrays = mini()
    path = tmp_path / "good.trufact"
    write_archive(path, manifest, arrays)
    original = path.read_bytes()
    arrays["images/exvivo-7.npy"] = np.array([object()])
    with pytest.raises(ValueError):
        write_archive(path, manifest, arrays)
    assert path.read_bytes() == original
    assert not list(tmp_path.glob(".trufact-review-*"))


@pytest.mark.parametrize("candidate_id2, valid", [([0, 1], True), ([0, 5], False), ([0], False)])
def test_candidate_pairs_of_unfinished_planes_are_validated(tmp_path, candidate_id2, valid):
    manifest, arrays = mini()
    soma = dict(xy_in=[[1, 2], [3, 4]], xy_ex=[[1, 2], [3, 4]], id1=[], id2=[], pairs=[],
                candidate_id1=[0, 1], candidate_id2=candidate_id2,
                candidate_pairs=[dict(score=1.), dict(score=2.)], candidate_iteration=2)
    manifest["report"]["planes"] = [dict(plane=7, ok=True, R=[[1, 0], [0, 1]], t=[0, 0], scale=1., theta=0.,
                                         tx=0., ty=0., sp_status="failed", soma=soma)]
    path = tmp_path / "candidate.trufact"
    write_archive(path, manifest, arrays)
    if valid:
        assert read_archive(path)[0] == manifest
    else:
        with pytest.raises(ValueError):
            read_archive(path)
