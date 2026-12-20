"""Pixel- and coordinate-level regressions for native-grid image export."""
from dataclasses import replace
import json

import numpy as np
from PIL import Image
import pytest
import tifffile

from trufact_desktop.alignment_image import AlignmentImage, ImageOptions
from trufact_desktop.loading import read_image
from trufact_desktop.source_files import retain_sources


@pytest.fixture
def data():
    inv = np.arange(20, dtype=np.uint16).reshape(4, 5) * 997
    ex = np.zeros((9, 12), np.uint16)
    # Mirror horizontally, turn 90 degrees, translate. Independent landmark:
    # input (r,c) lands at (1+c, 3+r) in ex-vivo.
    ex[1:6, 3:7] = inv.T
    pose = dict(scale=1., R=[[0., -1.], [1., 0.]], t=[5., 3.], flip=True,
                theta=90., tx=3., ty=5., plane=7)
    return AlignmentImage(inv, ex, pose, ((0, 20000), (0, 20000)), 1., (True, True),
                          ((3, 7), (1, 6)), 2, ("in_vivo_test.tif", "ex_vivo_test.tif"), (1, 0), "Test run")


def test_forward_and_inverse_use_native_pixel_centers(data):
    forward = data.pixels(ImageOptions("forward", "tif"))
    inverse = data.pixels(ImageOptions("reverse", "tif"))
    assert forward.shape == data.ex.shape and forward.dtype == np.float32
    np.testing.assert_array_equal(np.isfinite(forward), np.pad(np.ones((5, 4), bool), ((1, 3), (3, 5))))
    np.testing.assert_array_equal(forward[1:6, 3:7], data.inv.T)
    np.testing.assert_array_equal(inverse, data.inv)
    overlay = data.pixels(ImageOptions())
    np.testing.assert_array_equal(overlay[..., 0], overlay[..., 1])
    np.testing.assert_array_equal(overlay[..., 2], overlay[..., 1])


@pytest.mark.parametrize(("kind", "frame"), [("forward", "exvivo"), ("reverse", "invivo")])
@pytest.mark.parametrize("area", ["frame", "crop"])
def test_transformed_tiff_display_and_intensity_share_the_grid(data, tmp_path, kind, frame, area):
    # High intensity offset reproduces scientific float TIFFs that clip to white
    # if opened with an ordinary 0..255 display range.
    data.inv = data.inv + np.uint16(32768)
    data.ex = data.ex + np.uint16(32768)
    data.levels = ((32768, 52768), (32000, 54000))
    data.reference_frame = frame
    data.calibrations[frame] = dict(x_um=.65, y_um=.65, source="user_confirmed")
    view = ImageOptions(kind, "tif_display", area)
    numeric = replace(view, format="tif")
    png = replace(view, format="png")
    for opt in (png, view, numeric):
        data.write(opt, tmp_path / data.filename(opt))
    with tifffile.TiffFile(tmp_path / data.filename(view)) as tf:
        pixels = tf.asarray()
        display_meta = json.loads(tf.pages[0].description)
        assert tf.pages[0].tags["ResolutionUnit"].value == tifffile.RESUNIT.CENTIMETER
    with Image.open(tmp_path / data.filename(png)) as actual:
        np.testing.assert_array_equal(np.asarray(actual), pixels)
    with tifffile.TiffFile(tmp_path / data.filename(numeric)) as tf:
        intensity = tf.asarray()
        raw_meta = json.loads(tf.pages[0].description)
    assert raw_meta["grid"] == display_meta["grid"]
    assert raw_meta["physical_calibration"] == display_meta["physical_calibration"]
    assert intensity.shape == pixels.shape
    assert np.nanmin(intensity) >= 32768 and intensity.dtype == np.float32
    assert pixels.dtype == np.uint8
    assert display_meta["display_range"] == list(data.levels[0 if kind == "forward" else 1])
    assert "display contrast" in display_meta["pixel_values"] and "float32" in raw_meta["pixel_values"]
    assert np.unique(pixels).size > 2
    assert not pixels[~np.isfinite(intensity)].any()


def test_subpixel_scale_crop_and_uncropped_offset(data):
    data.record.update(R=np.eye(2), scale=1.5, flip=False, t=[-1.5, -.75])
    crop = ImageOptions("forward", "tif", "crop")
    np.testing.assert_array_equal(data.pixels(crop), data.pixels(replace(crop, area="frame"))[1:6, 3:7])
    # Output (0,0) samples source at (1,.5) in a plane with a known intensity ramp.
    assert data.pixels(replace(crop, area="frame"))[0, 0] == pytest.approx(5.5 * 997)
    union = ImageOptions(area="union")
    assert data.grid(union) == (-2, -1, 9, 12)
    np.testing.assert_array_equal(data.pixels(union)[2:, 1:], data.pixels(ImageOptions()))
    data.view_range = ((-50, -40), (25, 30))
    with pytest.raises(ValueError, match="outside"):
        data.pixels(crop)


@pytest.mark.parametrize(("image", "reference", "area"), [
    ("inv", "invivo", "frame"), ("reverse", "invivo", "crop"), ("overlay_in", "invivo", "union"),
    ("ex", "exvivo", "crop"), ("forward", "exvivo", "frame"), ("overlay", "exvivo", "union"),
])
def test_calibrated_tiff_measures_the_output_pixel_grid(data, tmp_path, image, reference, area):
    data.calibrations = {
        "invivo": dict(x_um=1.31, y_um=1.31, source="user_confirmed"),
        "exvivo": dict(x_um=.51, y_um=.62, source="export_override"),
    }
    data.reference_frame = reference
    data.view_range = ((1, 4), (1, 3))
    data.record["scale"] = 1.5
    opt = ImageOptions(image, "tif", area)
    path = tmp_path / data.filename(opt)
    data.write(opt, path)
    pitch = data.calibrations[reference]
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        assert page.tags["ResolutionUnit"].value == tifffile.RESUNIT.CENTIMETER
        for tag, axis in (("XResolution", "x_um"), ("YResolution", "y_um")):
            numerator, denominator = page.tags[tag].value
            assert 10000 * denominator / numerator == pytest.approx(pitch[axis])
        meta = json.loads(page.description)
        assert meta["physical_calibration"] == pitch
        assert meta["origin_row_col"] == list(data.grid(opt)[:2])
        assert meta["in_vivo"]["pixel_size_um"] == data.calibrations["invivo"]
        assert meta["ex_vivo"]["pixel_size_um"] == data.calibrations["exvivo"]
        np.testing.assert_array_equal(tif.asarray(), data.pixels(opt))


@pytest.mark.parametrize("image", ["ex", "forward", "overlay", "comparison", "comparison_in"])
def test_uncalibrated_target_and_montages_keep_pixel_units(data, tmp_path, image):
    data.calibrations = {"invivo": dict(x_um=1.31, y_um=1.31, source="user_confirmed")}
    opt = ImageOptions(image, "tif")
    path = tmp_path / data.filename(opt)
    data.write(opt, path)
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        assert page.tags["ResolutionUnit"].value == tifffile.RESUNIT.NONE
        assert json.loads(page.description)["physical_calibration"] is None


@pytest.mark.parametrize("pitch", [1e-12, 1e20])
def test_out_of_range_tiff_spacing_rejects_save_without_replacing_file(data, tmp_path, pitch):
    data.calibrations = {"invivo": dict(x_um=pitch, y_um=pitch, source="export_override")}
    opt = ImageOptions("reverse", "tif")
    path = tmp_path / data.filename(opt)
    path.write_bytes(b"prior export")
    with pytest.raises(ValueError, match="TIFF cannot represent that pixel size"):
        data.write(opt, path, overwrite=True)
    assert path.read_bytes() == b"prior export"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("key", ["inv", "ex", "forward", "reverse", "overlay", "overlay_in",
                                "comparison", "comparison_in"])
@pytest.mark.parametrize("fmt", ["png", "jpg", "tif"])
def test_encoded_files_match_native_canvas(data, tmp_path, key, fmt):
    opt = ImageOptions(key, fmt)
    path = tmp_path / data.filename(opt)
    data.write(opt, path)
    expected = data.pixels(opt)
    if fmt == "tif":
        with tifffile.TiffFile(path) as tf:
            pixels = tf.asarray()
            assert pixels.dtype == expected.dtype
            meta = json.loads(tf.pages[0].description)
            assert meta["grid"] == ("in-vivo" if key in ("reverse", "inv", "overlay_in", "comparison_in") else "ex-vivo")
            assert meta["origin_row_col"] == [0, 0]
            assert meta["in_vivo"]["plane"] == 2 and meta["ex_vivo"]["plane"] == 7
            if key == "reverse":
                mapping = meta["source_to_local_grid_rc"]["ex_vivo"]
                np.testing.assert_array_equal(np.array(mapping["matrix"]) @ [3, 4] + mapping["offset"], [1, 2])
        np.testing.assert_array_equal(pixels, expected)
    else:
        with Image.open(path) as image:
            assert image.format == ("PNG" if fmt == "png" else "JPEG")
            assert image.size == data.dimensions(opt)
            actual = np.array(image)
        assert np.abs(actual.astype(float) - expected).max() < (1 if fmt == "png" else 12)
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        data.write(opt, path)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_only_header_adds_rows_and_raw_16bit_png_is_lossless(data, tmp_path):
    plain = data.pixels(ImageOptions())
    annotated = data.pixels(ImageOptions(parameters=True))
    assert annotated.shape[0] > plain.shape[0]
    np.testing.assert_array_equal(annotated[-plain.shape[0]:], plain)
    opt = ImageOptions("inv", "png16")
    path = tmp_path / data.filename(opt)
    data.write(opt, path)
    np.testing.assert_array_equal(np.array(Image.open(path)), data.inv)


def test_in_vivo_overlay_comparison_union_and_active_crop(data):
    data.reference_frame = "invivo"
    overlay = ImageOptions("overlay_in")
    full = data.pixels(overlay)
    original = data.pixels(ImageOptions("inv"))
    assert full.shape == (4, 5, 3)
    np.testing.assert_array_equal(full, np.repeat(original[..., None], 3, axis=2))
    data.visible = (False, True)
    comparison = data.pixels(ImageOptions("comparison_in"))
    assert comparison.shape == (4, 15, 3)
    assert not comparison[:, :5, 1].any()
    np.testing.assert_array_equal(comparison[:, 5:10], full)
    np.testing.assert_array_equal(comparison[:, 10:], full)
    data.visible = (True, True)
    union = replace(overlay, area="union")
    assert data.grid(union) == (-3, -1, 9, 8)
    np.testing.assert_array_equal(data.pixels(union)[3:7, 1:6], full)
    crop = replace(overlay, area="crop")
    data.view_range = ((.8, 3.7), (1., 2.8))
    assert data.grid(crop) == (1, 1, 3, 4)
    np.testing.assert_array_equal(data.pixels(crop), full[1:3, 1:4])
    np.testing.assert_array_equal(data.pixels(ImageOptions("inv", "tif", "crop")), data.inv[1:3, 1:4])
    meta = data.metadata(crop)
    assert meta["origin_row_col"] == [1, 1] and meta["grid"] == "in-vivo"
    mapping = meta["source_to_local_grid_rc"]["ex_vivo"]
    np.testing.assert_array_equal(np.array(mapping["matrix"]) @ [3, 4] + mapping["offset"], [0, 1])
    with pytest.raises(ValueError, match="same reference frame"):
        data.pixels(ImageOptions("overlay", area="crop"))


def test_inverse_overlay_subpixel_sampling_and_display_levels(data):
    angle = np.deg2rad(16)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    data.record.update(scale=1.2, R=rotation, t=[2.25, 3.15], flip=True)
    ex_rows, ex_cols = np.indices(data.ex.shape)
    data.ex = 10 * ex_rows + ex_cols
    data.levels = ((0, 20000), (0, 255))
    data.opacity = .5
    image = data.pixels(ImageOptions("overlay_in"))
    for r, c in ((0, 0), (1, 2), (2, 3)):
        er, ec = 1.2 * rotation @ [r, data.inv.shape[1] - 1 - c] + [2.25, 3.15]
        ex_value = round(10 * er + ec)
        green = round(round(255 * float(data.inv[r, c]) / 20000) * .5)
        np.testing.assert_array_equal(image[r, c], [ex_value, green, ex_value])


def test_export_dialog_overrides_only_the_selected_tiff_grid(data, app, tmp_path, wait_until):
    from PyQt6.QtCore import QSettings
    from trufact_desktop.alignment_image_dialog import AlignmentImageDialog
    from trufact_desktop.plane_image_set import PlaneImageSet
    data.calibrations["exvivo"] = dict(x_um=.75, y_um=.75, source="user_confirmed")
    settings = QSettings(str(tmp_path / "calibration.ini"), QSettings.Format.IniFormat)
    dialog = AlignmentImageDialog(data, settings, set(), batch=PlaneImageSet(data))
    try:
        dialog.batch_mode.click()
        assert dialog.pixel_sizes.roles == ("invivo", "exvivo")
        inv, ex = (dialog.pixel_sizes.edits[k] for k in ("invivo", "exvivo"))
        assert not inv.text() and float(ex.text()) == .75
        inv.setText("invalid")
        dialog.folder.setText(str(tmp_path))
        dialog.save_button.click()
        assert "positive In-vivo pixel size" in dialog.message.text() and not dialog.writer
        assert not (tmp_path / dialog.batch_name.text()).exists()
        dialog.single_mode.click()
        dialog.image.setCurrentIndex(dialog.image.findData("reverse"))
        dialog.format.setCurrentIndex(dialog.format.findData("tif"))
        assert dialog.pixel_sizes.roles == ("invivo",)
        inv.setText("1.33")
        dialog.save_button.click()
        wait_until(lambda: dialog.saved_path is not None)
        with tifffile.TiffFile(dialog.saved_path) as tf:
            assert json.loads(tf.pages[0].description)["physical_calibration"] == dict(
                x_um=1.33, y_um=1.33, source="export_override")
        assert list(data.calibrations) == ["exvivo"]
        dialog.image.setCurrentIndex(dialog.image.findData("forward"))
        ex.clear()
        assert "exvivo" not in dialog.pixel_sizes.export_data().calibrations
        assert data.calibrations["exvivo"]["x_um"] == .75
        dialog.image.setCurrentIndex(dialog.image.findData("comparison"))
        assert not dialog.pixel_sizes.roles
    finally:
        dialog.close()


def test_dialog_uses_displayed_frame_for_default_overlay_and_current_view(data, app, tmp_path):
    from PyQt6.QtCore import QSettings
    from trufact_desktop.alignment_image_dialog import AlignmentImageDialog
    data.reference_frame = "invivo"
    settings = QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat)
    dialog = AlignmentImageDialog(data, settings, set())
    try:
        assert dialog.image.currentData() == "overlay_in" and dialog.area.currentText() == "In-vivo frame"
        for key in ("inv", "reverse", "overlay_in", "comparison_in", "forward", "overlay", "comparison", "ex"):
            dialog.image.setCurrentIndex(dialog.image.findData(key))
            assert (dialog.area.findData("crop") >= 0) == (key in ("inv", "reverse", "overlay_in", "comparison_in"))
    finally:
        dialog.close()


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "uint32", "float64"])
def test_native_original_survives_file_removal_and_multifile_reindex(tmp_path, dtype):
    planes = np.arange(18 * 20, dtype=dtype).reshape(18, 20)
    if dtype in ("uint32", "float64"):
        planes += 2**25
    a, b = tmp_path / "ex1.tif", tmp_path / "ex2.tif"
    tifffile.imwrite(a, planes)
    tifffile.imwrite(b, planes[::-1])
    loaded = read_image([b, a])
    a.unlink()
    b.unlink()
    remaining, _ = retain_sources(loaded, {b})
    assert remaining.stack[0].arr.dtype == np.float32
    original = remaining.original_plane(0)
    np.testing.assert_array_equal(original, planes[::-1])
    assert original.dtype == planes.dtype


def test_save_dialog_formats_overwrite_and_folder(data, app, wait_until, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QMessageBox
    from trufact_desktop.alignment_image_dialog import AlignmentImageDialog
    source = tmp_path / "source.tif"
    source.write_bytes(b"keep the source")
    settings = QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat)
    dialog = AlignmentImageDialog(data, settings, {source.resolve()})
    assert dialog.options() == ImageOptions()
    dialog.parameters.setChecked(True)
    assert dialog.name.text().endswith("_with-params.png")
    dialog.image.setCurrentIndex(dialog.image.findData("inv"))
    assert dialog.format.currentData() == "tif" and not dialog.parameters.isChecked()
    assert dialog.format.findData("png16") >= 0 and dialog.area.count() == 1
    dialog.folder.setText(str(tmp_path))
    dialog.name.setText(source.name)
    dialog.save_button.click()
    assert "run input" in dialog.message.text() and source.read_bytes() == b"keep the source"
    dialog.image.setCurrentIndex(dialog.image.findData("reverse"))
    dialog.name.setText("my-inverse.tif")
    dialog.format.setCurrentIndex(dialog.format.findData("jpg"))
    assert dialog.name.text() == "my-inverse.jpg" and dialog.area.currentText() == "In-vivo frame"
    output = tmp_path / dialog.name.text()
    output.write_bytes(b"old output")
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.No)
    dialog.save_button.click()
    assert output.read_bytes() == b"old output" and not dialog.saved_path
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Yes)
    dialog.save_button.click()
    wait_until(lambda: dialog.writer is None)
    assert dialog.saved_path == output and settings.value("figures/last_folder") == str(tmp_path)
    with Image.open(output) as saved:
        assert saved.format == "JPEG" and saved.size == (5, 4)
    dialog.image.setCurrentIndex(dialog.image.findData("ex"))
    assert dialog.format.currentData() == "jpg"
    dialog.close()


@pytest.mark.parametrize("include_cells", [False, True])
def test_plane_pair_dialog_previews_exact_files_and_saves_one_folder(
        data, include_cells, window, app, wait_until, tmp_path):
    from PyQt6.QtCore import QSettings
    from trufact_desktop.alignment_image_dialog import AlignmentImageDialog
    from trufact_desktop.cell_map_image import CellMapImage
    from trufact_desktop.plane_image_set import PlaneImageSet
    from test_review_controls import record

    cells = None
    if include_cells:
        plane = record()
        plane["plane"] = data.record["plane"]
        window.aligner.cells.show_record(plane, data.ex.shape)
        cells = CellMapImage.from_view(window.aligner.cells)
    batch = PlaneImageSet(data, cells)
    settings = QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat)
    dialog = AlignmentImageDialog(data, settings, set(), batch=batch)
    dialog.show()
    app.processEvents()
    try:
        assert dialog.single_mode.isChecked() and dialog.fields.isVisible() and dialog.name.isVisible()
        assert not dialog.batch_panel.isVisible() and not dialog.batch_name.isVisible()
        assert dialog.single_mode.x() < dialog.batch_mode.x()
        assert dialog.save_button.text() == "Save"
        dialog.batch_mode.click()
        assert dialog.batch_mode.isChecked() and dialog.batch_panel.isVisible()
        assert not dialog.fields.isVisible() and not dialog.name.isVisible()
        assert dialog.save_button.text() == ("Save 18 files" if include_cells else "Save 16 files")
        entries = [dialog.batch_files.topLevelItem(row) for row in range(dialog.batch_files.topLevelItemCount())]
        assert tuple(item.text(i) for item in entries for i in range(2)) == batch.filenames
        assert all(item.text(0).endswith(".png") and item.text(1).endswith(".tif") for item in entries)
        dialog.single_mode.click()
        assert dialog.name.isVisible() and dialog.fields.isVisible()
        assert dialog.options() == ImageOptions() and dialog.save_button.text() == "Save"
        dialog.batch_mode.click()
        dialog.folder.setText(str(tmp_path))
        dialog.batch_name.setText("..")
        dialog.save_button.click()
        assert dialog.writer is None and "valid result name" in dialog.message.text()
        (tmp_path / "earlier").mkdir()
        dialog.batch_name.setText("earlier")
        dialog.save_button.click()
        assert dialog.writer is None and "already exists" in dialog.message.text()
        dialog.batch_name.setText("selected pair")
        dialog.save_button.click()
        wait_until(lambda: dialog.writer is None)
        assert dialog.saved_path == tmp_path / "selected pair", dialog.message.text()
        assert {path.name for path in dialog.saved_path.iterdir()} == set(batch.filenames)
        assert settings.value("figures/last_folder") == str(tmp_path)
    finally:
        dialog.close()


@pytest.mark.parametrize("shape", [(40, 40), (20, 80), (80, 20)])
def test_save_preview_shows_only_image_and_dialog_surface(data, shape, app, tmp_path):
    from PyQt6.QtCore import QPoint, QSettings
    from PyQt6.QtGui import QColor, QImage
    from trufact_desktop.alignment_image_dialog import AlignmentImageDialog

    data.ex = np.full(shape, 20000, dtype=np.uint16)
    data.visible = (False, True)  # Uniform magenta up to every image edge.
    settings = QSettings(str(tmp_path / "prefs.ini"), QSettings.Format.IniFormat)
    dialog = AlignmentImageDialog(data, settings, set())
    dialog.show()
    app.processEvents()
    try:
        panel = dialog.fields
        capture = QImage(panel.size(), QImage.Format.Format_RGB32)
        panel.render(capture)
        thumb = dialog.thumbnail
        start = thumb.mapTo(panel, QPoint())
        center = start + thumb.rect().center()
        surface = capture.pixelColor(start.x() - 2, center.y())
        assert capture.pixelColor(center) == QColor("magenta")
        if thumb.pixmap().width() < thumb.width():
            ends = (QPoint(start.x() + 1, center.y()), QPoint(start.x() + thumb.width() - 2, center.y()))
        else:
            ends = (QPoint(center.x(), start.y() + 1), QPoint(center.x(), start.y() + thumb.height() - 2))
        assert all(capture.pixelColor(p) == surface for p in ends)
    finally:
        dialog.close()
