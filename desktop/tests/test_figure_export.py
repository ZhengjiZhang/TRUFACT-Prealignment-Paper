"""PNG pixels, displayed-run identity, saving and unavailable-result handling."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import tifffile
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import QFileDialog, QMessageBox

from trufact_desktop.figure_export import write_png
from trufact_desktop.alignment_image_dialog import AlignmentImageDialog
from test_alignment import prepare


def pixels(image):
    image = image.convertToFormat(QImage.Format.Format_RGBA8888)
    bits = image.constBits()
    bits.setsize(image.sizeInBytes())
    return np.frombuffer(bits, np.uint8).copy().reshape(image.height(), image.width(), 4)


@pytest.mark.parametrize("output", ["screen", "png"])
def test_centroid_marker_diameter_and_white_intersection(window, app, output):
    from test_review_controls import record

    cells = window.aligner.cells
    window.tabs.setCurrentWidget(cells)
    cells.adapt_size.setChecked(False)
    cells.point_size.setValue(13)
    data = record()
    data["sp_n_final"] = 3
    # On the native 100 px grid, offset the last two pairs by 3 and 16 pixels.
    # The on-screen plot is several times wider and needs smaller offsets.
    offset = (1, 8) if output == "screen" else (3, 16)
    data["soma"].update(id1=[0, 1, 2], id2=[0, 1, 2], pairs=[{} for _ in range(3)],
                        xy_ex=[[20, 50], [50, 50], [74, 50]],
                        xy_in=[[20, 50], [50 + offset[0], 50], [74 + offset[1], 50]])
    cells.show_record(data, (100, 100))
    cells.pair.setValue(0)
    cells.lines_on.setChecked(False)
    cells.canvas.setRange(xRange=(0, 100), yRange=(0, 100), padding=0)

    def rgb():
        app.processEvents()
        image = cells.canvas.grab().toImage() if output == "screen" else window.figures.capture("cells", area="Current view")[0]
        return pixels(image)[:, :, :3]

    before = rgb()
    yellow = (before == [255, 220, 69]).all(axis=2)
    rows = np.flatnonzero(yellow.any(axis=1))
    y = rows[len(rows) // 2]
    columns = np.flatnonzero(yellow[y])
    disks = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
    assert len(disks) == 3
    cells.matched_on.click()
    after = rgb()[y]
    # Fully coincident, partially intersecting and separated pairs on the same scan line.
    # Up to two edge pixels vary with antialiasing and subpixel placement.
    white = (after == 255).all(axis=1)
    green = (after == [85, 255, 102]).all(axis=1)
    magenta = (after == [255, 102, 255]).all(axis=1)
    assert white[disks[0]].sum() >= len(disks[0]) - 2
    assert white[disks[1]].any() and magenta[disks[1]].any()
    assert green[disks[1][-1]+1:disks[2][0]].any()
    assert not white[disks[2][0]:].any()
    assert abs(int(magenta[disks[2]].sum()) - len(disks[2])) <= 2
    assert abs(int(green[disks[2][-1]+1:].sum()) - len(disks[2])) <= 2


def test_figures_render_current_ranges_layers_and_keep_results(window, wait_until, tmp_path, app):
    prepare(window, wait_until, tmp_path)
    window.run_action.trigger()
    wait_until(lambda: not window.busy, timeout=90)
    ctrl = window.aligner
    saved_results = deepcopy(ctrl.export_payload)
    window.set_plane('exvivo', 1)
    outputs = []
    for kind, tab, subpage in (('alignment', 1, None), ('cells', 2, None),
                              ('scores', 3, None), ('iterations', 3, None),
                              ('across', 4, 0), ('across', 4, 1)):
        window.tabs.setCurrentIndex(tab)
        if subpage is not None:
            ctrl.across.pages.setCurrentIndex(subpage)
        for _ in range(4):
            app.processEvents()
        image, name = window.figures.capture(kind)
        assert image.width() == (ctrl.view.ex_item.image.shape[1] if kind in ("alignment", "cells") else 1600)
        assert image.height() > 250
        assert pixels(image).std() > 10
        assert 'Plane 1' in image.text('Title') if kind != 'across' else 'Across planes' in image.text('Title')
        target = tmp_path / name
        write_png(image, target)
        loaded = QImage(str(target))
        assert not loaded.isNull() and loaded.text('Title') == image.text('Title')
        np.testing.assert_array_equal(pixels(loaded), pixels(image))
        outputs.append(target)
    assert len(set(outputs)) == 6
    window.tabs.setCurrentIndex(1)
    app.processEvents()
    view = ctrl.view
    view.view.setRange(xRange=(70, 210), yRange=(80, 220), padding=0)
    original_range = np.array(view.view.viewRange())
    original_transform = view.in_item.transform()
    before, _ = window.figures.capture('alignment')
    view.reference_frame.setCurrentIndex(view.reference_frame.findData("invivo"))
    inv_overlay, inv_name = window.figures.capture("alignment")
    assert (inv_overlay.height(), inv_overlay.width()) == view.in_item.image.shape
    dialog = window.figures.alignment_dialog()
    dialog.single_mode.click()
    assert dialog.image.currentData() == "overlay_in" and dialog.name.text() == inv_name
    np.testing.assert_array_equal(pixels(inv_overlay)[:, :, :3], dialog.data.pixels(dialog.options()))
    dialog.close()
    view.reference_frame.setCurrentIndex(view.reference_frame.findData("exvivo"))
    # Restore this specific test crop before checking the layer controls.
    view.view.setRange(xRange=original_range[0], yRange=original_range[1], padding=0)
    view.in_on.setChecked(False)
    view.ex_on.setChecked(False)
    after, _ = window.figures.capture('alignment')
    assert np.count_nonzero(pixels(before) != pixels(after)) > 100
    np.testing.assert_allclose(view.view.viewRange(), original_range)
    assert view.in_item.transform() == original_transform
    assert not view.in_on.isChecked() and not view.ex_on.isChecked()
    ctrl.panel.scale_tol.setValue(.18)
    old, _ = window.figures.capture('alignment')
    assert 'previous run' in old.text('Description')
    assert ctrl.export_payload == saved_results
    window.set_plane('exvivo', 2)  # Failed layer: no old plot is exportable.
    assert not view.save_png.isEnabled() and not ctrl.cells.save_png.isEnabled()
    assert not ctrl.cells.save_statistics.isEnabled()
    for kind in ('alignment', 'cells', 'scores', 'iterations'):
        with pytest.raises(ValueError, match='No result'):
            window.figures.capture(kind)
    # Cross-plane figures still have the successful layers.
    assert ctrl.across.save_png.isEnabled()
    assert 'torch' not in sys.modules and 'trufact_alignment.pipeline' not in sys.modules


def test_save_png_freezes_plane_and_remembers_folder(window, wait_until, tmp_path, app, monkeypatch):
    prepare(window, wait_until, tmp_path)
    window.aligner.start()
    wait_until(lambda: not window.busy, timeout=90)
    window.set_plane('exvivo', 1)
    window.tabs.setCurrentIndex(1)
    app.processEvents()
    destination = tmp_path / '导出 图像'
    destination.mkdir()
    suggestions = []

    def choose(dialog):
        assert dialog.single_mode.isChecked()
        suggestions.append(Path(dialog.name.text()))
        window.set_plane('exvivo', 3)  # A nested event loop must not relabel the frozen image.
        dialog.folder.setText(str(destination))
        dialog.name.setText('overlay')
        dialog.save_button.click()
        wait_until(lambda: dialog.writer is None)
        assert dialog.saved_path, dialog.message.text()

    monkeypatch.setattr(AlignmentImageDialog, 'exec', choose)
    window.aligner.view.save_png.click()
    image = QImage(str(destination / 'overlay.png'))
    assert image.text('Title') == 'Alignment · Plane 1'
    assert suggestions[0].name.endswith('z001_overlay.png')
    assert window.seg_panel.settings.value('figures/last_folder') == str(destination)
    assert window.panels['exvivo'].plane.value() == 3
    assert 'Saved image' in window.statusBar().currentMessage()

    def save_set(dialog):
        assert dialog.single_mode.isChecked()
        dialog.batch_mode.click()
        assert dialog.batch_mode.isChecked() and dialog.batch.data.record["plane"] == 3
        assert len(dialog.batch.filenames) == 16  # Both reference frames, alignment-only run.
        window.set_plane("exvivo", 1)
        dialog.save_button.click()
        wait_until(lambda: dialog.writer is None)
        assert dialog.saved_path, dialog.message.text()

    monkeypatch.setattr(AlignmentImageDialog, "exec", save_set)
    folder = window.figures.save("alignment")
    assert folder.parent == destination and folder.name.endswith("_in-z001_ex-z003")
    assert len(list(folder.iterdir())) == 16
    for path in folder.glob("*.tif"):
        with tifffile.TiffFile(path) as tif:
            assert json.loads(tif.pages[0].description)["ex_vivo"]["plane"] == 3
    assert "Saved image set" in window.statusBar().currentMessage()


def test_cancel_overwrite_and_write_errors_preserve_files(window, tmp_path, monkeypatch):
    image = QImage(50, 40, QImage.Format.Format_ARGB32)
    image.fill(0xff123456)
    monkeypatch.setattr(window.figures, 'capture', lambda kind: (image, 'test.png'))
    chosen = ['']
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a, **kw: (chosen[0], 'PNG image (*.png)'))
    warnings = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: warnings.append(a[-1]))
    assert window.figures.save('scores') is None
    path = tmp_path / 'existing.PNG'
    path.write_bytes(b'keep this file')
    chosen[0] = str(path)
    monkeypatch.setattr(QMessageBox, 'question', lambda *a: QMessageBox.StandardButton.No)
    assert window.figures.save('scores') is None and path.read_bytes() == b'keep this file'
    monkeypatch.setattr(QMessageBox, 'question', lambda *a: QMessageBox.StandardButton.Yes)
    assert window.figures.save('scores') == path
    assert not QImage(str(path)).isNull()
    chosen[0] = str(tmp_path / 'absent' / 'figure.png')
    assert window.figures.save('scores') is None and warnings
    assert not (tmp_path / 'absent').exists()
    assert window.seg_panel.settings.value('figures/last_folder') == str(tmp_path)


def test_input_png_cannot_be_overwritten(window, wait_until, tmp_path, monkeypatch):
    path = tmp_path / 'input.png'
    image = QImage(60, 60, QImage.Format.Format_ARGB32)
    image.fill(0xff778899)
    image.save(str(path))
    original = path.read_bytes()
    window.load_path('invivo', path)
    wait_until(lambda: not window.busy)
    monkeypatch.setattr(window.figures, 'capture', lambda kind: (image, 'figure.png'))
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a, **kw: (str(path), 'PNG image (*.png)'))
    warnings = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: warnings.append(a[-1]))
    assert window.figures.save('scores') is None
    assert path.read_bytes() == original and 'input image' in warnings[-1]


def test_failed_statistics_can_export_available_evidence_only(window, app):
    from test_review_controls import record
    current = record('failed')
    current['assessment'] = 'uncertain'
    current['soma']['score_distribution'] = dict(iteration=1, n_matched=0,
        bins=[0, 1, 2], density=[.4, .6], x=[0, 1, 2], h0=[], gmm=[], cutoff=None,
        statistics_ok=False, reason='No cutoff found')
    cells = window.aligner.cells
    window.tabs.setCurrentWidget(cells.statistics)
    cells.show_record(current, (1000, 1000))
    app.processEvents()
    assert cells.save_score.isEnabled() and cells.save_statistics.isEnabled()
    assert not cells.save_iterations.isEnabled() and not cells.save_png.isEnabled()
    image, _ = window.figures.capture('scores')
    assert 'failed' in image.text('Description') and 'uncertain' in image.text('Description')
    with pytest.raises(ValueError, match='No SomaPrint'):
        window.figures.capture('cells')
    with pytest.raises(ValueError, match='No iteration curve'):
        window.figures.capture('iterations')
    # Candidate pairs of an unfinished run can be exported; the figure says what they are.
    from test_review_controls import candidate_record
    cells.show_record(candidate_record(), (1000, 1000))
    app.processEvents()
    image, _ = window.figures.capture('cells')
    assert 'Candidate pairs: 2' in image.text('Description') and 'uncertain' in image.text('Description')
    cells.clear()
    assert not cells.save_score.isEnabled()


def test_encoding_failure_does_not_replace_existing_image(tmp_path):
    path = tmp_path / 'figure.png'
    path.write_bytes(b'previous image')

    class UnencodableImage:
        def save(self, device, format):
            device.write(b'incomplete output')
            return False

    with pytest.raises(OSError, match='encode'):
        write_png(UnencodableImage(), path)
    assert path.read_bytes() == b'previous image'


@pytest.mark.parametrize("kind", ["cells", "alignment"])
def test_png_area_and_layer_choices_preserve_zoom(window, app, kind):
    from test_review_controls import record

    ctrl, figures = window.aligner, window.figures
    example = record()
    if kind == "cells":
        window.tabs.setCurrentWidget(ctrl.cells)
        ctrl.cells.show_record(example, (1000, 1000))
        box = ctrl.cells.canvas.getViewBox()
    else:
        window.tabs.setCurrentWidget(ctrl.view)
        example.update(scale=1., R=np.eye(2), t=[2., 3.], flip=False, tx=3., ty=2., theta=0.)
        image = np.indices((100, 100))[0].astype(float)
        ctrl.view.show_record(example, image, image.T.copy())
        box = ctrl.view.view
    for _ in range(4):
        app.processEvents()
    box.setRange(xRange=(8, 35), yRange=(8, 35), padding=0)
    original = np.array(box.viewRange())
    if kind == "alignment":
        dialog = figures.alignment_dialog()
        dialog.single_mode.click()
        assert dialog.area.currentData() == "frame"
        full = dialog.data.pixels(dialog.options())
        dialog.area.setCurrentIndex(dialog.area.findData("crop"))
        current = dialog.data.pixels(dialog.options())
        assert current.size < full.size and dialog.name.text().endswith("_crop.png")
        for key in ("forward", "reverse", "inv", "ex", "comparison"):
            dialog.image.setCurrentIndex(dialog.image.findData(key))
            assert not dialog.thumbnail.pixmap().isNull(), key
        np.testing.assert_allclose(box.viewRange(), original)
        return
    dialog = figures.cell_dialog()
    assert dialog.area.currentText() == "Full map"
    full = dialog.cell_map.render("frame")
    assert dialog.name.text().endswith("_full.png")
    np.testing.assert_allclose(box.viewRange(), original)
    dialog.area.setCurrentText("Current view")
    current = dialog.cell_map.render("crop")
    assert dialog.name.text().endswith("_current.png")
    top, left, bottom, right = dialog.cell_map.bounds("crop")
    np.testing.assert_array_equal(pixels(current), pixels(full)[top:bottom, left:right])
    np.testing.assert_allclose(box.viewRange(), original)
    ctrl.cells.lines_on.setChecked(False)
    dialog.lines.setCurrentText("Include lines")
    with_lines = dialog.cell_map.render("crop", dialog.lines.currentData())
    dialog.lines.setCurrentText("Omit lines")
    without_lines = dialog.cell_map.render("crop", dialog.lines.currentData())
    assert not np.array_equal(pixels(with_lines), pixels(without_lines))
    assert not ctrl.cells.lines.isVisible() and not ctrl.cells.lines_on.isChecked()


def test_cell_png_omits_selection_and_restores_it_even_on_error(window, app, monkeypatch):
    from test_review_controls import record
    import trufact_desktop.figure_export as export_module

    cells = window.aligner.cells
    window.tabs.setCurrentIndex(2)
    cells.show_record(record(), (1000, 1000))
    cells.pair.setValue(0)
    # Let layout/range changes and the deferred adaptive point-size update settle.
    for _ in range(5):
        app.processEvents()
    baseline, _ = window.figures.capture('cells')
    cells.pair.setValue(1)
    app.processEvents()
    assert cells.highlight.isVisible() and cells.selected_marker.isVisible()
    selected, _ = window.figures.capture('cells')
    np.testing.assert_array_equal(pixels(baseline), pixels(selected))
    assert cells.pair.value() == 1
    assert cells.highlight.isVisible() and cells.selected_marker.isVisible()
    assert 'Selected: white' not in selected.text('Description')

    def fail_render(*args, **kwargs):
        assert cells.highlight.isVisible() and cells.selected_marker.isVisible()
        raise ValueError('Render failed')

    monkeypatch.setattr(export_module.CellMapImage, 'render', fail_render)
    with pytest.raises(ValueError, match='Render failed'):
        window.figures.capture('cells')
    assert cells.pair.value() == 1
    assert cells.highlight.isVisible() and cells.selected_marker.isVisible()


@pytest.mark.parametrize("fmt", ["png", "jpg", "tif"])
def test_cell_save_button_writes_frozen_plane(window, app, wait_until, tmp_path, monkeypatch, fmt):
    from PIL import Image
    from test_review_controls import record

    cells = window.aligner.cells
    window.tabs.setCurrentWidget(cells)
    cells.show_record(record(), (1000, 1000))
    app.processEvents()

    def choose(dialog):
        cells.clear()
        dialog.area.setCurrentText("Current view")
        dialog.format.setCurrentIndex(dialog.format.findData(fmt))
        assert not dialog.thumbnail.pixmap().isNull()
        dialog.folder.setText(str(tmp_path))
        dialog.save_button.click()
        wait_until(lambda: dialog.writer is None)
        assert dialog.saved_path, dialog.message.text()
        expected = dialog.cell_map.render("crop", dialog.lines.currentData())
        with Image.open(dialog.saved_path) as saved:
            assert saved.format == {"png": "PNG", "jpg": "JPEG", "tif": "TIFF"}[fmt]
            assert saved.size == (expected.width(), expected.height())
            assert saved.mode == "RGB"
            if fmt != "jpg":
                np.testing.assert_array_equal(np.asarray(saved), pixels(expected)[:, :, :3])
    monkeypatch.setattr(AlignmentImageDialog, "exec", choose)
    cells.save_png.click()
    assert list(tmp_path.glob(f"cell_matches_plane_*_current.{fmt}"))


def test_alignment_and_cells_share_all_save_options(window, app, wait_until, tmp_path):
    from test_review_controls import record

    ctrl = window.aligner
    example = record()
    example.update(scale=1., R=np.eye(2), t=[2., 3.], flip=False, tx=3., ty=2., theta=0.)
    intensities = np.indices((100, 100))[0].astype(float) + 2500
    ctrl.view.show_record(example, intensities, intensities.T.copy())
    ctrl.cells.show_record(example, intensities.shape)
    app.processEvents()
    for launch, initial in ((window.figures.cell_dialog, "cells"), (window.figures.alignment_dialog, "overlay")):
        dialog = launch()
        assert dialog.single_mode.isChecked() and len(dialog.batch.filenames) == 18
        assert dialog.batch.filenames[-1] == "09_cell_matches.tif"
        assert dialog.registered_tiffs.currentData() == "tif_display"
        assert dialog.image.currentData() == initial
        assert [dialog.image.itemData(i) for i in range(dialog.image.count())] == [
            "inv", "ex", "forward", "reverse", "overlay", "overlay_in", "comparison", "comparison_in", "cells"]
        dialog.image.setCurrentIndex(dialog.image.findData("cells"))
        assert dialog.form.isRowVisible(dialog.lines) and dialog.parameters.isHidden()
        dialog.format.setCurrentIndex(dialog.format.findData("tif"))
        assert dialog.pixel_sizes.roles == ("exvivo",)
        dialog.image.setCurrentIndex(dialog.image.findData("reverse"))
        assert not dialog.form.isRowVisible(dialog.lines)
        assert dialog.format.currentData() == "tif_display" and dialog.pixel_sizes.roles == ("invivo",)
        dialog.batch_mode.click()
        if initial == "cells":
            dialog.registered_tiffs.setCurrentIndex(dialog.registered_tiffs.findData("tif"))
            dialog.folder.setText(str(tmp_path))
            dialog.save_button.click()
            wait_until(lambda: dialog.saved_path is not None)
            assert tifffile.imread(next(dialog.saved_path.glob("03*.tif"))).dtype == np.float32
        dialog.close()
