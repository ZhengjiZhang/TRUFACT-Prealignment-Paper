"""File removal and modeless controls exercise actual Qt session state."""
from copy import deepcopy
import numpy as np
import tifffile
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from test_alignment import prepare


def test_floating_display_keeps_canvas_and_switches_owner(window, app):
    first, second = window.viewers.values()
    for _ in range(5):
        app.processEvents()
    geometry = first.canvas.geometry()
    first.display.toggle.click()
    app.processEvents()
    dialog = window._display_dialog
    assert dialog.isVisible() and not dialog.isModal()
    assert first.canvas.geometry() == geometry
    first.contrast.setValue(160)
    second.display.toggle.click()
    app.processEvents()
    assert window._display_dialog is dialog and dialog.owner is second.display
    assert not first.display.toggle.isChecked()
    assert dialog.windowTitle() == "Ex-vivo display"
    QTest.keyClick(dialog, Qt.Key.Key_Escape)
    app.processEvents()
    assert not dialog.isVisible() and not second.display.toggle.isChecked()
    first.display.toggle.click()
    assert first.contrast.value() == 160
    dialog.close()


def test_remove_single_returns_to_clickable_empty_state(window, wait_until, tmp_path):
    prepare(window, wait_until, tmp_path)
    other = window.loaded["exvivo"]
    source = window.loaded["invivo"].path
    card = window.panels["invivo"].file_card
    assert card.minimumHeight() >= 44
    assert card.filename.text() == source.name
    card.remove.click()
    assert "invivo" not in window.loaded and window.loaded["exvivo"] is other
    assert source.is_file() and not window.run_action.isEnabled()
    assert not any(k[0] == "invivo" for k in window.segment_results)
    viewer = window.viewers["invivo"]
    assert viewer.image.image is None and viewer.empty_hint.isVisible()
    assert viewer.plane_total.text() == "of 0" and not viewer.plane.isEnabled()
    assert card.filename.text() == "No image selected" and card.remove.isHidden()
    window.load_path("invivo", source)
    wait_until(lambda: not window.busy)
    assert not viewer.empty_hint.isVisible() and not card.remove.isHidden()


def test_multifile_removal_preserves_mask_ownership_and_pixels(window, wait_until, tmp_path):
    paths = []
    for n in (3, 1, 2):
        path = tmp_path / f"image{n}.tif"
        tifffile.imwrite(path, np.full((20, 30), n, np.uint16))
        paths.append(path)
    window.load_path("exvivo", paths)
    wait_until(lambda: not window.busy)
    old = window.loaded["exvivo"]
    for n in (1, 2, 3):
        window.segment_results["exvivo", n] = dict(source="masks", loaded=old, plane=n,
            masks=np.full((20, 30), n, np.int32), signature=None, summary="Imported")
    card = window.panels["exvivo"].file_card
    assert card.manage.isVisible() and card.remove.isHidden()
    assert card.filename.text() == "3 files loaded"
    keep = {old.plane_path(0), old.plane_path(2)}
    window.remove_images("exvivo", keep=keep)
    new = window.loaded["exvivo"]
    assert new.stack[1].arr is old.stack[2].arr
    assert new.plane_path(1) == old.plane_path(2)
    record = window.segment_results["exvivo", 2]
    assert record["loaded"] is new and record["plane"] == 2
    assert np.all(record["masks"] == 3)
    assert old.stack[2].z_idx == 2 and new.stack[1].z_idx == 1
    window.remove_images("exvivo", keep={new.plane_path(1)})
    last = window.loaded["exvivo"]
    assert last.channel_count == 1 and last.plane_channel(0) == 0
    assert last.path.name == "image3.tif"
    assert card.manage.isHidden() and not card.remove.isHidden()
    assert all(p.exists() for p in paths)


def test_pixel_calibration_confirms_square_pitch_per_source(window, wait_until, tmp_path):
    import sys
    first, second = (tmp_path / f"plane{n}.tif" for n in (1, 2))
    pixels = np.ones((20, 24), np.uint16)
    tifffile.imwrite(first, pixels, resolution=(12500, 12500), resolutionunit="CENTIMETER")
    tifffile.imwrite(second, pixels, resolution=(12500, 25000), resolutionunit="CENTIMETER")
    window.load_path("invivo", first)
    window.load_path("exvivo", [second, first])
    wait_until(lambda: not window.busy)
    window.seg_panel.python.setText(sys.executable)
    panel = window.pixel_calibration
    assert panel.snapshot() == {"invivo": {str(first): 1.31}, "exvivo": {}}
    assert panel.fields["invivo"].value() == 1.31
    assert "0.8" in panel.hints["invivo"].text()
    assert panel.fields["exvivo"].value() == .8
    panel.confirm["exvivo"].setChecked(True)
    panel.fields["invivo"].setValue(1.234567)
    panel.confirm["invivo"].setChecked(True)
    assert window.aligner.soma_panel.config()["in_pixel_um"] == 1.234567
    window.set_plane("exvivo", 2)
    assert panel.fields["exvivo"].value() == 0
    assert not panel.confirm["exvivo"].isEnabled()
    panel.fields["exvivo"].setValue(.75)
    panel.confirm["exvivo"].setChecked(True)
    snap = window.aligner.capture(analysis=True)
    assert snap["pixel_size_um"] == {"invivo": {str(first): 1.234567},
                                     "exvivo": {str(first): .8, str(second): .75}}
    panel.apply_all.click()
    window.set_plane("exvivo", 1)
    assert panel.confirm["exvivo"].isChecked() and panel.fields["exvivo"].value() == .75
    window.remove_images("exvivo", keep=[first])
    window.remove_images("invivo")
    assert panel.snapshot() == {"invivo": {}, "exvivo": {str(first): .75}}
    assert snap["pixel_size_um"]["exvivo"][str(first)] == .8
    assert snap["pixel_size_um"]["invivo"][str(first)] == 1.234567


def test_confirmed_m1_scale_is_opt_in_and_follows_pixel_sizes(window, wait_until):
    import sys
    from trufact_desktop.resources import example_directory
    window.load_path("invivo", example_directory() / "in_vivo_M1_2P.tif")
    window.load_path("exvivo", example_directory() / "ex_vivo_M1_2P.tif")
    wait_until(lambda: not window.busy)
    window.seg_panel.python.setText(sys.executable)
    cal, scale = window.pixel_calibration, window.aligner.panel
    assert "0.342773" in cal.hints["invivo"].text()
    assert "0.710227" in cal.hints["exvivo"].text()
    assert cal.fields["invivo"].value() == 1.31
    assert cal.fields["invivo"].cleanText() == "1.31"
    assert cal.fields["exvivo"].cleanText() == "0.710227"
    assert scale.lock_scale.cleanText() == "1.8" and scale.scale_tol.cleanText() == "0.2"
    assert not scale.use_pixel_scale.isEnabled()
    assert cal.confirm["invivo"].isChecked() and not cal.confirm["invivo"].isEnabled()
    cal.confirm["exvivo"].click()
    assert "1.84448" in scale.pixel_scale_hint.text()
    assert scale.auto_scale.isChecked() and scale.scale_tol.value() == .2
    assert window.aligner.capture(analysis=True)["starting_scale_source"] == "cell_areas"
    scale.use_pixel_scale.click()
    snapshot = window.aligner.capture(analysis=True)
    assert snapshot["starting_scale_source"] == "pixel_sizes"
    run = snapshot["config"]
    assert not run["auto_scale"] and run["lock_scale"] == 1.844481 and run["scale_tol"] == .05
    assert run["somaprint"]["in_pixel_um"] == 1.31 and not scale.lock_scale.isEnabled()
    cal.fields["exvivo"].setValue(.655)
    assert scale.config()["lock_scale"] == 2
    scale.use_pixel_scale.click()
    assert scale.lock_scale.isEnabled() and not scale.auto_scale.isChecked()
    cal.fields["exvivo"].setValue(.5)
    assert scale.config()["lock_scale"] == 2
    scale.use_pixel_scale.click()
    scale.auto_scale.click()
    assert not scale.use_pixel_scale.isChecked() and scale.scale_tol.value() == .2
    scale.use_pixel_scale.click()
    cal.fields["exvivo"].setValue(.001)
    assert scale.auto_scale.isChecked() and not scale.use_pixel_scale.isEnabled()
    assert "outside" in scale.pixel_scale_hint.text()
    assert run["lock_scale"] == 1.844481


def test_pixel_size_accepts_typed_precision_and_locale(window):
    from PyQt6.QtCore import QLocale
    field = window.pixel_calibration.fields["invivo"]
    field.setLocale(QLocale("de_DE"))
    field.lineEdit().selectAll()
    QTest.keyClicks(field, "10,012300")
    QTest.keyClick(field, Qt.Key.Key_Return)
    assert field.value() == 10.0123 and field.cleanText() == "10,0123"
    field.setValue(10)
    assert field.cleanText() == "10"


def test_calibrated_scale_uses_run_range_instead_of_viewed_file(window, wait_until, tmp_path):
    sources = [tmp_path / f"plane{n}.tif" for n in (2, 1)]
    for path in sources:
        tifffile.imwrite(path, np.ones((12, 14), np.uint16))
    window.load_path("invivo", sources[0])
    window.load_path("exvivo", sources)
    wait_until(lambda: not window.busy)
    cal, scale, ex = window.pixel_calibration, window.aligner.panel, window.panels["exvivo"]
    cal.fields["exvivo"].setValue(.5)
    cal.confirm["exvivo"].click()
    assert not scale.use_pixel_scale.isEnabled()
    ex.range_enabled.click()
    ex.range_end.setValue(1)
    scale.use_pixel_scale.click()
    assert scale.use_pixel_scale.isChecked() and scale.lock_scale.value() == 2.62
    window.set_plane("exvivo", 2)
    cal.fields["exvivo"].setValue(1.)
    cal.confirm["exvivo"].click()
    assert scale.lock_scale.value() == 2.62
    ex.range_enabled.click()
    assert scale.auto_scale.isChecked() and not scale.use_pixel_scale.isEnabled()
    assert "different pixel sizes" in scale.pixel_scale_hint.text()
    cal.apply_all.click()
    scale.use_pixel_scale.click()
    assert scale.lock_scale.value() == 1.31
    window.aligner.soma_panel.enabled.click()
    cal.confirm["invivo"].click()
    assert scale.auto_scale.isChecked() and not scale.use_pixel_scale.isChecked()
    assert not cal.snapshot()["invivo"]
    cal.confirm["exvivo"].click()
    assert cal.confirm["invivo"].isChecked() and not cal.confirm["invivo"].isEnabled()
    cal.confirm["exvivo"].click()
    cal.confirm["invivo"].click()
    window.aligner.soma_panel.enabled.click()
    assert cal.confirm["invivo"].isChecked() and not cal.confirm["invivo"].isEnabled()
    scale.use_pixel_scale.click()
    window.remove_images("exvivo")
    assert scale.auto_scale.isChecked() and not scale.use_pixel_scale.isEnabled()


def test_removal_is_blocked_while_busy(window, wait_until, tmp_path):
    prepare(window, wait_until, tmp_path)
    old = window.loaded["invivo"]
    window.pipeline_flow.active = True
    try:
        window._refresh_segmentation()
        assert not window.panels["invivo"].file_card.isEnabled()
        window.remove_images("invivo")
        assert window.loaded["invivo"] is old
    finally:
        window.pipeline_flow.active = False
        window._refresh_segmentation()


def test_removal_retains_reviewable_export_snapshot(window, wait_until, tmp_path):
    prepare(window, wait_until, tmp_path)
    ctrl = window.aligner
    ctrl.start(analysis=True)
    wait_until(lambda: not window.busy, timeout=90)
    snapshot = ctrl.result_snapshot
    export = deepcopy(ctrl.export_payload)
    window.remove_images("exvivo")
    assert ctrl.result_snapshot is snapshot and ctrl.export_payload == export
    assert "previous run" in ctrl.view.notice.text()
    assert "Settings or inputs changed" in window.run_status.status_label.text()
    assert window.export_action.isEnabled() and not window.run_action.isEnabled()
    ctrl.show_plane(3)
    assert "Viewing plane 3" in ctrl.view.summary.text()
    np.testing.assert_array_equal(ctrl.view.ex_item.image, snapshot["exvivo"].stack[2].arr)
    ctrl.show_plane(1)
    assert "Viewing plane 1" in ctrl.view.summary.text()
    for navigation in window.result_navigations:
        navigation.plane_requested.emit(3)
        assert "Viewing plane 3" in ctrl.view.summary.text()
        navigation.plane_requested.emit(1)
        assert "Viewing plane 1" in ctrl.view.summary.text()


def test_manage_dialog_applies_and_cancel_keeps_sources(window, wait_until, tmp_path):
    from PyQt6.QtCore import QTimer
    from trufact_desktop.source_files import SourceFilesDialog
    paths = []
    for n in range(2):
        path = tmp_path / f"plane{n}.tif"
        tifffile.imwrite(path, np.ones((12, 14), np.uint16))
        paths.append(path)
    window.load_path("exvivo", paths)
    wait_until(lambda: not window.busy)
    old = window.loaded["exvivo"]
    def cancel():
        dialog = window.findChild(SourceFilesDialog)
        dialog.clear_selection()
        dialog.reject()
    QTimer.singleShot(0, cancel)
    window.manage_images("exvivo")
    assert window.loaded["exvivo"] is old
    def apply():
        dialog = next(d for d in window.findChildren(SourceFilesDialog) if d.isVisible())
        dialog.clear_selection()
        dialog.accept()
    QTimer.singleShot(0, apply)
    window.manage_images("exvivo")
    assert "exvivo" not in window.loaded
    assert all(p.exists() for p in paths)
