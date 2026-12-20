"""Local display changes preserve source data, spatial views and run snapshots."""
from copy import deepcopy
import numpy as np
from test_alignment import prepare
from test_review_controls import record


def test_image_mask_display_preserves_pixels_labels_and_view(window, wait_until, tmp_path, app):
    prepare(window, wait_until, tmp_path)
    viewer = window.viewers["invivo"]
    viewer.display.toggle.setChecked(True)
    app.processEvents()
    pixels = viewer.image.image.copy()
    masks = np.zeros(pixels.shape, np.int32)
    masks[2:8, 2:8] = 17
    original = masks.copy()
    viewer.set_masks(masks)
    viewer.view.setRange(xRange=(0, 20), yRange=(0, 20), padding=0)
    bounds = np.array(viewer.view.viewRange())
    viewer.masks_on.setChecked(True)
    viewer.outlines_on.setChecked(False)
    viewer.mask_opacity.setValue(60)
    assert viewer.mask_item.image[4, 4, 3] == 153
    viewer.mask_opacity_auto.click()
    assert viewer.mask_opacity.value() == 26
    assert viewer.mask_item.image[4, 4, 3] == round(255 * .26)
    viewer.image_on.setChecked(False)
    assert not viewer.image.isVisible() and viewer.mask_item.isVisible()
    viewer.contrast.setValue(200)
    viewer.outlines_on.setChecked(True)
    assert viewer.mask_item.image[2, 2, 3] == 255
    np.testing.assert_array_equal(pixels, viewer.image.image)
    np.testing.assert_array_equal(masks, original)
    np.testing.assert_allclose(viewer.view.viewRange(), bounds)
    assert viewer.mask_counts == (1, 1)


def test_alignment_contrast_is_independent_and_shared_with_gray_previews(window, app):
    view = window.aligner.view
    window.tabs.setCurrentWidget(view)
    a = np.arange(80*90).reshape(80, 90)
    b = np.arange(120*150).reshape(120, 150)
    r = record()
    r.update(scale=1., R=np.eye(2), t=[0, 0], flip=False, theta=0, tx=0, ty=0)
    view.show_record(r, a, b)
    view.display.toggle.setChecked(True)
    app.processEvents()
    view.view.setRange(xRange=(20, 60), yRange=(20, 60), padding=0)
    bounds = np.array(view.view.viewRange())
    ex_levels = view.ex_item.getLevels().copy()
    in_levels = view.in_item.getLevels().copy()
    view.contrasts[0].setValue(200)
    np.testing.assert_allclose(view.ex_item.getLevels(), ex_levels)
    np.testing.assert_allclose(np.ptp(view.in_item.getLevels()), np.ptp(in_levels)/2)
    np.testing.assert_allclose(view.single_items[0].getLevels(), view.in_item.getLevels())
    view.contrasts[1].setValue(50)
    np.testing.assert_allclose(view.single_items[1].getLevels(), view.ex_item.getLevels())
    np.testing.assert_allclose(view.view.viewRange(), bounds)
    np.testing.assert_array_equal(view.in_item.image, a)
    np.testing.assert_array_equal(view.ex_item.image, b)
    view.show_record({**r, "plane": 2}, a, b)
    assert view.contrasts[0].value() == 200
    np.testing.assert_allclose(view.view.viewRange(), bounds)


def test_cell_display_keeps_pairs_selection_and_view(window, app):
    cells = window.aligner.cells
    window.tabs.setCurrentWidget(cells)
    r = record()
    cells.show_record(r, (1000, 1000))
    cells.display.toggle.setChecked(True)
    app.processEvents()
    cells.fit_matched()
    bounds = np.array(cells.canvas.viewRange())
    before = deepcopy(r)
    cells.adapt_size.setChecked(False)  # exactly the chosen size
    cells.point_size.setValue(11)
    cells.unmatched_intensity.setValue(0)
    assert cells.matched_ex.opts["size"] == 11
    assert cells.unmatched_ex.opts["brush"].color().alpha() == 0
    cells.unmatched_intensity.setValue(100)
    assert cells.unmatched_ex.opts["brush"].color().alpha() == 255
    assert cells.selected_marker.opts["size"] == 21  # 10 px larger than the 11 px markers
    np.testing.assert_allclose(cells.canvas.viewRange(), bounds)
    assert r == before and cells.pair.value() == 1
    cells.show_record({**r, "plane": 2}, (1000, 1000))
    assert cells.matched_ex.opts["size"] == 11
    np.testing.assert_allclose(cells.canvas.viewRange(), bounds)


def test_display_options_do_not_stale_completed_analysis(window, wait_until, tmp_path):
    prepare(window, wait_until, tmp_path)
    ctrl = window.aligner
    ctrl.start(analysis=True)
    wait_until(lambda: not window.busy, timeout=90)
    export = deepcopy(ctrl.export_payload)
    config = ctrl.settings(True)
    notice = ctrl.view.notice.text()
    for viewer in window.viewers.values():
        viewer.contrast.setValue(180)
        viewer.mask_opacity.setValue(50)
        viewer.image_on.setChecked(False)
    ctrl.view.contrasts[0].setValue(180)
    ctrl.view.contrasts[1].setValue(70)
    ctrl.view.opacity.setValue(40)
    ctrl.cells.point_size.setValue(10)
    ctrl.cells.unmatched_intensity.setValue(10)
    assert ctrl.settings(True) == config
    assert ctrl.export_payload == export
    assert ctrl.view.notice.text() == notice
    assert not window.busy


def test_point_size_follows_zoom_within_limits_and_can_be_fixed(window, app):
    from trufact_desktop.cell_view import typical_spacing
    cells = window.aligner.cells
    window.tabs.setCurrentWidget(cells)
    grid = [[x, y] for x in range(0, 1000, 25) for y in range(0, 1000, 25)]  # cells 25 px apart
    assert typical_spacing(grid) == 25 and typical_spacing([[1, 1]]) is None
    data = dict(plane=1, ok=True, sp_status="done", assessment="correct", sp_n_final=3,
                soma=dict(xy_in=grid, xy_ex=grid, id1=[0, 1, 2], id2=[0, 1, 2], iterations=[],
                          pairs=[{"score": 1.}, {"score": 2.}, {"score": 3.}]))
    cells.show_record(data, (1000, 1000))
    cells.adapt_size.setChecked(True)
    cells.point_size.setValue(7)

    def size_at(span):
        cells.canvas.setRange(xRange=(400, 400 + span), yRange=(400, 400 + span), padding=0)
        for _ in range(4):
            app.processEvents()
        return cells.matched_ex.opts["size"]

    def spacing_on_screen():
        return 25 / cells.canvas.getViewBox().viewPixelSize()[0]

    far, wide, middle, near = size_at(40000), size_at(2400), size_at(600), size_at(30)
    # Smaller when cells are close together on screen, larger when zoomed in; never beyond the slider's range.
    assert far < wide < middle < near
    assert far == cells.point_size.minimum() and near == cells.point_size.maximum()
    # Square-root rule, anchored at 7 px for the comfortable spacing.
    assert size_at(600) == middle
    assert abs(middle - 7 * (spacing_on_screen() / cells.ANCHOR_SPACING) ** .5) <= .26
    # The view grew fourfold between the two zooms; the markers grew about twofold.
    assert abs(middle / wide - 2) <= .2
    # Reversible: the same view always gives the same size, whatever came before.
    history = [size_at(span) for span in (600, 90, 5000, 600, 2400, 30, 600)]
    assert history[0] == history[3] == history[6] == middle and history[4] == wide
    # The chosen size still scales the result, and the unmatched points follow.
    cells.point_size.setValue(13)
    assert cells.matched_ex.opts["size"] > middle
    assert cells.unmatched_ex.opts["size"] < cells.matched_ex.opts["size"]
    # Adaptation off: exactly the chosen size at any zoom.
    cells.adapt_size.setChecked(False)
    assert size_at(40000) == size_at(30) == 13
    cells.adapt_size.setChecked(True)
    cells.point_size.setValue(7)
