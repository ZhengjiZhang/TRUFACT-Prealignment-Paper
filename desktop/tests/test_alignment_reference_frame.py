"""Landmark, viewport, and result-state checks for the selectable alignment frame."""
import numpy as np
import pytest
from PyQt6.QtCore import QPoint, QPointF

from test_alignment_navigation import drag, position, wheel
from test_review_controls import record


def display(window, app, flip):
    view = window.aligner.view
    window.tabs.setCurrentWidget(view)
    window.resize(1400, 850)
    angle = np.deg2rad(31)
    r = dict(record(), scale=1.6, R=[[np.cos(angle), -np.sin(angle)],
                                      [np.sin(angle), np.cos(angle)]],
             t=[94, 67], tx=67., ty=94., theta=31., flip=flip)
    inv = np.arange(80 * 110, dtype=np.uint16).reshape(80, 110)
    ex = np.zeros((360, 450), np.uint16)
    view.show_record(r, inv, ex)
    app.processEvents()
    return view, r, inv, ex


@pytest.mark.parametrize("flip", [False, True])
def test_inverse_maps_both_layers_and_keeps_inspection_region(window, app, flip):
    view, result, inv, ex = display(window, app, flip)
    assert view.reference_frame.currentData() == "exvivo"
    row, col = 27, 39
    ex_rc = result["scale"] * (np.asarray(result["R"]) @ [row, inv.shape[1] - 1 - col if flip else col]) + result["t"]
    landmark = QPointF(ex_rc[1] + .5, ex_rc[0] + .5)
    view.view.setRange(xRange=(landmark.x()-25, landmark.x()+25),
                       yRange=(landmark.y()-18, landmark.y()+18), padding=0)
    app.processEvents()
    zoomed = np.asarray(view.view.viewRange())

    view.reference_frame.setCurrentIndex(view.reference_frame.findData("invivo"))
    app.processEvents()
    assert view.in_item.transform().isIdentity() and view.single_items[0].transform().isIdentity()
    assert view.ex_item.transform() == view.single_items[1].transform()
    for item in (view.ex_item, view.single_items[1]):
        p = item.transform().map(landmark)
        np.testing.assert_allclose([p.y(), p.x()], [row+.5, col+.5])
    assert view.in_title.text == "In-vivo" and view.ex_title.text == "Transformed ex-vivo"
    assert "In-vivo → ex-vivo" in view.result_header.plain_text
    extent = np.asarray(view.view.viewRange())
    np.testing.assert_allclose(extent.mean(axis=1), [col+.5, row+.5])
    # Aspect locking can add a fraction of a pixel when a subplot title changes width.
    np.testing.assert_allclose(np.ptp(extent, axis=1), np.ptp(zoomed, axis=1) / 1.6, rtol=.01)
    for box in view.single_views:
        np.testing.assert_allclose(box.state["targetRange"], extent)
    np.testing.assert_array_equal(view.ex_item.image, ex)
    np.testing.assert_array_equal(view.in_item.image, inv)

    view.reference_frame.setCurrentIndex(0)
    app.processEvents()
    np.testing.assert_allclose(view.view.viewRange(), zoomed)
    assert view.ex_item.transform().isIdentity()


def test_inverse_full_frame_reset_and_synchronized_navigation(window, app):
    view, r, inv, ex = display(window, app, True)
    view.fit()
    view.reference_frame.setCurrentIndex(1)
    app.processEvents()
    full = np.asarray(view.view.viewRange())
    np.testing.assert_allclose(full.mean(axis=1), [inv.shape[1]/2, inv.shape[0]/2])
    assert np.all(np.ptp(full, axis=1) >= inv.shape[::-1])
    box = view.single_views[1]
    point = position(view, box)
    wheel(view.canvas, point, 120)
    drag(view.canvas, point, point + QPoint(18, 21))
    app.processEvents()
    zoomed = np.asarray(view.view.viewRange())
    assert np.all(np.ptp(zoomed, axis=1) < np.ptp(full, axis=1))
    for box in view.single_views:
        np.testing.assert_allclose(box.state["targetRange"], zoomed)
    # Reviewing the next layer, a failed plane, or a completed preview retains the chosen frame.
    view.show_record(dict(r, plane=2, t=[28, 89], ty=28, tx=89, preview=True), inv, ex)
    np.testing.assert_allclose(view.view.viewRange(), zoomed)
    view.clear_image("No transform available.")
    assert not view.reference_frame.isEnabled() and not view.save_png.isEnabled()
    view.show_record(r, inv, ex)
    assert view.reference_frame.isEnabled() and view.reference_frame.currentData() == "invivo"
    view.fit()
    np.testing.assert_allclose(view.view.viewRange(), full)


def test_inverse_canvas_paints_mirrored_rotated_landmarks_in_both_layers(window, app):
    view, r, inv, ex = display(window, app, True)
    inv = np.zeros_like(inv)
    ex = np.zeros_like(ex)
    r.update(scale=2., theta=90., R=[[0., -1.], [1., 0.]], t=[250., 60.], ty=250., tx=60.)
    points = [(27, 39), (61, 75)]
    for row, col in points:
        inv[row-1:row+2, col-1:col+2] = 1000
        # Independently place the matching ex-vivo landmark: mirror, rotate 90°, scale, translate.
        er, ec = 250 - 2 * (inv.shape[1] - 1 - col), 60 + 2 * row
        ex[er-2:er+3, ec-2:ec+3] = 1000
    view.show_record(r, inv, ex)
    view.reference_frame.setCurrentIndex(1)
    view.opacity.setValue(100)
    view.fit()
    for in_on, ex_on in ((True, False), (False, True), (True, True)):
        view.in_on.setChecked(in_on)
        view.ex_on.setChecked(ex_on)
        app.processEvents()
        buffer = view.canvas.viewport().grab().toImage()
        for row, col in [*points, (42, 65)]:
            scene = view.view.mapViewToScene(QPointF(col+.5, row+.5))
            pos = view.canvas.mapFromScene(scene)
            pixel = buffer.pixelColor(round(pos.x() * buffer.devicePixelRatio()),
                                      round(pos.y() * buffer.devicePixelRatio()))
            rgb = np.array(pixel.getRgb()[:3])
            bright = np.array([ex_on, in_on, ex_on]) if (row, col) in points else np.zeros(3, bool)
            assert np.all(rgb[bright] >= 250) and np.all(rgb[~bright] < 40), (row, col, rgb)
