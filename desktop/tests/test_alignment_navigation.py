"""Real viewport mouse events: all alignment panels share anchored navigation."""
from copy import deepcopy
import numpy as np
import pytest
from PyQt6.QtCore import Qt, QPoint, QPointF, QEvent
from PyQt6.QtGui import QWheelEvent, QMouseEvent
from PyQt6.QtWidgets import QApplication
from test_review_controls import record


def show_alignment(window, app):
    view = window.aligner.view
    window.tabs.setCurrentWidget(view)
    window.resize(1400, 900)
    r = record()
    r.update(scale=1.2, R=np.eye(2), t=[30, 50], flip=True, theta=0, tx=50, ty=30)
    view.show_record(r, np.arange(120*170).reshape(120,170), np.arange(400*500).reshape(400,500))
    for _ in range(5): app.processEvents()
    return view


def position(view, box):
    rect = box.sceneBoundingRect()
    return view.canvas.mapFromScene(rect.topLeft() + QPointF(rect.width()*.61, rect.height()*.43))


def wheel(canvas, pos, delta):
    event = QWheelEvent(QPointF(pos), QPointF(canvas.viewport().mapToGlobal(pos)),
        QPoint(), QPoint(0, delta), Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(canvas.viewport(), event)


def drag(canvas, start, end):
    for kind, point, button, buttons in (
        (QEvent.Type.MouseButtonPress, start, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton),
        (QEvent.Type.MouseMove, end, Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton),
        (QEvent.Type.MouseButtonRelease, end, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton)):
        event = QMouseEvent(kind, QPointF(point), QPointF(canvas.viewport().mapToGlobal(point)),
                            button, buttons, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(canvas.viewport(), event)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_all_panels_pan_and_zoom_about_cursor(window, app, index):
    view = show_alignment(window, app)
    box = [view.view, *view.single_views][index]
    original = deepcopy(view.record)
    transform = view.in_item.transform()
    pixels = view.in_item.image.copy()
    point = position(view, box)
    scene = view.canvas.mapToScene(point)
    anchor = box.mapSceneToView(scene)
    before = np.asarray(view.view.viewRange())
    for _ in range(3):
        wheel(view.canvas, point, 120)
        app.processEvents()
    after = np.asarray(view.view.viewRange())
    assert np.all(np.diff(after, axis=1) < np.diff(before, axis=1))
    actual = box.mapSceneToView(scene)
    np.testing.assert_allclose([actual.x(), actual.y()], [anchor.x(), anchor.y()], atol=1e-6)
    for _ in range(3):
        wheel(view.canvas, point, -120)
        app.processEvents()
    np.testing.assert_allclose(view.view.viewRange(), before, atol=1e-6)
    start = position(view, box)
    drag(view.canvas, start, start + QPoint(18, 14))
    app.processEvents()
    moved = np.asarray(view.view.viewRange())
    assert not np.allclose(moved, before)
    np.testing.assert_allclose(np.diff(moved, axis=1), np.diff(before, axis=1), atol=1e-6)
    for preview in view.single_views:
        np.testing.assert_allclose(preview.state['targetRange'], view.view.viewRange(), atol=1e-6)
        assert preview.state['aspectLocked'] == 1
    np.testing.assert_array_equal(view.in_item.image, pixels)
    assert view.in_item.transform() == transform
    assert view.record['soma'] == original['soma']
    view.fit()
    for preview in view.single_views:
        np.testing.assert_allclose(preview.state['targetRange'], view.view.viewRange(), atol=1e-6)
