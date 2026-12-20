"""Exercise actual viewport clicks, with a rotated/mirrored registration and nonsequential labels."""
import numpy as np
import pytest
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtTest import QTest

from test_review_controls import record


def click_view(canvas, box, point):
    pixel = canvas.mapFromScene(box.mapViewToScene(point))
    QTest.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, pos=pixel)


@pytest.mark.parametrize("inverse", [False, True])
def test_inspection_across_views(window, app, inverse):
    ctrl = window.aligner
    align, cells, inspector = ctrl.view, ctrl.cells, ctrl.inspection
    mask = np.zeros((128, 128), np.int32)
    mask[28:33,18:23] = 7
    mask[66:75,49:72] = 64001
    # Horizontal mirror followed by a 90-degree rotation and translation: x'=y, y'=x.
    r = dict(record(), scale=1., R=[[0,-1],[1,0]], t=[127,0], flip=True,
             theta=90., tx=0., ty=127.)
    exmask = mask.T.copy()
    exmask[90:94,90:94] = 40
    r["soma"].update(xy_in=[[30,20],[70,60]],xy_ex=[[30,20],[70,60],[91.5,91.5]])
    for p, label in zip(r["soma"]["pairs"], (7,64001)):
        p.update(invivo_mask_label=label, exvivo_mask_label=label)
    window.tabs.setCurrentWidget(align)
    align.show_record(r,mask,exmask)
    cells.show_record(r,exmask.shape)
    inspector.bind(r,mask,exmask)
    align.reference_frame.setCurrentIndex(int(inverse))
    assert align.full_roi.isChecked()
    app.processEvents()
    for i, box in enumerate(inspector.boxes[:3]):
        cells.pair.setValue(1)
        # Click the ROI near its end, away from its centroid.
        target = QPointF(69.5,70.5) if inverse else QPointF(70.5,69.5)
        click_view(align.canvas,box,target)
        assert cells.pair.value()==2
        assert inspector.rings[i].items[1].rect().width() > 23
    center = QPointF(60.5,70.5) if inverse else QPointF(70.5,60.5)
    align.view.setRange(xRange=(center.x()-25,center.x()+25),yRange=(center.y()-20,center.y()+20),padding=0)
    scale = align.view.viewPixelSize()[0]
    def ring_metrics():
        return [(ring.items[1].rect().width() / view.viewPixelSize()[0], ring.items[1].pen().widthF())
                for ring, view in zip(inspector.rings[:3], inspector.boxes[:3])]

    full_size = ring_metrics()
    align.view.scaleBy((16, 16))
    app.processEvents()
    overview = ring_metrics()
    for (diameter, stroke), (small, thin) in zip(full_size, overview):
        assert diameter == pytest.approx(16 * small, rel=.01)
        assert thin < stroke < 16 * thin
    align.view.scaleBy((1/16, 1/16))
    align.full_roi.setChecked(False)
    def screen_radius():
        return inspector.rings[0].items[0].rect().width() / (2*align.view.viewPixelSize()[0])
    before = screen_radius()
    align.view.scaleBy((.25, .25))
    app.processEvents()
    assert 8 <= before <= screen_radius() <= min(30, before * 2)
    assert all(item.pen().isCosmetic() for item in inspector.rings[0].items)
    align.view.scaleBy((4, 4))
    window.tabs.setCurrentWidget(cells)
    QTest.qWait(30)
    box = inspector.boxes[-1]
    assert (box.viewRect().center()-QPointF(70,60)).manhattanLength()<1
    assert box.viewPixelSize()[0]==pytest.approx(scale,rel=.03)
    cells.matched_on.setChecked(False)
    assert cells.selected_marker.isVisible()
    assert len(cells.selected_marker.points()) == 2
    click_view(cells.canvas,box,QPointF(70,60))
    assert cells.pair.value()==2
    click_view(cells.canvas,box,QPointF(70,60))
    assert cells.pair.value()==0
    assert not cells.selected_marker.isVisible()
    click_view(cells.canvas,box,QPointF(70,60))
    assert cells.pair.value()==2
    cells.image_mode.click()
    assert inspector.background[0].isVisible() and inspector.rings[-1].items[1].isVisible()
    cells.fit()
    click_view(cells.canvas,box,QPointF(30,20))
    assert cells.pair.value()==1
    cells.clear_selection.click()
    assert cells.pair.value()==0 and not inspector.rings[-1].items[0].isVisible()
    click_view(cells.canvas,box,QPointF(30,20))
    cells.canvas.setFocus()
    QTest.keyClick(cells.canvas,Qt.Key.Key_Escape)
    assert cells.pair.value()==0
    click_view(cells.canvas,box,QPointF(91.5,91.5))
    assert cells.pair.value()==0
    assert "Unmatched" in cells.pair_info.text()
    cells.clear()
    assert all(not ring.items[1].isVisible() for ring in inspector.rings)
