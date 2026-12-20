"""Real core in the external process, plus GUI lifecycle and overlay geometry."""
import importlib.util
from pathlib import Path
import sys
import numpy as np
import pytest
from PyQt6.QtCore import QPointF, QTimer

spec = importlib.util.spec_from_file_location("alignment_fixture",
    Path(__file__).parents[1] / "packaging/alignment_fixture.py")
fixture_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture_module)


def prepare(window, wait_until, tmp_path, *, case=None):
    if case is None:
        case = fixture_module.make_fixture(tmp_path)
    for role in ("invivo", "exvivo"):
        window.load_path(role, case[role])
    wait_until(lambda: not window.busy)
    window.seg_panel.python.setText(sys.executable)
    for role, paths in (("invivo", [case["in_mask"]]), ("exvivo", case["ex_masks"])):
        for plane, path in enumerate(paths, 1):
            window.segment_results[role, plane] = dict(masks=np.load(path),
                signature=window.seg_panel.signature(role), summary="Synthetic supplied masks")
    panel = window.aligner.panel
    panel.gpu.setChecked(False)
    panel.auto_scale.setChecked(False)
    panel.lock_scale.setValue(1.3)
    panel.k.setValue(8)
    panel.k_b.setValue(10)
    window._refresh_segmentation()
    return case


def test_real_core_alignment_flip_failures_and_rerun(window, wait_until, tmp_path):
    case = prepare(window, wait_until, tmp_path)
    window.results_action.setChecked(False)
    ticks, arrivals = [], []
    window.aligner.process.item_completed.connect(lambda r: arrivals.append((r, window.busy)))
    window.aligner.start()
    QTimer.singleShot(0, lambda: ticks.append(True))
    wait_until(lambda: bool(ticks))
    assert not window.seg_panel.batch_button.isEnabled()
    wait_until(lambda: not window.busy, timeout=90)
    assert not window.aligner.last_run.get("error"), window.aligner.last_run
    assert window.results_action.isChecked() and window.aligner.view.results_widget.isVisible()
    assert set(window.aligner.records) == {1, 2, 3}
    assert not window.aligner.records[2]["ok"]
    method = window.aligner.export_payload["method"]
    assert method["id"] == "trufact-automated-prealignment-1"
    assert "k" in method["changed_settings"]
    assert "auto_scale" in method["changed_settings"]
    first = window.aligner.records[1]
    assert first["final_transform"]["t"] == first["t"]
    assert first["coarse_transform"]["s"] > 0
    assert first["search"]["scored"] == first["search"]["clustered"]
    assert all(busy for _, busy in arrivals)
    for plane in (1, 3):
        record = window.aligner.records[plane]
        assert record["ok"], record
        assert record["flip"] is True
        assert record["scale"] == pytest.approx(1.3, abs=0.015)
        assert record["theta"] == pytest.approx(27, abs=0.5)
        np.testing.assert_allclose(record["t"], np.array(case["truth"]["t"]) +
                                   ([0, 0] if plane == 1 else [12, 7]), atol=2)
        assert record["final_verify"] >= 50
        table = window.aligner.view.table
        row = window.aligner.view.rows[plane]
        assert float(table.item(row, 14).text()) == pytest.approx(record["t"][1], abs=.051)
        assert float(table.item(row, 15).text()) == pytest.approx(record["t"][0], abs=.051)
    assert window.aligner.view.table.item(window.aligner.view.rows[2], 14).text() == "—"
    view = window.aligner.view
    view.table.selectRow(view.rows[3])
    assert window.panels["exvivo"].plane.value() == 3
    assert "not run" in view.summary.text()
    view.view.setRange(xRange=(80, 200), yRange=(300, 420), padding=0)
    before = np.array(view.view.viewRange())
    view.table.selectRow(view.rows[1])
    np.testing.assert_allclose(view.view.viewRange(), before)
    window.set_plane("exvivo", 3)
    assert view.table.currentRow() == view.rows[3]
    assert "Viewing plane 3" in view.summary.text()
    window.aligner.panel.scale_tol.setValue(0.15)
    assert "changed" in view.notice.text()
    # Changing registration doesn't invalidate masks or start Cellpose.
    originals = {key: id(r["masks"]) for key, r in window.segment_results.items()}
    window.aligner.start()
    wait_until(lambda: not window.busy, timeout=90)
    assert {key: id(r["masks"]) for key, r in window.segment_results.items()} == originals
    assert "torch" not in sys.modules and "trufact_alignment.pipeline" not in sys.modules


@pytest.mark.parametrize("flip", [False, True])
def test_overlay_maps_pixel_centers_with_row_col_and_flip(flip):
    from trufact_desktop.align_view import image_transform
    angle = np.deg2rad(56)
    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    record = dict(scale=1.7, R=R, t=np.array([31., -72.]), flip=flip)
    transform = image_transform(record, 211)
    for r, c in [(0, 0), (19, 73), (105, 210)]:
        point = np.array([r, 210-c if flip else c])
        expected = 1.7 * (R @ point) + record["t"]
        q = transform.map(QPointF(c + 0.5, r + 0.5))
        np.testing.assert_allclose([q.y() - 0.5, q.x() - 0.5], expected, atol=1e-10)


def test_missing_or_changed_masks_block_run(window, wait_until, tmp_path):
    prepare(window, wait_until, tmp_path)
    del window.segment_results["exvivo", 3]
    window.aligner.start()
    assert not window.busy
    assert "plane 3 first" in window.aligner.panel.message.text()
    window.panels["exvivo"].range_enabled.setChecked(True)
    window.panels["exvivo"].range_end.setValue(1)
    window.seg_panel.diameter_checks["invivo"].setChecked(True)
    window.seg_panel.recipes["invivo"][1].setValue(22)
    window.aligner.start()
    assert not window.busy
    assert "settings changed" in window.aligner.panel.message.text()


def test_macro_gpu_and_clustering_all_mapping(window):
    window.allow_gpu.setChecked(False)
    assert not window.seg_panel.params("invivo").gpu
    assert window.aligner.panel.config()["backend"] == "numba"
    assert not window.aligner.panel.gpu.isEnabled()
    window.allow_gpu.setChecked(True)
    assert window.seg_panel.params("invivo").gpu
    assert window.aligner.panel.config()["backend"] == "auto"
    panel = window.aligner.panel
    assert panel.flip.parentWidget().layout().getWidgetPosition(panel.flip)[0] == 0
    assert panel.flip.text() == "Also search mirrored orientation" and panel.config()["check_flip"]
    panel.flip.setChecked(False)
    panel.gpu.setChecked(False)
    window.allow_gpu.click()
    assert not window.seg_panel.gpu.isEnabled() and not panel.gpu.isEnabled()
    window.allow_gpu.click()
    assert window.seg_panel.params("invivo").gpu and panel.config()["backend"] == "numba"
    assert not panel.config()["check_flip"]
    assert panel.config()["cluster_top"] is None and panel.config()["max_hyp"] is None
    assert panel.restore.isEnabled() and "Custom" in panel.search_group.title()
    panel.k.setValue(12)
    panel.auto_scale.setChecked(False)
    panel.tolerance.setValue(0.15)
    panel.restore.click()
    assert not panel.restore.isEnabled() and "Paper defaults" in panel.search_group.title()
    cfg = panel.config()
    assert cfg["backend"] == "numba" and cfg["check_flip"] and cfg["auto_scale"]
    assert (cfg["scale_tol"], cfg["k"], cfg["k_b"], cfg["n_neighbors"]) == (0.2, 15, 20, 30)
    assert cfg["code_tol"] == 0.10 and cfg["inlier_radius"] == 12
    assert cfg["select"] == cfg["refine"] == "verify" and cfg["refine_max_iters"] == 5


def test_stop_during_preparation_and_close(window, wait_until, tmp_path):
    prepare(window, wait_until, tmp_path)
    window.aligner.start()
    window.stop_action.trigger()
    wait_until(lambda: not window.busy)
    assert window.aligner.last_run.get("cancelled")
    window.aligner.start()
    window.close()
    wait_until(lambda: not window.busy)
    assert window.aligner.last_run.get("cancelled")


def test_stop_after_result_keeps_overlay_and_replacement_drops_old_run(window, wait_until, tmp_path, monkeypatch):
    case = prepare(window, wait_until, tmp_path)
    window.results_action.setChecked(False)
    root = Path(__file__).resolve().parents[2]
    wrapper = tmp_path / "slow_align.py"
    wrapper.write_text(
        "import sys, time, runpy\n"
        f"sys.path.insert(0, {str(root)!r})\n"
        "import trufact_alignment.pipeline as core\n"
        "original = core.run_pipeline\n"
        "def slow(*args, **kwargs):\n"
        "    callback = kwargs['on_aligned']\n"
        "    def receive(rec):\n"
        "        callback(rec)\n"
        "        time.sleep(60)\n"
        "    kwargs['on_aligned'] = receive\n"
        "    return original(*args, **kwargs)\n"
        "core.run_pipeline = slow\n"
        f"runpy.run_path({str(root / 'desktop/worker/entry.py')!r}, run_name='__main__')\n",
        encoding="utf-8")
    monkeypatch.setattr("trufact_desktop.align_process.worker_entry", lambda: wrapper)
    window.aligner.start()
    wait_until(lambda: 1 in window.aligner.records, timeout=90)
    assert window.busy
    window.stop_action.trigger()
    wait_until(lambda: not window.busy)
    assert window.aligner.records[1]["ok"]
    assert window.aligner.last_run.get("cancelled")
    assert not window.results_action.isChecked()
    window.aligner.show_plane(1)
    assert window.aligner.view.in_item.image is not None
    window.aligner.start()
    wait_until(lambda: 1 in window.aligner.records, timeout=90)
    window.load_path("invivo", case["invivo"])
    wait_until(lambda: not window._workers)
    assert not window.aligner.records
    assert window.aligner.view.in_item.image is None
    wait_until(lambda: not window.busy)
    assert window.aligner.last_run.get("cancelled")
    assert window.aligner.export_payload is None
    window.close()
    wait_until(lambda: not window.busy)
    assert window.aligner.process.process.state().name == "NotRunning"


def test_failed_analysis_launch_is_visible_and_controls_recover(window, wait_until, tmp_path):
    prepare(window, wait_until, tmp_path)
    bad = tmp_path / "not_an_executable.exe"
    bad.write_text("Not a Windows executable.", encoding="utf-8")
    window.seg_panel.python.setText(str(bad))
    for (role, plane), record in window.segment_results.items():
        record["signature"] = window.seg_panel.signature(role)
    window.aligner.start()
    wait_until(lambda: not window.busy)
    assert "Could not start" in window.aligner.last_run["error"]
    assert "failed" in window.aligner.panel.message.text().lower()
    assert window.aligner.panel.run.isEnabled()
    assert window.seg_panel.batch_button.isEnabled()
    assert not window.stop_action.isEnabled()


@pytest.mark.parametrize("flip", [False, True])
def test_separate_alignment_images_share_transform_range_and_clear(window, app, flip):
    from test_review_controls import record
    view = window.aligner.view
    window.tabs.setCurrentWidget(view)
    window.resize(1500, 900)
    r = record()
    r.update(label="z=001", theta=37., tx=72., ty=35., final_verify=12, final_inliers=18)
    angle = np.deg2rad(37)
    r.update(scale=.7, R=[[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]],
             t=[35., 72.], flip=flip)
    a = np.arange(120 * 170, dtype=np.uint16).reshape(120, 170)
    b = np.arange(400 * 500, dtype=np.uint16).reshape(400, 500)
    original_a, original_b = a.copy(), b.copy()
    view.show_record(r, a, b)
    for _ in range(5):
        app.processEvents()
    for item, image in zip(view.single_items, (a, b)):
        np.testing.assert_array_equal(item.image, image)
    np.testing.assert_array_equal(a, original_a)
    np.testing.assert_array_equal(b, original_b)
    for row, col in ((0, 0), (30, 60), (119, 169)):
        q = view.single_items[0].transform().map(QPointF(col + .5, row + .5))
        point = [row, 169 - col if flip else col]
        expected = .7 * (np.asarray(r["R"]) @ point) + r["t"]
        np.testing.assert_allclose([q.y()-.5, q.x()-.5], expected, atol=1e-10)
    assert view.single_items[1].transform().isIdentity()
    view.view.setRange(xRange=(75, 250), yRange=(40, 220), padding=0)
    for _ in range(5):
        app.processEvents()
    for preview in view.single_views:
        np.testing.assert_allclose(preview.state["targetRange"], view.view.viewRange())
        assert preview.state["aspectLocked"] == 1
    view.in_on.setChecked(False)
    view.ex_on.setChecked(False)
    view.opacity.setValue(0)
    assert all(item.isVisible() and item.opacity() == 1 for item in view.single_items)
    view.show_record(dict(plane=2, ok=False, error="No cells"), a, b)
    assert all(item.image is None for item in (view.in_item, view.ex_item, *view.single_items))
    assert not view.save_png.isEnabled()
    view.show_record(r, a, b)
    assert all(item.image is not None for item in view.single_items)
