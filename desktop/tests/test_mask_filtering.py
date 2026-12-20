"""Desktop area controls must agree with the core without destroying raw labels."""
import subprocess
import sys
import numpy as np
import pytest
from trufact_alignment.preview import mask_boundaries
from trufact_desktop.mask_state import mask_current
from test_alignment import prepare
from test_batch_segmentation import inputs
from test_mask_inputs import imported_fixture
from test_mask_assignments import open_files, idle


def example_mask():
    masks = np.zeros((32, 40), np.int32)
    masks[0, :10] = 3                 # below lower bound
    masks[2:5, :5] = 100003           # exactly lower bound, sparse label
    masks[6:10, :5] = 17             # exactly upper bound
    masks[12:17, :5] = 22            # above upper bound
    return masks


def test_modes_and_independent_area_controls(window):
    p = window.seg_panel
    assert not p.diameter_checks["invivo"].isChecked()
    assert p.params("invivo").diameter is None
    assert not p.recipes["invivo"][1].isEnabled()
    assert p.params("exvivo").diameter is None
    p.diameter_checks["invivo"].setChecked(True)
    assert p.params("invivo").diameter == 19 and p.recipes["invivo"][1].isEnabled()
    assert p.params("exvivo").diameter is None
    p.diameter_checks["invivo"].setChecked(False)
    assert p.params("invivo").diameter is None
    lo, hi, unlimited = p.area_controls["invivo"]
    hi.setValue(20)
    assert p.area_range("invivo") == (15, 20)
    lo.setValue(2000)  # raises the upper bound to keep a valid range
    assert p.params("invivo").max_area == 2001
    unlimited.setChecked(True)
    assert p.params("invivo").max_area is None and not hi.isEnabled()
    lo.setValue(0)
    assert lo.text().startswith("0") and p.area_range("invivo") == (0, None)
    assert p.area_range("exvivo") == (15, 800)


def test_advanced_normalization_is_independent_and_default_compatible(window):
    from trufact_alignment.segmentation import SegParams
    panel = window.seg_panel
    window.show_settings_page(panel)
    default = SegParams()
    for role in ("invivo", "exvivo"):
        assert panel.params(role) == default
        assert not panel.advanced_toggles[role].isChecked()
    low, high, local, size = panel.normalize_controls["exvivo"]
    assert not low.isVisible()
    panel.advanced_toggles["exvivo"].click()
    assert low.isVisible() and not size.isEnabled() and not local.isChecked()
    assert panel.params("exvivo") == default
    low.setValue(2)
    high.setValue(97)
    local.click()
    assert size.isEnabled()
    size.setValue(120)
    expected = dict(default.normalize_dict, percentile=[2., 97.], tile_norm_blocksize=120)
    assert panel.params("exvivo").eval_kwargs()["normalize"] == expected
    panel.advanced_toggles["exvivo"].click()
    assert not low.isVisible() and panel.params("exvivo").normalize_dict == expected
    assert panel.params("invivo") == default
    local.setChecked(False)
    assert not size.isEnabled() and panel.params("exvivo").normalize_dict["tile_norm_blocksize"] == 0
    low.setValue(100)
    assert 0 <= low.value() < high.value() <= 100
    high.setValue(0)
    assert 0 <= low.value() < high.value() <= 100


def test_preview_boundaries_and_core_agree_without_mutation(window, tmp_path):
    m = example_mask()
    original = m.copy()
    v = window.viewers["invivo"]
    v.set_masks(m, area_range=(15, 20))
    assert set(np.unique(v._mask)) == {0, 17, 100003}
    assert v.mask_counts == (4, 2)
    assert "Excluded: 2" in v.mask_info.text()
    # The core uses skimage; keep it out of the GUI/test process just like the app.
    path = tmp_path / "mask.npy"
    np.save(path, m)
    count = subprocess.check_output([sys.executable, "-c",
        "import sys,numpy as np; from trufact_alignment.segmentation import SegParams,centroids_from_masks; "
        "print(len(centroids_from_masks(np.load(sys.argv[1]),SegParams(max_area=20))[0]))",
        str(path)], text=True)
    assert int(count.strip()) == v.mask_counts[1]
    np.testing.assert_array_equal(v.mask_item.image[..., 3] > 0, mask_boundaries(v._mask))
    v.outlines_on.setChecked(False)
    v.masks_on.setChecked(True)
    np.testing.assert_array_equal(v.mask_item.image[..., 3] > 0, v._mask > 0)
    v.set_masks(m, area_range=(0, None))
    np.testing.assert_array_equal(v._mask, original)
    np.testing.assert_array_equal(m, original)
    v.set_masks(m, area_range=(30, None))
    assert not v._mask.any() and v.mask_counts == (4, 0)


def test_import_assignment_preview_uses_current_area_range(window, wait_until, tmp_path):
    inputs(window, wait_until, tmp_path)
    window.seg_panel.area_controls["exvivo"][1].setValue(20)
    path = tmp_path / "z001.npy"
    m = example_mask()
    np.save(path, m)
    d = open_files(window, wait_until, "exvivo", [path])
    assert d.preview.mask_counts == (4, 2)
    assert set(np.unique(d.preview._mask)) == {0, 17, 100003}
    d.apply()
    wait_until(lambda: window.mask_inputs.editor is None, timeout=30)
    np.testing.assert_array_equal(window.segment_results["exvivo", 1]["masks"], m)
    assert window.viewers["exvivo"].mask_counts == (4, 2)
    # The packaged importer check must handle valid exclusions on real masks.
    from trufact_desktop._align_smoke import AlignmentCheck
    AlignmentCheck.check_imported_preview(window, "exvivo", 1, path)
    window.seg_panel.area_controls["exvivo"][2].setChecked(True)
    assert window.viewers["exvivo"].mask_counts == (4, 3)
    AlignmentCheck.check_imported_preview(window, "exvivo", 1, path)
    np.testing.assert_array_equal(window.segment_results["exvivo", 1]["masks"], m)
    d = window.mask_inputs.open_editor("exvivo")
    idle(d, wait_until)
    assert d.preview.mask_counts == (4, 3)
    d.reject()


def test_area_changes_reuse_generated_masks_but_inference_changes_do_not(window, wait_until, tmp_path):
    prepare(window, wait_until, tmp_path)
    old = window.segment_results["invivo", 1]
    window.seg_panel.area_controls["invivo"][1].setValue(900)
    sig = window.seg_panel.signature("invivo")
    assert mask_current(old, window.loaded["invivo"], sig)
    snapshot = window.aligner.capture()
    # ModelCheck normally fills the content identity before this reuse check.
    snapshot["signatures"] = {r: window.seg_panel.signature(r) for r in ("invivo", "exvivo")}
    assert window.aligner._mask_records(snapshot)["invivo", 1] is old
    assert snapshot["config"]["seg_invivo"]["max_area"] == 900
    window.seg_panel.diameter_checks["invivo"].setChecked(True)
    window.seg_panel.recipes["invivo"][1].setValue(22)
    assert not mask_current(old, window.loaded["invivo"], window.seg_panel.signature("invivo"))


@pytest.mark.parametrize("imported", [True, False])
def test_area_change_marks_old_analysis_and_preserves_export(window, wait_until, tmp_path, imported):
    (imported_fixture if imported else prepare)(window, wait_until, tmp_path)
    # A new analysis can reuse masks generated with a different area range.
    window.seg_panel.area_controls["exvivo"][1].setValue(850)
    window.aligner.start()
    wait_until(lambda: not window.busy, timeout=90)
    assert not window.aligner.last_run.get("error")
    payload = window.aligner.export_payload
    snapshot = window.aligner.result_snapshot
    old_records = dict(window.aligner.records)
    assert "previous run" not in window.aligner.view.notice.text()
    window.seg_panel.area_controls["exvivo"][1].setValue(900)
    assert "previous run" in window.aligner.view.notice.text()
    assert snapshot["config"]["seg_exvivo"]["max_area"] == 850
    assert window.aligner.export_payload is payload
    assert window.aligner.records == old_records
    window.seg_panel.area_controls["exvivo"][1].setValue(850)
    assert "previous run" not in window.aligner.view.notice.text()
