"""Input identity and exported results must agree across GUI and script paths."""
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from trufact_alignment.planes import load_plane, load_stack
from trufact_alignment.tiff_pages import TiffLayoutError
from trufact_alignment.masks_io import load_mask_source, save_masks_npy
from trufact_alignment.pipeline import (
    PipelineConfig, PipelineError, PipelineResult, load_inputs, segment_inputs, build_table,
)
from trufact_alignment.segmentation import SegParams


def _tif(array, **kwargs):
    buf = io.BytesIO()
    tifffile.imwrite(buf, array, photometric="minisblack", **kwargs)
    return buf.getvalue()


@pytest.mark.parametrize("shape_yx", [(6, 8), (8, 8)])
@pytest.mark.parametrize("axes", ["XY", "CXY"])
def test_xy_tiff_pixels_agree_with_yx_and_zxy_across_input_modes(shape_yx, axes):
    # An asymmetric pattern also detects an incorrect transpose in square images.
    expected = np.arange(np.prod(shape_yx), dtype=np.uint16).reshape(shape_yx)
    stored = expected.T
    channel = 0
    if axes == "CXY":
        stored = np.stack([stored + 1000, stored])
        channel = 1
    source = ("plane1.tif", _tif(stored, metadata={"axes": axes}))
    yx_source = ("yx.tif", _tif(expected, metadata={"axes": "YX"}))
    zxy_source = ("zxy.tif", _tif(np.stack([expected.T, expected.T + 1000]),
                                metadata={"axes": "ZXY"}))

    single = load_stack(source, channel=channel)
    multiple = load_stack([source, ("plane2.tif", source[1])], channel=channel)
    assert len(single) == 1 and len(multiple) == 2
    loaded = [load_plane(source, channel=channel), single[0].arr,
              *(plane.arr for plane in multiple), load_plane(yx_source),
              load_plane(zxy_source, plane=0)]
    for image in loaded:
        assert image.dtype == np.float32
        np.testing.assert_array_equal(image, expected)
    np.testing.assert_array_equal(load_plane(zxy_source, plane=1), expected + 1000)


@pytest.mark.parametrize("channel", [0, 1, 4, 99])
def test_multifile_tiff_selects_the_same_channel_as_single_file(channel):
    pixels = np.broadcast_to(np.arange(5, dtype=np.uint16)[:, None, None], (5, 12, 16)).copy()
    source = ("plane1.tif", _tif(pixels, metadata={"axes": "CYX"}))
    if channel >= 5:
        for sources in (source, [source, ("plane2.tif", source[1])]):
            with pytest.raises(TiffLayoutError, match="Channel 99 is outside 0..4"):
                load_stack(sources, channel=channel)
        return
    single = load_stack(source, channel=channel)
    multiple = load_stack([source, ("plane2.tif", source[1])], channel=channel)
    assert len(single) == 1 and len(multiple) == 2
    for plane in multiple:
        np.testing.assert_array_equal(plane.arr, pixels[channel])
        np.testing.assert_array_equal(plane.arr, single[0].arr)


def test_multifile_rejects_a_file_with_multiple_depths():
    stack = ("stack1.tif", _tif(np.zeros((2, 12, 16), np.uint16), metadata={"axes": "ZYX"}))
    plane = ("plane2.tif", _tif(np.zeros((12, 16), np.uint16)))
    with pytest.raises(ValueError, match="stack1.tif.*one plane per file.*2 planes"):
        load_stack([stack, plane])


@pytest.mark.parametrize("channel", [0, 1, 99])
def test_imagej_time_channel_selection_keeps_source_labels(channel):
    pixels = np.broadcast_to(np.arange(12, dtype=np.uint16).reshape(2, 3, 2, 1, 1),
                             (2, 3, 2, 12, 16)).copy()
    source = ("hyper.tif", _tif(pixels, imagej=True,
              metadata={"axes": "TZCYX", "Labels": [f"page-{i}" for i in range(12)]}))
    if channel >= 2:
        with pytest.raises(TiffLayoutError, match="Channel 99 is outside 0..1"):
            load_stack(source, channel=channel)
        return
    stack = load_stack(source, channel=channel)
    expected = [channel + 2 * z for z in range(3)]
    assert stack.meta["source_page_indices"] == expected
    for z, (plane, page) in enumerate(zip(stack, expected)):
        assert int(plane.arr[0, 0]) == page
        assert plane.label == f"z={z+1:03d}: page-{page}"


@pytest.mark.parametrize("filename", ["vol_z001_seg.npy", "mouse_z2_region_z010_seg.npy",
    "exvivo_slice1-0-90umZstack2um-zoom1.4_z5isInvivo100um_00001_seg.npy"])
def test_volume_export_with_source_z_tokens_can_be_reimported(filename):
    masks = np.arange(4 * 12 * 16, dtype=np.int32).reshape(4, 12, 16)
    # The GUI's export bytes and filename convention, through the public importer.
    source = (filename, save_masks_npy(masks, filename))
    restored = load_mask_source(source, n_planes=4)
    assert restored.kind == "volume"
    np.testing.assert_array_equal(restored.volume, masks)
    with pytest.raises(ValueError, match="mask volume has 4 planes, the stack has 2"):
        load_mask_source(source, n_planes=2)


def _in_vivo_stack_inputs(n_mask_planes):
    image = np.stack([np.full((16, 16), 10, np.uint16), np.full((16, 16), 20, np.uint16)])
    masks = np.zeros((n_mask_planes, 16, 16), np.uint16)
    for z in range(n_mask_planes):
        for label, (r, c) in enumerate(((1, 1), (1, 8), (8, 1), (8, 8)), 1):
            masks[z, r+z, c] = label
    cfg = PipelineConfig(in_plane=3, use_cache=False, somaprint=None, seg_invivo=SegParams(min_area=1))
    inp = load_inputs(("in.tif", _tif(image, metadata={"axes": "ZYX"})),
                      ("ex.tif", _tif(image[0])), cfg,
                      in_mask_source=("in_seg.npy", save_masks_npy(masks)))
    return PipelineResult(cfg=cfg, inputs=inp), masks


def test_in_vivo_mask_uses_clamped_actual_image_plane():
    res, masks = _in_vivo_stack_inputs(2)
    segment_inputs(res, [])
    assert res.inputs.in_meta["plane_used"] == 1
    assert (res.inputs.in_image == 20).all()
    np.testing.assert_array_equal(res.masks_in, masks[1])


def test_in_vivo_volume_masks_must_have_the_images_plane_count():
    res, _ = _in_vivo_stack_inputs(4)
    with pytest.raises(PipelineError, match="mask volume has 4 planes.*image has 2"):
        segment_inputs(res, [])


def test_table_translation_matches_horizontal_and_vertical_image_motion():
    from trufact_alignment.figures import warp_invivo
    image = np.zeros((64, 64)); image[10, 10] = 1
    ev = SimpleNamespace(sp_status="done", coarse_inliers=4, coarse_verify=4,
                         runner_up_coarse_verify=2, excess=1)
    row = dict(z_idx=0, label="z=001", n_ex_cells=4, final_inliers=4, orientation="normal",
               s_init_area=1, s_final=1, R_final=np.eye(2), t_final=np.array([5, 17]),
               sp_verdict="correct", sp_n_final=4, final_verify=4, evidence=ev, composite=None,
               invivo_image=image, slice_image=np.zeros_like(image))
    res = SimpleNamespace(ok=[row], inputs=SimpleNamespace(ex_stack=SimpleNamespace(kind="stack")))
    table = build_table(res)
    moved_row, moved_col = np.unravel_index(np.argmax(warp_invivo(row, in_norm=image)), image.shape)
    assert table.iloc[0].tx == moved_col - 10 == 17
    assert table.iloc[0].ty == moved_row - 10 == 5


def test_cli_reused_output_does_not_retain_old_success_or_figures(tmp_path):
    import run_pipeline as cli
    image = np.zeros((20, 20), np.uint16)
    masks = np.zeros_like(image)
    for label, (r, c) in enumerate(((2, 2), (2, 12), (12, 2), (12, 12)), 1):
        masks[r:r+2, c:c+2] = label
    (tmp_path / "in.tif").write_bytes(_tif(image))
    (tmp_path / "ex.tif").write_bytes(_tif(np.stack([image, image]), metadata={"axes": "ZYX"}))
    (tmp_path / "in_seg.npy").write_bytes(save_masks_npy(masks))
    (tmp_path / "ex_seg.npy").write_bytes(save_masks_npy(np.zeros((2, 20, 20), np.uint16)))
    out = tmp_path / "out"; out.mkdir()
    stale = ["ranking.csv", "pair_distance_summary.csv", "pair_residuals.csv", "exvivo_seg.npy",
             "score_vs_z.png", "transforms_vs_z.png", "rank01_z=002.png",
             "pair_distances_rank02_z=003.png", "pair_vectors_rank100_plane.png"]
    for name in stale:
        (out / name).write_bytes(b"old correct result")
    (out / "user_notes.txt").write_bytes(b"keep")
    (out / "user.png").write_bytes(b"keep")
    (out / "subdirectory").mkdir()
    (out / "subdirectory" / "ranking.csv").write_bytes(b"keep")
    params = tmp_path / "params.json"
    params.write_text(json.dumps({"seg_invivo": {"min_area": 1}, "seg_exvivo": {"min_area": 1}}))
    code = cli.main(["--invivo", str(tmp_path / "in.tif"), "--exvivo", str(tmp_path / "ex.tif"),
                     "--invivo-masks", str(tmp_path / "in_seg.npy"), "--exvivo-masks", str(tmp_path / "ex_seg.npy"),
                     "--out", str(out), "--params", str(params), "--z-range", "1", "1", "1",
                     "--no-cache", "--no-somaprint", "--figures", "none", "--quiet"])
    assert code == 1
    assert json.loads((out / "result.json").read_text())["n_ok"] == 0
    assert all(not (out / name).exists() for name in stale)
    for file in (out / "user_notes.txt", out / "user.png", out / "subdirectory" / "ranking.csv"):
        assert file.read_bytes() == b"keep"
    assert (out / "invivo_seg.npy").exists()


def test_filename_masks_follow_sorted_image_identity():
    sources = [(f"slice_z{n:03d}.tif", _tif(np.full((8, 9), n, np.uint16)))
               for n in reversed(range(10, 23))]
    mask = np.full((8, 9), 7, np.uint16)
    inputs = load_inputs(sources[0], sources, PipelineConfig(),
                         ex_mask_source=("slice_z012_seg.npy", save_masks_npy(mask)))
    assert [p.label for p in inputs.ex_stack.planes] == [f"z={n:03d}" for n in range(1, 14)]
    assert inputs.ex_stack[2].src_name == "slice_z012.tif"
    assert np.all(inputs.ex_stack[2].arr == 12)
    assert inputs.ex_masks.indices == [2]
    np.testing.assert_array_equal(inputs.ex_masks.for_plane(2, mask.shape), mask)
    assert inputs.ex_stack.meta["files"][2]["plane"] == 3


def test_companion_without_z_and_positional_fallback():
    mask = save_masks_npy(np.ones((8, 9), np.uint16))
    names = ["beta.tif", "alpha.tif", "gamma.tif"]
    ms = load_mask_source([("alpha_seg.npy", mask), ("stack_z003_seg.npy", mask)],
                          n_planes=3, plane_names=names)
    assert ms.indices == [1, 2]
    with pytest.raises(ValueError, match="both claim"):
        load_mask_source([("alpha_seg.npy", mask), ("stack_z002_seg.npy", mask)],
                         n_planes=3, plane_names=names)
    with pytest.raises(ValueError, match="ambiguous companion"):
        load_mask_source(("alpha_seg.npy", mask), n_planes=2,
                         plane_names=["alpha.tif", "alpha.png"])


def test_failed_tiff_load_cannot_substitute_plane_zero(monkeypatch):
    import trufact_alignment.planes as module
    source = ("stack.tif", _tif(np.stack([np.full((8, 9), n, np.uint16) for n in [11, 22, 33]])))
    def broken(*args, **kwargs):
        raise ValueError("requested TIFF cannot be decoded")
    monkeypatch.setattr(module, "_load_tif_stack", broken)
    with pytest.raises(ValueError, match="cannot be decoded"):
        load_plane(source, plane=2)


@pytest.mark.parametrize("name,option", [("exvivo_seg.npy", "--exvivo-masks"),
    ("invivo_seg.npy", "--invivo-masks"), ("config.json", "--params"),
    ("score_vs_z.png", "--invivo"), ("rank01_z=001.png", "--exvivo"),
    ("CONFIG.JSON", "--params"), ("Result.Json", "--params"),
    ("INVIVO_SEG.NPY", "--invivo-masks"), ("EXVIVO_SEG.NPY", "--exvivo-masks"),
    ("RANKING.CSV", "--invivo-masks"), ("PAIR_DISTANCE_SUMMARY.CSV", "--invivo-masks"),
    ("PAIR_RESIDUALS.CSV", "--exvivo-masks"), ("SCORE_VS_Z.PNG", "--invivo"),
    ("TRANSFORMS_VS_Z.PNG", "--exvivo"), ("RANK01_z=001.PNG", "--exvivo"),
    ("PAIR_DISTANCES_RANK01_z=001.PNG", "--exvivo"),
    ("PAIR_VECTORS_RANK01_z=001.PNG", "--exvivo")])
def test_cli_rejects_input_output_collision_before_computation(tmp_path, monkeypatch, capsys, name, option):
    import run_pipeline as cli
    out = tmp_path / "out"; out.mkdir()
    source = out / name
    data = b"{}" if option == "--params" else b"original input must survive"
    source.write_bytes(data)
    previous_output = out / "rank99_previous.png"
    previous_output.write_bytes(b"previous figure")
    def should_not_run(*args, **kwargs):
        pytest.fail("input/output conflict must be detected before reading or computing")
    monkeypatch.setattr(cli, "load_inputs", should_not_run)
    args = ["--invivo", "in.tif", "--exvivo", "ex.tif", "--out", str(out), option, str(source)]
    assert cli.main(args) == 2
    assert "Choose a different --out" in capsys.readouterr().err
    assert source.read_bytes() == data
    assert previous_output.read_bytes() == b"previous figure"


def test_cli_cleanup_recognizes_case_variants_and_preserves_unrelated_files(tmp_path):
    import run_pipeline as cli
    keep = ["CONFIG.JSON", "RESULT.JSON", "personal_notes.txt", "raw_image.png"]
    stale = ["RANKING.CSV", "EXVIVO_SEG.NPY", "RANK01_z=001.PNG",
             "PAIR_VECTORS_RANK01_z=001.PNG"]
    for name in keep + stale:
        (tmp_path / name).write_bytes(b"previous output or personal file")
    cli._clear_previous_outputs(tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == set(keep)
    assert all((tmp_path / name).read_bytes() == b"previous output or personal file" for name in keep)


@pytest.mark.parametrize("status,count", [("done", 0), ("done", 8), ("stopped", 90), ("failed", 90), ("off", 0)])
def test_table_final_count_is_blank_unless_completed(status, count):
    import pandas as pd
    ev = SimpleNamespace(sp_status=status, coarse_inliers=4, coarse_verify=4,
                         runner_up_coarse_verify=2, excess=1)
    row = dict(z_idx=2, label="z=003", source_file="slice_z012.tif", n_ex_cells=4,
               final_inliers=4, orientation="normal", s_init_area=1, s_final=1,
               R_final=np.eye(2), t_final=np.zeros(2), sp_verdict="uncertain", sp_n_final=count,
               final_verify=4, evidence=ev, composite=None)
    res = SimpleNamespace(ok=[row], inputs=SimpleNamespace(ex_stack=SimpleNamespace(kind="images")))
    table = build_table(res)
    assert table.iloc[0].source_file == "slice_z012.tif"
    assert table.iloc[0].plane == "z=003"
    if status == "done":
        assert table.iloc[0].sp_n_final == count
    else:
        assert pd.isna(table.iloc[0].sp_n_final)
        assert pd.read_csv(io.StringIO(table.to_csv(index=False))).sp_n_final.isna().all()
    assert row["sp_n_final"] == count


def test_cli_unicode_paths_are_printable_on_legacy_console(monkeypatch):
    import run_pipeline as cli
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252")
    monkeypatch.setattr(cli.sys, "stdout", stream)
    cli._console_print("image 细胞 μ.tif", flush=True)
    value = raw.getvalue().decode("cp1252")
    assert "image " in value and ".tif" in value
