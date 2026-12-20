# -*- coding: utf-8 -*-
"""Issue 8c-2: the Streamlit-free run (pipeline.py) and the command line (run_pipeline.py).

On the synthetic pair of test_gui_smoke (in-vivo image + 4-plane stack, plane 2 = the
true partner), with the segmentation worker's threshold stand-in ($TRUFACT_SEG_STANDIN)
and a temporary cache directory:
  * run_pipeline: the true plane is ranked first and 'correct'; the table and the export
    are well-formed and agree with each other; a second run is answered by the cache;
    the export's pipeline_config round-trips; masks_npy round-trips through the masks
    input and gives the identical table; z_range selects; PipelineError for a bad
    z-range and for too few in-vivo cells; a SomaPrint-off run still ranks;
  * run_pipeline.py (a real subprocess): writes result.json / config.json / ranking.csv /
    the two _seg.npy / the figures; --params with the export re-runs identically; a bad
    argument exits 2; --figures none writes no figure;
  * figures: the three figure functions return figures with the expected axes.
"""
from __future__ import annotations
import json
import subprocess
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile as tiff

from _synth import make_pair
from trufact_alignment.pipeline import (PipelineConfig, PipelineError, load_inputs, run_pipeline, run_from_sources,
                      runtime_summary, select_planes, theta_deg)
from trufact_alignment.segmentation import SegParams
from trufact_alignment.decision import SomaPrintParams

ROOT = Path(__file__).resolve().parents[1]
STANDIN = "1000"


def _render(points, shape, radius=4.0, amp=3000.0):
    img = np.zeros(shape, np.float32)
    rr, cc = np.mgrid[0:shape[0], 0:shape[1]]
    for r, c in points:
        r0, r1 = int(max(r - 6, 0)), int(min(r + 7, shape[0]))
        c0, c1 = int(max(c - 6, 0)), int(min(c + 7, shape[1]))
        if r1 <= r0 or c1 <= c0:
            continue
        d2 = (rr[r0:r1, c0:c1] - r) ** 2 + (cc[r0:r1, c0:c1] - c) ** 2
        img[r0:r1, c0:c1] = np.maximum(img[r0:r1, c0:c1], amp * (d2 <= radius ** 2))
    return (img + 100.0).astype(np.uint16)


@pytest.fixture(scope="module")
def fixture_files(tmp_path_factory):
    """The smoke test's synthetic pair as files: invivo.tif + a 4-plane ImageJ stack."""
    d = tmp_path_factory.mktemp("fx")
    A, B, truth = make_pair(0, n_a=300, field=(700, 700), min_sep=14.0, clutter=1.0)
    Bt = truth["s"] * (A @ truth["R"].T) + truth["t"]; Bt = Bt - Bt.min(0) + 40.0
    rng = np.random.default_rng(5)
    keep = rng.random(len(Bt)) > 0.25
    B_true = Bt[keep] + rng.normal(0, 0.4, (keep.sum(), 2))
    H = int(B_true.max(0)[0] + 60); W = int(B_true.max(0)[1] + 60)
    clut = rng.random((len(B_true), 2)) * [H, W]
    planes = [rng.random((350, 2)) * [H, W], np.vstack([B_true, clut]),
              rng.random((350, 2)) * [H, W], rng.random((350, 2)) * [H, W]]
    tiff.imwrite(d / "invivo.tif", _render(A, (700, 700)))
    tiff.imwrite(d / "exvivo_stack.tif", np.stack([_render(p, (H, W)) for p in planes]),
                 imagej=True, metadata={"axes": "ZYX"})
    return dict(invivo=d / "invivo.tif", exvivo=d / "exvivo_stack.tif", truth=truth)


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("TRUFACT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("TRUFACT_SEG_STANDIN", STANDIN)
    return tmp_path


def _cfg(**kw):
    return PipelineConfig(workers=2, **kw)


def test_config_round_trip_and_validation():
    cfg = _cfg(z_range=(2, 4, 1), seg_invivo=SegParams(diameter=None, min_area=20), cluster_top=500,
               somaprint=None, max_hyp=10000, max_hyp_reference_points=2000)
    d = cfg.to_dict()
    assert d["z_range"] == [2, 4, 1] and d["seg_invivo"]["diameter"] is None and d["somaprint"] is None
    back = PipelineConfig.from_dict(json.loads(json.dumps(d)))
    assert back == cfg and back.to_dict() == d
    assert PipelineConfig.from_dict({}) == PipelineConfig()               # defaults for a subset
    assert PipelineConfig.from_dict({}).align_params(1.5).cluster_top is None
    assert PipelineConfig.from_dict({"cluster_top": None}).cluster_top is None
    assert PipelineConfig.from_dict({"cluster_top": "auto"}).to_dict()["cluster_top"] == "auto"
    p = cfg.align_params(1.5)
    assert p.scale_prior == 1.5 and p.scale_band_abs == pytest.approx(1.5 * cfg.scale_tol) and p.cluster_top == 500
    assert p.max_hyp_reference_points == 2000
    assert p.cpu_candidate_budget(200, 800) == 5000
    for bad in (dict(backend="gpu"), dict(select="best"), dict(z_range=(0, 3, 1)), dict(z_range=(1, 3, 0)),
                dict(scale_tol=0), dict(max_hyp=0), dict(max_hyp_reference_points=0),
                dict(cluster_top=0), dict(cluster_top="invalid")):
        with pytest.raises(ValueError):
            PipelineConfig(**bad)


def test_run_pipeline_end_to_end(fixture_files, env):
    truth = fixture_files["truth"]
    cfg = _cfg()
    events = []
    inputs = load_inputs(str(fixture_files["invivo"]), [str(fixture_files["exvivo"])], cfg)
    assert inputs.in_name == "invivo.tif" and len(inputs.ex_stack) == 4 and inputs.ex_stack.kind == "stack"
    segmented_sources = []
    def on_segmented(partial):
        assert partial.masks_in is not None and len(partial.planes) == 4
        assert all(r.get("masks") is not None for r in partial.planes)
        assert partial.align_results == [] and partial.plan is None
        segmented_sources.append(partial.source_in)
    res = run_pipeline(inputs, cfg, progress=lambda ph, d, n, lab, **k: events.append((ph, d, n, lab)),
                       on_segmented=on_segmented)
    # progress: 5 segment events (in-vivo + 4 planes), 4 align events
    assert [e[:3] for e in events][:5] == [("segment", i, 5) for i in range(1, 6)]
    assert events[0][3] == "in-vivo image" and sorted(e[:2] for e in events[5:]) == [("align", i) for i in range(1, 5)]
    # the result
    assert len(res.invivo) == 300 and res.source_in == "cellpose" and res.n_z_total == 4 == res.n_selected
    assert res.mask_counts == {"cellpose": 4, "cache": 0, "masks": 0} and res.seg_stats.n_items == 5
    from trufact_alignment import backend_cuda
    expected_backend = "cuda" if backend_cuda.is_available() else "numba"
    assert 1 <= res.plan.workers <= 2 and res.plan.backend == expected_backend and len(res.ok) == 4 and res.failed == []
    if res.plan.workers < 2:
        assert "workers cut from 2 to 1" in res.plan.reason
    t = res.table
    assert list(t.columns[:3]) == ["rank", "z", "n_ex_cells"] and "z_idx" in t.columns
    first = t.iloc[0]
    assert int(first["z"]) == 2 and first["assessment"] == "correct" and first["orientation"] == "normal"
    assert abs(float(first["s"]) - truth["s"]) < 0.01 and int(first["final_verify"]) > 100
    # SomaPrint's unchanged heuristic can also support an unrelated synthetic plane.
    # The default policy must report that result, without silently restoring a verify gate.
    # The true partner must still rank first (checked above).
    for row in res.ok:
        ev = row["evidence"]
        assert row["assessment_final"] == (ev.sp_verdict if ev.sp_status == "done" else "uncertain")
        groups = ev.pair_diagnostics["groups"]
        assert groups["inliers"]["n_pairs"] == ev.final_inliers
        assert groups["verify"]["n_pairs"] == ev.final_verify
        assert groups["somaprint"]["status"] == ev.sp_status
        assert groups["somaprint"]["n_pairs"] == (ev.sp_n_final if ev.sp_status == "done" else 0)
        from trufact_alignment.decision import Evidence
        restored = Evidence.from_dict(json.loads(json.dumps(ev.to_dict())))
        assert restored.pair_diagnostics == ev.pair_diagnostics
    # Issue 9c: the table carries the statistic; the unrelated planes barely beat their runner-up
    assert "null" not in t.columns and float(first["excess"]) > 4 and (t["excess"].iloc[1:] < 4).all()
    assert (t["coarse_verify"] >= t["runner_up_coarse_verify"]).all()
    assert theta_deg(res.ok[0]["R_final"]) == pytest.approx(float(first["theta_deg"]), abs=1e-3)
    # the export agrees with the table and carries the config
    ex = json.loads(json.dumps(res.export, default=float))
    assert ex["n_ok"] == 4 and ex["ranking"][0]["z_idx"] == 2 and ex["ranking"][0]["assessment"] == "correct"
    assert ex["coordinates"]["transform_order"] == "row,col"
    for exported, (_, tab_row) in zip(ex["ranking"], t.iterrows()):
        assert round(exported["tx"], 1) == tab_row.tx
        assert round(exported["ty"], 1) == tab_row.ty
    assert ex["mask_sources"] == {"invivo": "cellpose", "exvivo": {"cellpose": 4, "cache": 0, "masks": 0}}
    assert ex["config"]["prealign"]["workers"] == res.plan.workers and ex["config"]["prealign"]["backend_resolved"] == expected_backend
    assert ex["config"]["segmentation"]["process"]["n_items"] == 5
    assert PipelineConfig.from_dict(ex["pipeline_config"]) == cfg
    assert ex["timings"]["segmentation"] > 0 and ex["timings"]["alignment"] > 0
    assert ex["z_range"] == dict(enabled=False, z_lo=1, z_hi=4, z_step=1)
    # review R10 / R3: the seed is a plain integer (no use_fixed_seed flag); how SomaPrint ended
    assert ex["config"]["prealign"]["seed"] == 42 and "use_fixed_seed" not in ex["config"]["prealign"]
    sr = ex["somaprint_run"]
    # Full search changes the winners on the three independent noise planes.
    # A one-round null result may have no statistical cutoff. Require the true
    # plane to finish and keep each failure explicit and outside the supported tier.
    assert sr["enabled"] and not sr["failed_on_every_plane"]
    assert res.ok[0]["evidence"].sp_status == "done"
    assert sr["status_counts"]["off"] == 0
    assert sum(sr["status_counts"].values()) == 4
    assert sr["n_failed"] == sr["status_counts"]["failed"] == (t["sp_assessment"] == "failed").sum()
    assert "note" in t.columns
    for row in res.ok:
        if row["evidence"].sp_status == "failed":
            assert "no cutoff found" in row["evidence"].sp_error
            assert row["display_assessment"] == "uncertain"
    assert ex["method"]["registration_defaults"] is True
    assert all(r["search"]["scored"] == r["search"]["clustered"] for r in ex["ranking"])
    assert all(r["search"]["cpu_budget"] is None for r in ex["ranking"])
    for row in res.ok:
        ev = row["evidence"]
        assert bool(row["note"]) == (ev.sp_status != "done")
    assert t["composite"].isna().all() and ex["config"]["decision_rule"]["method"] == "somaprint"
    summ = runtime_summary(res)
    assert f"{res.plan.workers} worker process(es)" in summ["work"] and "4 from Cellpose" in summ["masks"]
    assert "worker start-up ~" in summ["work"] and ex["config"]["prealign"]["worker_startup_s"] >= 0
    assert "Cellpose process: 5 image(s)" in summ["masks"] and "cache now 5 file(s)" in summ["masks"]

    # a second run: everything from the cache, no process, the same table
    cached_events = []
    res2 = run_pipeline(inputs, cfg, progress=lambda ph, d, n, lab, **k: cached_events.append((ph, d, n)),
                        on_segmented=on_segmented)
    assert cached_events[:5] == [("segment", i, 5) for i in range(1, 6)]
    assert cached_events[5][0] == "align"  # Step A is already 100% before Step B progresses
    assert res2.mask_counts == {"cellpose": 0, "cache": 4, "masks": 0} and res2.source_in == "cache"
    assert res2.seg_stats.n_items == 0 and "no Cellpose process needed" in runtime_summary(res2)["masks"]
    assert res2.table.equals(t)

    # the masks round-trip: fed back as given masks (cache off) -> identical table
    in_npy, ex_npy = res.masks_npy("invivo"), res.masks_npy("exvivo")
    assert isinstance(in_npy, bytes) and isinstance(ex_npy, bytes)
    cfg3 = _cfg(use_cache=False)
    res3 = run_from_sources(str(fixture_files["invivo"]), [str(fixture_files["exvivo"])], cfg3,
                            in_mask_source=("invivo_seg.npy", in_npy), ex_mask_source=("exvivo_stack_seg.npy", ex_npy),
                            on_segmented=on_segmented)
    assert segmented_sources == ["cellpose", "cache", "masks"]
    assert res3.mask_counts == {"cellpose": 0, "cache": 0, "masks": 4} and res3.source_in == "masks"
    assert res3.table.equals(t)
    assert res3.export["config"]["segmentation"]["given_masks"] == {"invivo": "invivo_seg.npy",
                                                                   "exvivo": ["exvivo_stack_seg.npy"]}


def test_z_range_somaprint_off_and_errors(fixture_files, env):
    src = (str(fixture_files["invivo"]), [str(fixture_files["exvivo"])])
    # z-range (2..4 step 2 -> planes 2 and 4), SomaPrint off: the true plane still first
    cfg = _cfg(z_range=(2, 4, 2), somaprint=None)
    res = run_from_sources(*src, cfg)
    assert [r["z_idx"] + 1 for r in res.planes] == [2, 4] and res.n_z_total == 4 and (res.z_lo, res.z_hi) == (2, 4)
    assert res.notes and "Z-range restricted" in res.notes[0]
    assert int(res.table.iloc[0]["z"]) == 2 and res.table.iloc[0]["sp_assessment"] == "n/a"
    assert res.ex_masks_volume() is None and res.masks_npy("exvivo") is None       # not every plane
    assert res.export["z_range"] == dict(enabled=True, z_lo=2, z_hi=4, z_step=2)
    assert res.export["config"]["somaprint"]["enabled"] is False
    assert (res.table["assessment"] == "uncertain").all()
    # hi clamped to the stack
    planes, lo, hi = select_planes(res.inputs.ex_stack, (3, 99, 1))
    assert [p.z_idx for p in planes] == [2, 3] and (lo, hi) == (3, 4)
    with pytest.raises(PipelineError, match="Invalid z-range"):
        run_from_sources(*src, _cfg(z_range=(5, 9, 1)))
    # too few in-vivo cells: an area filter that drops everything
    previews = []
    with pytest.raises(PipelineError, match="in-vivo cells"):
        run_from_sources(*src, _cfg(seg_invivo=SegParams(min_area=10_000, max_area=None)),
                         on_segmented=previews.append)
    assert len(previews) == 1 and previews[0].masks_in is not None and len(previews[0].invivo) == 0
    # unreadable input
    with pytest.raises(PipelineError, match="Could not read"):
        run_from_sources(str(fixture_files["invivo"]), ["/no/such/stack.tif"], _cfg())


def test_somaprint_not_importable_is_a_user_error_before_any_work(fixture_files, env, monkeypatch):
    """Review R3 / R8: SomaPrint enabled but its package cannot be imported (a missing
    dependency): the run stops BEFORE segmentation with the reason, instead of every plane
    failing quietly. With SomaPrint off the same environment runs."""
    import sys
    src = (str(fixture_files["invivo"]), [str(fixture_files["exvivo"])])
    monkeypatch.setitem(sys.modules, "somaprint", None)          # `from somaprint import ...` -> ImportError
    with pytest.raises(PipelineError, match="SomaPrint is enabled but cannot be imported"):
        run_from_sources(*src, _cfg())
    res = run_from_sources(*src, _cfg(somaprint=None))
    assert len(res.ok) == 4 and int(res.table.iloc[0]["z"]) == 2


@pytest.mark.parametrize("status,options,z_range", [("failed", {"n_vec1": 10**6}, None),
    ("stopped", {"n_vec2": 10**6}, (2, 2, 1)), ("mixed", {"n_vec2": 10**6}, None)])
def test_somaprint_failing_on_every_plane_is_reported_not_hidden(fixture_files, env, tmp_path, status, options, z_range):
    """Review R3: SomaPrint settings that make it abort on every plane (n_vec1 above the
    cell count -> its round-1 scoring raises inside SomaPrint, which returns normally with
    aborted_reason). The alignment results stand; no plane is 'correct'; the table, the
    notes and the export say why; the CLI writes everything and exits 3."""
    src = (str(fixture_files["invivo"]), [str(fixture_files["exvivo"])])
    cfg = _cfg(somaprint=SomaPrintParams(**options), z_range=z_range)
    count = 1 if z_range else 4
    res = run_from_sources(*src, cfg)
    assert len(res.ok) == count and res.somaprint_no_completed and res.somaprint_completed == 0
    assert res.somaprint_failed_all == (status == "failed")
    t = res.table
    assert int(t.iloc[0]["z"]) == 2 and t.iloc[0]["assessment"] == "uncertain"           # the true plane: capped
    assert (t["assessment"] == "uncertain").all()
    assert t["sp_n_final"].isna().all()
    assert all(row["sp_n_final"] is None for row in res.export["ranking"])
    assert [row["evidence"]["sp_n_final"] for row in res.export["ranking"]] == [
        row["evidence"].sp_n_final for row in res.ok]

    expected_statuses = {"stopped", "failed"} if status == "mixed" else {status}
    assert set(t["sp_assessment"]) == expected_statuses
    assert "SomaPrint did not complete" in t.iloc[0]["note"]
    assert any(n.startswith("SomaPrint ") for n in res.notes)
    sr = res.export["somaprint_run"]
    assert sr["failed_on_every_plane"] == (status == "failed")
    assert sr["n_failed"] == int((t["sp_status"] == "failed").sum())
    assert sum(sr["status_counts"][s] for s in expected_statuses) == count
    assert sr["no_completed_assessment"] and sr["n_completed"] == 0
    assert res.export["ranking"][0]["evidence"]["sp_status"] in expected_statuses
    if status == "failed":
        assert res.export["ranking"][0]["somaprint_error"].startswith("SomaPrint aborted: round-1 scoring failed")
    else:
        assert res.export["ranking"][0]["evidence"]["sp_abort"].startswith("insufficient anchors")
    # the command line: exit 3, but result.json / ranking.csv / masks are all written
    params = tmp_path / "sp_fail.json"
    params.write_text(json.dumps({"somaprint": options, "workers": 2, "z_range": z_range}))
    out = tmp_path / "out_spfail"
    p = subprocess.run([sys.executable, str(ROOT / "run_pipeline.py"), "--invivo", src[0], "--exvivo", src[1][0],
                        "--out", str(out), "--params", str(params), "--figures", "none", "--quiet"],
                       capture_output=True, text=True, timeout=900, cwd=str(ROOT))
    assert p.returncode == 3, (p.stdout, p.stderr[-2000:])
    assert f"incomplete: SomaPrint completed on 0/{count}" in p.stderr
    assert {"result.json", "ranking.csv", "config.json", "invivo_seg.npy"} <= {f.name for f in out.iterdir()}
    assert (out / "exvivo_seg.npy").exists() == (z_range is None)
    data = json.loads((out / "result.json").read_text())
    assert data["somaprint_run"]["no_completed_assessment"] and data["n_ok"] == count
    assert {s for s, n in data["somaprint_run"]["status_counts"].items() if n} == expected_statuses


def test_cli_end_to_end(fixture_files, env, tmp_path):
    out = tmp_path / "out"
    cmd = [sys.executable, str(ROOT / "run_pipeline.py"), "--invivo", str(fixture_files["invivo"]),
           "--exvivo", str(fixture_files["exvivo"]), "--out", str(out), "--workers", "2"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=900, cwd=str(ROOT))
    assert p.returncode == 0, p.stderr[-3000:]
    assert "4/4 plane(s) ok" in p.stdout and "[align 4/4]" in p.stdout and "Work share" in p.stdout, p.stdout
    names = {f.name for f in out.iterdir()}
    assert {"result.json", "config.json", "ranking.csv", "invivo_seg.npy", "exvivo_seg.npy",
            "score_vs_z.png", "transforms_vs_z.png"} <= names, names
    assert {"pair_distance_summary.csv", "pair_residuals.csv", "pair_distances_rank01_z=002.png",
            "pair_vectors_rank01_z=002.png"} <= names
    residual_summary = pd.read_csv(out / "pair_distance_summary.csv")
    residuals = pd.read_csv(out / "pair_residuals.csv")
    assert len(residual_summary) == 12 and set(residual_summary["plane"]) == {1, 2, 3, 4}
    assert residual_summary["n_pairs"].sum() == len(residuals)
    assert np.allclose(residuals["distance"], np.hypot(residuals["dx"], residuals["dy"]))
    assert len([n for n in names if n.startswith("rank") and n.endswith(".png")]) == 3 and "rank01_z=002.png" in names
    table = pd.read_csv(out / "ranking.csv")
    assert int(table.iloc[0]["z"]) == 2 and table.iloc[0]["assessment"] == "correct" and "z_idx" not in table.columns
    data = json.loads((out / "result.json").read_text())
    assert data["ranking"][0]["z_idx"] == 2 and data["mask_sources"]["exvivo"]["cellpose"] == 4
    cfg_back = PipelineConfig.from_dict(json.loads((out / "config.json").read_text()))
    assert cfg_back.workers == 2
    # the export as --params (its pipeline_config), masks given, no figures: the same ranking
    out2 = tmp_path / "replay"  # replay previous outputs as inputs into a separate directory
    cmd2 = [sys.executable, str(ROOT / "run_pipeline.py"), "--invivo", str(fixture_files["invivo"]),
            "--exvivo", str(fixture_files["exvivo"]), "--out", str(out2), "--params", str(out / "result.json"),
            "--invivo-masks", str(out / "invivo_seg.npy"), "--exvivo-masks", str(out / "exvivo_seg.npy"),
            "--no-cache", "--figures", "none", "--quiet"]
    p2 = subprocess.run(cmd2, capture_output=True, text=True, timeout=900, cwd=str(ROOT))
    assert p2.returncode == 0 and p2.stdout == "", (p2.stdout, p2.stderr[-2000:])
    assert not list(out2.glob("*.png"))
    table2 = pd.read_csv(out2 / "ranking.csv")
    assert table2.equals(table)
    data2 = json.loads((out2 / "result.json").read_text())
    assert data2["mask_sources"] == {"invivo": "masks", "exvivo": {"cellpose": 0, "cache": 0, "masks": 4}}
    # review R5: two inputs with the same file name (invivo/image.tif, exvivo/image.tif) used
    # to write the same <stem>_seg.npy twice; the masks are named by role and both survive
    same = tmp_path / "same"; (same / "invivo").mkdir(parents=True); (same / "exvivo").mkdir()
    import shutil
    shutil.copy(fixture_files["invivo"], same / "invivo" / "image.tif")
    shutil.copy(fixture_files["exvivo"], same / "exvivo" / "image.tif")
    out3 = tmp_path / "out3"
    cmd3 = [sys.executable, str(ROOT / "run_pipeline.py"), "--invivo", str(same / "invivo" / "image.tif"),
            "--exvivo", str(same / "exvivo" / "image.tif"), "--out", str(out3), "--params", str(out / "result.json"),
            "--invivo-masks", str(out / "invivo_seg.npy"), "--exvivo-masks", str(out / "exvivo_seg.npy"),
            "--no-cache", "--figures", "none", "--quiet"]
    p_same = subprocess.run(cmd3, capture_output=True, text=True, timeout=900, cwd=str(ROOT))
    assert p_same.returncode == 0, (p_same.stdout, p_same.stderr[-2000:])
    from trufact_alignment.masks_io import load_mask_source
    m_in = load_mask_source(str(out3 / "invivo_seg.npy"))
    m_ex = load_mask_source(str(out3 / "exvivo_seg.npy"), n_planes=4)
    assert m_in.volume is None and list(m_in.planes) == [0] and m_in.planes[0].shape == (700, 700)   # the in-vivo masks
    assert m_ex.volume is not None and m_ex.volume.shape[0] == 4 and m_ex.volume.shape[1:] != (700, 700)  # the stack's
    assert pd.read_csv(out3 / "ranking.csv").equals(table)
    # Issue 9c's analysis script runs on the export (evidence for the acceptance rule)
    p_an = subprocess.run([sys.executable, str(ROOT / "analyze_shortlist.py"), str(out / "result.json")],
                          capture_output=True, text=True, timeout=300, cwd=str(ROOT))
    assert p_an.returncode == 0, p_an.stderr[-2000:]
    assert (out / "result_shortlist.png").exists() and "candidate rules" in p_an.stdout
    assert "skipped" not in p_an.stdout
    # review R9: a plane whose shortlist holds the winner alone is a legitimate export; the
    # analysis leaves it out and says so instead of crashing on an empty losers array
    import analyze_shortlist as an
    data = json.loads((out / "result.json").read_text())
    first = data["ranking"][0]["evidence"]
    first["shortlist"] = [first["shortlist"][int(first["winner_index"])]]; first["winner_index"] = 0
    single = out / "result_single.json"; single.write_text(json.dumps(data, default=float))
    skipped = []
    rows = an.plane_rows(data, skipped)
    assert len(rows) == len(data["ranking"]) - 1 and skipped == [(data["ranking"][0]["z_idx"], "single candidate: no losing candidates to compare with")]
    p_single = subprocess.run([sys.executable, str(ROOT / "analyze_shortlist.py"), str(single)],
                              capture_output=True, text=True, timeout=300, cwd=str(ROOT))
    assert p_single.returncode == 0, p_single.stderr[-2000:]
    assert "skipped 1 plane(s) (single candidate" in p_single.stdout
    # a user error: exit 2 with the reason
    p3 = subprocess.run(cmd[:-2] + ["--z-range", "9", "12", "1"], capture_output=True, text=True, timeout=300, cwd=str(ROOT))
    assert p3.returncode == 2 and "Invalid z-range" in p3.stderr


def test_figures_from_a_result(fixture_files, env):
    from trufact_alignment import figures
    res = run_from_sources(str(fixture_files["invivo"]), [str(fixture_files["exvivo"])], _cfg())
    f1 = figures.alignment_panel(res.ok[0], title="t")
    assert len(f1.axes) == 4 and f1._suptitle.get_text() == "t"
    f2 = figures.transforms_vs_z(res.table)
    assert len(f2.axes) == 5 and f2.axes[0].get_xlabel() == "plane index (1-based)"
    assert f2.axes[4].get_ylabel() == "Flip"
    f3 = figures.score_vs_z(res.table)
    assert len(f3.axes) == 1
    w = figures.warp_invivo(res.ok[0])
    assert w.shape == res.ok[0]["slice_image"].shape and 0 <= w.max() <= 1
    # Issue 9a: the lab's colours -- in-vivo green, ex-vivo magenta, a match white
    iv = np.zeros((3, 3)); iv[0, 0] = 1; iv[1, 1] = 1
    ex = np.zeros((3, 3)); ex[2, 2] = 1; ex[1, 1] = 1
    rgb = figures.overlay_rgb(iv, ex)
    assert rgb[0, 0].tolist() == [0, 1, 0] and rgb[2, 2].tolist() == [1, 0, 1] and rgb[1, 1].tolist() == [1, 1, 1]
    assert "green = in-vivo" in f1.axes[3].get_title() and figures.INVIVO_COLOR != figures.EXVIVO_COLOR
    import matplotlib.pyplot as plt
    plt.close("all")


def test_pipeline_modules_import_without_streamlit_or_torch():
    code = ("import sys; from trufact_alignment import pipeline, figures; import run_pipeline; "
            "print(sorted(k for k in ('streamlit', 'torch', 'cellpose') if k in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
                         env=dict(os.environ, PYTHONPATH=str(ROOT)))
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == "[]", out.stdout


def test_completed_alignment_callback_and_isolated_caller_match_pool(fixture_files, env):
    """A Qt-owned worker can reuse the full pipeline without starting another pool."""
    cfg = PipelineConfig(backend="numba", workers=1, somaprint=None)
    inputs = load_inputs(str(fixture_files["invivo"]), str(fixture_files["exvivo"]), cfg)
    pool_events = []
    pool = run_pipeline(inputs, cfg, on_aligned=lambda rec: pool_events.append(
        (rec["z_idx"], rec["ok"], rec.get("final_verify"))))
    direct_events = []
    direct = run_pipeline(inputs, cfg, in_process=True, on_aligned=lambda rec: direct_events.append(
        (rec["z_idx"], rec["ok"], rec.get("final_verify"))))
    assert sorted(pool_events) == sorted(direct_events)
    assert len(pool_events) == 4
    assert all(ok for _, ok, _ in pool_events)
    pd.testing.assert_frame_equal(pool.table, direct.table)
    for left, right in zip(pool.ok, direct.ok):
        np.testing.assert_allclose(left["R_final"], right["R_final"], atol=1e-12)
        np.testing.assert_allclose(left["t_final"], right["t_final"], atol=1e-12)
    assert direct.plan.workers == 1
