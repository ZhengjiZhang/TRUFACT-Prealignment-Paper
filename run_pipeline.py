# -*- coding: utf-8 -*-
"""run_pipeline.py -- the TRU-FACT pre-alignment run from the command line (Issue 8c-2).

    python run_pipeline.py --invivo IN.jpg --exvivo STACK.tif --out results/run1
    python run_pipeline.py --invivo IN.tif --exvivo z001.tif z002.tif ... --out results/run2 \\
        --params config.json --exvivo-masks stack_seg.npy --figures all

The same run as the demo GUI (pipeline.run_pipeline): segmentation (given masks > the
segmentation cache > Cellpose in a separate process), pre-alignment + SomaPrint on every
plane in worker processes, verdicts, ranking. Written to --out:

    result.json      the export (what the GUI's download button carries)
    ranking.csv      the ranking table
    config.json      the PipelineConfig used (feed it back with --params)
    invivo_seg.npy, exvivo_seg.npy        the masks, Cellpose-style (re-usable as input; named
                                          by role, not by input file -- two inputs called
                                          image.tif used to overwrite each other, review R5)
    score_vs_z.png, transforms_vs_z.png   (unless --figures none)
    rank01_<label>.png, ...               alignment panels of the top 3 (or all planes)

--params takes a JSON file: a PipelineConfig.to_dict() (the GUI export's "pipeline_config"
works as is), or any subset of its keys on top of the defaults. Command-line options
override the file. Exit code 0 when at least one plane ran, 1 when none did, 2 on a user
error (nothing written), 3 when SomaPrint was enabled but completed on no aligned plane
(all stopped/failed, including user_stop; disabled SomaPrint is exempt)
(everything IS written -- the alignment stands, verdicts are capped at 'uncertain' -- and
the reason is in the notes and in result.json's somaprint_run; review R3).
"""
from __future__ import annotations
import argparse
import json
import re
import sys
import time
from pathlib import Path

from trufact_alignment.pipeline import PipelineConfig, PipelineError, load_inputs, run_pipeline, runtime_summary
from trufact_alignment.tiff_pages import PAGE_LAYOUTS


def _parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--invivo", required=True, help="in-vivo image (2D; a z-stack with --in-plane)")
    ap.add_argument("--exvivo", required=True, nargs="+", help="ex-vivo z-stack TIF, or several plane images")
    ap.add_argument("--out", required=True, help="output directory (created)")
    ap.add_argument("--params", help="JSON: a PipelineConfig (a GUI export's pipeline_config) or a subset")
    ap.add_argument("--in-channel", type=int); ap.add_argument("--in-plane", type=int)
    ap.add_argument("--ex-channel", type=int)
    for side in ("in", "ex"):
        ap.add_argument(f"--{side}-page-layout", choices=PAGE_LAYOUTS,
                        help="TIFF pages: auto metadata, single channel, interleaved by depth, or grouped by channel; manual modes describe one volume without time")
        ap.add_argument(f"--{side}-page-channels", type=int,
                        help="saved channel count for interleaved/grouped TIFF pages")
    ap.add_argument("--z-range", nargs=3, type=int, metavar=("LO", "HI", "STEP"), help="planes to process, 1-based inclusive")
    ap.add_argument("--invivo-masks", help="a Cellpose _seg.npy or ImageJ ROI zip for the in-vivo image")
    ap.add_argument("--exvivo-masks", nargs="+", help="(Z, Y, X) _seg.npy, or one file per plane named ..._z###")
    ap.add_argument("--no-cache", action="store_true", help="do not use the segmentation cache")
    ap.add_argument("--cache-dir", help="segmentation cache directory (default ~/.trufact_cache/segmentation)")
    ap.add_argument("--workers", type=int, help="alignment worker processes (default: auto)")
    ap.add_argument("--backend", choices=["auto", "numba", "cuda"], help="candidate scoring backend")
    ap.add_argument("--no-somaprint", action="store_true")
    ap.add_argument("--figures", choices=["top3", "all", "none"], default="top3",
                    help="alignment panels for the top 3 planes (default), every plane, or none")
    ap.add_argument("--paper-overlays", action="store_true",
                    help="also save clean selected and refined pose overlays for planes drawn by --figures")
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args(argv)


def _config_from(args) -> PipelineConfig:
    d = {}
    if args.params:
        with open(args.params, encoding="utf-8") as f:
            d = json.load(f)
        if "pipeline_config" in d:                     # a whole GUI export was given
            d = d["pipeline_config"]
    base = PipelineConfig.from_dict(d) if d else PipelineConfig()
    over = {}
    if args.in_channel is not None: over["in_channel"] = args.in_channel
    if args.in_plane is not None: over["in_plane"] = args.in_plane
    if args.ex_channel is not None: over["ex_channel"] = args.ex_channel
    for side in ("in", "ex"):
        if getattr(args, f"{side}_page_layout") in ("auto", "single"):
            over[f"{side}_page_channels"] = None
        for suffix in ("page_layout", "page_channels"):
            key = f"{side}_{suffix}"
            if getattr(args, key) is not None:
                over[key] = getattr(args, key)
    if args.z_range is not None: over["z_range"] = tuple(args.z_range)
    if args.no_cache: over["use_cache"] = False
    if args.cache_dir: over["cache_dir"] = args.cache_dir
    if args.workers is not None: over["workers"] = (None if args.workers <= 0 else args.workers)
    if args.backend: over["backend"] = args.backend
    if args.no_somaprint: over["somaprint"] = None
    from dataclasses import replace
    return replace(base, **over) if over else base


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._=-]+", "_", str(name)).strip("_") or "plane"


_OUTPUT_NAMES = {"result.json", "config.json", "ranking.csv", "pair_distance_summary.csv",
                 "pair_residuals.csv", "invivo_seg.npy", "exvivo_seg.npy",
                 "score_vs_z.png", "transforms_vs_z.png"}
_PANEL_NAME = re.compile(r"(?:rank|pair_(?:distances|vectors)_rank|pose_(?:selected|refined)_rank)\d{2,}_[A-Za-z0-9._=-]+\.png")


def _reserved_output(name):
    name = name.casefold()
    return name in _OUTPUT_NAMES or _PANEL_NAME.fullmatch(name) is not None


def _protect_input_files(args, cfg, out):
    """Reject collisions before computation, cleanup or export; never overwrite an input."""
    sources = [args.invivo, *args.exvivo, args.invivo_masks,
               *(args.exvivo_masks or []), args.params]
    sources.extend(p.model for p in (cfg.seg_invivo, cfg.seg_exvivo) if Path(p.model).is_file())
    directory = out.resolve()
    existing = ([p for p in out.iterdir() if p.is_file() and _reserved_output(p.name)]
                if out.exists() else [])
    for source in filter(None, sources):
        path = Path(source).resolve()
        conflict = path.parent == directory and _reserved_output(path.name)
        # Resolve symlinks and existing hardlinks as well as literal path aliases.
        if not conflict and path.exists():
            conflict = any(path == p.resolve() or path.samefile(p) for p in existing)
        if conflict:
            raise ValueError(f"Input file {source} conflicts with a generated output in {out}. "
                             "Choose a different --out directory; the input has not been changed.")


def _clear_previous_outputs(out: Path):
    """Remove reserved stale products after input protection and successful computation."""
    for path in out.iterdir():
        if path.is_file() and _reserved_output(path.name) and path.name.casefold() not in {"result.json", "config.json"}:
            path.unlink()


def _console_print(*args, file=None, flush=False):
    """Keep filenames printable in redirected Windows consoles with narrow encodings."""
    stream = sys.stdout if file is None else file
    message = " ".join(map(str, args))
    encoding = getattr(stream, "encoding", None)
    if encoding:
        message = message.encode(encoding, errors="backslashreplace").decode(encoding)
    print(message, file=stream, flush=flush)


def main(argv=None) -> int:
    args = _parse_args(argv)
    say = (lambda *a: None) if args.quiet else (lambda *a: _console_print(*a, flush=True))
    try:
        cfg = _config_from(args)
        _protect_input_files(args, cfg, Path(args.out))
    except (ValueError, TypeError, OSError, json.JSONDecodeError) as e:
        _console_print(f"error: bad parameters: {e}", file=sys.stderr)
        return 2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def progress(phase, done, total, label, **info):
        if phase == "segment":
            say(f"  [segment {done}/{total}] {label}")
        else:
            say(f"  [align {done}/{total}] {label} ({'ok' if info.get('ok') else 'failed'}, {info.get('wall', 0):.1f}s)")

    try:
        say("Reading inputs ...")
        inputs = load_inputs(args.invivo, [str(p) for p in args.exvivo], cfg,
                             in_mask_source=args.invivo_masks, ex_mask_source=args.exvivo_masks, log=say)
        say(f"  in-vivo {inputs.in_name}: {inputs.in_image.shape[1]} x {inputs.in_image.shape[0]} px; "
            f"ex-vivo {inputs.ex_stack.name}: {len(inputs.ex_stack)} plane(s) ({inputs.ex_stack.kind})")
        res = run_pipeline(inputs, cfg, progress=progress)
    except PipelineError as e:
        _console_print(f"error: {e}", file=sys.stderr)
        return 2

    # ---- outputs --------------------------------------------------------------- #
    _clear_previous_outputs(out)
    (out / "result.json").write_text(json.dumps(res.export, indent=2, default=float), encoding="utf-8")
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    if len(res.table):
        res.table.drop(columns=["z_idx"]).to_csv(out / "ranking.csv", index=False)
        from trufact_alignment.pipeline import pair_diagnostic_tables
        distance_summary, residual_pairs = pair_diagnostic_tables(res)
        distance_summary.to_csv(out / "pair_distance_summary.csv", index=False)
        residual_pairs.to_csv(out / "pair_residuals.csv", index=False)
    (out / "invivo_seg.npy").write_bytes(res.masks_npy("invivo"))        # by role (review R5)
    ex_npy = res.masks_npy("exvivo")
    if ex_npy is not None:
        (out / "exvivo_seg.npy").write_bytes(ex_npy)
    n_fig = 0
    if args.figures != "none" and len(res.table):
        from trufact_alignment import figures
        from trufact_alignment.pair_figures import residual_distributions, residual_vectors
        figures.save(figures.score_vs_z(res.table), out / "score_vs_z.png")
        figures.save(figures.transforms_vs_z(res.table), out / "transforms_vs_z.png")
        n_fig = 2
        top = res.ok if args.figures == "all" else res.ok[:3]
        for rank_, r in enumerate(top, 1):
            ev = r["evidence"]
            status = r["display_assessment"] if ev.sp_status != "off" else "SomaPrint off"
            pairs = f" · {ev.sp_n_final} final pairs" if ev.sp_status == "done" else ""
            title = f"#{rank_}  {r['label']}  ·  {status}{pairs}"
            figures.save(figures.alignment_panel(r, title=title), out / f"rank{rank_:02d}_{_safe(r['label'])}.png")
            n_fig += 1
            if args.paper_overlays:
                from PIL import Image
                for stage, rgb in figures.pose_overlays(r):
                    Image.fromarray(rgb).save(out / f"pose_{stage}_rank{rank_:02d}_z{r['z_idx'] + 1:03d}.png")
                    n_fig += 1
            diagnostics = ev.pair_diagnostics
            if diagnostics is not None:
                for kind, plot in (("distances", residual_distributions), ("vectors", residual_vectors)):
                    figures.save(plot(diagnostics), out / f"pair_{kind}_rank{rank_:02d}_{_safe(r['label'])}.png")
                    n_fig += 1

    # ---- report ---------------------------------------------------------------- #
    for note in res.notes:
        say(f"note: {note}")
    summ = runtime_summary(res)
    say(f"\nDone in {time.time() - t0:.1f} s: segmentation {res.timings.get('segmentation', 0):.1f} s, "
        f"alignment + SomaPrint {res.timings.get('alignment', 0):.1f} s; "
        f"{len(res.ok)}/{res.n_selected} plane(s) ok, {len(res.failed)} failed.")
    if summ["work"]:
        say(summ["work"])
    say(summ["masks"])
    if len(res.table):
        say("\n" + res.table.drop(columns=["z_idx"]).head(10).to_string(index=False))
    for fr in res.failed:
        say(f"failed: {fr['label']}: {fr['error']}")
    written = ["result.json", "config.json", "invivo_seg.npy"]
    if len(res.table):
        written.extend(["ranking.csv", "pair_distance_summary.csv", "pair_residuals.csv"])
    if ex_npy is not None:
        written.append("exvivo_seg.npy")
    say(f"\nWritten to {out}: {', '.join(written)}, {n_fig} figure(s).")
    if res.somaprint_no_completed:
        _console_print(f"incomplete: SomaPrint completed on 0/{len(res.ok)} aligned planes "
              "(outputs written; see each plane's status and reason in result.json)",
              file=sys.stderr)
        return 3
    return 0 if res.ok else 1


if __name__ == "__main__":
    sys.exit(main())
