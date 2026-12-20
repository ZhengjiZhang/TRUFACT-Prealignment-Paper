# -*- coding: utf-8 -*-
"""pipeline.py -- one TRU-FACT pre-alignment run, Streamlit-free (Issue 8c-2).

Everything the demo GUI does between "Run Pipeline" and the page, as plain functions, so
the GUI, the command line (run_pipeline.py) and a later PyQt front end share ONE
orchestration:

    cfg    = PipelineConfig(...)                       # every setting of a run (JSON-able)
    inputs = load_inputs(in_source, ex_source, cfg, in_mask_source=..., ex_mask_source=...)
    res    = run_pipeline(inputs, cfg, progress=cb)   # -> PipelineResult
    res.table      # the ranking table (pandas), res.ok / res.failed (per-plane dicts)
    res.export     # the JSON-able export dict (what the GUI's download button carries)

The run, in order (each step is also a function here):
  1. select_planes       the z-range / step selection of the ex-vivo planes
  2. segment_inputs      in-vivo image + selected planes in ONE batch: given masks > the
                         segmentation cache > Cellpose in a separate process (seg_worker)
  3. plane_params        the per-plane AlignParams (scale prior from the median cell areas)
  4. align               plan_run + align_planes (worker processes): select_pose -> evidence
  5. rank                decide_batch + rank_order -> verdicts, the ranked list
  6. build_table / build_export

Per-plane results are plain dicts (the GUI's drill-in reads them by key); PipelineError
carries a message for the user when a run cannot continue (too few in-vivo cells, an
empty plane selection, unusable in-vivo masks). progress(phase, done, total, label,
**info) is called per image ("segment") and per plane ("align").
"""
from __future__ import annotations
import gc
import time
import traceback
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from trufact_alignment import __version__, paper
from trufact_alignment.planes import load_stack, load_plane, Stack
from trufact_alignment.tiff_pages import validate_page_layout
from trufact_alignment.segmentation import SegParams, filtered_regions
from trufact_alignment.seg_cache import SegCache, default_root
from trufact_alignment.seg_worker import masks_for_batch, WorkerStats
from trufact_alignment.masks_io import load_mask_source, save_masks_npy, MaskSet
from trufact_alignment.verify_select import AlignParams, resolve_cluster_top
from trufact_alignment.decision import decide_batch, rank_order, DecisionRule, SomaPrintParams
from trufact_alignment.pair_diagnostics import summary_rows, pair_rows
from trufact_alignment.align_planes import (align_planes, plan_run, work_share, available_memory_mb, process_rss_mb,
                          RunPlan)

MASK_SOURCE_LABEL = {"masks": "given masks", "cache": "cache", "cellpose": "Cellpose"}
BACKENDS = ("auto", "numba", "cuda")


class PipelineError(RuntimeError):
    """A run that cannot continue; the message is meant for the user."""


# =========================================================================== #
# Configuration
# =========================================================================== #
@dataclass(frozen=True)
class PipelineConfig:
    """Every setting of a run. Nested objects are the core's own (SegParams, DecisionRule,
    SomaPrintParams); to_dict()/from_dict() round-trip through JSON, so a GUI export's
    `pipeline_config` is exactly what run_pipeline.py --params takes."""
    # inputs
    in_channel: int = 0
    in_plane: int = 0                                  # plane of an in-vivo z-stack (0-based)
    ex_channel: int = 0
    in_page_layout: str = "auto"                    # single | interleaved | grouped overrides
    in_page_channels: Optional[int] = None
    ex_page_layout: str = "auto"
    ex_page_channels: Optional[int] = None
    z_range: Optional[Tuple[int, int, int]] = None     # (lo, hi, step), 1-based inclusive; None = all
    # segmentation
    seg_invivo: SegParams = field(default_factory=SegParams)
    seg_exvivo: SegParams = field(default_factory=SegParams)
    use_cache: bool = True
    cache_dir: Optional[str] = None                    # None = seg_cache.default_root()
    # scale prior
    auto_scale: bool = True                            # prior from the median cell areas ...
    scale_tol: float = paper.SCALE_TOLERANCE                            # ... searched within +- this fraction
    lock_scale: float = 1.80                           # the prior when auto_scale is False
    # pre-alignment (AlignParams without the per-plane scale fields)
    inlier_radius: float = paper.INLIER_RADIUS
    k: int = paper.K_IN
    k_b: int = paper.K_EX
    n_neighbors: int = paper.NEAREST_SHAPES
    code_tol: float = paper.SHAPE_TOLERANCE
    max_hyp: Optional[int] = None     # full coverage on both backends by default
    max_hyp_reference_points: int = 1000
    cluster_top: int | str | None = None
    select: str = "verify"                             # "verify" | "inlier"
    refine: str = "verify"                             # "verify" | "nn"
    refine_max_iters: int = paper.MAX_REFITS
    check_flip: bool = True
    seed: int = 42                                     # the run's random seed (triangle subsampling,
                                                       # random null poses); always fixed: the same
                                                       # seed + inputs + settings reproduce the run
    backend: str = "auto"                              # "auto" | "numba" | "cuda"
    workers: Optional[int] = None                      # None = auto
    # Default decision follows completed SomaPrint; excess/null rules are explicit replay
    # options. Random-pose null is diagnostic in the default policy; n_null = 0 skips it.
    rule: DecisionRule = field(default_factory=DecisionRule)
    n_null: int = 0
    # SomaPrint (None = off); in_pixel_um is the in-vivo pixel size used for the target
    # pixel size when SomaPrint is off (SomaPrintParams carries its own copy otherwise)
    somaprint: Optional[SomaPrintParams] = field(default_factory=SomaPrintParams)
    in_pixel_um: float = 1.31

    def __post_init__(self):
        validate_page_layout(self.in_page_layout, self.in_page_channels)
        validate_page_layout(self.ex_page_layout, self.ex_page_channels)
        resolve_cluster_top(self.cluster_top, 0)
        if self.backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {self.backend!r}")
        if self.select not in ("verify", "inlier") or self.refine not in ("verify", "nn"):
            raise ValueError("select must be 'verify' | 'inlier', refine 'verify' | 'nn'")
        if self.z_range is not None:
            lo, hi, step = self.z_range
            if lo < 1 or hi < lo or step < 1:
                raise ValueError(f"z_range must be (lo >= 1, hi >= lo, step >= 1), got {self.z_range}")
            object.__setattr__(self, "z_range", (int(lo), int(hi), int(step)))
        if self.scale_tol <= 0 or self.lock_scale <= 0:
            raise ValueError("scale_tol and lock_scale must be positive")
        if (self.max_hyp is not None and int(self.max_hyp) < 1) or int(self.max_hyp_reference_points) < 1:
            raise ValueError("max_hyp and max_hyp_reference_points must be >= 1")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["seg_invivo"] = self.seg_invivo.to_dict()
        d["seg_exvivo"] = self.seg_exvivo.to_dict()
        d["rule"] = self.rule.to_dict()
        d["somaprint"] = None if self.somaprint is None else self.somaprint.to_dict()
        d["z_range"] = None if self.z_range is None else list(self.z_range)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PipelineConfig":
        d = dict(d)                                    # keys absent = defaults; "somaprint": null = off
        for key, klass in (("seg_invivo", SegParams), ("seg_exvivo", SegParams), ("rule", DecisionRule)):
            if key in d:
                d[key] = klass.from_dict(d[key])
        if "somaprint" in d:
            d["somaprint"] = None if d["somaprint"] is None else SomaPrintParams.from_dict(d["somaprint"])
        if d.get("z_range") is not None:
            d["z_range"] = tuple(int(v) for v in d["z_range"])
        return cls(**d)

    def align_params(self, scale_prior: float) -> AlignParams:
        """The AlignParams of a plane whose scale prior is `scale_prior`."""
        s = float(scale_prior)
        return AlignParams(
            scale_prior=s, scale_band_abs=s * float(self.scale_tol),
            inlier_radius=float(self.inlier_radius),
            k=int(self.k), k_b=int(self.k_b), n_neighbors=int(self.n_neighbors),
            code_tol=float(self.code_tol), max_hyp=self.max_hyp,
            max_hyp_reference_points=int(self.max_hyp_reference_points),
            select=self.select, refine=self.refine, refine_max_iters=int(self.refine_max_iters),
            check_flip=bool(self.check_flip), seed=int(self.seed), backend=self.backend,
            cluster_top=self.cluster_top,
        )


# =========================================================================== #
# Inputs
# =========================================================================== #
@dataclass
class PipelineInputs:
    in_image: np.ndarray
    in_name: str
    ex_stack: Stack
    in_masks: Optional[MaskSet] = None
    ex_masks: Optional[MaskSet] = None
    in_mask_names: List[str] = field(default_factory=list)
    ex_mask_names: List[str] = field(default_factory=list)
    in_meta: Dict[str, Any] = field(default_factory=dict)


def _names_of(source) -> List[str]:
    from trufact_alignment.planes import _as_item, _is_item_tuple
    if source is None:
        return []
    many = isinstance(source, list) or (isinstance(source, tuple) and not _is_item_tuple(source))
    return [_as_item(s)[0] for s in (list(source) if many else [source]) if s is not None]


def load_inputs(in_source, ex_source, cfg: PipelineConfig, *, in_mask_source=None,
                ex_mask_source=None, log: Optional[Callable[[str], None]] = None) -> PipelineInputs:
    """Read the images (planes.load_stack / load_plane: paths, uploads, (name, bytes))
    and the optional mask files (masks_io.load_mask_source) once. Raises PipelineError
    with the reason when something cannot be read."""
    from .tiff_pages import TiffChannelError

    def input_error(role, control, flag, error):
        guidance = (f' Adjust "{control}" (CLI {flag}).'
                    if isinstance(error, TiffChannelError) else "")
        return PipelineError(f"Could not read the {role} input: {error}{guidance}")

    try:
        ex_stack = load_stack(ex_source, cfg.ex_channel, log=log,
                              page_layout=cfg.ex_page_layout, page_channels=cfg.ex_page_channels)
    except Exception as e:                             # noqa: BLE001
        raise input_error("ex-vivo", "Ex-vivo channel", "--ex-channel", e) from e
    try:
        in_meta = {}
        in_image = load_plane(in_source, cfg.in_channel, cfg.in_plane, meta=in_meta, log=log,
                              page_layout=cfg.in_page_layout, page_channels=cfg.in_page_channels)
    except Exception as e:                             # noqa: BLE001
        raise input_error("in-vivo", "In-vivo channel (for multi-channel TIF)", "--in-channel", e) from e
    if len(ex_stack) == 0:
        raise PipelineError("No planes found in the ex-vivo input.")
    in_name = _names_of(in_source)[0] if _names_of(in_source) else "in-vivo"
    try:
        in_masks = load_mask_source(in_mask_source) if in_mask_source else None
        ex_masks = (load_mask_source(ex_mask_source, n_planes=len(ex_stack),
                                     plane_names=([p.src_name for p in ex_stack.planes]
                                                  if ex_stack.kind == "images" else None))
                    if ex_mask_source else None)
    except Exception as e:                             # noqa: BLE001
        raise PipelineError(f"Could not read the mask files: {e}") from e
    return PipelineInputs(in_image=in_image, in_name=in_name, ex_stack=ex_stack,
                          in_meta=in_meta,
                          in_masks=in_masks, ex_masks=ex_masks,
                          in_mask_names=_names_of(in_mask_source), ex_mask_names=_names_of(ex_mask_source))


# =========================================================================== #
# Result
# =========================================================================== #
@dataclass
class PipelineResult:
    cfg: PipelineConfig
    inputs: PipelineInputs
    # in-vivo
    invivo: np.ndarray = None                          # (N, 2) centroids after the area filter
    in_areas: np.ndarray = None
    masks_in: np.ndarray = None
    source_in: str = ""
    in_labels: np.ndarray = field(default=None, init=False)
    # planes (dicts, one per selected plane, in stack order)
    planes: List[dict] = field(default_factory=list)
    ok: List[dict] = field(default_factory=list)       # ranked
    failed: List[dict] = field(default_factory=list)
    n_z_total: int = 0
    z_lo: int = 1
    z_hi: int = 1
    # how it ran
    plan: Optional[RunPlan] = None
    align_results: list = field(default_factory=list)  # align_planes' PlaneResults (work_share)
    seg_stats: WorkerStats = field(default_factory=WorkerStats)
    mask_counts: Dict[str, int] = field(default_factory=lambda: {k: 0 for k in MASK_SOURCE_LABEL})
    timings: Dict[str, float] = field(default_factory=dict)
    main_rss_mb: Optional[float] = None
    mem_before_align: Optional[float] = None
    cache_stats: Optional[Dict[str, Any]] = None
    notes: List[str] = field(default_factory=list)     # for the page: what happened along the way
    somaprint_failures: int = 0                        # aligned planes with status failed
    somaprint_failed_all: bool = False                 # every aligned plane has status failed
    somaprint_completed: int = 0                       # aligned planes with status done
    somaprint_no_completed: bool = False               # enabled, aligned planes exist, no done
    table: pd.DataFrame = field(default_factory=pd.DataFrame)
    export: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_selected(self) -> int:
        return len(self.planes)

    @property
    def work(self) -> Dict[str, Any]:
        return work_share(self.align_results)

    def ex_masks_volume(self) -> Optional[np.ndarray]:
        """The masks of every plane of the stack as one (Z, H, W) array -- only when every
        plane was segmented (no z-range) and all planes have one size; else None."""
        ms = [r.get("masks") for r in self.planes]
        if len(self.planes) != self.n_z_total or any(m is None for m in ms) or len({m.shape for m in ms}) != 1:
            return None
        return np.stack(ms)

    def masks_npy(self, which: str) -> Optional[bytes]:
        """Cellpose-style _seg.npy bytes: 'invivo' (2D) or 'exvivo' (the stack volume)."""
        if which == "invivo":
            return save_masks_npy(self.masks_in, self.inputs.in_name)
        vol = self.ex_masks_volume()
        return None if vol is None else save_masks_npy(vol, self.inputs.ex_stack.name)


def theta_deg(R) -> float:
    R = np.asarray(R, float)
    return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))


# =========================================================================== #
# The steps
# =========================================================================== #
def select_planes(stack: Stack, z_range) -> Tuple[list, int, int]:
    """The planes to process: all, or the (lo, hi, step) selection (1-based inclusive,
    hi clamped to the stack). Returns (planes, z_lo, z_hi)."""
    n = len(stack)
    if z_range is None:
        return list(stack.planes), 1, n
    lo, hi, step = z_range
    lo, hi = max(1, int(lo)), min(n, int(hi))
    if lo > hi:
        raise PipelineError(f"Invalid z-range: [{lo}, {hi}] (stack has {n} slices).")
    sel = [p for p in stack.planes if lo <= p.z_idx + 1 <= hi and (p.z_idx + 1 - lo) % int(step) == 0]
    if not sel:
        raise PipelineError("No planes selected after applying the z-range filter.")
    return sel, lo, hi


def _plane_record(idx, plane) -> dict:
    return {
        "index": idx + 1, "z_idx": plane.z_idx, "label": plane.label, "filename": plane.label, "source_file": plane.src_name,
        "ok": False, "seg_ok": False, "error": None, "somaprint_error": None,
        "exvivo": None, "ex_areas": None,
        "arr": plane.arr,                              # this plane's raw image (for the overlay)
    }


def segment_inputs(res: PipelineResult, selected, progress=None):
    """Step 2: the in-vivo image + every selected plane in one batch (given masks > the
    cache > Cellpose in seg_worker's process). Fills res.invivo / masks_in / source_in and
    each plane record's masks, centroids, mask_source; failures per plane."""
    cfg, inp = res.cfg, res.inputs
    cache = SegCache(cfg.cache_dir or default_root()) if cfg.use_cache else None
    res.planes = [_plane_record(i, p) for i, p in enumerate(selected)]

    imgs, params, given, names, who = [], [], [], [], []
    try:
        given_in = None
        if inp.in_masks is not None:                   # a (Z, Y, X) file for an in-vivo z-stack: its plane
            n_image_planes = inp.in_meta.get("n_output_planes")
            if (inp.in_masks.volume is not None and n_image_planes is not None
                    and len(inp.in_masks) != n_image_planes):
                raise ValueError(f"mask volume has {len(inp.in_masks)} planes, "
                                 f"the in-vivo image has {n_image_planes}")
            given_in = inp.in_masks.for_plane(
                int(inp.in_meta.get("plane_used", cfg.in_plane)) if inp.in_masks.volume is not None else 0,
                inp.in_image.shape)
    except Exception as e:                             # noqa: BLE001
        raise PipelineError(f"In-vivo masks cannot be used: {e}") from e
    imgs.append(inp.in_image); params.append(cfg.seg_invivo); given.append(given_in)
    names.append(inp.in_name); who.append(None)
    for idx, plane in enumerate(selected):
        try:
            g = (inp.ex_masks.for_plane(plane.z_idx, plane.arr.shape)
                 if inp.ex_masks is not None and inp.ex_masks.has(plane.z_idx) else None)
        except Exception as e:                         # noqa: BLE001
            res.planes[idx]["error"] = f"{type(e).__name__}: {e}"
            continue
        imgs.append(plane.arr); params.append(cfg.seg_exvivo); given.append(g)
        names.append(f"{inp.ex_stack.name} {plane.label}"); who.append(idx)

    def _on_segmented(done, total, i):
        if progress is not None:
            label = "in-vivo image" if who[i] is None else res.planes[who[i]]["label"]
            progress("segment", done, total, label)

    t0 = time.time()
    seg_res, res.seg_stats = masks_for_batch(imgs, params, given=given, cache=cache,
                                             source_names=names, progress=_on_segmented)
    res.timings["segmentation"] = time.time() - t0
    if res.seg_stats.n_items and res.seg_stats.exit_code not in (None, 0):
        res.notes.append(f"The segmentation process failed (exit code {res.seg_stats.exit_code}). "
                         f"Last lines of its log:\n{res.seg_stats.stderr_tail}")

    r0 = seg_res[0]
    if r0.error is not None:
        raise PipelineError(f"In-vivo segmentation failed: {r0.error}")
    res.masks_in, res.source_in = r0.masks, r0.source
    res.invivo, res.in_areas, res.in_labels, _ = filtered_regions(
        res.masks_in, cfg.seg_invivo.min_area, cfg.seg_invivo.max_area)

    for r, idx in zip(seg_res[1:], who[1:]):
        rec = res.planes[idx]
        try:
            if r.error is not None:
                raise RuntimeError(r.error)
            masks = r.masks
            rec["mask_source"] = r.source
            rec["masks"] = masks.astype(np.uint16 if masks.max() < 2 ** 16 else np.int32)
            exvivo, ex_areas, rec["ex_labels"], _ = filtered_regions(
                masks, cfg.seg_exvivo.min_area, cfg.seg_exvivo.max_area)
            if len(exvivo) < 4:
                raise RuntimeError(f"Only {len(exvivo)} ex-vivo cells after filter (need >= 4)")
            rec["exvivo"], rec["ex_areas"], rec["seg_ok"] = exvivo, ex_areas, True
        except Exception as e:                         # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["traceback"] = traceback.format_exc()
    res.mask_counts = {k: 0 for k in MASK_SOURCE_LABEL}
    for rec in res.planes:
        if rec.get("mask_source"):
            res.mask_counts[rec["mask_source"]] += 1
    res.cache_stats = cache.stats() if cache is not None else None

    # the segmentation process has exited: what this process and the machine hold now
    gc.collect()
    res.main_rss_mb = process_rss_mb()
    res.mem_before_align = available_memory_mb()


def search_parameters(cfg, med_in, med_ex):
    """Derive the same per-plane search for early and regular execution."""
    area_scale = float(np.sqrt(med_ex / med_in))
    return cfg.align_params(area_scale if cfg.auto_scale else float(cfg.lock_scale)), area_scale


def plane_params(res: PipelineResult) -> List[int]:
    """Step 3: the per-plane AlignParams. The scale prior is sqrt(median ex-vivo area /
    median in-vivo area) (always computed, for the report), used as the prior when
    cfg.auto_scale, else cfg.lock_scale. Returns the indices of the planes to align."""
    cfg = res.cfg
    todo = []
    med_in = float(np.median(res.in_areas))
    for idx, rec in enumerate(res.planes):
        if not rec["seg_ok"]:
            continue
        med_ex = float(np.median(rec["ex_areas"]))
        rec["params"], s_init_area = search_parameters(cfg, med_in, med_ex)
        rec.update(med_area_in=med_in, med_area_ex=med_ex, s_init_area=s_init_area)
        todo.append(idx)
    return todo


def align(res: PipelineResult, todo: List[int], progress=None, *, on_aligned=None, in_process=False,
          on_alignment_stage=None, overlap_search=False, prepared_searches=None):
    """Step 4: select_pose -> evidence (SomaPrint included) on every plane in worker
    processes; plan_run decides the worker count and the scoring backend once."""
    cfg, inp = res.cfg, res.inputs
    res.plan = plan_run(len(todo), cfg.backend, 1 if in_process else cfg.workers)

    def _on_plane_done(done, total, r):
        rec = res.planes[todo[r.index]]
        _store_alignment(res, rec, r)
        if on_aligned is not None:
            on_aligned(rec)
        if progress is not None:
            progress("align", done, total, res.planes[todo[r.index]]["label"], ok=r.ok, wall=r.wall)

    t0 = time.time()
    res.align_results = align_planes(
        res.invivo, [res.planes[i]["exvivo"] for i in todo], [res.planes[i]["params"] for i in todo],
        sp=cfg.somaprint, in_pixel_um=float(cfg.in_pixel_um),
        n_null=int(cfg.n_null), flip_width=float(inp.in_image.shape[1]), plan=res.plan,
        progress=_on_plane_done, in_process=in_process,
        **({"overlap_search": True} if overlap_search else {}),
        **({"prepared_searches": prepared_searches} if prepared_searches is not None else {}),
        **({"on_stage": lambda stage, index, sel: on_alignment_stage(stage, res.planes[todo[index]], sel)}
           if on_alignment_stage is not None else {}),
    ) if todo else []
    res.timings["alignment"] = time.time() - t0


def _store_alignment(res, rec, r):
    """Attach one completed result before notifying observing clients."""
    inp = res.inputs
    if not r.ok:
        rec["error"] = r.error or "alignment failed"
        return
    sel, ev = r.sel, r.ev
    used_flip = bool(sel.used_flip)
    rec["select"] = sel                            # full SelectResult (shortlist members)
    if ev.sp_error is not None:
        rec["somaprint_error"] = ev.sp_error
    if r.note:
        rec["backend_note"] = r.note
    rec.update(dict(
        ok=True, evidence=ev,
        final_verify=int(ev.final_verify), verify_frac=float(ev.verify_frac),
        verify_null=float(ev.null_p95), n_ex_cells=int(ev.n_ex_cells), final_inliers=int(ev.final_inliers),
        orientation=("flipped" if used_flip else "normal"),
        s_final=float(sel.final_transform.s), target_pixel_um=float(ev.target_pixel_um),
        sp_verdict=ev.sp_verdict, sp_n_final=int(ev.sp_n_final),
        R_final=np.asarray(sel.final_transform.R, float), t_final=np.asarray(sel.final_transform.t, float),
        sp_result=ev.sp_result, invivo_used=sel.invivo_used, exvivo=rec["exvivo"],
        used_flip=used_flip, invivo_original=res.invivo, in_labels=res.in_labels,
        invivo_image=inp.in_image,                 # shared ref (one copy)
        slice_image=rec["arr"],
        refine_history=list(sel.refine_history), backend_used=sel.backend_used,
        filename=rec["label"],
    ))


def rank(res: PipelineResult):
    """Step 5: decide_batch (the pure rule) on every aligned plane, then rank_order with
    the rule's method (one key shape per batch, review R1). When SomaPrint was enabled
    and completed on NO plane, the run is reported as such (res.somaprint_no_completed,
    a note, the export): the geometric results stand, every verdict is capped at
    'uncertain' by the rule, and the CLI exits 3 (review R3)."""
    ok = [r for r in res.planes if r["ok"]]
    res.failed = [r for r in res.planes if not r["ok"]]
    if ok:
        verdicts = decide_batch([r["evidence"] for r in ok], res.cfg.rule)
        for r, v in zip(ok, verdicts):
            r["verdict"] = v
            r["assessment_final"] = v.label
            r["display_assessment"] = paper.display_label(v.label, r["evidence"].sp_status)
            r["verify_thr"] = v.thr
            r["composite"] = v.composite
            r["note"] = v.note
        ok = [ok[i] for i in rank_order([r["evidence"] for r in ok], verdicts, res.cfg.rule.method)]
    res.ok = ok
    res.somaprint_completed = sum(r["evidence"].sp_status == "done" for r in ok)
    res.somaprint_failures = sum(r["evidence"].sp_status == "failed" for r in ok)
    res.somaprint_failed_all = bool(ok) and res.somaprint_failures == len(ok)
    res.somaprint_no_completed = (res.cfg.somaprint is not None and bool(ok)
                                  and res.somaprint_completed == 0)
    if res.cfg.somaprint is not None and ok:
        failed = [r for r in ok if r["evidence"].sp_status == "failed"]
        if res.somaprint_failed_all:
            res.notes.append(
                f"SomaPrint failed on every plane ({len(failed)}/{len(ok)}); first reason: "
                f"{failed[0]['evidence'].sp_error}. The alignment results below stand, but no "
                f"plane can be 'correct' without SomaPrint -- fix the cause (or disable SomaPrint) and rerun.")
        elif failed:
            res.notes.append(f"SomaPrint failed on {len(failed)} of {len(ok)} plane(s) (their verdicts are "
                             f"capped at 'uncertain'; see the note column and result.json).")
        if res.somaprint_no_completed and not res.somaprint_failed_all:
            res.notes.append(
                f"SomaPrint completed on 0/{len(ok)} aligned planes; no completed SomaPrint assessment. "
                "Alignment results are retained; see each plane's status and reason.")


def build_table(res: PipelineResult) -> pd.DataFrame:
    """The ranking table. A real z-stack shows the z index, separate plane images their
    label. final_verify counts confirmed pairs at the final transform; coarse_verify and
    runner_up_coarse_verify count them at the shortlisted transforms. Inliers likewise
    name their stage. s, theta_deg, tx and ty describe final_transform.
    tx is horizontal (column, right-positive), ty vertical (row, down-positive),
    both in ex-vivo pixels; internal transform vectors remain in row,col order.
    `z_idx` (0-based) is an internal column for the plots."""
    is_stack = res.inputs.ex_stack.kind == "stack"
    rows = []
    for rank_, r in enumerate(res.ok, 1):
        row = {"rank": rank_}
        if is_stack:
            row["z"] = r["z_idx"] + 1
        else:
            row["plane"] = r["label"]
            row["source_file"] = r.get("source_file")
        row.update(dict(
            n_ex_cells=r["n_ex_cells"], final_inliers=r["final_inliers"], orientation=r["orientation"],
            s_init=round(float(r["s_init_area"]), 4),
            s=round(float(r["s_final"]), 4),
            theta_deg=round(theta_deg(r["R_final"]), 3),
            tx=round(float(r["t_final"][1]), 1), ty=round(float(r["t_final"][0]), 1),
            assessment=r.get("assessment_final", r["sp_verdict"]),
            display_assessment=paper.display_label(r.get("assessment_final", r["sp_verdict"]),
                                                   r["evidence"].sp_status),
            sp_assessment=(r["sp_verdict"] if r["evidence"].sp_status in ("off", "done") else r["evidence"].sp_status),
            sp_status=r["evidence"].sp_status,
            sp_n_final=(r["sp_n_final"] if r["evidence"].sp_status == "done" else None),
            final_verify=r.get("final_verify", -1),
            coarse_inliers=int(r["evidence"].coarse_inliers),
            coarse_verify=int(r["evidence"].coarse_verify),
            runner_up_coarse_verify=int(r["evidence"].runner_up_coarse_verify),
            excess=(round(float(r["evidence"].excess), 2) if np.isfinite(r["evidence"].excess) else float("nan")),
            composite=(round(r["composite"], 2) if r["composite"] is not None else None),
            note=r.get("note", ""),
            z_idx=r["z_idx"],
        ))
        rows.append(row)
    return pd.DataFrame(rows)


def pair_diagnostic_tables(res: PipelineResult):
    """Per-plane summaries and per-pair residuals, in ex-vivo pixels, for CSV export.

    The full unit calibration and coordinate convention also live in each Evidence's
    JSON diagnostics. These tables do not participate in assessment or ranking.
    """
    summaries, pairs = [], []
    for rank_, row in enumerate(res.ok, 1):
        diagnostics = row["evidence"].pair_diagnostics
        if diagnostics is None:
            continue
        plane = dict(rank=rank_, plane=row["z_idx"] + 1, label=row["label"],
                     assessment=row["assessment_final"], target_pixel_um=diagnostics["target_pixel_um"])
        summaries.extend({**plane, **r} for r in summary_rows(diagnostics))
        pairs.extend({**plane, **r} for r in pair_rows(diagnostics))
    return pd.DataFrame(summaries), pd.DataFrame(pairs)


def build_export(res: PipelineResult) -> Dict[str, Any]:
    """The JSON-able record of the run (the GUI's download, the CLI's result.json)."""
    cfg, inp, ws = res.cfg, res.inputs, res.work
    return dict(
        software_version=__version__, method=paper.method_record(cfg),
        coordinates=dict(transform_order="row,col", x_axis="column (right-positive)",
                         y_axis="row (down-positive)", translation_unit="ex-vivo pixel"),
        in_vivo_file=inp.in_name,
        in_vivo_input={k: v for k, v in inp.in_meta.items() if k != "log"},
        ex_vivo_zstack_file=inp.ex_stack.name,
        ex_vivo_input=dict(kind=inp.ex_stack.kind, **{k: v for k, v in inp.ex_stack.meta.items() if k != "log"}),
        n_z_total=int(res.n_z_total),
        n_z_processed=int(res.n_selected),
        n_ok=int(len(res.ok)),
        n_failed=int(len(res.failed)),
        n_invivo_cells=int(len(res.invivo)),
        in_image_width=int(inp.in_image.shape[1]),
        mask_sources=dict(invivo=res.source_in, exvivo=dict(res.mask_counts)),
        somaprint_run=dict(enabled=cfg.somaprint is not None, n_failed=int(res.somaprint_failures),
                           failed_on_every_plane=bool(res.somaprint_failed_all),
                           n_completed=int(res.somaprint_completed),
                           no_completed_assessment=bool(res.somaprint_no_completed),
                           status_counts={st: sum(1 for r in res.ok if r["evidence"].sp_status == st)
                                          for st in ("off", "done", "stopped", "failed")}),
        z_range=dict(enabled=cfg.z_range is not None, z_lo=int(res.z_lo), z_hi=int(res.z_hi),
                     z_step=int(cfg.z_range[2]) if cfg.z_range else 1),
        config=dict(
            auto_detect_scale=bool(cfg.auto_scale),
            initial_scale_used=(None if cfg.auto_scale else float(cfg.lock_scale)),
            scale_search_tol=float(cfg.scale_tol),
            prealign=dict(
                k=int(cfg.k), k_b=int(cfg.k_b), n_neighbors=int(cfg.n_neighbors),
                code_tol=float(cfg.code_tol), max_hyp=cfg.max_hyp,
                max_hyp_reference_points=int(cfg.max_hyp_reference_points),
                select=cfg.select, refine=cfg.refine, refine_max_iters=int(cfg.refine_max_iters),
                inlier_radius=float(cfg.inlier_radius), check_flip=bool(cfg.check_flip),
                seed=int(cfg.seed),
                backend=cfg.backend, workers=int(res.plan.workers) if res.plan else 0,
                backend_resolved=res.plan.backend if res.plan else None,
                backend_reason=res.plan.reason if res.plan else None,
                worker_rss_mb=ws.get("worker_rss_mb"),
                worker_startup_s=ws.get("startup_s"),
                cluster_top=cfg.cluster_top,
            ),
            decision_rule=cfg.rule.to_dict(),
            verify_n_null=int(cfg.n_null),
            somaprint=dict(enabled=cfg.somaprint is not None,
                           **(cfg.somaprint or SomaPrintParams()).to_dict()),
            segmentation=dict(
                invivo=cfg.seg_invivo.to_dict(), exvivo=cfg.seg_exvivo.to_dict(),
                cache=dict(enabled=bool(cfg.use_cache), dir=str(cfg.cache_dir or default_root())),
                process=res.seg_stats.to_dict(),
                main_rss_mb=res.main_rss_mb,
                given_masks=dict(invivo=(inp.in_mask_names[0] if inp.in_mask_names else None),
                                 exvivo=list(inp.ex_mask_names)),
            ),
            in_channel=int(cfg.in_channel),
            ex_channel=int(cfg.ex_channel),
        ),
        pipeline_config=cfg.to_dict(),
        timings={k: float(v) for k, v in res.timings.items()},
        ranking=[
            dict(
                rank=rank_, z_idx=int(r["z_idx"] + 1), label=r["label"], source_file=r.get("source_file"),
                n_ex_cells=int(r["n_ex_cells"]), final_inliers=int(r["final_inliers"]),
                final_verify=int(r["evidence"].final_verify),
                coarse_inliers=int(r["evidence"].coarse_inliers),
                coarse_verify=int(r["evidence"].coarse_verify),
                coarse_transform=r["select"].coarse_transform.to_dict(),
                final_transform=r["select"].final_transform.to_dict(),
                orientation=r["orientation"], mask_source=r.get("mask_source"),
                med_area_in=float(r["med_area_in"]), med_area_ex=float(r["med_area_ex"]),
                s_init_area=float(r["s_init_area"]),
                sp_verdict=r["sp_verdict"],
                sp_n_final=(int(r["sp_n_final"]) if r["evidence"].sp_status == "done" else None),
                composite=r["composite"], assessment=r["assessment_final"],
                R_final=r["R_final"].tolist(), t_final=r["t_final"].tolist(), s_final=float(r["s_final"]),
                tx=float(r["t_final"][1]), ty=float(r["t_final"][0]),
                target_pixel_um=float(r["target_pixel_um"]),
                prealign=r["params"].to_dict(),
                backend_used=r.get("backend_used"), backend_note=r.get("backend_note"),
                search=paper.search_record(r["select"], r["params"]),
                display_assessment=r["display_assessment"],
                candidate_budget=r["select"].meta.get("candidate_budget"),
                candidates_scored=r["select"].meta.get("n_candidates", {}),
                candidates_clustered=r["select"].meta.get("n_clustered", {}),
                evidence=r["evidence"].to_dict(), verdict=r["verdict"].to_dict(),
                somaprint=(r["sp_result"].to_dict(include_score_matrices=False)
                           if r["sp_result"] is not None else None),
                somaprint_error=r.get("somaprint_error"),
            )
            for rank_, r in enumerate(res.ok, 1)
        ],
        failed=[dict(z_idx=int(fr["z_idx"] + 1), label=fr["label"], source_file=fr.get("source_file"), mask_source=fr.get("mask_source"),
                     error=fr["error"]) for fr in res.failed],
    )


# =========================================================================== #
# The run
# =========================================================================== #
def run_pipeline(inputs: PipelineInputs, cfg: PipelineConfig, progress=None, *, on_segmented=None,
                 on_aligned=None, in_process=False, on_alignment_stage=None, overlap_search=False,
                 prepared_searches=None) -> PipelineResult:
    """Steps 1-6 on loaded inputs. Raises PipelineError when the run cannot continue.

    Optional on_segmented(result) observes masks/centroids after segmentation and before
    alignment. Treat the result as read-only; returning continues the run automatically.
    No GUI dependency is introduced, and callers without a callback behave as before.
    on_aligned(record) observes each completed alignment, including failures.
    on_alignment_stage(stage, record, selection) is a read-only observer for
    in_process=True: alignment, alignment_ready (selection available), somaprint.
    Preview events are not completed records and must not enter ranking/export.
    in_process=True runs alignment sequentially in the caller, for clients already
    isolating the run in a cancellable worker. With overlap_search, independent
    transforms may be prepared ahead while callbacks, ranking and SomaPrint
    retain input order. A same-run SearchAhead may supply completed searches
    for byte-identical geometry. Default pool behavior is unchanged.
    """
    if on_alignment_stage is not None and not in_process:
        raise ValueError("on_alignment_stage requires in_process=True.")
    t_start = time.time()
    res = PipelineResult(cfg=cfg, inputs=inputs)
    res.n_z_total = len(inputs.ex_stack)
    if cfg.somaprint is not None:                      # before any work: a missing dependency is
        try:                                           # a user error, not a per-plane failure (R3)
            from somaprint import run_somaprint        # noqa: F401
        except Exception as e:                         # noqa: BLE001
            raise PipelineError(f"SomaPrint is enabled but cannot be imported ({type(e).__name__}: {e}). "
                                "Install its dependencies (python -m trufact_alignment.doctor lists them) "
                                "or disable SomaPrint.") from e
    selected, res.z_lo, res.z_hi = select_planes(inputs.ex_stack, cfg.z_range)
    if cfg.z_range is not None:
        res.notes.append(f"Z-range restricted: [{res.z_lo}, {res.z_hi}] step {cfg.z_range[2]} -> "
                         f"{len(selected)} slice(s) out of {res.n_z_total} total.")
    segment_inputs(res, selected, progress)
    if on_segmented is not None:
        on_segmented(res)
    if len(res.invivo) < 4:
        raise PipelineError(f"Only {len(res.invivo)} in-vivo cells detected -- cannot run alignment. "
                            "Adjust min/max area filters or the in-vivo channel.")
    todo = plane_params(res)
    align(res, todo, progress, on_aligned=on_aligned, in_process=in_process,
          on_alignment_stage=on_alignment_stage, overlap_search=overlap_search,
          **({"prepared_searches": prepared_searches} if prepared_searches is not None else {}))
    rank(res)
    res.timings["total"] = time.time() - t_start
    res.table = build_table(res)
    res.export = build_export(res)
    return res


def run_from_sources(in_source, ex_source, cfg: PipelineConfig, *, in_mask_source=None,
                     ex_mask_source=None, progress=None, log=None, on_segmented=None) -> PipelineResult:
    """load_inputs + run_pipeline in one call (scripts)."""
    return run_pipeline(load_inputs(in_source, ex_source, cfg, in_mask_source=in_mask_source,
                                    ex_mask_source=ex_mask_source, log=log), cfg, progress,
                        on_segmented=on_segmented)


def runtime_summary(res: PipelineResult) -> Dict[str, str]:
    """The Runtime lines as plain text (the GUI shows them as captions, the CLI prints
    them): 'work' (where the alignment work went, workers, backend) and 'masks' (where the
    masks came from, the Cellpose process, memory, cache)."""
    ws, plan, ss = res.work, res.plan, res.seg_stats
    n_fallback = sum(1 for r in res.planes if r.get("backend_note"))
    work = ""
    if ws["total"] > 0 and plan is not None:
        pre = 100.0 * ws["prealign"] / ws["total"]
        sc = 100.0 * ws["score"] / ws["total"]
        work = (f"Work share: pre-alignment {pre:.0f}% (candidate scoring {sc:.0f}%) · "
                f"SomaPrint {100.0 - pre:.0f}% · {plan.workers} worker process(es)"
                + (f" (~{ws['worker_rss_mb'] / 1024:.2f} GB each)" if ws.get("worker_rss_mb") else "")
                + f" · scoring backend {plan.caption}"
                + (f" · worker start-up ~{ws['startup_s']:.1f} s" if ws.get("startup_s") is not None else "")
                + (f" · CPU fallback on {n_fallback} plane(s)" if n_fallback else ""))
    cs = res.cache_stats
    masks = (
        f"Masks: in-vivo from {MASK_SOURCE_LABEL[res.source_in]} · ex-vivo "
        + (", ".join(f"{res.mask_counts[k]} from {MASK_SOURCE_LABEL[k]}"
                     for k in ("cellpose", "cache", "masks") if res.mask_counts[k]) or "none")
        + (f" · Cellpose process: {ss.n_items} image(s) in {ss.seconds:.1f} s"
           f" (start-up {(ss.import_s or 0) + (ss.model_load_s or 0):.1f} s"
           + (f", peak {ss.peak_rss_mb / 1024:.1f} GB" if ss.peak_rss_mb else "")
           + f", exit code {ss.exit_code})" if ss.n_items else " · no Cellpose process needed")
        + (f" · this process {res.main_rss_mb / 1024:.1f} GB" if res.main_rss_mb else "")
        + (f" · {res.mem_before_align / 1024:.1f} GB free before alignment" if res.mem_before_align else "")
        + (f" · cache now {cs['n_files']} file(s), {cs['bytes'] / 2 ** 20:.1f} MB" if cs else "")
    )
    return dict(work=work, masks=masks)
