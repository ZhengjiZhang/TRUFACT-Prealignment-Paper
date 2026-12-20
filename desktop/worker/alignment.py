"""Desktop transport adapter; registration remains the shared pipeline."""
import json
from dataclasses import replace
import math
from pathlib import Path
import sys
import traceback


def json_values(value):
    """JSON null represents missing/non-finite statistics, never a measured zero."""
    if isinstance(value, dict):
        return {key: json_values(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_values(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value



def score_distribution(record):
    """Numerical equivalent of somaprint.visualization.plot_score_distribution.

    Transport only the last iteration's 40 bins and 400-point curves. No matrices,
    fitting or Matplotlib rendering is needed in the GUI process.
    """
    import numpy as np
    from scipy.stats import norm
    if record is None or record.per_pair_table is None or record.per_pair_table.empty:
        return None
    best = record.per_pair_table["score"].to_numpy()
    best = best[np.isfinite(best)]
    if not len(best):
        return None
    bins = np.linspace(0, float(best.max()) + 5.0, 41)
    density, _ = np.histogram(best, bins=bins, density=True)
    x = np.linspace(0, bins[-1], 400)
    valid = bool(record.statistics_ok)
    h0, gmm = [], []
    if valid and np.isfinite(record.null_mu) and np.isfinite(record.null_sigma) and record.null_sigma > 0:
        h0 = norm.pdf(x, record.null_mu, record.null_sigma).tolist()
    if valid and record.gmm_fit is not None:
        g = record.gmm_fit
        gmm = (g["p1"] * norm.pdf(x, g["mu1"], g["sigma1"])
               + g["p2"] * norm.pdf(x, g["mu2"], g["sigma2"])).tolist()
    return json_values(dict(iteration=int(record.iter), n_matched=int(record.n_matched) if valid else None,
        bins=bins.tolist(), density=density.tolist(), x=x.tolist(), h0=h0, gmm=gmm,
        cutoff=float(record.cutoff) if valid and np.isfinite(record.cutoff) and record.cutoff > 0 else None,
        statistics_ok=valid, reason=record.reason,
        null_mu=float(record.null_mu) if h0 else None,
        null_sigma=float(record.null_sigma) if h0 else None,
        gmm_fit={k: float(v) for k, v in record.gmm_fit.items()} if gmm else None))


def soma_payload(rec):
    import numpy as np
    ev = rec["evidence"]
    sp = ev.sp_result
    result = dict(iterations=[], id1=[], id2=[], pairs=[],
                  candidate_id1=[], candidate_id2=[], candidate_pairs=[], candidate_iteration=None,
                  xy_in=[], xy_ex=[], score_distribution=None, converged=False, converged_at=-1)
    # Cell positions exist for every aligned plane, with or without SomaPrint pairs,
    # so the cell map can always be shown. xy_in is already transformed.
    A = rec["invivo_used"]
    X = (rec["s_final"] * (rec["R_final"] @ A.T)).T + rec["t_final"]
    result["xy_in"] = np.asarray(X)[:, ::-1].tolist()
    result["xy_ex"] = np.asarray(rec["exvivo"])[:, ::-1].tolist()
    if sp is None:
        return result
    result.update(converged=bool(sp.converged), converged_at=int(sp.converged_at_iter))
    for it in sp.iterations:
        valid = bool(it.statistics_ok)
        result["iterations"].append(dict(iter=int(it.iter), count=int(it.n_matched) if valid else None,
            cutoff=float(it.cutoff) if valid else None, mean_score=float(it.mean_accepted_score) if valid else None,
            null_mean=float(it.null_mu) if valid else None, null_sigma=float(it.null_sigma) if valid else None,
            statistics_ok=valid, event=it.event, reason=it.reason))
    result["score_distribution"] = score_distribution(sp.last_iteration())
    def pair_stats(table, id1, id2):
        stats = {}
        if table is not None:
            for row in table.to_dict("records"):
                stats[int(row["id1"]), int(row["id2"])] = row
        return [{key: float(stats[a, b][key]) if key in stats.get((a, b), {}) else None
                 for key in ("score", "posterior", "LR", "pvalue")} for a, b in zip(id1, id2)]
    if ev.sp_status != "done":
        # A run that did not finish has no final pairs. The pairs accepted in its last
        # valid iteration are sent under separate keys: they are shown for review and
        # never counted as final pairs.
        valid = [it for it in sp.iterations if it.statistics_ok and len(it.id_accepted_1)]
        if valid:
            it = valid[-1]
            result["candidate_id1"] = np.asarray(it.id_accepted_1, dtype=int).tolist()
            result["candidate_id2"] = np.asarray(it.id_accepted_2, dtype=int).tolist()
            result["candidate_pairs"] = pair_stats(it.per_pair_table, result["candidate_id1"],
                                                   result["candidate_id2"])
            result["candidate_iteration"] = int(it.iter)
        return json_values(result)
    # IDs index filtered centroid arrays, not original Cellpose mask labels.
    result["id1"] = np.asarray(sp.final_id1, dtype=int).tolist()
    result["id2"] = np.asarray(sp.final_id2, dtype=int).tolist()
    result["pairs"] = pair_stats(sp.final_stats_table, result["id1"], result["id2"])
    return json_values(result)


def _await_job(stream):
    """Listen for the final job. An optional serial task can use idle CPU time
    for individual searches as new stack masks arrive. Missing, corrupt or
    short-lived files are harmless. No result is emitted before validation.
    """
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    from trufact_alignment.align_planes import SearchAhead, available_memory_mb
    from trufact_alignment.pipeline import PipelineConfig, search_parameters
    from trufact_alignment.segmentation import filtered_regions

    searches = SearchAhead()
    source = None

    def prepare(item):
        nonlocal source
        try:
            cfg = PipelineConfig.from_dict(item["config"])
            invivo = item["role"] == "invivo"
            if not invivo and source is None:
                return
            with np.load(item["path"], allow_pickle=False) as z:
                masks = z["masks"]
            seg = cfg.seg_invivo if invivo else cfg.seg_exvivo
            pts, areas, _, _ = filtered_regions(masks, seg.min_area, seg.max_area)
            if len(pts) < 4:
                return
            median = float(np.median(areas))
            if invivo:
                source = pts, median, float(masks.shape[1])
                return
            A, med_in, width = source
            params, _ = search_parameters(cfg, med_in, median)
            # Leave at least 512 MiB free even before accounting for the
            # triangle filters. A large job can wait for the normal run.
            source_pairs = len(A) * params.k * (params.k - 1) // 2 * params.n_neighbors
            target_triangles = len(pts) * params.k_b * (params.k_b - 1) // 2
            budget = 512 + (224 * source_pairs + 128 * target_triangles) / 2**20
            if (available_memory_mb() or 0) < budget or cfg.backend == "numba":
                return
            from numba import cuda, set_num_threads
            if not cuda.is_available() or cuda.current_context().get_memory_info()[0] < 4 * 1024**3:
                return
            set_num_threads(1)
            searches.prepare(A, pts, params, width)
        except Exception:
            # Do not change the backend or the normal per-plane failure path.
            return

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = []
        for line in stream:
            message = json.loads(line)
            if isinstance(message, str):
                for future in pending:
                    future.cancel()
                return message, searches
            pending = [future for future in pending if not future.done()]
            if len(pending) < 3:
                pending.append(pool.submit(prepare, message))
    return None, None


def main(job_path):
    import numpy as np
    from trufact_alignment.paper import method_record, search_record
    from trufact_alignment.pipeline import PipelineConfig, PipelineInputs, run_pipeline, theta_deg
    from trufact_alignment.planes import Plane, Stack
    from trufact_alignment.masks_io import MaskSet
    from trufact_alignment.decision import decide, decide_batch, rank_order

    ahead = None
    if job_path == "-":
        job_path, ahead = _await_job(sys.stdin.buffer)
        if job_path is None:
            return 0
    folder = Path(job_path)
    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    cfg = PipelineConfig.from_dict(job["config"])
    def arr(name):
        return np.load(folder / name, mmap_mode="r", allow_pickle=False)
    planes = [Plane(p["plane"] - 1, p["label"], arr(f"ex_{i}.npy"), p["source"])
              for i, p in enumerate(job["planes"])]
    inp = PipelineInputs(arr("in.npy"), job["in_name"],
        Stack(planes, job["kind"], job["ex_name"]),
        in_masks=MaskSet(planes={0: arr("in_mask.npy")}),
        ex_masks=MaskSet(planes={p.z_idx: arr(f"mask_{i}.npy") for i, p in enumerate(planes)}),
        in_meta=job["in_meta"])
    def emit(**event):
        print(json.dumps(json_values(event), allow_nan=False), flush=True)
    def stage_changed(stage, rec, selection):
        event = dict(event="stage", stage=stage, plane=rec["z_idx"] + 1, label=rec["label"])
        if selection is not None:
            pose = selection.final_transform
            event["preview"] = dict(plane=rec["z_idx"] + 1, ok=True, preview=True,
                scale=float(pose.s), scale_prior=float(rec["params"].scale_prior),
                R=pose.R.tolist(), t=pose.t.tolist(), theta=theta_deg(pose.R),
                tx=float(pose.t[1]), ty=float(pose.t[0]), flip=bool(selection.used_flip),
                final_verify=int(selection.final_verify), final_inliers=int(selection.final_inliers),
                coarse_verify=int(selection.coarse_verify), coarse_inliers=int(selection.coarse_inliers),
                backend=selection.backend_used, sp_status="pending" if cfg.somaprint else "off",
                assessment="—", sp_n_final=None)
        emit(**event)

    observed = {}
    def completed(rec):
        payload = dict(plane=rec["z_idx"] + 1, label=rec["label"], ok=rec["ok"],
                       error=rec.get("error"))
        if rec.get("params") is not None:
            payload["scale_prior"] = float(rec["params"].scale_prior)
        if rec["ok"]:
            ev = rec["evidence"]
            payload.update(search=search_record(rec["select"], rec["params"]),
                coarse_transform=rec["select"].coarse_transform.to_dict(),
                final_transform=rec["select"].final_transform.to_dict(),
                scale=rec["s_final"], R=rec["R_final"].tolist(),
                t=rec["t_final"].tolist(), theta=theta_deg(rec["R_final"]),
                tx=float(rec["t_final"][1]), ty=float(rec["t_final"][0]),
                flip=rec["used_flip"], coarse_inliers=int(ev.coarse_inliers),
                coarse_verify=int(ev.coarse_verify), final_inliers=int(ev.final_inliers),
                final_verify=int(ev.final_verify), backend=rec["backend_used"],
                backend_note=rec.get("backend_note", ""), target_pixel_um=float(ev.target_pixel_um),
                n_ex=int(ev.n_ex_cells))
            verdict = decide(ev, cfg.rule)
            payload.update(sp_status=ev.sp_status, assessment=verdict.label,
                assessment_note=verdict.note, sp_reason=ev.sp_error or ev.sp_abort,
                sp_n_final=int(ev.sp_n_final) if ev.sp_status == "done" else None,
                soma=soma_payload(rec))
            soma = payload["soma"]
            prefix = "" if ev.sp_status == "done" else "candidate_"
            for a, b, pair in zip(soma[prefix + "id1"], soma[prefix + "id2"], soma[prefix + "pairs"], strict=True):
                for role, cell, labels, points in (
                    ("invivo", a, rec["in_labels"], rec["invivo_original"]),
                    ("exvivo", b, rec["ex_labels"], rec["exvivo"]),
                ):
                    y, x = points[cell]
                    pair[f"{role}_mask_label"] = int(labels[cell])
                    pair[f"{role}_x_px"] = float(x)
                    pair[f"{role}_y_px"] = float(y)
        observed[payload["plane"]] = rec
        emit(event="plane", result=payload)
        if cfg.somaprint is not None:
            aligned = [r for _, r in sorted(observed.items()) if r["ok"]]
            evs = [r["evidence"] for r in aligned]
            order = rank_order(evs, decide_batch(evs, cfg.rule), cfg.rule.method)
            emit(event="ranking", planes=[aligned[i]["z_idx"] + 1 for i in order])
    def segmented(res):
        # Missing masks are rejected by the caller; this stage only extracts centroids.
        for rec in res.planes:
            if not rec["seg_ok"]:
                completed(rec)
        emit(event="prepared", n_in=len(res.invivo), pipeline_config=cfg.to_dict(), method=method_record(cfg))
    def progress(phase, done, total, label, **info):
        if phase == "align":
            emit(event="progress", done=done, total=total, label=label)
    emit(event="source", path=__file__)
    # The GUI already selected image planes before transport. Keep the full
    # original-input config in the prepared/export record, but do not select twice.
    res = run_pipeline(inp, replace(cfg, z_range=None), progress=progress, on_segmented=segmented,
                       on_aligned=completed, in_process=True, on_alignment_stage=stage_changed,
                       overlap_search=True, prepared_searches=ahead)
    emit(event="done", completed=len(res.ok), failed=len(res.failed),
         timings=res.timings, backend=res.plan.backend, reason=res.plan.reason,
         sp_enabled=cfg.somaprint is not None, sp_completed=res.somaprint_completed,
         sp_no_completed=res.somaprint_no_completed,
         sp_status_counts={status: sum(r["evidence"].sp_status == status for r in res.ok)
                           for status in ("done", "stopped", "failed", "off")},
         ranking=[r["z_idx"] + 1 for r in res.ok] if cfg.somaprint is not None else [])


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1]))
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, ImportError):
            error += " Select a Python environment with the TRU-FACT core dependencies installed (for example prealign)."
        print(json.dumps(dict(event="error", error=error)), flush=True)
        traceback.print_exc()
        raise SystemExit(1)
