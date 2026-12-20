"""Versioned desktop result export; no Qt or computation dependencies."""
from copy import deepcopy
from .version import VERSION
from .result_labels import display_assessment, result_reason, RANKING_POLICY
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import tempfile

CSV_FIELDS = (
    "rank", "ranking_status", "run_status", "plane", "label", "source", "execution_status", "assessment",
    "sp_status", "sp_n_final", "final_verify", "scale", "theta", "tx", "ty",
    "flip", "final_inliers", "coarse_verify", "coarse_inliers", "n_ex",
    "backend", "error", "sp_reason", "assessment_note",
    "display_assessment", "display_reason",
)


PAIR_FIELDS = (
    "pair_type", "candidate_iteration", "pair",
    *(f"{role}_{field}" for role in ("invivo", "exvivo")
      for field in ("source", "plane", "cell_id", "mask_file", "mask_plane", "mask_label",
                    "roi_label", "x_px", "y_px")),
    "score", "posterior", "LR", "pvalue",
)


def cell_pair_rows(record, *, candidate=False):
    """One row per displayed identity, preserving its original pair number after sorting."""
    if not candidate and record.get("sp_status") != "done":
        return
    if candidate and record.get("sp_status") == "done":
        return
    soma = record.get("soma") or {}
    prefix = "candidate_" if candidate else ""
    pairs = zip(*(soma.get(prefix + field, []) for field in ("id1", "id2", "pairs")), strict=True)
    for number, (a, b, stats) in enumerate(pairs, 1):
        native_ex = soma.get("xy_ex", [])
        coordinates = {}
        if b < len(native_ex):
            coordinates["exvivo_x_px"], coordinates["exvivo_y_px"] = native_ex[b]
        yield dict({**record.get("pair_inputs", {}), **coordinates, **stats}, pair=number,
                   pair_type="candidate" if candidate else "final",
                   candidate_iteration=soma.get("candidate_iteration") if candidate else None,
                   invivo_cell_id=a + 1, exvivo_cell_id=b + 1)


def report_pair_rows(payload):
    invivo = payload["inputs"]["invivo"]["selected_planes"][0]
    for record in payload["planes"]:
        for row in cell_pair_rows(record):
            # Old reports lack original labels and native in-vivo coordinates.
            yield dict({"invivo_plane": invivo["plane"], "invivo_source": invivo.get("source"),
                        "exvivo_plane": record["plane"], "exvivo_source": record.get("source")}, **row)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def json_values(value):
    if isinstance(value, dict):
        return {k: json_values(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_values(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def input_metadata(loaded, planes):
    return dict(files=[str(p) for p in loaded.sources], kind=loaded.stack.kind,
        requested_channel=loaded.requested_channel, total_planes=len(loaded.stack),
        reader_metadata=deepcopy({k: v for k, v in loaded.stack.meta.items() if k != "log"}),
        selected_planes=[dict(plane=p, label=loaded.stack[p - 1].label,
            source=str(loaded.plane_path(p - 1)), channel_used=loaded.plane_channel(p - 1),
            shape=list(loaded.stack[p - 1].arr.shape)) for p in planes])


def incomplete_plane(plane, result):
    """A task ended without a result; this is not a failed matching result."""
    cancelled = bool(result.get("cancelled"))
    return dict(plane=plane, ok=None,
        execution_status="cancelled" if cancelled else "not_completed",
        error=result.get("error") or ("Stopped before a result was received."
              if cancelled else "No result was received before the task ended."))


def freeze_export(snapshot, records, ranks, result):
    """Copy only exportable data, never live widgets, image arrays or masks."""
    inputs = dict(invivo=input_metadata(snapshot["invivo"], [snapshot["in_plane"]]),
                  exvivo=input_metadata(snapshot["exvivo"], snapshot["planes"]))
    rows = []
    for meta in inputs["exvivo"]["selected_planes"]:
        plane = meta["plane"]
        record = records.get(plane)
        if record is None:
            row = incomplete_plane(plane, result)
        else:
            row = deepcopy(record)
            row["execution_status"] = "completed" if record["ok"] else "failed"
        row.update(source=meta["source"], label=meta["label"], rank=ranks.get(plane))
        if row.get("sp_status") != "done":
            row["sp_n_final"] = None
        row["display_assessment"] = display_assessment(row)
        row["display_reason"] = result_reason(row)
        rows.append(row)
    counts = {state: sum(r["execution_status"] == state for r in rows)
              for state in ("completed", "failed", "cancelled", "not_completed")}
    state = ("stopped" if result.get("cancelled") else "failed" if result.get("error")
             else "completed_with_failures" if counts["failed"] else
             "completed_with_warnings" if result.get("sp_enabled") and
             result.get("sp_completed", 0) < counts["completed"] else "completed")
    ranking_status = ("not_available" if not ranks else
                      "provisional" if result.get("cancelled") or result.get("error") else "complete")
    for row in rows:
        row.update(run_status=state, ranking_status=ranking_status)
    masks = []
    for (role, plane), rec in snapshot["mask_records"].items():
        masks.append(dict(role=role, plane=plane, source=rec.get("source"),
            description=rec.get("summary"), cells=rec.get("count"),
            model_identity=rec["signature"][2] if rec.get("signature") is not None else None,
            mask_file=rec.get("mask_file"), mask_sha256=rec.get("mask_sha256"),
            mask_plane=rec.get("mask_plane")))
    return json_values(dict(
        schema="trufact-desktop-results", schema_version=1,
        software_version=VERSION, method=deepcopy(snapshot.get("method")),
        started_at=snapshot["started_at"], finished_at=timestamp(),
        run_status=state, counts=counts, completion=deepcopy(result),
        ranking_complete=ranking_status == "complete", ranking_status=ranking_status,
        ranking_policy=RANKING_POLICY,
        coordinates=dict(plane_index_base=1, channel_index_base=0,
            transform_order="row,col", translation_unit="ex-vivo pixel",
            tx="horizontal (column, right-positive)", ty="vertical (row, down-positive)",
            theta_unit="degree", mirror="when flip=true: column = in_image_width - 1 - column; before scale/R/t",
            pair_ids="0-based indices into soma.xy_in / soma.xy_ex, not mask labels",
            pair_coordinates="x,y in ex-vivo pixels; xy_in already transformed",
            pair_statistics="soma.pairs[i] describes soma.id1[i], soma.id2[i]"),
        inputs=inputs, pixel_size_um=deepcopy(snapshot.get("pixel_size_um", {})),
        starting_scale_source=snapshot.get("starting_scale_source"),
        submitted_config=deepcopy(snapshot["config"]),
        pipeline_config=deepcopy(snapshot.get("pipeline_config")),
        external_python=snapshot["python"], masks=masks, planes=rows))


def export_path(folder, name):
    folder = Path(folder).expanduser()
    if not folder.is_absolute():
        raise ValueError("Choose an absolute export folder.")
    if (not name.strip() or name in (".", "..") or name.endswith((".", " "))
            or re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
            or name.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL",
                *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}):
        raise ValueError("Enter a valid result name without a path.")
    return folder / name


def report_targets(folder, name, formats):
    base = export_path(folder, name)
    if not formats or any(f not in ("csv", "json", "pairs") for f in formats):
        raise ValueError("Select at least one report.")
    return {base.with_name(base.name + ("_cell_pairs.csv" if f == "pairs" else "." + f)): f
            for f in formats}


def targets(folder, name, formats):
    """Path-only compatibility API for the original plane CSV and JSON reports."""
    if "pairs" in formats:
        raise ValueError("Use report_targets to retain the cell-pair CSV format.")
    return list(report_targets(folder, name, formats))


class ExportError(OSError):
    def __init__(self, cause, written):
        self.written = written
        message = str(cause)
        if written:
            message += "\nAlready saved:\n" + "\n".join(map(str, written))
        super().__init__(message)


def write_export(payload, paths, *, overwrite=False, pair_rows=None):
    """Prepare complete files before replacing targets; report any partial batch."""
    formats = paths if isinstance(paths, dict) else {path: path.suffix[1:] for path in paths}
    staged, written = [], []
    try:
        for path in paths:
            if path.exists() and not overwrite:
                raise FileExistsError(f"File already exists: {path}")
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, temp = tempfile.mkstemp(prefix=".trufact-export-", suffix=".tmp", dir=path.parent)
            staged.append((Path(temp), path))
            with os.fdopen(fd, "w", encoding="utf-8-sig" if path.suffix == ".csv" else "utf-8", newline="") as stream:
                if formats[path] == "pairs":
                    writer = csv.DictWriter(stream, fieldnames=PAIR_FIELDS, extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(report_pair_rows(payload) if pair_rows is None else pair_rows)
                elif path.suffix == ".csv":
                    writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(payload["planes"])
                else:
                    json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
                    stream.write("\n")
        for temp, path in staged:
            if path.exists() and not overwrite:
                raise FileExistsError(f"File already exists: {path}")
            os.replace(temp, path)
            written.append(path)
    except Exception as exc:
        raise ExportError(exc, written) from exc
    finally:
        for temp, _ in staged:
            temp.unlink(missing_ok=True)
    return written
