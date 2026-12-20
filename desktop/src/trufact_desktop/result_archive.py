"""Portable review archives: JSON and numeric NPY only, never executable pickle."""
from collections.abc import Mapping
import json
import os
from pathlib import Path
import tempfile
import zipfile
import numpy as np
from .export_data import json_values, timestamp

SCHEMA = "trufact-review"
VERSION = 1


class SnapshotArrays(Mapping):
    """Read native pixels one plane at a time; the frozen inputs own their storage."""
    def __init__(self, entries):
        self.entries = entries

    def __getitem__(self, key):
        entry = self.entries[key]
        if isinstance(entry, tuple):
            loaded, index = entry
            return loaded.original_plane(index)
        return entry

    def __iter__(self):
        return iter(self.entries)

    def __len__(self):
        return len(self.entries)


def capture_archive(controller, selected_plane=None, tab=1):
    snapshot, payload = controller.result_snapshot, controller.export_payload
    if snapshot is None or payload is None:
        raise ValueError("Run an analysis before saving results.")
    manifest = dict(schema=SCHEMA, version=VERSION, saved_at=timestamp(),
                    report=payload, selected_plane=selected_plane, tab=tab, images=[])
    arrays = {}
    for role, planes in (("invivo", [snapshot["in_plane"]]), ("exvivo", snapshot["planes"])):
        loaded = snapshot[role]
        for plane in planes:
            source = loaded.stack[plane - 1]
            key = f"images/{role}-{plane}.npy"
            arrays[key] = (loaded, plane - 1)
            mask = snapshot["mask_records"].get((role, plane))
            mask_key = f"masks/{role}-{plane}.npy" if mask is not None else None
            if mask is not None:
                arrays[mask_key] = mask["masks"]
            seg = snapshot["config"]["seg_" + role]
            manifest["images"].append(dict(role=role, plane=plane, array=key, mask=mask_key,
                source=str(loaded.plane_path(plane - 1)), label=source.label,
                channel=loaded.plane_channel(plane - 1), display=source.display,
                area_range=[seg["min_area"], seg["max_area"]]))
    # Arrays belong to the immutable analyzed snapshot, not current inputs/controls.
    return json_values(manifest), SnapshotArrays(arrays)


def write_archive(path, manifest, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".trufact-review-", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, allow_nan=False))
            for key, value in arrays.items():
                with archive.open(key, "w", force_zip64=True) as stream:
                    np.save(stream, value, allow_pickle=False)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def read_archive(path):
    """Read only named members in memory; never extract archive paths to disk."""
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if manifest.get("schema") != SCHEMA or manifest.get("version") != VERSION:
            raise ValueError("Unsupported saved-result format. Open a .trufact file saved by a compatible version.")
        report = manifest["report"]
        if report.get("schema") != "trufact-desktop-results" or report.get("schema_version") != 1:
            raise ValueError("Unsupported report version in saved results.")
        rows = report["planes"]
        planes = [row["plane"] for row in rows]
        if not planes or len(set(planes)) != len(planes) or any(type(p) is not int or p < 1 for p in planes):
            raise ValueError("Invalid plane list in saved results.")
        arrays, identities = {}, set()
        for item in manifest["images"]:
            role, plane = item["role"], item["plane"]
            identity = (role, plane)
            if role not in ("invivo", "exvivo") or type(plane) is not int or plane < 1 or identity in identities:
                raise ValueError("Invalid image list in saved results.")
            identities.add(identity)
            for field, prefix in (("array", "images"), ("mask", "masks")):
                key = item[field]
                if key is None and field == "mask":
                    continue
                if key != f"{prefix}/{role}-{plane}.npy":
                    raise ValueError("Invalid image reference in saved results.")
                with archive.open(key) as stream:
                    arr = np.load(stream, allow_pickle=False)
                if arr.ndim != 2 or not arr.size or arr.dtype.kind not in "uifb":
                    raise ValueError("Saved images must be nonempty numeric 2D arrays.")
                if field == "mask" and (arr.shape != arrays[item["array"]].shape or arr.dtype.kind not in "uib" or np.any(arr < 0)):
                    raise ValueError("Saved mask does not match its image.")
                arrays[key] = arr
        invivo = report["inputs"]["invivo"]["selected_planes"]
        expected = {("invivo", invivo[0]["plane"]), *(("exvivo", p) for p in planes)}
        if len(invivo) != 1 or identities != expected:
            raise ValueError("Saved results are missing analyzed image planes.")
        for row in rows:
            if not row.get("ok"):
                continue
            for key, shape in (("R", (2, 2)), ("t", (2,))):
                arr = np.asarray(row[key], dtype=float)
                if arr.shape != shape or not np.all(np.isfinite(arr)):
                    raise ValueError("Invalid saved transform.")
            for key in ("scale", "theta", "tx", "ty"):
                if not np.isfinite(float(row[key])):
                    raise ValueError("Invalid saved transform.")
            soma = row.get("soma") or {}
            # Final pairs of a completed run; candidate pairs of an unfinished one (newer archives).
            done = row.get("sp_status") == "done"
            prefix = "" if done else "candidate_"
            if done or prefix + "id1" in soma:
                for xy_key, id_key in (("xy_in", prefix + "id1"), ("xy_ex", prefix + "id2")):
                    xy = np.asarray(soma[xy_key], float).reshape(-1, 2)
                    ids = np.asarray(soma[id_key])
                    if ids.size and (ids.dtype.kind not in "ui" or ids.min() < 0 or ids.max() >= len(xy)):
                        raise ValueError("Invalid saved cell-pair indices.")
                if not len(soma[prefix + "id1"]) == len(soma[prefix + "id2"]) == len(soma[prefix + "pairs"]):
                    raise ValueError("Invalid saved cell pairs.")
    return manifest, arrays
