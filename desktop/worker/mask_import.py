"""Read supplied masks with the shared loader in the external Python process."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from trufact_alignment.masks_io import load_mask_source, rasterize_rois


def read_sources(paths):
    sources = {}
    for name in paths:
        path = Path(name).resolve()
        key = str(path)
        if key not in sources:
            data = path.read_bytes()
            sources[key] = (load_mask_source((path.name, data)),
                            hashlib.sha256(data).hexdigest())
    return sources


def roi_labels(masks, index):
    if index not in masks.rois:
        return {}
    return {"roi_labels": {str(i): roi.name for i, roi in enumerate(masks.rois[index], 1)}}


def explicit_job(folder, job):
    """Catalog and explicitly assigned masks share the maintained file readers."""
    sources = read_sources(job["paths"])
    if job["mode"] == "catalog":
        entries = []
        for path, (masks, digest) in sources.items():
            if masks.volume is not None and len(masks) != len(job["shapes"]):
                raise ValueError(f"{Path(path).name}: mask volume has {len(masks)} planes; "
                                 f"the input has {len(job['shapes'])}.")
            for index in masks.indices:
                shape = (list(masks.volume[index].shape) if masks.volume is not None else
                         list(masks.planes[index].shape) if index in masks.planes else None)
                entries.append(dict(path=path, mask_plane=index + 1, shape=shape,
                                    sha256=digest, volume=masks.volume is not None))
        return dict(entries=entries, records=[])
    records, targets, used = [], set(), set()
    for item in job["assignments"]:
        plane, source_plane = int(item["plane"]), int(item["mask_plane"])
        path = str(Path(item["path"]).resolve())
        if plane in targets or (path, source_plane) in used:
            raise ValueError("Each image plane and each source mask can be assigned only once.")
        if not 1 <= plane <= len(job["shapes"]):
            raise ValueError(f"Invalid target plane {plane}.")
        targets.add(plane)
        used.add((path, source_plane))
        masks, digest = sources[path]
        if digest != item["sha256"]:
            raise ValueError(f"{Path(path).name}: file changed since it was added. Add the file again.")
        index = source_plane - 1
        if index not in masks.indices:
            raise ValueError(f"{Path(path).name}: no source plane {source_plane}.")
        shape = job["shapes"][plane - 1]
        if index in masks.rois:
            labels, _, failed = rasterize_rois(masks.rois[index], shape)
            if failed:
                raise ValueError(f"Plane {plane}: {failed} ROI(s) could not be read.")
            masks.planes[index] = labels
        labels = masks.for_plane(index, shape)
        filename = f"mask_{plane}.npy"
        np.save(folder / filename, labels, allow_pickle=False)
        records.append(dict(plane=plane, filename=filename, mask_plane=source_plane,
                            count=int(np.count_nonzero(np.unique(labels) > 0)),
                            mask_file=path, mask_sha256=digest, **roi_labels(masks, index)))
    return dict(records=records)


def main(folder):
    folder = Path(folder)
    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    if job["mode"] in ("catalog", "assigned"):
        result = explicit_job(folder, job)
        (folder / "result.json").write_text(json.dumps(result), encoding="utf-8")
        return
    paths = [Path(p) for p in job["paths"]]
    if len({p.name for p in paths}) != len(paths):
        raise ValueError("Mask filenames must be distinct; rename duplicate filenames.")
    if job["mode"] == "current" and len(paths) != 1:
        raise ValueError("Current plane accepts one file. Choose Stack / numbered planes for multiple files.")
    items, provenance = [], {}
    for path in paths:
        data = path.read_bytes()
        items.append((path.name, data))
        provenance[path.name] = dict(mask_file=str(path), mask_sha256=hashlib.sha256(data).hexdigest())
    n_planes = 1 if job["mode"] == "current" else len(job["shapes"])
    masks = load_mask_source(items, n_planes=n_planes)
    records = []
    for index in masks.indices:
        plane = job["plane"] if job["mode"] == "current" else index + 1
        shape = job["shapes"][plane - 1]
        if index in masks.rois:
            labels, _, failed = rasterize_rois(masks.rois[index], shape)
            if failed:
                raise ValueError(f"Plane {plane}: {failed} ROI(s) could not be read; no masks were imported.")
            masks.planes[index] = labels
        labels = masks.for_plane(index, shape)
        filename = f"mask_{plane}.npy"
        np.save(folder / filename, labels, allow_pickle=False)
        records.append(dict(plane=plane, filename=filename, mask_plane=index + 1 if masks.volume is not None else 1,
            count=int(np.count_nonzero(np.unique(labels) > 0)), **provenance[masks.source_of(index)], **roi_labels(masks, index)))
    # A single manifest is published only after every mask has validated.
    (folder / "result.json").write_text(json.dumps(dict(records=records)), encoding="utf-8")


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
