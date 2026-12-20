"""Read-only file-size accounting, deduplicated by filesystem file identity.

Reclaimable bytes estimate file payload whose last hard link is in the selected
paths, not exact allocated disk blocks. No files are modified or deleted.
"""
import argparse
import json
import os
from pathlib import Path
import stat


def inspect_paths(paths):
    files = {}
    seen_paths = set()
    skipped = []
    errors = []
    logical_bytes = 0
    file_count = 0

    def visit(path):
        nonlocal logical_bytes, file_count
        path = os.path.abspath(os.fspath(path))
        key = os.path.normcase(path)
        if key in seen_paths:
            return
        seen_paths.add(key)
        try:
            info = os.lstat(path)
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                skipped.append(path)  # Windows reparse points, including junctions.
                return
            if stat.S_ISDIR(info.st_mode):
                with os.scandir(path) as entries:
                    for entry in entries:
                        visit(entry.path)
                return
            if not stat.S_ISREG(info.st_mode):
                skipped.append(path)
                return
            if not info.st_ino:
                raise OSError("Filesystem did not supply a usable file identity")
            identity = (info.st_dev, info.st_ino)
            record = files.setdefault(identity, [info.st_size, info.st_nlink, 0])
            if record[:2] != [info.st_size, info.st_nlink]:
                raise OSError("File changed while scanning; rerun with writes stopped")
            record[2] += 1
            logical_bytes += info.st_size
            file_count += 1
        except OSError as exc:
            errors.append({"path": path, "error": str(exc)})

    for path in paths:
        visit(path)
    unique = sum(size for size, links, selected in files.values())
    reclaimable = sum(size for size, links, selected in files.values() if selected == links)
    return {
        "paths": [os.path.abspath(os.fspath(p)) for p in paths],
        "file_paths": file_count,
        "unique_files": len(files),
        "logical_bytes": logical_bytes,
        "unique_payload_bytes": unique,
        "duplicate_hardlink_bytes": logical_bytes - unique,
        "estimated_reclaimable_payload_bytes": reclaimable,
        "externally_linked_payload_bytes": unique - reclaimable,
        "skipped_links_or_special_paths": skipped,
        "errors": errors,
        "note": "Payload sizes, not allocated disk blocks. Scan quiescent paths. "
                "Reclaim estimate assumes every selected path is deleted and no open "
                "handles retain files. Compression, sparse files, filesystem metadata "
                "and block rounding can change actual free space. No deletion performed.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    report = inspect_paths(args.paths)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
