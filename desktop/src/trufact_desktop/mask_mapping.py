"""Deterministic suggestions; ambiguous matches are never applied."""
from collections import Counter, defaultdict
from pathlib import Path
import re


def entry_key(entry):
    return (entry["path"], entry["mask_plane"])


def mask_stem(path):
    return re.sub(r"(?:_seg|_masks?|[-]masks?)$", "", Path(path).stem, flags=re.I).casefold()


def suggest(entries, loaded):
    paths = [loaded.plane_path(i) for i in range(len(loaded.stack))]
    counts = Counter(paths)
    names = defaultdict(set)
    for plane, path in enumerate(paths, 1):
        if counts[path] == 1:  # a stack filename alone cannot select a depth
            names[path.stem.casefold()].add(plane)
    proposed, reasons = {}, {}
    for key, entry in entries.items():
        if entry.get("volume"):
            proposed[key] = entry["mask_plane"]
            reasons[key] = "Stack order"
            continue
        tokens = re.findall(r"(?:^|[_-])z(\d+)", Path(entry["path"]).stem, re.I)
        by_name = names.get(mask_stem(entry["path"]), set())
        by_number = {int(tokens[0])} if len(tokens) == 1 else set()
        if len(tokens) > 1:
            reasons[key] = "Ambiguous plane numbers"
            continue
        if by_number and not 1 <= next(iter(by_number)) <= len(paths):
            reasons[key] = "Plane number outside input"
            continue
        options = by_name | by_number
        if len(options) == 1:
            proposed[key] = next(iter(options))
            reasons[key] = "Matched by name" if by_name else "Matched by plane number"
        elif len(options) > 1:
            reasons[key] = "Conflicting or ambiguous names/numbers"
        elif len(paths) == 1:
            proposed[key] = 1
            reasons[key] = "Single input plane"
        else:
            reasons[key] = "Choose a plane manually"
    targets = Counter(proposed.values())
    for key, plane in list(proposed.items()):
        if targets[plane] > 1:
            del proposed[key]
            reasons[key] = f"Multiple masks suggest plane {plane}"
    return proposed, reasons
