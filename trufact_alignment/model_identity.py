"""Identity of explicit local Cellpose weights, without importing Cellpose.

New segmentation/cache operations hash file contents. UI refreshes may reuse a
digest while the file's stat signature is unchanged; a new run always rehashes.
Built-in model names retain their existing Cellpose-version-based cache identity.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from pathlib import Path

_RECENT = OrderedDict()


def resolve_model_reference(model) -> str:
    """Freeze a local path against the caller's cwd; preserve bare model names.

    Existing bare filenames are local too. Missing files must be explicit paths
    (e.g. ./custom.pt); missing bare tokens remain Cellpose model names. This does
    not require the file to exist: supplied masks do not need model weights.
    """
    name = str(model)
    path = Path(name).expanduser()
    if (path.is_file() or path.is_absolute() or path.drive
            or "/" in name or "\\" in name or name.startswith("~")):
        return str(path.resolve())
    return name


def model_identity(model, *, refresh=True) -> str:
    name = resolve_model_reference(model)
    path = Path(name)
    if not path.is_file():
        if path.is_absolute() or len(path.parts) > 1:
            return "missing:" + str(path.resolve())
        return "name:" + name
    path = path.resolve()
    stat = path.stat()
    stamp = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    previous = _RECENT.get(str(path))
    if not refresh and previous is not None and previous[0] == stamp:
        return previous[1]
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    identity = "sha256:" + digest.hexdigest()
    _RECENT[str(path)] = (stamp, identity)
    _RECENT.move_to_end(str(path))
    while len(_RECENT) > 64:
        _RECENT.popitem(last=False)
    return identity
