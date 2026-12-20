# -*- coding: utf-8 -*-
"""seg_cache.py -- the segmentation cache (Issue 8c): masks Cellpose already computed for
an image, keyed by the image's CONTENT and Cellpose inference settings, so a second
run with the same inference recipe never runs Cellpose again -- whatever the file is called,
wherever it lives, whichever tool asked (GUI, CLI, tests).

    cache = SegCache()                      # ~/.trufact_cache/segmentation (or $TRUFACT_CACHE_DIR)
    masks = cache.get(img, params)          # None on a miss
    cache.put(img, params, masks, source_name="stack.tif z=012")
    cache.stats() -> dict(n_files, bytes, root); cache.clear() -> n_removed

One .npz per (image, inference settings): compressed int32 masks + the settings as JSON + a note on
where the image came from + a timestamp. The image key is a SHA-1 of the float32 pixels
(dtype, shape, bytes) -- the same array segment_array would receive; the params key is a
SHA-1 of SegParams without the post-Cellpose area limits PLUS the Cellpose version (local
package metadata by default, or an explicit worker-reported version; no import),
and the SHA-256 content identity of explicitly selected local weights files,
so upgrading Cellpose invalidates old entries instead of serving
them. A hit is verified against both the full image key and the full params JSON stored
in the file. Anything unreadable in the cache directory is ignored, never raised: the
cache is an accelerator, not a source of truth.
"""
from __future__ import annotations
import hashlib
import json
import os
import time
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from .model_identity import model_identity as resolve_model_identity, resolve_model_reference

CACHE_ENV = "TRUFACT_CACHE_DIR"
_FORMAT = 1


def default_root() -> Path:
    base = os.environ.get(CACHE_ENV)
    return (Path(base) if base else Path.home() / ".trufact_cache") / "segmentation"


def image_key(arr) -> str:
    """SHA-1 of the image as segment_array sees it (float32, C-order), with shape."""
    img = np.ascontiguousarray(np.asarray(arr, dtype=np.float32))
    h = hashlib.sha1()
    h.update(f"float32:{img.shape}:".encode())
    h.update(img.tobytes())
    return h.hexdigest()


_CELLPOSE_VERSION: Optional[str] = None


def cellpose_version() -> str:
    """The installed Cellpose's version from the package metadata ("none" if absent) --
    without importing cellpose, so the main process stays torch-free."""
    global _CELLPOSE_VERSION
    if _CELLPOSE_VERSION is None:
        try:
            from importlib.metadata import version
            _CELLPOSE_VERSION = str(version("cellpose"))
        except Exception:                              # noqa: BLE001
            _CELLPOSE_VERSION = "none"
    return _CELLPOSE_VERSION


def params_json(params, *, version: Optional[str] = None, model_identity: Optional[str] = None,
                include_area: bool = False) -> str:
    """Canonical inference identity. Area limits filter raw masks only after Cellpose.

    ``include_area`` reads old cache entries keyed by the entire SegParams object.
    The run configuration still exports those limits for reproducibility.
    """
    d = dict(params.to_dict() if hasattr(params, "to_dict") else params)
    if not include_area:
        d.pop("min_area", None)
        d.pop("max_area", None)
    if "model" in d:
        d["model"] = resolve_model_reference(d["model"])
    identity = model_identity if model_identity is not None else resolve_model_identity(d.get("model", "cpsam"))
    if not identity.startswith("name:"):
        d["model_identity"] = identity
    return json.dumps(dict(d, cellpose=cellpose_version() if version is None else version),
                      sort_keys=True, default=str)


def params_key(params, *, version: Optional[str] = None, model_identity: Optional[str] = None,
               include_area: bool = False) -> str:
    return hashlib.sha1(params_json(params, version=version, model_identity=model_identity,
                                    include_area=include_area).encode()).hexdigest()


class SegCache:
    def __init__(self, root: Optional[os.PathLike] = None, *, cellpose_version: Optional[str] = None):
        self.root = Path(root) if root is not None else default_root()
        # None keeps local callers compatible; a worker's version scopes remote results.
        self.cellpose_version = cellpose_version

    # ------------------------------------------------------------------ keys / paths
    @staticmethod
    def key(arr) -> str:
        """The image's key. Compute it BEFORE segmentation and pass it to get/put: Cellpose
        normalises a float32 image in place, so hashing after eval would key the cache on
        pixels nobody will ever ask for again."""
        return image_key(arr)

    def path_for(self, arr, params, key: Optional[str] = None, *, model_identity: Optional[str] = None) -> Path:
        return self.root / f"{(key or image_key(arr))[:20]}_{params_key(params, version=self.cellpose_version, model_identity=model_identity)[:12]}.npz"

    # ------------------------------------------------------------------ read / write
    def get(self, arr, params, key: Optional[str] = None, *, model_identity: Optional[str] = None) -> Optional[np.ndarray]:
        key = key or image_key(arr)
        model_identity = self._identity(params, model_identity)
        p = self.path_for(arr, params, key, model_identity=model_identity)
        expected = params_json(params, version=self.cellpose_version, model_identity=model_identity)
        masks = self._read(p, key, expected, arr)
        if masks is not None:
            return masks
        # Existing installations may have raw masks under the previous full-params key.
        # Reuse an exact old entry once, then write the area-independent identity.
        legacy = params_key(params, version=self.cellpose_version,
                            model_identity=model_identity, include_area=True)
        old_path = self.root / f"{key[:20]}_{legacy[:12]}.npz"
        old_expected = params_json(params, version=self.cellpose_version,
                                   model_identity=model_identity, include_area=True)
        masks = self._read(old_path, key, old_expected, arr)
        if masks is not None:
            self.put(arr, params, masks, key=key, model_identity=model_identity)
        return masks

    @staticmethod
    def _read(path, key, expected, arr) -> Optional[np.ndarray]:
        if not path.exists():
            return None
        try:
            with np.load(path, allow_pickle=False) as z:
                if (int(z["format"]) != _FORMAT or str(z["image_key"]) != key
                        or str(z["params"]) != expected):
                    return None
                masks = np.asarray(z["masks"])
        except Exception:                              # noqa: BLE001 -- unreadable = miss
            return None
        return masks if masks.shape == tuple(np.asarray(arr).shape) else None

    def put(self, arr, params, masks, source_name: Optional[str] = None,
            key: Optional[str] = None, *, model_identity: Optional[str] = None) -> Optional[Path]:
        key = key or image_key(arr)
        model_identity = self._identity(params, model_identity)
        p = self.path_for(arr, params, key, model_identity=model_identity)
        tmp = None
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            # Each writer owns its temporary file; concurrent sessions may share p.
            # Close the handle before replacement (required on Windows).
            with tempfile.NamedTemporaryFile(dir=self.root, prefix=p.stem + ".", suffix=".tmp",
                                             delete=False) as f:
                tmp = Path(f.name)
                np.savez_compressed(f, masks=np.asarray(masks, dtype=np.int32), format=_FORMAT,
                                    image_key=key, params=params_json(params, version=self.cellpose_version, model_identity=model_identity),
                                    source_name=str(source_name or ""), created=time.strftime("%Y-%m-%dT%H:%M:%S"))
            try:
                os.replace(tmp, p)                      # a reader never sees a half file
            except PermissionError:
                # Windows can deny a simultaneous replacement even with unique
                # temp files. A peer's complete, identity-checked entry is usable.
                if self.get(arr, params, key=key, model_identity=model_identity) is None:
                    raise
            return p
        except Exception:                              # noqa: BLE001 -- a full disk etc. is not fatal
            return None
        finally:
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass

    @staticmethod
    def _identity(params, identity):
        if identity is not None:
            return identity
        d = params.to_dict() if hasattr(params, "to_dict") else params
        return resolve_model_identity(d.get("model", "cpsam"))

    # ------------------------------------------------------------------ housekeeping
    def stats(self) -> Dict[str, Any]:
        files = list(self.root.glob("*.npz")) if self.root.exists() else []
        return dict(root=str(self.root), n_files=len(files), bytes=int(sum(f.stat().st_size for f in files)))

    def clear(self) -> int:
        n = 0
        if self.root.exists():
            for f in self.root.glob("*.npz"):
                try:
                    f.unlink(); n += 1
                except Exception:                      # noqa: BLE001
                    pass
        return n

    def __repr__(self):
        s = self.stats()
        return f"SegCache({s['root']}: {s['n_files']} masks, {s['bytes'] / 2**20:.1f} MB)"
