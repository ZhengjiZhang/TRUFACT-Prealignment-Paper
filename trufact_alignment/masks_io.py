# -*- coding: utf-8 -*-
"""masks_io.py -- existing cell masks as pipeline input (Issue 8c), Streamlit-free.

    ms = load_mask_source(source_or_list, n_planes=len(stack))
    masks = ms.for_plane(z_idx, shape)      # the (H, W) label mask for that plane, checked

For separate image files, pass `plane_names` in stack order: exact image stem
matches (after removing _seg / _rois) take priority over positional z numbers.
Ambiguous names and duplicate target assignments raise errors.
Accepted forms:
  * ONE Cellpose ``_seg.npy`` (a dict with "masks", or a bare array): a 2D array is the
    mask of a single plane (the in-vivo image, or a one-plane stack); a 3D (Z, Y, X) array
    is the whole stack, plane z = masks[z] -- Z must equal the stack's plane count;
  * ONE ImageJ ROI zip: one plane, rasterised to the plane's shape when asked for;
  * SEVERAL files (``.npy`` / ``.zip``): one per plane, each name carrying the plane's
    POSITION in the stack (1-based, the number in brackets in the GUI preview -- not a
    Fiji label) as a ``z`` + digits token at the start of the name or after ``_`` / ``-``:
    ``stack_z012_seg.npy``, ``stack-z012.npy`` and ``z012_stack.npy`` all mean plane 12,
    index 11. Every file must carry exactly one such token (two -- ``a_z2_b_z010`` -- is
    ambiguous and refused), every number must be distinct; planes without a file are simply
    not covered (``has(z)`` is False). One 2D file so named is such a set of one, when the
    stack has several planes.
Each mask is checked against the plane's (H, W) on use; a mismatch or a missing plane is a
ValueError naming the plane. Sources are paths, bytes (with name=), upload-like objects
(.name + .getvalue()) or (name, bytes) tuples, exactly as planes.load_stack takes them.

    save_masks_npy(masks_2d_or_3d, source_name) -> bytes   # a Cellpose-style _seg.npy
"""
from __future__ import annotations
import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from trufact_alignment.planes import _as_item, _is_item_tuple

# the plane-number token: z + digits, at the start of the stem or after _ or - (so
# "zoom2", "_zstack" and "-zproj" never match: no digit right after the z)
_Z_RE = re.compile(r"(?:^|[_\-])z(\d+)", re.IGNORECASE)


# ---------------------------------------------------------------------------- #
# Reading one mask file
# ---------------------------------------------------------------------------- #
def _read_npy(item, name) -> np.ndarray:
    buf = io.BytesIO(item) if isinstance(item, bytes) else str(item)
    data = np.load(buf, allow_pickle=True)
    if isinstance(data, np.ndarray) and data.dtype == object and data.shape == ():
        data = data.item()                             # Cellpose's _seg.npy: a 0-d object array holding a dict
    if isinstance(data, dict):
        if "masks" not in data:
            raise ValueError(f"{name}: a dict without 'masks' (keys: {sorted(data)[:8]})")
        data = data["masks"]
    arr = np.asarray(data)
    if arr.ndim not in (2, 3):
        raise ValueError(f"{name}: masks must be 2D (H, W) or 3D (Z, H, W), got shape {arr.shape}")
    if arr.dtype == np.bool_:
        raise ValueError(f"{name}: masks must be integer labels (one label per cell), got a boolean mask")
    if not np.issubdtype(arr.dtype, np.integer):
        if np.all(np.mod(arr, 1) == 0):
            arr = arr.astype(np.int32)
        else:
            raise ValueError(f"{name}: masks must be integer labels, got dtype {arr.dtype}")
    if arr.size and arr.min() < 0:
        raise ValueError(f"{name}: masks must be non-negative labels (0 = background)")
    return arr


def rois_from_zip(item):
    """The ImagejRoi objects of a ROI zip (path or bytes), in archive order."""
    import roifile
    buf = io.BytesIO(item) if isinstance(item, bytes) else str(item)
    rois = []
    with zipfile.ZipFile(buf) as zf:
        for entry in zf.namelist():
            if entry.lower().endswith(".roi"):
                roi = roifile.ImagejRoi.frombytes(zf.read(entry))
                if not roi.name:
                    roi.name = Path(entry).stem
                rois.append(roi)
    return rois


def rasterize_rois(rois, shape) -> Tuple[np.ndarray, int, int]:
    """(H, W) label mask from ROI polygons, one label per ROI in order -- the same
    rasterisation as segmentation.roi_zip_to_mask. Returns (masks, n_ok, n_failed)."""
    from skimage.draw import polygon as draw_polygon
    H, W = int(shape[0]), int(shape[1])
    masks = np.zeros((H, W), dtype=np.uint16)
    n_failed = 0
    for i, roi in enumerate(rois, start=1):
        try:
            coords = roi.coordinates()                 # (N, 2) [x, y]
        except Exception:                              # noqa: BLE001
            n_failed += 1
            continue
        if coords is None or len(coords) < 3:
            n_failed += 1
            continue
        try:
            rr, cc = draw_polygon(coords[:, 1], coords[:, 0], shape=(H, W))
            if len(rr) > 0:
                masks[rr, cc] = i
        except Exception:                              # noqa: BLE001
            n_failed += 1
    return masks, len(rois) - n_failed, n_failed


# ---------------------------------------------------------------------------- #
# A set of masks for a stack (or one image)
# ---------------------------------------------------------------------------- #
@dataclass
class MaskSet:
    """Masks by plane index. `volume` = one (Z, H, W) array; `planes` = per-plane 2D
    arrays; `rois` = per-plane ROI lists rasterised on demand. `names` records where each
    plane's masks came from (for the export)."""
    volume: Optional[np.ndarray] = None
    planes: Dict[int, np.ndarray] = field(default_factory=dict)
    rois: Dict[int, list] = field(default_factory=dict)
    names: Dict[int, str] = field(default_factory=dict)
    kind: str = ""                                     # "volume" | "planes" | "rois" | "mixed"

    @property
    def indices(self) -> List[int]:
        if self.volume is not None:
            return list(range(self.volume.shape[0]))
        return sorted(set(self.planes) | set(self.rois))

    def __len__(self):
        return len(self.indices)

    def has(self, z_idx: int) -> bool:
        return z_idx in self.indices

    def source_of(self, z_idx: int) -> str:
        return self.names.get(z_idx, self.names.get(-1, "masks"))

    def for_plane(self, z_idx: int, shape) -> np.ndarray:
        """The (H, W) label mask of plane `z_idx` (0-based), checked against `shape`."""
        H, W = int(shape[0]), int(shape[1])
        if self.volume is not None:
            if not 0 <= z_idx < self.volume.shape[0]:
                raise ValueError(f"no mask for plane {z_idx + 1}: the mask volume has {self.volume.shape[0]} planes")
            m = self.volume[z_idx]
        elif z_idx in self.planes:
            m = self.planes[z_idx]
        elif z_idx in self.rois:
            m, n_ok, n_failed = rasterize_rois(self.rois[z_idx], (H, W))
            self.planes[z_idx] = m                     # rasterise once
        else:
            raise ValueError(f"no mask for plane {z_idx + 1} (masks were given for planes "
                             f"{[i + 1 for i in self.indices]})")
        if tuple(m.shape) != (H, W):
            raise ValueError(f"mask for plane {z_idx + 1} is {m.shape[1]}x{m.shape[0]} px but the image is "
                             f"{W}x{H} px ({self.source_of(z_idx)})")
        return np.asarray(m)


def _z_index(name: str) -> Optional[int]:
    """0-based plane index from the name's z-number token, None when there is none;
    ValueError when the name carries several (ambiguous, never guessed)."""
    found = _Z_RE.findall(Path(name).stem)
    if len(found) > 1:
        raise ValueError(f"{name}: ambiguous plane number -- the name carries several z-number tokens "
                         f"({', '.join('z' + d for d in found)}); rename it to keep one")
    return (int(found[0]) - 1) if found else None


def load_mask_source(source, n_planes: Optional[int] = None, *, plane_names=None) -> MaskSet:
    """See the module doc. `n_planes` (the stack's plane count) makes the checks strict:
    a 3D volume must have exactly that many planes; per-plane files must not name a
    plane beyond it. For separate image files, `plane_names` lists source names in
    stack order. A unique companion filename wins over a positional z token.
    """
    many = isinstance(source, list) or (isinstance(source, tuple) and not _is_item_tuple(source))
    srcs = [s for s in (list(source) if many else [source]) if s is not None]
    items = [_as_item(s) for s in srcs]
    if not items:
        raise ValueError("no mask file given")

    if plane_names is not None:
        plane_names = list(plane_names)
        if n_planes is not None and len(plane_names) != n_planes:
            raise ValueError("plane_names must describe every plane in stack order")
        n_planes = len(plane_names)

    def target_index(name):
        if plane_names is not None:
            stem = Path(name).stem
            suffix = "_seg" if Path(name).suffix.lower() == ".npy" else "_rois"
            if stem.lower().endswith(suffix):
                stem = stem[:-len(suffix)]
            matches = [i for i, image_name in enumerate(plane_names)
                       if Path(image_name).stem.casefold() == stem.casefold()]
            if len(matches) > 1:
                raise ValueError(f"{name}: ambiguous companion image name; matches multiple planes")
            if matches:
                return matches[0]
        return _z_index(name)

    # One 3D NPY is a volume regardless of incidental z-number tokens in its
    # source filename (GUI exports preserve that name). Only 2D files use them.
    single_array = None
    if len(items) == 1 and Path(items[0][0]).suffix.lower() == ".npy":
        nm, item = items[0]
        single_array = _read_npy(item, nm)
        if single_array.ndim == 3:
            if n_planes is not None and single_array.shape[0] != n_planes:
                raise ValueError(f"{nm}: mask volume has {single_array.shape[0]} planes, the stack has {n_planes}")
            return MaskSet(volume=single_array, names={-1: nm}, kind="volume")

    # A remaining single 2D file is one plane. With a multi-plane stack and a
    # z-number token it is a per-plane set of one; volumes were handled above.
    per_plane = len(items) > 1 or (n_planes not in (None, 1) and target_index(items[0][0]) is not None)
    if not per_plane:
        nm, item = items[0]
        ext = Path(nm).suffix.lower()
        if ext == ".npy":
            arr = single_array
            if n_planes is not None and n_planes != 1:
                raise ValueError(f"{nm}: one 2D mask for a {n_planes}-plane stack; give a (Z, H, W) _seg.npy "
                                 f"or one file per plane named ..._z###")
            return MaskSet(planes={0: arr}, names={0: nm}, kind="planes")
        if ext == ".zip":
            if n_planes is not None and n_planes != 1:
                raise ValueError(f"{nm}: one ROI zip for a {n_planes}-plane stack; give one zip per plane "
                                 f"named ..._z###")
            return MaskSet(rois={0: rois_from_zip(item)}, names={0: nm}, kind="rois")
        raise ValueError(f"{nm}: masks must be a Cellpose _seg.npy or an ImageJ ROI .zip")

    # several files: one per plane, index from the name
    ms = MaskSet(kind="mixed")
    seen: Dict[int, str] = {}
    for nm, item in items:
        z = target_index(nm)
        if z is None:
            raise ValueError(f"{nm}: with several mask files each name must carry its plane number as "
                             f"_z### / -z### / a leading z### (1-based position in the stack, e.g. "
                             f"stack_z012_seg.npy for plane 12)")
        if z in seen:
            raise ValueError(f"{nm} and {seen[z]} both claim plane z={z + 1:03d}")
        if z < 0 or (n_planes is not None and z >= n_planes):
            raise ValueError(f"{nm}: plane z={z + 1:03d} is outside the stack ({n_planes} planes)")
        seen[z] = nm
        ext = Path(nm).suffix.lower()
        if ext == ".npy":
            arr = single_array if single_array is not None else _read_npy(item, nm)
            if arr.ndim != 2:
                raise ValueError(f"{nm}: a per-plane mask file (named ..._z###) must be 2D, got shape "
                                 f"{arr.shape}; upload a whole-stack volume as a single file")
            ms.planes[z] = arr
        elif ext == ".zip":
            ms.rois[z] = rois_from_zip(item)
        else:
            raise ValueError(f"{nm}: masks must be a Cellpose _seg.npy or an ImageJ ROI .zip")
        ms.names[z] = nm
    kinds = {("planes" if z in ms.planes else "rois") for z in seen}
    ms.kind = kinds.pop() if len(kinds) == 1 else "mixed"
    return ms


def save_masks_npy(masks, source_name: str = "") -> bytes:
    """A Cellpose-style ``_seg.npy`` (a dict with 'masks' + provenance) as bytes; masks
    2D for one image or 3D (Z, H, W) for a stack -- what load_mask_source reads back."""
    arr = np.asarray(masks)
    if arr.ndim not in (2, 3):
        raise ValueError(f"masks must be 2D or 3D, got shape {arr.shape}")
    if arr.size and arr.min() < 0:
        raise ValueError("masks must be non-negative labels")
    arr = arr.astype(np.uint16 if (arr.size == 0 or arr.max() < 2 ** 16) else np.int32)   # Cellpose's own choice
    buf = io.BytesIO()
    np.save(buf, dict(masks=arr, filename=str(source_name), source="trufact"), allow_pickle=True)
    return buf.getvalue()
