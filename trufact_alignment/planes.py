# -*- coding: utf-8 -*-
"""planes.py -- the ONE plane / z-stack loader (Issue 8a), Streamlit-free.

    stack = load_stack(source, channel=0)        # ex-vivo: z-stack, multi-plane set, one image
    img   = load_plane(source, channel=0, plane=0)   # in-vivo: one 2D image (plane of a stack)

`source` is a path, raw bytes (with `name=`), an object with `.name` and `.getvalue()`
(a Streamlit upload), or a list of those (one plane per file). Nothing is written to disk:
in-memory sources are parsed through a BytesIO handle.

The parsing logic is the demo GUI's, moved here verbatim (the functions
_select_channel_from_page / _split_single_page_stack / _load_slices_via_series /
load_ex_vivo_zstack / load_ex_vivo_input / load_invivo_2d of app_gui_somaprint_3d_demo.py
before Issue 8a), so the plane arrays and labels are byte-identical to what the GUI
produced. Rules, in order:
  * one TIF -> a z-stack: tifffile's series axes ('ZYX', 'CZYX', 'TZCYX', ...) name each
    dimension; a missing Z is taken from the first T / I / Q axis (2P / ScanImage stacks);
    T collapses to frame 0; S (samples) and C select `channel` (range checked); a file whose
    series is built from fewer pages than the file has (ScanImage) or claims more array elements
    than the pages store is read through the page-layout resolver (_series_extent; a series that covers the
    file is trusted even when one plane remains after the channel is taken out); a
    single-page file whose array is still a volume is split by shape heuristics;
  * load_plane reads the file by the same rules and returns plane `plane` of it;
  * separate 2D pages use tiff_pages to resolve channels from metadata or an explicit
    single/interleaved/grouped layout. Unknown layouts keep page order with a warning;
    known multi-channel ambiguity raises TiffLayoutError, including in load_plane;
  * ScanImage averaging/count conflicts use the saved-frame grid before series;
    a shorter slow-stack prefix requires per-page proof of complete acquisitions;
  * several files, or one PNG / JPG -> one plane per file (`kind="images"`), ordered by
    the last number in each file name when every name has a distinct one;
  * Fiji per-slice "Labels" (ImageJ metadata) become the plane labels when they line up.
`Stack.meta` keeps everything the file said about itself that we could read (axes,
shape, page count, channels, z spacing, pixel size, unit, ScanImage/ImageJ presence, the
loader log) even where the interface uses only part of it.
"""
from __future__ import annotations
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import tifffile as tiff
from trufact_alignment.tiff_pages import (
    TiffLayoutError, saved_channel_index, select_tiff_pages, validate_page_layout, scanimage_needs_page_mapping,
)
from trufact_alignment.preview import tiff_display_metadata

_TIF = (".tif", ".tiff")
_IMG = (".png", ".jpg", ".jpeg", ".bmp")


# ---------------------------------------------------------------------------- #
# Types
# ---------------------------------------------------------------------------- #
@dataclass
class Plane:
    z_idx: int                       # 0-based depth index in the stack (or file order)
    label: str                       # "z=001: <Fiji label>" | "z=012" | file name
    arr: np.ndarray                  # (H, W) float32
    src_name: Optional[str] = None   # the file this plane came from (multi-file sets)
    display: Dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self):
        return tuple(self.arr.shape)


@dataclass
class Stack:
    planes: List[Plane]
    kind: str                        # "stack" (one TIF: depth axis is meaningful) | "images"
    name: str                        # file name, or "N files"
    meta: Dict[str, Any] = field(default_factory=dict)

    def __len__(self):
        return len(self.planes)

    def __getitem__(self, i):
        return self.planes[i]

    def __iter__(self):
        return iter(self.planes)

    def arrays(self):
        return [p.arr for p in self.planes]


# ---------------------------------------------------------------------------- #
# Sources: path | bytes | upload-like | list of those
# ---------------------------------------------------------------------------- #
def _is_item_tuple(s):
    return isinstance(s, tuple) and len(s) == 2 and isinstance(s[0], str)


def _as_item(src, name=None) -> Tuple[str, Union[Path, bytes]]:
    """(name, path-or-bytes) for one source."""
    if isinstance(src, (str, Path)):
        p = Path(src)
        return (name or p.name), p
    if isinstance(src, (bytes, bytearray, memoryview)):
        if not name:
            raise ValueError("bytes sources need name= (the file name decides the format)")
        return name, bytes(src)
    if hasattr(src, "getvalue") and hasattr(src, "name"):      # Streamlit UploadedFile
        return (name or str(src.name)), bytes(src.getvalue())
    if _is_item_tuple(src):
        return src[0], (bytes(src[1]) if isinstance(src[1], (bytes, bytearray)) else Path(src[1]))
    raise TypeError(f"unsupported source {type(src).__name__}")


def _handle(item):
    """Something tifffile / PIL can open: the path string, or a BytesIO of the bytes."""
    return io.BytesIO(item) if isinstance(item, bytes) else str(item)


def _ext(name):
    return Path(name).suffix.lower()


# ---------------------------------------------------------------------------- #
# The parsing rules
# ---------------------------------------------------------------------------- #
def _channel_index(channel, count, meta=None):
    """Shared channel policy, optionally recording the actual selection."""
    used = saved_channel_index(channel, count)
    if meta is not None:
        meta.update(channel_requested=int(channel), channel_used=used,
                    n_channels=count, channel_selection_applied=count is not None)
    return used


def _select_channel_from_page(arr, channel, meta=None):
    """Given a page's ndarray (2D, or 3D with channel axis), return a 2D single-channel
    view, validating any channel axis identified by the shape heuristic."""
    arr = np.squeeze(arr)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        # Determine channel axis by shape heuristic
        if arr.shape[-1] in (2, 3, 4):
            return arr[..., _channel_index(channel, arr.shape[-1], meta)]
        if arr.shape[0] in (2, 3, 4):
            return arr[_channel_index(channel, arr.shape[0], meta)]
        # No obvious channel axis -- return first plane
        return arr[0]
    # ndim > 3: recursively strip leading singleton-ish dims
    return _select_channel_from_page(arr[0], channel, meta)


def _split_single_page_stack(arr, channel, meta=None):
    """A file has only ONE tifffile "page" but its array may still be a 3D or 4D volume
    (common for ImageJ stacks that store everything in one strip). Split it into a list
    of 2D slices."""
    arr = np.squeeze(arr)
    if arr.ndim == 2:
        _channel_index(channel, 1, meta)
        return [arr]
    if arr.ndim == 3:
        # Could be (Z, H, W), (H, W, C), or (C, H, W).
        # Heuristic: smallest dim <= 4 is a channel axis; otherwise axis 0 is Z.
        min_dim = min(arr.shape)
        min_ax = int(np.argmin(arr.shape))
        if min_dim <= 4:
            c = _channel_index(channel, min_dim, meta)
            return [np.take(arr, c, axis=min_ax)]
        return [arr[z] for z in range(arr.shape[0])]
    if arr.ndim == 4:
        # ImageJ hyperstack, most commonly (Z, C, H, W). If axis 1 is small (<=4) -> channel.
        if arr.shape[1] <= 4:
            c = _channel_index(channel, arr.shape[1], meta)
            return [arr[z, c] for z in range(arr.shape[0])]
        if arr.shape[-1] <= 4:
            c = _channel_index(channel, arr.shape[-1], meta)
            return [arr[z, ..., c] for z in range(arr.shape[0])]
        # No obvious channel axis -- treat axis 0 as Z, take first plane
        return [_select_channel_from_page(arr[z], channel, meta) for z in range(arr.shape[0])]
    raise ValueError(f"Cannot handle array with ndim={arr.ndim}, shape={arr.shape}")


def _series_page_grid(series):
    """Source page indices with singleton dimensions for axes stored inside a page.

    This small array undergoes the same axis selections as the pixels. A physical
    page may hold channels or depth as well as Y/X; those dimensions broadcast.
    Unmappable series have no page map, so optional labels cannot be guessed.
    """
    shape = tuple(series.shape)
    page_shape = tuple(series.keyframe.shape)
    prefix = len(shape) - len(page_shape)
    if prefix < 0 or shape[prefix:] != page_shape:
        return None
    grid_shape = shape[:prefix]
    if int(np.prod(grid_shape, dtype=np.int64)) != len(series.pages):
        return None
    if any(p is None for p in series.pages):
        return None
    return np.array([p.index for p in series.pages], dtype=np.int64).reshape(
        grid_shape + (1,) * len(page_shape))


def _load_slices_via_series(tf, channel, log_fn=None, meta=None):
    """Load planes from a TIF using tifffile's series interpretation.

    Correctly handles ImageJ hyperstacks that interleave color channels with planes
    (e.g. 91 planes x 2 color channels stored as 182 pages). Uses the ``series[0].axes``
    string ('ZYX', 'CZYX', 'ZCYX', 'TZCYX', etc.) to identify each dimension rather than
    shape heuristics."""
    def _log(msg):
        if log_fn is not None:
            try:
                log_fn(msg)
            except Exception:
                pass

    if not tf.series:
        _log("[loader] No tifffile series info -- falling back to per-page iteration.")
        raise ValueError("No usable TIFF series; page interpretation is required.")

    series = tf.series[0]
    axes = str(series.axes).upper()
    shape = tuple(int(s) for s in series.shape)
    # Validate known axes before decoding: a bulk-read error must not turn an
    # invalid channel request into a shape-based fallback selecting other pixels.
    for axis, size in zip(axes, shape):
        if axis in "CS":
            _channel_index(channel, size)
    channel_sizes = [size for axis, size in zip(axes, shape) if axis in "CS"]
    # Unknown image-sequence axes cannot establish single-channel storage.
    count = (min([s for s in channel_sizes if s > 1] or [1]) if channel_sizes
             else (1 if not set(axes) - set("TZYX") else None))
    _channel_index(channel, count, meta)
    unidentified_channels = count is None
    _log(f"[loader] tifffile series axes='{axes}', shape={shape}")
    if meta is not None:
        meta["axes"] = axes; meta["shape"] = shape; meta["source"] = "series"

    # If there is no explicit Z axis, the depth/stack axis is often mislabelled as
    # T (time), I (image sequence) or Q (unknown) -- common in 2P / ScanImage stacks.
    # Treat the FIRST such axis as the depth axis, so its planes are KEPT instead of
    # being collapsed to a single frame by the 'T' handling below.
    if 'Z' not in axes:
        for _L in ('T', 'I', 'Q'):
            if _L in axes:
                axes = axes.replace(_L, 'Z', 1)
                _log(f"[loader] no Z axis -- treating '{_L}' as the depth (Z) axis.")
                if meta is not None:
                    meta["depth_axis_from"] = _L
                break

    try:
        arr = series.asarray()
    except Exception:
        # If the entire series is stored in one volumetric page, keep its known
        # axes when bulk decoding fails. A shape heuristic could select other pixels.
        if len(tf.pages) != 1 or tuple(tf.pages[0].shape) != shape:
            raise
        arr = tf.pages[0].asarray()
    page_grid = _series_page_grid(series)

    if 'T' in axes:
        t_idx = axes.index('T')
        t_size = arr.shape[t_idx]
        if t_size > 1:
            _log(f"[loader] T axis has {t_size} frames -- using frame 0 only.")
        arr = np.take(arr, 0, axis=t_idx)
        if page_grid is not None:
            page_grid = np.take(page_grid, 0, axis=t_idx)
        axes = axes.replace('T', '')

    if 'S' in axes:
        s_idx = axes.index('S')
        s_size = arr.shape[s_idx]
        c = _channel_index(channel, s_size)
        _log(f"[loader] S axis has {s_size} samples -- extracting sample {c}.")
        arr = np.take(arr, c, axis=s_idx)
        if page_grid is not None:
            page_grid = np.take(page_grid, c if page_grid.shape[s_idx] > 1 else 0, axis=s_idx)
        axes = axes.replace('S', '')

    if 'C' in axes:
        c_idx = axes.index('C')
        c_size = arr.shape[c_idx]
        c = _channel_index(channel, c_size)
        _log(f"[loader] C axis has {c_size} channels -- extracting channel {c}.")
        arr = np.take(arr, c, axis=c_idx)
        if page_grid is not None:
            page_grid = np.take(page_grid, c if page_grid.shape[c_idx] > 1 else 0, axis=c_idx)
        axes = axes.replace('C', '')
    else:
        _log("[loader] No C axis -- no cross-page channel selection applied.")
    if unidentified_channels and meta is not None:
        warning = ("Channel layout is unknown: treating the image sequence as planes; no cross-page "
                   "channel selection was applied. Set the TIFF page layout if channels are stored on separate pages.")
        meta.update(channel_used=None, n_channels=None, channel_selection_applied=False,
                    page_layout="unidentified", layout_source="assumed", warnings=[warning])
        _log(f"[loader] WARNING: {warning}")

    if page_grid is not None and meta is not None and axes in ("ZYX", "ZXY", "YX", "XY"):
        n_planes = arr.shape[0] if axes.startswith("Z") else 1
        meta["source_page_indices"] = np.broadcast_to(page_grid.ravel(), (n_planes,)).tolist()

    if axes == 'ZYX':
        n_z = arr.shape[0]
        _log(f"[loader] Final: {n_z} plane(s), each {arr.shape[1:]} (H, W).")
        return [arr[z] for z in range(n_z)]
    if axes == 'YX':
        _log(f"[loader] Final: 1 plane, {arr.shape} (H, W).")
        return [arr]
    if axes == 'XY':
        arr = np.swapaxes(arr, 0, 1)
        _log(f"[loader] Final (swapped XY): 1 plane, {arr.shape} (H, W).")
        return [arr]
    if axes == 'ZXY':
        arr = np.swapaxes(arr, 1, 2)
        n_z = arr.shape[0]
        _log(f"[loader] Final (swapped XY): {n_z} plane(s), each {arr.shape[1:]} (H, W).")
        return [arr[z] for z in range(n_z)]

    _log(f"[loader] Unexpected axes '{axes}' after C/T reduction; treating axis 0 as Z.")
    return [arr[z] for z in range(arr.shape[0])]


def _series_extent(tf):
    """Return (series page count, claimed array elements, stored array elements).

    Compare array elements, not logical Z/C frames against physical TIFF pages: one
    volumetric page can contain several Z planes. A partial first series (ScanImage)
    or a series claiming more data than the pages hold still needs the page fallback.
    No pixel arrays are read here; page shapes describe their storage extent.
    """
    try:
        if not tf.series:
            return 0, 0, 0
        s = tf.series[0]
        from math import prod
        return len(s.pages), prod(s.shape), sum(prod(page.shape) for page in tf.pages)
    except Exception:
        return 0, 0, 0


def _tif_metadata(tf, meta):
    """Best effort: what the file says about itself. Never raises."""
    meta["n_pages"] = len(tf.pages)
    try:
        ij = tf.imagej_metadata
    except Exception:
        ij = None
    if ij:
        meta["imagej"] = True
        for k_src, k in (("spacing", "z_spacing"), ("unit", "unit"), ("channels", "ij_channels"),
                         ("slices", "ij_slices"), ("frames", "ij_frames")):
            if k_src in ij:
                try:
                    meta[k] = ij[k_src] if k == "unit" else float(ij[k_src])
                except Exception:
                    pass
        if isinstance(ij.get("Labels"), (list, tuple)):
            meta["fiji_labels"] = True
    try:
        if tf.is_scanimage:
            meta["scanimage"] = True
    except Exception:
        pass
    try:
        page = tf.pages[0]
        xres = page.tags.get("XResolution")
        unit = page.tags.get("ResolutionUnit")
        if xres is not None:
            num, den = xres.value
            if num and den:
                ppu = float(num) / float(den)              # pixels per unit
                um_per_unit = {2: 25400., 3: 10000.}.get(unit.value if unit else None)
                # ImageJ can store the micro sign as a literal ASCII Unicode escape.
                ij_unit = str(meta.get("unit", "")).strip().lower()
                if um_per_unit is None and ij_unit in ("um", "micron", "µm", "μm", r"\u00b5m", r"\u03bcm"):
                    um_per_unit = 1.0
                if ppu > 0 and um_per_unit is not None:
                    pitch = um_per_unit / ppu
                    # Preserve the older X-only field's treatment of unit density.
                    if ppu != 1.0:
                        meta["pixel_size_um"] = pitch
                    yres = page.tags.get("YResolution")
                    if yres is not None:
                        ynum, yden = yres.value
                        if yden and np.isclose(ynum / yden, ppu, rtol=1e-6, atol=0):
                            meta["square_pixel_size_um"] = pitch
    except Exception:
        pass


def _read_image_2d(item, name, channel, meta=None, *, native_pixels=False):
    """One 2D float32 image from a TIF / PNG / JPG / BMP source (path or bytes) -- the
    logic of segmentation.load_as_2d, on a path or an in-memory handle."""
    ext = _ext(name)
    h = _handle(item)
    if ext in _IMG:
        from .image_io import read_intensity_image
        return read_intensity_image(h, native_scalar=native_pixels)
    img = np.squeeze(tiff.imread(h))
    while img.ndim > 3:
        img = img[0]
    if img.ndim == 2:
        _channel_index(channel, 1, meta)
        return img.astype(np.float32)
    if img.shape[-1] in (2, 3, 4):
        ch_axis = -1; n_ch = img.shape[-1]
    elif img.shape[0] in (2, 3, 4):
        ch_axis = 0; n_ch = img.shape[0]
    else:
        return img[0].astype(np.float32)
    channel = _channel_index(channel, n_ch, meta)
    return (img[..., channel] if ch_axis == -1 else img[channel]).astype(np.float32)


def _load_page_slices(tf, channel, layout, channels, meta, log):
    indices, interpretation = select_tiff_pages(tf, channel, layout, channels)
    for key in ("channel_used", "n_channels", "depth_axis_from", "warnings", "source_page_indices"):
        meta.pop(key, None)  # discard any tentative interpretation of a rejected series
    meta.update(interpretation, source="pages")
    log(f"[loader] {meta['layout_source']}: page layout {meta['page_layout']}, "
        f"channel used {meta['channel_used']}, {len(indices)} output plane(s).")
    if meta.get("time_index") is not None:
        log(f"[loader] Using time/frame index {meta['time_index']}.")
    for warning in meta.get("warnings", []):
        log(f"[loader] WARNING: {warning}")
    return [tf.pages[i].asarray() for i in indices]


def _display_metadata(tf, channel, meta, log, name):
    """Optional display colour must not prevent readable pixels from loading."""
    try:
        return tiff_display_metadata(tf, channel)
    except (ValueError, TypeError, KeyError, IndexError) as e:
        warning = f"{name}: display colour metadata unavailable; using grayscale ({e})"
        meta.setdefault("warnings", []).append(warning)
        if log is not None:
            log(f"[loader] {warning}")
        return {}


def _load_tif_stack(item, name, channel, log=None, meta=None, *, page_layout="auto", page_channels=None,
                    native_pixels=False):
    """All planes of one TIF (the pre-8a load_ex_vivo_zstack): list of 2D float32 arrays
    and their labels."""
    meta = {} if meta is None else meta
    validate_page_layout(page_layout, page_channels)
    meta.update(page_layout_requested=page_layout, page_channels_requested=page_channels,
                channel_requested=int(channel))
    lines: List[str] = []

    def _log(msg):
        lines.append(str(msg))
        if log is not None:
            try:
                log(msg)
            except Exception:
                pass

    with tiff.TiffFile(_handle(item)) as tf:
        n_pages = len(tf.pages)
        _tif_metadata(tf, meta)

        # Best-effort: extract Fiji per-slice "Labels" from ImageJ metadata
        fiji_labels = None
        try:
            ij = tf.imagej_metadata
            if ij and "Labels" in ij:
                lbls = ij["Labels"]
                if isinstance(lbls, (list, tuple)):
                    fiji_labels = list(lbls)
        except Exception:
            fiji_labels = None

        # Independent series do not imply depth. Only acquisition metadata or an
        # explicit page-layout override may join them into one volume.
        if (page_layout == "auto" and len(tf.series) > 1
                and not tf.imagej_metadata
                and "SI.hChannels.channelSave" not in (tf.scanimage_metadata or {}).get("FrameData", {})):
            raise TiffLayoutError(
                f"{name}: TIFF contains {len(tf.series)} independent series; Auto cannot interpret "
                "them as depth planes. Export one series, or specify the TIFF page layout explicitly.")

        # -- Axis-aware slice loading (single-page or multi-page) --
        if page_layout != "auto":
            slice_arrays = _load_page_slices(tf, channel, page_layout, page_channels, meta, _log)
        elif scanimage_needs_page_mapping(tf):
            # tifffile may describe raw frames instead of averaged pages, or a
            # partial file using the planned rather than stored slice count.
            slice_arrays = _load_page_slices(tf, channel, "auto", None, meta, _log)
        elif n_pages == 1:
            arr = tf.pages[0].asarray()
            try:
                slice_arrays = _load_slices_via_series(tf, channel, log_fn=_log, meta=meta)
            except TiffLayoutError:
                raise
            except Exception:
                slice_arrays = _split_single_page_stack(arr, channel, meta)
                meta["source"] = "single-page-split"
        else:
            series_pages, series_elements, stored_elements = _series_extent(tf)
            partial = series_pages < n_pages or series_elements > stored_elements
            slice_arrays = []
            if not partial:
                try:
                    slice_arrays = _load_slices_via_series(tf, channel, log_fn=_log, meta=meta)
                except TiffLayoutError:
                    raise
                except Exception:
                    pass
            # ScanImage / non-standard TIFs: tf.series[0] can be built from ONE page of
            # many (one series per page -> it describes page 0 only) OR over-claim (its
            # metadata claims more array elements than the pages store). In both cases read the
            # pages through the channel-layout resolver. The test is the series' extent, NOT
            # how many planes remain after the channel is taken out: a 2-channel
            # single-depth file (CYX, 2 pages) is one plane and stays on the series path
            # (review R2), as does a well-formed hyperstack.
            if not slice_arrays or partial:
                _log(f"[loader] series describes {series_pages} of {n_pages} pages "
                     f"(claims {series_elements} elements, pages store {stored_elements}) "
                     "-> reading pages directly.")
                meta["source"] = "pages"
                if all(len(p.shape) == 2 for p in tf.pages):
                    pages = _load_page_slices(tf, channel, "auto", None, meta, _log)
                else:
                    pages = [np.squeeze(tf.pages[i].asarray()) for i in range(n_pages)]
                fixed = []
                for p in pages:
                    if p.ndim == 3:                     # a per-page channel axis
                        if p.shape[-1] in (2, 3, 4):
                            p = p[..., _channel_index(channel, p.shape[-1], meta)]
                        elif p.shape[0] in (2, 3, 4):
                            p = p[_channel_index(channel, p.shape[0], meta)]
                        else:
                            p = p[0]
                    fixed.append(np.asarray(p))
                slice_arrays = fixed

        if "channel_used" not in meta:
            _channel_index(channel, None, meta)
            meta.setdefault("warnings", []).append(
                "Channel layout is unknown: shape-based fallback did not identify a channel axis; "
                "no channel selection was applied. Specify the TIFF page layout if needed.")

        # Page fallback / manual mapping must use the SAME page selection for labels.
        if fiji_labels is not None and "source_page_indices" in meta:
            fiji_labels = ([fiji_labels[i] for i in meta["source_page_indices"]]
                           if len(fiji_labels) == n_pages else None)
        # Labels without a source-page map are usable only if already per-output-plane.
        # A stride inferred from label/output counts mixes time and channel axes.
        elif fiji_labels is not None and len(fiji_labels) != len(slice_arrays):
            fiji_labels = None

        meta["display"] = _display_metadata(tf, meta.get("channel_used", channel), meta, _log, name)
    meta["log"] = lines
    meta["n_output_planes"] = len(slice_arrays)
    arrays = [np.asarray(a) if native_pixels else np.asarray(a).astype(np.float32) for a in slice_arrays]
    labels = [(f"z={z+1:03d}: {fiji_labels[z]}" if fiji_labels is not None and z < len(fiji_labels)
               else f"z={z+1:03d}") for z in range(len(arrays))]
    return arrays, labels


# ---------------------------------------------------------------------------- #
# Entry points
# ---------------------------------------------------------------------------- #
def load_stack(source, channel=0, *, name=None, log: Optional[Callable[[str], None]] = None,
               page_layout="auto", page_channels=None, native_pixels=False) -> Stack:
    """Every plane of an ex-vivo input (see the module doc for the rules).

    source  : path | bytes (with name=) | upload-like | list of those.
    channel : nonnegative saved-channel index; known single-channel files use 0;
              out-of-range multichannel requests raise.
    log     : optional callable told what the loader decided (the GUI shows it).
    native_pixels : retain the decoded dtype for original-plane export; default float32.
    page_layout : auto | single | interleaved | grouped; manual modes require a single
                  TIFF with one 2D image per page, one volume, and no time axis.
    page_channels : channel count for interleaved/grouped manual modes.
    """
    validate_page_layout(page_layout, page_channels)
    many = isinstance(source, list) or (isinstance(source, tuple) and not _is_item_tuple(source))
    srcs = [s for s in (list(source) if many else [source]) if s is not None]
    items = [_as_item(s, name if len(srcs) == 1 else None) for s in srcs]
    if not items:
        return Stack(planes=[], kind="images", name="", meta={})

    # A single TIF -> the full z-stack loader (handles multi-page / hyperstacks).
    if len(items) == 1 and _ext(items[0][0]) in _TIF:
        nm, item = items[0]
        meta: Dict[str, Any] = dict(channel=int(channel))
        arrays, labels = _load_tif_stack(item, nm, channel, log=log, meta=meta,
                                       page_layout=page_layout, page_channels=page_channels, native_pixels=native_pixels)
        planes = [Plane(z_idx=z, label=labels[z], arr=arrays[z], display=meta.get("display", {})) for z in range(len(arrays))]
        return Stack(planes=planes, kind="stack", name=nm, meta=meta)

    if page_layout != "auto":
        raise TiffLayoutError("Manual TIFF page layout requires one TIFF file, not a set of images.")
    # Otherwise each file is one plane. These planes do NOT come from one file, so there
    # is no intrinsic depth axis. Distinct filename numbers determine sort order only;
    # all labels and mask positions use the resulting 1-based position.
    names = [nm for nm, _ in items]
    parsed = [(int(re.findall(r"\d+", nm)[-1]) if re.findall(r"\d+", nm) else None) for nm in names]
    smart = all(p is not None for p in parsed) and len(set(parsed)) == len(parsed)
    order = sorted(range(len(items)), key=lambda i: parsed[i]) if smart else list(range(len(items)))
    meta = dict(channel=int(channel), channel_requested=int(channel), source="files",
                n_files=len(items), depth_from_names=bool(smart), files=[])
    planes = []
    for new_z, i in enumerate(order):
        nm, item = items[i]
        label = f"z={new_z + 1:03d}"
        display = {}
        file_meta = dict(channel_requested=int(channel), channel_used=None, n_channels=None,
                         channel_selection_applied=False)
        if _ext(nm) in _TIF:
            file_meta = {}
            arrays, _ = _load_tif_stack(item, nm, channel, log=log, meta=file_meta, native_pixels=native_pixels)
            if len(arrays) != 1:
                raise ValueError(f"{nm}: multiple-file input requires one plane per file after channel "
                                 f"selection, but this file has {len(arrays)} planes; "
                                 "upload this stack on its own or split it into plane files")
            arr = arrays[0]
            display = file_meta.get("display", {})
            if file_meta.get("warnings"):
                meta.setdefault("warnings", []).extend(file_meta["warnings"])
        else:
            saved_channel_index(channel, None)
            arr = _read_image_2d(item, nm, channel, native_pixels=native_pixels)
        meta["files"].append(dict(name=nm, plane=new_z + 1, source_number=parsed[i], **file_meta))
        planes.append(Plane(z_idx=new_z, label=label, arr=arr, src_name=nm, display=display))
    # Mixed single/multichannel files can legitimately use different indices.
    # Only summarize a common value; per-file records remain authoritative.
    for key in ("channel_used", "n_channels", "channel_selection_applied"):
        values = [fm.get(key) for fm in meta["files"]]
        meta[key] = values[0] if all(v == values[0] for v in values) else None
    return Stack(planes=planes, kind="images", name=(names[0] if len(names) == 1 else f"{len(names)} files"),
                 meta=meta)


def load_plane(source, channel=0, plane=0, *, name=None, page_layout="auto", page_channels=None,
               meta=None, log=None) -> np.ndarray:
    """One 2D float32 image (the in-vivo input): plane `plane` (clamped) of the file read
    by the SAME rules as load_stack -- a multi-page / z-stack TIF (including stacks whose
    axis is labelled I/Q/T because there is no Z metadata), a single page that holds a
    whole volume, a ScanImage file read page by page (review R4: the plane index used to
    be honoured only when the file had several pages AND the series path saw them)."""
    nm, item = _as_item(source, name)
    validate_page_layout(page_layout, page_channels)
    meta = {} if meta is None else meta
    if _ext(nm) in _TIF:
        arrays, _labels = _load_tif_stack(item, nm, channel, meta=meta, log=log,
                                        page_layout=page_layout, page_channels=page_channels)
        if not arrays:
            raise TiffLayoutError(f"{nm}: no readable planes in the TIFF.")
        if arrays:
            p = min(max(int(plane), 0), len(arrays) - 1)
            meta["plane_used"] = p
            if "source_page_indices" in meta:
                meta["source_page_index"] = meta["source_page_indices"][p]
            return np.asarray(arrays[p]).astype(np.float32)
    elif page_layout != "auto":
        raise TiffLayoutError("Manual TIFF page layout requires a TIFF file.")
    saved_channel_index(channel, None)
    arr = _read_image_2d(item, nm, channel, meta)
    meta.update(plane_used=0, n_output_planes=1)
    return arr
