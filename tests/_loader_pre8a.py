# -*- coding: utf-8 -*-
"""The demo GUI's plane loader as it was BEFORE Issue 8a, frozen verbatim (Streamlit
replaced by a no-op; segmentation.load_as_2d copied in so this module imports
nothing heavy -- importing segmentation at pytest collection time pulls scikit-image
into the process before any test runs), so planes.load_stack / load_plane can be checked
against it byte for byte -- on generated TIFs in test_planes.py, and on real files with
compare_loader_pre8a.py. Not used by the pipeline. Delete when Issue 10 archives the
pre-refactor code."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import tifffile as tiff


def load_as_2d(tif_path, channel):
    """加载图像并强制压成单通道 2D float32。
    - TIF: 按 channel 参数选通道
    - PNG/JPG/BMP: 始终单通道 (RGB → max(R,G,B) 兼容 grayscale / 任意伪彩色)
    """
    ext = tif_path.suffix.lower()

    # ─── PNG / JPG / BMP 分支 ───
    if ext in (".png", ".jpg", ".jpeg", ".bmp"):
        from PIL import Image
        img = np.array(Image.open(str(tif_path)))
        if img.ndim == 2:
            return img.astype(np.float32)
        if img.ndim == 3:
            # RGB / RGBA:取 per-pixel max 兼容 grayscale 和任意伪彩色
            #   - 若 R=G=B (灰度的 RGB 副本): max = 灰度值
            #   - 若绿色伪彩色: max = G channel
            #   - 若洋红伪彩色: max = max(R, B)
            return img[..., :3].max(axis=-1).astype(np.float32)
        raise ValueError(f"PNG ndim 不识别: {img.ndim}")

    # ─── TIF 分支 (原逻辑) ───
    img = np.squeeze(tiff.imread(str(tif_path)))
    while img.ndim > 3:
        img = img[0]
    if img.ndim == 2:
        return img.astype(np.float32)
    if img.shape[-1] in (2, 3, 4):
        ch_axis = -1; n_ch = img.shape[-1]
    elif img.shape[0] in (2, 3, 4):
        ch_axis = 0; n_ch = img.shape[0]
    else:
        return img[0].astype(np.float32)
    if isinstance(channel, (int, np.integer)):
        # Clamp instead of raising: if the requested channel exceeds what's available
        # (e.g. a single-channel image), fall back to the last available channel.
        channel = min(max(int(channel), 0), n_ch - 1)
        return (img[..., channel] if ch_axis == -1 else img[channel]).astype(np.float32)
    raise ValueError(f"channel 必须是 int: {channel!r}")


class _St:                                  # the only Streamlit use in the loader: st.caption
    caption = None


st = _St()


def _select_channel_from_page(arr, channel):
    """
    Given a page's ndarray (2D, or 3D with channel axis), return a 2D
    single-channel view.  Mirrors the logic in segmentation.load_as_2d.
    """
    arr = np.squeeze(arr)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        # Determine channel axis by shape heuristic
        if arr.shape[-1] in (2, 3, 4):
            return arr[..., min(channel, arr.shape[-1] - 1)]
        if arr.shape[0] in (2, 3, 4):
            return arr[min(channel, arr.shape[0] - 1)]
        # No obvious channel axis — return first plane
        return arr[0]
    # ndim > 3: recursively strip leading singleton-ish dims
    return _select_channel_from_page(arr[0], channel)


def _split_single_page_stack(arr, channel):
    """
    A file has only ONE tifffile "page" but its array may still be a
    3D or 4D volume (common for ImageJ stacks that store everything in
    one strip).  Split it into a list of 2D slices.

    Returns
    -------
    list of 2D np.ndarray (each shape (H, W))
    """
    arr = np.squeeze(arr)
    if arr.ndim == 2:
        return [arr]
    if arr.ndim == 3:
        # Could be (Z, H, W), (H, W, C), or (C, H, W).
        # Heuristic: smallest dim <= 4 is a channel axis;
        # otherwise axis 0 is Z.
        min_dim = min(arr.shape)
        min_ax = int(np.argmin(arr.shape))
        if min_dim <= 4:
            # Channel axis — apply channel selection, single 2D slice
            c = min(channel, min_dim - 1)
            return [np.take(arr, c, axis=min_ax)]
        # No channel axis — treat axis 0 as Z
        return [arr[z] for z in range(arr.shape[0])]
    if arr.ndim == 4:
        # ImageJ hyperstack, most commonly (Z, C, H, W).
        # If axis 1 is small (<=4) → treat as channel.
        if arr.shape[1] <= 4:
            c = min(channel, arr.shape[1] - 1)
            return [arr[z, c] for z in range(arr.shape[0])]
        if arr.shape[-1] <= 4:
            c = min(channel, arr.shape[-1] - 1)
            return [arr[z, ..., c] for z in range(arr.shape[0])]
        # No obvious channel axis — treat axis 0 as Z, take first plane
        return [_select_channel_from_page(arr[z], channel) for z in range(arr.shape[0])]
    raise ValueError(f"Cannot handle array with ndim={arr.ndim}, shape={arr.shape}")


def _load_slices_via_series(tf, channel, log_fn=None):
    """
    Load planes from a TIF using tifffile's series interpretation.

    Correctly handles ImageJ hyperstacks that interleave color channels
    with planes (e.g. 91 planes x 2 color channels stored as 182
    pages).  Uses the ``series[0].axes`` string ('ZYX', 'CZYX', 'ZCYX',
    'TZCYX', etc.) to identify each dimension rather than shape heuristics.
    """
    def _log(msg):
        if log_fn is not None:
            try:
                log_fn(msg)
            except Exception:
                pass

    if not tf.series:
        _log("[loader] No tifffile series info -- falling back to per-page iteration.")
        slice_arrays = []
        for page in tf.pages:
            slice_arrays.append(_select_channel_from_page(page.asarray(), channel))
        return slice_arrays

    series = tf.series[0]
    axes = str(series.axes).upper()
    shape = tuple(int(s) for s in series.shape)
    _log(f"[loader] tifffile series axes='{axes}', shape={shape}")

    # If there is no explicit Z axis, the depth/stack axis is often mislabelled as
    # T (time), I (image sequence) or Q (unknown) -- common in 2P / ScanImage stacks.
    # Treat the FIRST such axis as the depth axis, so its planes are KEPT instead of
    # being collapsed to a single frame by the 'T' handling below. (If a real Z axis
    # is present we leave T as time and collapse it, as before.)
    if 'Z' not in axes:
        for _L in ('T', 'I', 'Q'):
            if _L in axes:
                axes = axes.replace(_L, 'Z', 1)
                _log(f"[loader] no Z axis -- treating '{_L}' as the depth (Z) axis.")
                break

    arr = series.asarray()

    if 'T' in axes:
        t_idx = axes.index('T')
        t_size = arr.shape[t_idx]
        if t_size > 1:
            _log(f"[loader] T axis has {t_size} frames -- using frame 0 only.")
        arr = np.take(arr, 0, axis=t_idx)
        axes = axes.replace('T', '')

    if 'S' in axes:
        s_idx = axes.index('S')
        s_size = arr.shape[s_idx]
        c = min(int(channel), s_size - 1)
        _log(f"[loader] S axis has {s_size} samples -- extracting sample {c}.")
        arr = np.take(arr, c, axis=s_idx)
        axes = axes.replace('S', '')

    if 'C' in axes:
        c_idx = axes.index('C')
        c_size = arr.shape[c_idx]
        c = min(int(channel), c_size - 1)
        _log(f"[loader] C axis has {c_size} channels -- extracting channel {c}.")
        arr = np.take(arr, c, axis=c_idx)
        axes = axes.replace('C', '')
    else:
        _log("[loader] No C axis -- file is single-channel per slice, channel parameter ignored.")

    if axes == 'ZYX':
        n_z = arr.shape[0]
        _log(f"[loader] Final: {n_z} plane(s), each {arr.shape[1:]} (H, W).")
        return [arr[z] for z in range(n_z)]
    if axes == 'YX' or axes == 'XY':
        _log(f"[loader] Final: 1 plane, {arr.shape} (H, W).")
        return [arr]
    if axes == 'ZXY':
        arr = np.swapaxes(arr, 1, 2)
        n_z = arr.shape[0]
        _log(f"[loader] Final (swapped XY): {n_z} plane(s), each {arr.shape[1:]} (H, W).")
        return [arr[z] for z in range(n_z)]

    _log(f"[loader] Unexpected axes '{axes}' after C/T reduction; treating axis 0 as Z.")
    return [arr[z] for z in range(arr.shape[0])]


def load_invivo_2d(path, channel, plane=0):
    """Return a single 2D in-vivo image. If the file is a multi-page / z-stack TIF
    (including stacks whose axis is labelled I/Q/T because there is no Z metadata),
    return the chosen `plane` (clamped) rather than silently collapsing to the first
    page -- which is what load_as_2d does for an (N,H,W) stack, giving 'only layer 1'."""
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        try:
            with tiff.TiffFile(str(path)) as tf:
                if len(tf.pages) > 1:
                    planes = _load_slices_via_series(tf, channel)
                    if len(planes) > 1:
                        p = min(max(int(plane), 0), len(planes) - 1)
                        return np.asarray(planes[p]).astype(np.float32)
        except Exception:
            pass
    return load_as_2d(path, channel=channel)


def load_ex_vivo_zstack(file_bytes, name, source_dir, channel):
    """
    Load a 3D z-stack TIF from bytes and return list of per-slice dicts.

    Correctly handles ImageJ hyperstacks with multiple color channels by
    delegating axis parsing to ``_load_slices_via_series`` (which uses
    tifffile's ``series[0].axes`` to identify Z / C / T axes explicitly).

    Returns
    -------
    list of dict with keys: z_idx, label, arr (2D float32), shape.
    """
    src = source_dir / f"_source_{name}"
    src.write_bytes(file_bytes)

    _log_sink = st.caption if hasattr(st, "caption") else None

    with tiff.TiffFile(str(src)) as tf:
        n_pages = len(tf.pages)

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

        # ── Axis-aware slice loading (single-page or multi-page) ──
        if n_pages == 1:
            arr = tf.pages[0].asarray()
            try:
                slice_arrays = _load_slices_via_series(tf, channel, log_fn=_log_sink)
            except Exception:
                slice_arrays = _split_single_page_stack(arr, channel)
        else:
            try:
                slice_arrays = _load_slices_via_series(tf, channel, log_fn=_log_sink)
            except Exception:
                slice_arrays = []
            # ScanImage / non-standard TIFs: tf.series[0] can cover only ONE page (series
            # underdelivers -> a single plane) OR over-claim (its metadata says more frames
            # than there are pages). In both cases read the pages directly (each page = one
            # plane). A well-formed hyperstack returns 1 < planes <= n_pages, so it is left
            # to the series path (which correctly de-interleaves channels).
            if n_pages > 1 and (len(slice_arrays) <= 1 or len(slice_arrays) > n_pages):
                if _log_sink:
                    _log_sink(f"[loader] series returned {len(slice_arrays)} plane(s) but the "
                              f"file has {n_pages} pages -> reading pages directly.")
                pages = [np.squeeze(tf.pages[i].asarray()) for i in range(n_pages)]
                fixed = []
                for p in pages:
                    if p.ndim == 3:                     # a per-page channel axis
                        if p.shape[-1] in (2, 3, 4):
                            p = p[..., min(int(channel), p.shape[-1] - 1)]
                        elif p.shape[0] in (2, 3, 4):
                            p = p[min(int(channel), p.shape[0] - 1)]
                        else:
                            p = p[0]
                    fixed.append(np.asarray(p))
                slice_arrays = fixed

        # If channel was applied via series/hyperstack, trim fiji_labels
        if fiji_labels is not None and len(fiji_labels) != len(slice_arrays):
            n_slices = len(slice_arrays)
            n_labels = len(fiji_labels)
            if n_labels > n_slices and n_labels % n_slices == 0:
                stride = n_labels // n_slices
                c = min(int(channel), stride - 1)
                fiji_labels = fiji_labels[c::stride][:n_slices]
            else:
                fiji_labels = None

    # Wrap into dicts with labels
    results = []
    for z, arr_2d in enumerate(slice_arrays):
        arr_2d = np.asarray(arr_2d).astype(np.float32)
        if fiji_labels is not None and z < len(fiji_labels):
            label = f"z={z+1:03d}: {fiji_labels[z]}"
        else:
            label = f"z={z+1:03d}"
        results.append(dict(
            z_idx=z,
            label=label,
            arr=arr_2d,
            shape=arr_2d.shape,
        ))
    return results


def load_ex_vivo_input(ex_files, source_dir, channel):
    """Accept flexible ex-vivo input and return the SAME list-of-planes structure
    (dicts with z_idx, label, arr, shape) the rest of the pipeline expects.

    Auto-detects the input:
      * one multi-page TIF / ImageJ hyperstack -> its Z pages become the planes
        (full z-stack path);
      * one single-page image (TIF/PNG/JPG)     -> a single plane;
      * several uploaded files                  -> one plane per file (multi-plane).
    So a single image, a multi-plane set, and a 3D z-stack all flow through the same
    per-plane alignment + ranking; the ranking is simply trivial when there is 1 plane.
    """
    files = list(ex_files) if isinstance(ex_files, (list, tuple)) else [ex_files]
    files = [f for f in files if f is not None]
    if not files:
        return []
    # A single TIF -> use the full z-stack loader (handles multi-page / hyperstacks).
    if len(files) == 1 and files[0].name.lower().endswith((".tif", ".tiff")):
        return load_ex_vivo_zstack(files[0].getvalue(), files[0].name, source_dir, channel)
    # Otherwise each uploaded file is one plane. These planes do NOT come from one
    # file, so there is no intrinsic depth axis. Try to derive a depth index from the
    # filenames (e.g. slice_z012.tif -> 12); if every file yields a DISTINCT number,
    # sort by it and label by that depth. Otherwise fall back to the raw filename.
    import re
    parsed = [(int(re.findall(r"\d+", f.name)[-1]) if re.findall(r"\d+", f.name) else None)
              for f in files]
    smart = all(p is not None for p in parsed) and len(set(parsed)) == len(parsed)
    order = sorted(range(len(files)), key=lambda i: parsed[i]) if smart else list(range(len(files)))
    results = []
    for new_z, i in enumerate(order):
        f = files[i]
        p = source_dir / f"_plane_{new_z:03d}_{f.name}"
        p.write_bytes(f.getvalue())
        arr = np.asarray(load_as_2d(p, channel=channel)).astype(np.float32)
        label = f"z={parsed[i]:03d}" if smart else f.name     # smart depth, else raw name
        results.append(dict(z_idx=new_z, label=label, arr=arr, shape=arr.shape,
                            src_name=f.name))
    return results


def _ex_input_name(ex_files):
    """Human-readable name for one-or-many uploaded ex-vivo files."""
    files = list(ex_files) if isinstance(ex_files, (list, tuple)) else [ex_files]
    files = [f for f in files if f is not None]
    if len(files) == 1:
        return files[0].name
    return f"{len(files)} files"


def _ex_input_kind(ex_files):
    """'stack' when a single TIF is uploaded (real z-stack: depth axis is meaningful,
    show z-index); 'images' for multiple files or a single non-TIF image (show the
    per-plane label, which is a filename-derived depth or the raw filename)."""
    files = [f for f in (list(ex_files) if isinstance(ex_files, (list, tuple))
                         else [ex_files]) if f is not None]
    if len(files) == 1 and files[0].name.lower().endswith((".tif", ".tiff")):
        return "stack"
    return "images"


# ================================================================
# Per-slice drill-in renderer (used inside Top-K st.tabs)
# ================================================================
