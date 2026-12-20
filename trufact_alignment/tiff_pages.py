"""Channel mapping for TIFFs stored as separate 2D pages.

Used only for an explicit page-layout override or the loader's page fallback.
The normal tifffile series path remains responsible for complete axis metadata.
"""
from __future__ import annotations

import json
import re
from math import prod
from xml.etree import ElementTree as ET

import numpy as np

PAGE_LAYOUTS = ("auto", "single", "interleaved", "grouped")


class TiffLayoutError(ValueError):
    """A layout needs user input; must not be swallowed by another read fallback."""


class TiffChannelError(TiffLayoutError):
    """Invalid saved-channel index, distinct from an unresolved page layout."""


def saved_channel_index(channel, count):
    """Resolve a saved-channel position; None means the layout is unidentified.

    A known singleton always uses zero for nonnegative requests. Hardware channel
    identifiers (such as ScanImage channelSave) are not positions in this range.
    """
    channel = int(channel)
    if channel < 0 or (count is not None and count > 1 and channel >= count):
        legal = (f"0..{count - 1} ({count} saved channel(s), zero-based)"
                 if count is not None else "the nonnegative, zero-based range (layout unresolved)")
        raise TiffChannelError(f"Channel {channel} is outside {legal}.")
    return None if count is None else (0 if count == 1 else channel)


def validate_page_layout(layout, channels):
    if layout not in PAGE_LAYOUTS:
        raise TiffLayoutError(f"page_layout must be one of {PAGE_LAYOUTS}")
    if layout in ("interleaved", "grouped"):
        if isinstance(channels, bool) or not isinstance(channels, (int, np.integer)) or channels < 2:
            raise TiffLayoutError("Interleaved/grouped pages require page_channels >= 2.")
    elif channels is not None:
        raise TiffLayoutError("page_channels is only used with interleaved/grouped pages.")


def _positive(value, name):
    try:
        n = int(value)
        if n > 0 and float(value) == n:
            return n
    except (TypeError, ValueError, OverflowError):
        pass
    raise TiffLayoutError(f"Invalid TIFF {name}: {value!r}. Specify the page layout explicitly.")


def scanimage_needs_page_mapping(tf):
    """Resolve averaging/count conflicts before trusting a ScanImage series."""
    fd = (tf.scanimage_metadata or {}).get("FrameData", {})
    if "SI.hChannels.channelSave" not in fd:
        return False
    average = _positive(fd.get("SI.hScan2D.logAverageFactor", 1), "ScanImage logAverageFactor")
    if average > 1:
        return True
    declared = fd.get("SI.hStackManager.actualNumSlices", fd.get("SI.hStackManager.numSlices"))
    if declared is None:
        return False
    expected = (_positive(declared, "ScanImage slices")
                * _positive(fd.get("SI.hStackManager.framesPerSlice"), "ScanImage framesPerSlice")
                * len(np.atleast_1d(fd["SI.hChannels.channelSave"])))
    return expected != len(tf.pages)


def _scanimage_partial_slices(tf, fd, declared, frames, average, channels):
    """Accept only a proved prefix of complete slow-stack slice acquisitions.

    Divisibility alone cannot detect a missing channel page or a shifted frame
    group. Check every page's acquisition/frame counters, plus the end marker of
    each slice. No pixels are synthesized or discarded to repair a partial group.
    """
    n = len(tf.pages)
    stored = frames // average
    group = stored * channels
    actual, remainder = divmod(n, group)
    base = (f"TIFF page axes 'ZTC' / shape {(declared, stored, channels)} "
            f"do not map exactly to {n} pages.")

    def fail(reason):
        raise TiffLayoutError(f"{base} Cannot automatically resolve the partial ScanImage stack: "
                              f"{reason}. Specify the page layout explicitly or export one complete volume.")

    if remainder or not 0 < actual < declared:
        fail("the saved pages do not form a shorter set of complete slice/channel/frame groups")
    if fd.get("SI.hFastZ.enable", False):
        fail("fast-Z acquisition needs an explicit volume mapping")
    for key in ("SI.hStackManager.numVolumes", "SI.hFastZ.numVolumes"):
        if _positive(fd.get(key, 1), "ScanImage numVolumes") != 1:
            fail("multiple volumes are configured")

    fields = ("acquisitionNumbers", "frameNumbers", "frameNumberAcquisition", "endOfAcquisition")
    for i, page in enumerate(tf.pages):
        description = page.description or ""
        values = {}
        for field in fields:
            matches = re.findall(r"^" + field + r"\s*=\s*(\d+)\s*$", description, flags=re.MULTILINE)
            if len(matches) != 1:
                fail(f"page {i + 1} lacks an unambiguous {field}")
            values[field] = int(matches[0])
        z, within = divmod(i, group)
        t = within // channels
        frame = (t + 1) * average
        if (values["acquisitionNumbers"] != z + 1
                or values["frameNumberAcquisition"] != frame
                or values["frameNumbers"] != z * frames + frame):
            fail(f"page {i + 1} has non-contiguous or inconsistent acquisition/frame counters")
        if values["endOfAcquisition"] != int(t == stored - 1):
            fail(f"page {i + 1} has an inconsistent slice-completion marker")
    return actual


def _metadata_spec(tf):
    """Return axes/shape of the PAGE grid and its source, or None if unidentified.

    These format-specific orders mirror tifffile's ImageJ and ScanImage series.
    A channel count alone in an unrecognised format is never treated as an order.
    """
    n = len(tf.pages)
    ij = tf.imagej_metadata
    if ij:
        c = _positive(ij.get("channels", 1), "ImageJ channels")
        t = _positive(ij.get("frames", 1), "ImageJ frames")
        z = _positive(ij.get("slices", max(n // (c * t), 1)), "ImageJ slices")
        if "images" in ij and _positive(ij["images"], "ImageJ images") != n:
            raise TiffLayoutError("ImageJ image count disagrees with stored pages. Specify the page layout explicitly.")
        return "TZC", (t, z, c), "metadata:ImageJ", {}

    si = tf.scanimage_metadata
    fd = (si or {}).get("FrameData", {})
    if "SI.hChannels.channelSave" in fd:
        saved = np.atleast_1d(fd["SI.hChannels.channelSave"]).tolist()
        c = _positive(len(saved), "ScanImage saved channels")
        frames = _positive(fd.get("SI.hStackManager.framesPerSlice"), "ScanImage framesPerSlice")
        average = _positive(fd.get("SI.hScan2D.logAverageFactor", 1), "ScanImage logAverageFactor")
        # framesPerSlice counts acquired frames; logAverageFactor frames become
        # one saved image. Never truncate a partial group into a guessed layout.
        if frames % average:
            raise TiffLayoutError(
                f"ScanImage framesPerSlice {frames} is not divisible by logAverageFactor {average}. "
                "Specify the page layout explicitly.")
        stored_frames = frames // average
        # Multiple volumes need an explicit volume selection, not concatenated depth.
        volumes = _positive(fd.get("SI.hStackManager.numVolumes", 1), "ScanImage numVolumes")
        if volumes != 1:
            raise TiffLayoutError("ScanImage contains multiple volumes. Export one volume before page-layout selection.")
        z = _positive(fd.get("SI.hStackManager.actualNumSlices",
                         fd.get("SI.hStackManager.numSlices", max(n // (c * stored_frames), 1))), "ScanImage slices")
        extra = dict(
            saved_channel_ids=saved, frames_per_slice_acquired=frames,
            log_average_factor=average, frames_per_slice_saved=stored_frames,
            n_slices_declared=z, n_slices_saved=z, partial_stack=False)
        if n != z * stored_frames * c:
            actual = _scanimage_partial_slices(tf, fd, z, frames, average, c)
            reason = "Complete, contiguous slow-stack slice acquisitions verified from every page's counters."
            extra.update(n_slices_saved=actual, partial_stack=True,
                         source_acquisition_numbers=list(range(1, actual + 1)),
                         layout_recovery_reason=reason,
                         warnings=[f"Loaded {actual} planes; ScanImage acquisition settings specify {z}. "
                                   f"This file contains {actual} complete slices; only these saved planes will be analyzed."])
            z = actual
        return "ZTC", (z, stored_frames, c), "metadata:ScanImage", extra

    # Read the page header directly: TiffFile.shaped_metadata depends on series,
    # which may be absent precisely when this fallback is needed.
    shaped = tf.pages[0].shaped_description
    if shaped:
        # The older "shape=(...)" header has no axis names or channel information.
        md = json.loads(shaped) if shaped.lstrip().startswith("{") else {}
        axes, shape = str(md.get("axes", "")).upper(), md.get("shape", ())
        if "C" in axes or (axes.endswith("YX") and not set(axes) - set("TZYX")
                           and (n == 1 or any(a in axes for a in "TZ"))):
            if len(axes) != len(shape) or not axes.endswith("YX"):
                raise TiffLayoutError("Channel metadata has an unsupported page shape. Specify the page layout explicitly.")
            page_axes, page_shape = axes[:-2], tuple(shape[:-2])
            if "C" not in axes:
                page_axes, page_shape = page_axes + "C", page_shape + (1,)
                # Like the series path, a lone time axis is retained as depth.
                if "Z" not in page_axes:
                    page_axes = page_axes.replace("T", "Z")
            return page_axes, page_shape, "metadata:axes", {}

    # OME is normally resolved by tifffile, including explicit TiffData mappings.
    # If that failed, do not replace a known multi-channel dataset with raw pages.
    if tf.ome_metadata:
        root = ET.fromstring(tf.ome_metadata)
        if any(int(p.get("SizeC", "1")) > 1 for p in root.iter() if p.tag.split("}")[-1] == "Pixels"):
            raise TiffLayoutError("OME multi-channel page mapping could not be resolved. Specify the page layout explicitly or re-export the stack.")
    for series in tf.series:
        if "C" in series.axes and series.shape[series.axes.index("C")] > 1:
            raise TiffLayoutError("Multi-channel metadata does not describe all pages. Specify the page layout explicitly.")
    return None


def select_tiff_pages(tf, channel, layout="auto", channels=None):
    """Return original 0-based page indices and the interpretation to export.

    Manual layouts describe a SINGLE volume with no additional time axis. Metadata
    layouts containing T select frame 0 and record that choice in the result.
    """
    validate_page_layout(layout, channels)
    n = len(tf.pages)
    if any(len(p.shape) != 2 for p in tf.pages):
        raise TiffLayoutError("Page-layout selection requires one 2D image per TIFF page.")
    extra = {}
    if layout == "auto":
        try:
            spec = _metadata_spec(tf)
        except TiffLayoutError:
            raise
        except Exception as e:
            raise TiffLayoutError(f"Could not interpret TIFF page metadata: {e}. Specify the page layout explicitly.") from e
        if spec is None:
            saved_channel_index(channel, None)
            warning = ("Channel layout is unknown: reading every page as a plane; no cross-page channel "
                       "selection was applied. Set the TIFF page layout if channels are stored on separate pages.")
            return list(range(n)), dict(page_layout="unidentified", layout_source="assumed",
                channel_requested=int(channel), channel_used=None, n_channels=None,
                channel_selection_applied=False, source_page_indices=list(range(n)), warnings=[warning])
        axes, shape, source, extra = spec
    else:
        c = 1 if layout == "single" else int(channels)
        if n % c:
            raise TiffLayoutError(f"{n} TIFF pages cannot form complete groups of {c} channels.")
        axes, shape = (("CZ", (c, n // c)) if layout == "grouped" else ("ZC", (n // c, c)))
        source = "manual"
    shape = tuple(_positive(v, "axis size") for v in shape)
    if (len(axes) != len(shape) or len(set(axes)) != len(axes)
            or set(axes) - set("TZC") or "C" not in axes or prod(shape) != n):
        raise TiffLayoutError(f"TIFF page axes {axes!r} / shape {shape} do not map exactly to {n} pages. "
                              "Specify the page layout explicitly.")
    c = shape[axes.index("C")]
    used = saved_channel_index(channel, c)
    take = tuple(used if a == "C" else 0 if a == "T" else slice(None) for a in axes)
    indices = np.arange(n).reshape(shape)[take].reshape(-1).tolist()
    return indices, dict(page_layout=(layout if source == "manual" else axes), layout_source=source,
        channel_requested=int(channel), channel_used=used, n_channels=int(c),
        channel_selection_applied=True, source_page_indices=indices,
        time_index=(0 if "T" in axes else None), **extra)
