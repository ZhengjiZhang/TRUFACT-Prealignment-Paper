"""Display-only channel colours and mask overlays; never alters algorithm inputs."""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

COLORS = {"Grayscale": (255, 255, 255), "Red": (255, 0, 0),
          "Green": (0, 255, 0), "Blue": (0, 0, 255), "Cyan": (0, 255, 255),
          "Magenta": (255, 0, 255), "Yellow": (255, 255, 0)}


def tiff_display_metadata(tf, channel):
    """Read explicit ImageJ LUT / OME channel colour / RGB sample / palette metadata.

    Return JSON-ready display information. Channel numbers or names alone never imply
    a colour. Missing colour metadata is represented by an empty dict.
    """
    if channel is None:
        return {}
    channel = max(0, int(channel))
    ij = tf.imagej_metadata or {}
    luts = ij.get("LUTs")
    if luts is not None:
        luts = np.asarray(luts)
        if luts.ndim == 2:
            luts = luts[None]
        if luts.ndim == 3 and channel < len(luts) and luts.shape[1] == 3:
            return {"lut": luts[channel].T.astype(np.uint8).tolist(), "source": "ImageJ LUT"}
    if tf.ome_metadata:
        try:
            pixels = ET.fromstring(tf.ome_metadata).find(".//{*}Image/{*}Pixels")
        except ET.ParseError:
            pixels = None
        channels = [] if pixels is None else pixels.findall("{*}Channel")
        if channel < len(channels) and "Color" in channels[channel].attrib:
            rgba = int(channels[channel].attrib["Color"]) & 0xffffffff
            return {"rgb": [(rgba >> s) & 255 for s in (24, 16, 8)], "source": "OME channel color"}
    page = tf.pages[0]
    if page.photometric == 2 and channel < 3:  # explicit RGB samples
        return {"rgb": list(COLORS[("Red", "Green", "Blue")[channel]]), "source": "RGB sample"}
    if page.photometric == 3 and page.colormap is not None:
        return {"lut": (np.asarray(page.colormap).T / 257).round().astype(np.uint8).tolist(),
                "source": "TIFF palette"}
    return {}


def display_lut(choice="Auto", metadata=None):
    metadata = metadata or {}
    if choice == "Auto" and "lut" in metadata:
        return np.asarray(metadata["lut"], dtype=np.uint8)
    rgb = metadata.get("rgb", COLORS["Grayscale"]) if choice == "Auto" else COLORS[choice]
    return np.rint(np.linspace(0, 1, 256)[:, None] * np.asarray(rgb)[None]).astype(np.uint8)


def outline_color(lut):
    """Use green on predominantly red images, red on every other display colour."""
    r, g, b = np.asarray(lut, float).mean(axis=0)
    return (0, 255, 0) if r > 1.5 * max(g, b) else (255, 0, 0)


def mask_boundaries(masks):
    """Inner four-neighbour boundaries, including borders between touching labels."""
    m = np.asarray(masks)
    p = np.pad(m, 1)
    return (m > 0) & ((m != p[:-2, 1:-1]) | (m != p[2:, 1:-1]) |
                      (m != p[1:-1, :-2]) | (m != p[1:-1, 2:]))


def render_preview(arr, choice="Auto", metadata=None, masks=None, max_side=1200, *,
                   fill=False, outlines=True):
    """RGB preview with optional mask fill/outline; original arrays stay intact."""
    from trufact_alignment.figures import normalize_for_display
    lut = display_lut(choice, metadata)
    values = normalize_for_display(arr)
    indices = np.rint(values * (len(lut) - 1)).astype(np.int32)
    rgb = lut[indices]
    rgb[~np.isfinite(arr)] = 0  # custom LUTs need not start at black
    h, w = rgb.shape[:2]
    scale = min(1., max_side / max(h, w))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    if scale < 1:
        rgb = np.asarray(Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR)).copy()
    if masks is not None and (fill or outlines):
        color = np.asarray(outline_color(lut), dtype=np.uint16)
        if fill:
            occupied = np.asarray(masks) != 0
            if scale < 1:
                occupied = np.asarray(Image.fromarray(occupied.astype(np.uint8) * 255)
                                      .resize(size, Image.Resampling.BOX)) > 0
            rgb[occupied] = ((3 * rgb[occupied].astype(np.uint16) + color) // 4).astype(np.uint8)
        if outlines:
            edges = mask_boundaries(masks)
            if scale < 1:
                edges = np.asarray(Image.fromarray(edges.astype(np.uint8) * 255)
                                   .resize(size, Image.Resampling.BOX)) > 0
            rgb[edges] = color.astype(np.uint8)
    return rgb


def _area_selection(masks, params):
    """Select original labels using the same inclusive area rule as centroids."""
    labels, areas = np.unique(masks, return_counts=True)
    present = labels != 0
    keep = present & (areas >= params.min_area)
    if params.max_area is not None:
        keep &= areas <= params.max_area
    return labels[keep], (int(present.sum()), int(keep.sum()))


def mask_counts(masks, params):
    """Detected and retained label counts, without assuming contiguous IDs."""
    return _area_selection(masks, params)[1]


def filtered_mask_for_preview(masks, params):
    """Return a separate display mask with retained original IDs, plus counts.

    Filtering happens before any display resize, in the original image's pixels.
    The input is never changed; cache, analysis and mask downloads keep raw labels.
    """
    kept_labels, counts = _area_selection(masks, params)
    if counts[1] == counts[0]:
        display = np.array(masks, copy=True)
    elif not kept_labels.size:
        display = np.zeros_like(masks)
    else:
        display = np.where(np.isin(masks, kept_labels), masks, 0)
    return display, counts
