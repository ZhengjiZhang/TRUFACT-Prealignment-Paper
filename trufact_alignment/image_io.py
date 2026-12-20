"""Intensity decoding for ordinary images, shared by previews and segmentation."""
import numpy as np


def read_intensity_image(source, *, native_scalar=False):
    """Read PNG/JPEG/BMP as float32; colour max, alpha composited on black.

    Palette entries are colours, not intensities. Scalar images retain their
    precision, including 16-bit PNG, instead of passing through 8-bit RGB.
    native_scalar returns decoded scalar values in their storage type for export.
    """
    from PIL import Image

    with Image.open(source) as image:
        if image.mode in ("1", "L", "I", "F") or image.mode.startswith("I;16"):
            pixels = np.array(image)
            intensity = pixels if native_scalar else pixels.astype(np.float32)
            # PNG can encode transparency as one scalar value (tRNS), without
            # a separate alpha channel. Compare before any colour conversion.
            transparent = image.info.get("transparency")
            if transparent is not None:
                intensity[pixels == transparent] = 0
            return intensity

        # Also handles P/PA palettes, LA and RGB colour-key transparency.
        rgba = np.asarray(image.convert("RGBA"), dtype=np.float32)
        return rgba[..., :3].max(axis=-1) * (rgba[..., 3] / 255.0)
