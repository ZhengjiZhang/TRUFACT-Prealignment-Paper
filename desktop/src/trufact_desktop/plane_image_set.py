"""Full-frame images for the selected in-vivo and ex-vivo plane pair."""
from dataclasses import dataclass
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .alignment_image import AlignmentImage, ImageOptions
from .cell_map_image import CellMapImage


ALIGNMENT_TYPES = (
    ("inv", "01_in-vivo_original"),
    ("ex", "02_ex-vivo_original"),
    ("forward", "03_in-vivo_aligned-to_ex-vivo"),
    ("reverse", "04_ex-vivo_aligned-to_in-vivo"),
    ("overlay", "05_overlay_in_ex-vivo_frame"),
    ("overlay_in", "06_overlay_in_in-vivo_frame"),
    ("comparison", "07_alignment_comparison_in_ex-vivo_frame"),
    ("comparison_in", "08_alignment_comparison_in_in-vivo_frame"),
)


@dataclass(frozen=True)
class PlaneImageSet:
    data: AlignmentImage
    cell_map: CellMapImage | None = None
    registered_tiff_format: str = "tif_display"

    def __post_init__(self):
        if self.cell_map is not None and (self.cell_map.plane != self.data.record["plane"]
                or self.cell_map.dimensions("frame") != self.data.ex.shape[::-1]):
            raise ValueError("The cell map must belong to the selected ex-vivo plane and pixel grid.")
        if self.registered_tiff_format not in ("tif_display", "tif"):
            raise ValueError("Choose display contrast or analysis intensities for the registered TIFFs.")

    @property
    def folder_name(self):
        stem = Path(self.data.names[1]).stem
        stem = re.sub(r"^ex[-_ ]?vivo[-_ ]*", "", stem, flags=re.IGNORECASE)
        stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", stem).strip(" ._-") or "alignment"
        if re.match(r"^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])\.", stem, re.IGNORECASE):
            stem = "_" + stem
        return f'{stem[:80]}_in-z{self.data.in_plane:03d}_ex-z{self.data.record["plane"]:03d}'

    def _entries(self):
        image_types = ALIGNMENT_TYPES
        if self.cell_map is not None:
            image_types += (("cells", "09_cell_matches"),)
        for image_type, stem in image_types:
            for fmt in ("png", "tif"):
                yield image_type, fmt, f"{stem}.{fmt}"

    @property
    def filenames(self):
        return tuple(name for _, _, name in self._entries())

    def write(self, folder):
        """Publish a complete new directory after every image has been written."""
        folder = Path(folder)
        if folder.exists():
            raise FileExistsError(f"Folder already exists. Choose a new folder name: {folder}")
        folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder.parent, prefix=".trufact-images-") as temporary:
            staged = Path(temporary) / "images"
            staged.mkdir()
            for kind, fmt, name in self._entries():
                if kind == "cells":
                    self.cell_map.write("frame", None, fmt, staged / name,
                                        calibration=self.data.calibrations.get("exvivo"))
                else:
                    encoding = self.registered_tiff_format if fmt == "tif" and kind in ("forward", "reverse") else fmt
                    self.data.write(ImageOptions(kind, encoding), staged / name)
            if folder.exists():
                raise FileExistsError(f"Folder already exists. Choose a new folder name: {folder}")
            staged.rename(folder)
