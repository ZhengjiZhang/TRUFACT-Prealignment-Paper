"""Export the selected registration on pixel grids independent of the Qt viewport."""
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin
import tifffile


IMAGES = {
    "overlay": ("Color overlay (ex-vivo frame)", "overlay"),
    "overlay_in": ("Color overlay (in-vivo frame)", "overlay_in_in-vivo_frame"),
    "forward": ("In-vivo aligned to ex-vivo", "invivo-on-exvivo"),
    "reverse": ("Ex-vivo aligned to in-vivo", "exvivo-on-invivo"),
    "inv": ("Original in-vivo plane", "original-invivo"),
    "ex": ("Original ex-vivo plane", "original-exvivo"),
    "comparison": ("Three-panel comparison (ex-vivo frame)", "comparison"),
    "comparison_in": ("Three-panel comparison (in-vivo frame)", "comparison_in_in-vivo_frame"),
}
EXTENSION = {"png": ".png", "png16": ".png", "jpg": ".jpg", "tif": ".tif", "tif_display": ".tif"}
OVERLAYS = ("overlay", "overlay_in")
COMPARISONS = ("comparison", "comparison_in")
COLOR_IMAGES = OVERLAYS + COMPARISONS


def image_frame(image):
    return "invivo" if image in ("inv", "reverse", "overlay_in", "comparison_in") else "exvivo"


def tiff_resolution(calibration):
    """TIFF resolution tags for one native specimen grid."""
    if not calibration:
        return dict(resolution=None, resolutionunit="NONE")
    pitches = (calibration["x_um"], calibration["y_um"])
    # TIFF RATIONAL stores an unsigned 32-bit numerator and denominator.
    if not all(10000 / 0xffffffff <= pitch <= 10000 * 0xffffffff for pitch in pitches):
        raise ValueError("TIFF cannot represent that pixel size. Check the value in µm/px "
                         "or leave it blank to export in pixels.")
    return dict(resolution=tuple(10000 / pitch for pitch in pitches), resolutionunit="CENTIMETER")


def registration_matrix(record, width, *, inverse=False):
    """Map in-vivo pixel centers (row, column) to ex-vivo, or invert the entire pose."""
    matrix = record["scale"] * np.asarray(record["R"], dtype=float)
    offset = np.array(record["t"], dtype=float)
    if record["flip"]:
        offset += matrix[:, 1] * (width - 1)
        matrix[:, 1] *= -1
    if inverse:
        matrix = np.linalg.inv(matrix)
        offset = -matrix @ offset
    return matrix, offset


@dataclass(frozen=True)
class ImageOptions:
    image: str = "overlay"
    format: str = "png"
    area: str = "frame"
    parameters: bool = False


@dataclass
class AlignmentImage:
    inv: np.ndarray
    ex: np.ndarray
    record: dict
    levels: tuple
    opacity: float
    visible: tuple
    view_range: tuple
    in_plane: int
    names: tuple
    channels: tuple
    context: str
    reference_frame: str = "exvivo"
    calibrations: dict = field(default_factory=dict)

    @classmethod
    def from_window(cls, window):
        ctrl = window.aligner
        view, record = ctrl.view, ctrl.view.record
        if not record or not record.get("ok"):
            raise ValueError("No result is displayed for this plane.")
        # Copy only the pose, never the full SomaPrint record. The plane arrays
        # belong to the analyzed snapshot even if the input controls have changed.
        pose = {key: record[key] for key in ("plane", "scale", "theta", "tx", "ty", "flip")}
        pose.update(R=np.array(record["R"], float), t=np.array(record["t"], float))
        snap = getattr(ctrl, "result_snapshot", None)
        in_plane = snap["in_plane"] if snap else getattr(window, "in_plane", 1)
        run = snap if snap else getattr(window, "payload", {})
        sizes = run.get("pixel_size_um", {})
        calibrations = {}
        arrays, names, channels = [], [], []
        for role, plane, item in (("invivo", in_plane, view.in_item), ("exvivo", pose["plane"], view.ex_item)):
            if snap:
                source = snap[role]
                arrays.append(source.original_plane(plane - 1))
                path = source.plane_path(plane - 1)
                channels.append(source.plane_channel(plane - 1))
            elif hasattr(window, "items"):
                info = window.items[role, plane]
                arrays.append(window.arrays[info["array"]])
                path = info["source"]
                channels.append(info["channel"])
            else:
                arrays.append(item.image)
                path = ""
                channels.append(None)
            names.append(Path(path).name)
            pitch = sizes.get(role, {}).get(str(path))
            if type(pitch) in (float, int) and np.isfinite(pitch) and pitch > 0:
                origin = "in_vivo_setting" if role == "invivo" else "user_confirmed"
                calibrations[role] = dict(x_um=pitch, y_um=pitch, source=origin)
        return cls(*arrays, pose, tuple(tuple(i.getLevels()) for i in (view.in_item, view.ex_item)),
                   view.opacity.value() / 100, (view.in_on.isChecked(), view.ex_on.isChecked()),
                   tuple(tuple(v) for v in view.view.viewRange()), in_plane, tuple(names), tuple(channels),
                   view.notice.text() + "\n" + view.result_header.plain_text, view.reference_frame.currentData(),
                   calibrations)

    @property
    def overlay_key(self):
        return "overlay_in" if self.reference_frame == "invivo" else "overlay"

    @property
    def transform_text(self):
        r = self.record
        return (f'Scale {r["scale"]:.4f}   |   Angle {r["theta"]:.2f}°   |   '
                f'Tx {r["tx"]:.1f} px   |   Ty {r["ty"]:.1f} px   |   Flip {"Yes" if r["flip"] else "No"}')

    def filename(self, opt):
        stem = Path(self.names[1]).stem
        stem = re.sub(r"^ex[-_ ]?vivo[-_ ]*", "", stem, flags=re.I) or "alignment"
        parts = [stem, f'z{self.record["plane"]:03d}', IMAGES[opt.image][1]]
        if opt.area != "frame":
            parts.append({"union": "uncropped", "crop": "crop"}[opt.area])
        if opt.parameters:
            parts.append("with-params")
        if opt.format == "png16":
            parts.append("16bit")
        if opt.format == "tif" and opt.image in ("forward", "reverse"):
            parts.append("intensity-float32")
        return "_".join(parts) + EXTENSION[opt.format]

    def grid(self, opt):
        """Integer bounds in reference pixels, exclusive of the bottom/right edge."""
        in_grid = image_frame(opt.image) == "invivo"
        h, w = self.inv.shape if in_grid else self.ex.shape
        rect = (0, 0, h, w)
        if opt.area == "frame":
            return rect
        if opt.area == "crop" and image_frame(opt.image) != self.reference_frame:
            raise ValueError("Current view requires the same reference frame as the displayed alignment.")
        if opt.image in COLOR_IMAGES and opt.area in ("union", "crop"):
            matrix, offset = registration_matrix(self.record, self.inv.shape[1], inverse=in_grid)
            ih, iw = self.ex.shape if in_grid else self.inv.shape
            edges = np.array([[0, 0], [0, iw], [ih, 0], [ih, iw]], float) - .5
            corners = edges @ matrix.T + offset + .5
            top, left = np.floor(corners.min(axis=0)).astype(int)
            bottom, right = np.ceil(corners.max(axis=0)).astype(int)
            rect = (min(0, top), min(0, left), max(h, bottom), max(w, right))
        if opt.area == "crop":
            (x0, x1), (y0, y1) = self.view_range
            # Include exactly the pixel centers inside the visible half-open rectangle.
            top, left, bottom, right = rect
            rect = (max(top, int(np.ceil(y0 - .5))), max(left, int(np.ceil(x0 - .5))),
                    min(bottom, int(np.ceil(y1 - .5))), min(right, int(np.ceil(x1 - .5))))
            if rect[2] <= rect[0] or rect[3] <= rect[1]:
                raise ValueError("The current view is outside the image. Choose a full frame or reset the view.")
        return tuple(map(int, rect))

    def dimensions(self, opt):
        top, left, bottom, right = self.grid(opt)
        width = (right - left) * (3 if opt.image in COMPARISONS else 1)
        height = bottom - top
        if opt.parameters:
            height += _band_height(width)
        return width, height

    def pixels(self, opt, preview_limit=None):
        """Make a thumbnail or a full native-grid output. Preview never becomes input to a save."""
        top, left, bottom, right = self.grid(opt)
        width, height = right - left, bottom - top
        cols = 3 if opt.image in COMPARISONS else 1
        if preview_limit:
            real_width, real_height = self.dimensions(opt)
            factor = min(1., preview_limit / max(real_width, real_height))
            size = (max(1, round(width * factor)), max(1, round(height * factor)))
        else:
            size = (width, height)
        raw = opt.image in ("inv", "ex")
        on_in = image_frame(opt.image) == "invivo"
        numerical = opt.format in ("tif", "png16") and opt.image not in COLOR_IMAGES
        if raw:
            source = self.inv if on_in else self.ex
            region = source[top:bottom, left:right]
            if preview_limit:
                # Sample from original integer data without converting wide raw TIFFs for storage.
                rows = np.minimum(((np.arange(size[1]) + .5) * height / size[1]).astype(int), height - 1)
                columns = np.minimum(((np.arange(size[0]) + .5) * width / size[0]).astype(int), width - 1)
                region = region[np.ix_(rows, columns)]
            if numerical and not preview_limit:
                return region.astype(np.uint16, copy=False) if opt.format == "png16" else region
            return _display(region, self.levels[0 if on_in else 1])

        step = np.array([height / size[1], width / size[0]])
        origin = np.array([top, left], float)

        def sample(source, mapping, translation):
            # Pillow uses x/y pixel edges; the stored pose acts on row/column centers.
            shift = mapping @ (origin - .5) + translation + .5
            linear = (mapping * step)[::-1, ::-1]
            coeff = (linear[0, 0], linear[0, 1], shift[1], linear[1, 0], linear[1, 1], shift[0])
            image = Image.fromarray(np.asarray(source, dtype=np.float32))
            warped = image.transform(size, Image.Transform.AFFINE, coeff,
                                      Image.Resampling.BILINEAR, fillcolor=float("nan"))
            return np.asarray(warped)

        # Sample the moving image once from original pixels at reference-grid centers.
        to_source, offset = registration_matrix(self.record, self.inv.shape[1], inverse=not on_in)
        warped = sample(self.ex if on_in else self.inv, to_source, offset)
        if opt.image in ("forward", "reverse"):
            return warped if numerical and not preview_limit else _display(warped, self.levels[1 if on_in else 0])
        fixed = sample(self.inv if on_in else self.ex, np.eye(2), np.zeros(2))
        in_values, ex_values = (fixed, warped) if on_in else (warped, fixed)
        green = _display(in_values, self.levels[0])
        magenta = _display(ex_values, self.levels[1])
        rgb = np.zeros((*green.shape, 3), np.uint8)
        if self.visible[0]:
            rgb[..., 1] = np.rint(green * self.opacity).astype(np.uint8)
        if self.visible[1]:
            rgb[..., 0] = rgb[..., 2] = magenta
        if cols == 3:
            return np.concatenate((rgb, np.repeat(green[..., None], 3, axis=2),
                                   np.repeat(magenta[..., None], 3, axis=2)), axis=1)
        if opt.parameters:
            text = "In-vivo to ex-vivo: " + self.transform_text if on_in else self.transform_text
            return _add_parameters(rgb, text)
        return rgb

    def metadata(self, opt):
        matrix, offset = registration_matrix(self.record, self.inv.shape[1])
        pose = {k: self.record[k] for k in ("scale", "theta", "tx", "ty", "flip")}
        width, _ = self.dimensions(opt)
        in_grid = image_frame(opt.image) == "invivo"
        top, left, _, _ = self.grid(opt)
        mappings = {"in_vivo": (matrix, offset), "ex_vivo": (np.eye(2), np.zeros(2))}
        if in_grid:
            inverse = np.linalg.inv(matrix)
            mappings = {"in_vivo": (np.eye(2), np.zeros(2)), "ex_vivo": (inverse, -inverse @ offset)}
        to_grid = {name: dict(matrix=m.tolist(), offset=(b - [top, left]).tolist())
                   for name, (m, b) in mappings.items()}
        # A montage or annotated figure has no single continuous specimen grid.
        calibration = (None if opt.image in COMPARISONS or opt.parameters
                       else self.calibrations.get(image_frame(opt.image)))
        metadata = dict(image=IMAGES[opt.image][0], area=opt.area, forward_transform=pose,
                    physical_calibration=calibration,
                    header_rows=_band_height(width) if opt.parameters else 0,
                    grid="in-vivo" if in_grid else "ex-vivo", source_to_local_grid_rc=to_grid,
                    origin_row_col=[top, left], pixel_coordinates="zero-based pixel centers",
                    invivo_to_exvivo_matrix_rc=matrix.tolist(), invivo_to_exvivo_offset_rc=offset.tolist(),
                    in_vivo=dict(file=self.names[0], plane=self.in_plane, channel=self.channels[0],
                                 pixel_size_um=self.calibrations.get("invivo")),
                    ex_vivo=dict(file=self.names[1], plane=self.record["plane"], channel=self.channels[1],
                                 pixel_size_um=self.calibrations.get("exvivo")))
        if opt.image in ("forward", "reverse"):
            metadata["pixel_values"] = ("bilinear intensities, float32, NaN outside source"
                                        if opt.format == "tif" else "display contrast, 8-bit, black outside source")
            metadata["display_range"] = list(map(float, self.levels[0 if opt.image == "forward" else 1]))
        return metadata

    def write(self, opt, path, *, overwrite=False):
        data = self.pixels(opt)
        metadata = self.metadata(opt)
        meta = json.dumps(metadata, ensure_ascii=True)
        with image_output(path, overwrite) as stream:
            if opt.format in ("tif", "tif_display"):
                tifffile.imwrite(stream, data, photometric="rgb" if data.ndim == 3 else "minisblack",
                                 metadata=None, description=meta, **tiff_resolution(metadata["physical_calibration"]))
            elif opt.format == "jpg":
                Image.fromarray(data).save(stream, "JPEG", quality=95, subsampling=0, comment=meta.encode("ascii"))
            else:
                tags = PngImagePlugin.PngInfo()
                tags.add_text("Title", f'Alignment · Plane {self.record["plane"]}')
                tags.add_itxt("Description", self.context)
                tags.add_text("Registration", meta)
                Image.fromarray(data).save(stream, "PNG", pnginfo=tags)


@contextmanager
def image_output(path, overwrite):
    temp = tempfile.NamedTemporaryFile(prefix=".trufact-image-", suffix=".tmp", dir=path.parent, delete=False)
    name = temp.name
    try:
        with temp as stream:
            yield stream
        if overwrite:
            os.replace(name, path)
        else:
            # link fails atomically if another file appeared while rendering.
            # Windows rename already has these no-replace semantics (also on FAT/exFAT).
            if os.name == "nt":
                os.rename(name, path)
            else:
                os.link(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _display(values, levels):
    low, high = map(float, levels)
    scaled = (np.asarray(values, dtype=np.float32) - low) * (255 / max(high - low, np.finfo(float).eps))
    return np.rint(np.nan_to_num(scaled, nan=0.).clip(0, 255)).astype(np.uint8)


def _band_height(width):
    return max(1, round(width * .055))


def _add_parameters(rgb, text):
    height, width = rgb.shape[:2]
    band = _band_height(width)
    image = Image.new("RGB", (width, height + band), (20, 26, 32))
    draw = ImageDraw.Draw(image)
    font_size = max(1, round(band * .49))
    try:
        font = ImageFont.truetype("segoeuib.ttf", font_size)
    except OSError:
        font = ImageFont.load_default(size=font_size)
    length = draw.textlength(text, font=font)
    if length > width * .96:
        font = font.font_variant(size=max(1, int(font_size * width * .96 / length)))
    draw.text((width / 2, band / 2), text, font=font, anchor="mm", fill="white")
    image.paste(Image.fromarray(rgb), (0, band))
    return np.asarray(image)
