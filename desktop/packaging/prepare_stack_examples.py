"""Prepare the two optional green-channel stack examples from their source folders."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import tifffile


def save(folder, name, pixels, *, source, channel, resolution=None, metadata=None):
    path = folder / name
    axes = "ZYX" if pixels.ndim == 3 else "YX"
    tifffile.imwrite(path, pixels, imagej=True, photometric="minisblack",
                     metadata={"axes": axes, **(metadata or {})},
                     resolution=resolution, compression="deflate")
    with tifffile.TiffFile(path) as check:
        if check.series[0].axes != axes or not np.array_equal(check.asarray(), pixels):
            raise ValueError(f"Pixel verification failed for {name}")
    return dict(file=name, source=source.name, source_channel_zero_based=channel,
                shape=list(pixels.shape), dtype=str(pixels.dtype),
                pixel_sha256=hashlib.sha256(pixels.tobytes()).hexdigest())


def write_examples(wang, dataset2, output):
    one = output / "02_one_plane_to_stack"
    both = output / "03_stack_to_stack_Dataset2"
    for folder in (one, both):
        folder.mkdir(parents=True, exist_ok=True)
    jpg, = wang.glob("invivo_*.jpg")
    with Image.open(jpg) as im:
        if im.mode != "RGB":
            raise ValueError("Expected an RGB in-vivo JPEG")
        pixels = np.asarray(im)[..., 1].copy()
    records = [save(one, "in_vivo_single_plane.tif", pixels, source=jpg, channel=1)]
    combined = wang / "combined_green_zstack.tif"
    with tifffile.TiffFile(combined) as tf:
        green = tf.asarray()
    singles = sorted(wang.glob("*_z[0-9][0-9][0-9].tif"))
    if len(singles) != len(green) or not singles:
        raise ValueError("Missing ex-vivo source planes")
    for z, raw in enumerate(singles, 1):
        if not raw.stem.endswith(f"_z{z:03}") or not np.array_equal(tifffile.imread(raw)[..., 1], green[z-1]):
            raise ValueError(f"Combined green stack disagrees with {raw.name}")
    records.append(save(one, "ex_vivo_zstack_22_planes.tif", green.astype(np.uint16),
                        source=combined, channel=0))
    if not np.array_equal(green, green.astype(np.uint16)):
        raise ValueError("Green stack cannot be stored losslessly as uint16")
    record_dir = Path(__file__).resolve().parent / "sample_records"
    (record_dir / f"{one.name}.json").write_text(json.dumps(records, indent=2) + "\n")

    records = []
    for role, prefix, step in (("in_vivo", "invivo", 5), ("ex_vivo", "exvivo", 2)):
        path, = dataset2.glob(f"Dataset2_{prefix}_Step*.tif")
        with tifffile.TiffFile(path) as tf:
            series = tf.series[0]
            ij = tf.imagej_metadata
            channels = [i for i, lut in enumerate(ij["LUTs"])
                        if np.max(lut, axis=1).tolist() == [0, 255, 0]]
            if series.axes != "ZCYX" or len(channels) != 1:
                raise ValueError(f"Cannot identify the green Z stack in {path.name}")
            channel = channels[0]
            pixels = np.stack([series.pages[z * series.shape[1] + channel].asarray()
                               for z in range(series.shape[0])])
            res = tuple(tf.pages[0].tags[k].value for k in ("XResolution", "YResolution"))
            meta = {k: ij[k] for k in ("cf", "c0", "c1", "vunit") if k in ij}
            meta["unit"] = "micron"
        records.append(save(both, f"{role}_Dataset2_zstack.tif", pixels, source=path,
                            channel=channel, resolution=res, metadata={**meta, "spacing": step}))
        if role == "in_vivo":
            records.append(save(both, "in_vivo_Dataset2_z033.tif", pixels[32], source=path,
                                channel=channel, resolution=res, metadata=meta))
            records[-1]["source_plane_one_based"] = 33
    (record_dir / f"{both.name}.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wang_folder", type=Path)
    parser.add_argument("dataset2_folder", type=Path)
    args = parser.parse_args()
    write_examples(args.wang_folder, args.dataset2_folder,
                   Path(__file__).resolve().parents[1] / "src/trufact_desktop/example_data")
