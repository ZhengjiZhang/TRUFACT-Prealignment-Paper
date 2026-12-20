"""Verify and stage the maintainer's extracted M1 2P green-channel examples.

Usage: python desktop/packaging/prepare_examples.py PATH_TO_2_M1_2P_WangEtAl_Fig2
Requires originals plus Example_M1_2P_green/*.tif. All source files stay unchanged;
the already extracted single-channel TIFFs are copied byte-for-byte.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import tifffile

SOURCES = {
    "in_vivo_M1_2P.tif": ("invivo_S1H1AVG_160um-zoom2-biColor_00001_flippixellength_1d31.tif", 0),
    "ex_vivo_M1_2P.tif": ("exvivoS1H1_z160_confocal_maxzproj3.tif", 1),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    output = Path(__file__).resolve().parents[1] / "src/trufact_desktop/example_data"
    records = []
    for filename, (name, channel) in SOURCES.items():
        source = args.source / name
        extracted = args.source / "Example_M1_2P_green" / filename
        with tifffile.TiffFile(source) as tf:
            series = tf.series[0]
            if series.axes != "CYX" or series.shape[0] <= channel:
                raise ValueError(f"Unexpected source layout: {name}")
            color = np.max(tf.imagej_metadata["LUTs"][channel], axis=1).tolist()
            if color != [0, 255, 0]:
                raise ValueError(f"Expected green channel in {name}")
            expected = series.asarray()[channel]
        with tifffile.TiffFile(extracted) as tf:
            actual = tf.asarray()
            if len(tf.pages) != 1 or tf.series[0].axes != "YX":
                raise ValueError(f"Not a single-channel plane: {filename}")
            if actual.dtype != expected.dtype or not np.array_equal(actual, expected):
                raise ValueError(f"Pixel mismatch: {filename}")
            metadata = tf.imagej_metadata
            tags = tf.pages[0].tags
            resolution = {key: tags[key].value for key in ("XResolution", "YResolution", "ResolutionUnit") if key in tags}
        records.append(dict(file=filename, source_file=name,
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            source_channel_zero_based=channel, channel_identification="ImageJ LUT [0, 255, 0]",
            shape_yx=list(actual.shape), dtype=str(actual.dtype),
            pixel_sha256=hashlib.sha256(actual.tobytes()).hexdigest(),
            sha256=hashlib.sha256(extracted.read_bytes()).hexdigest(),
            output_resolution=resolution, output_imagej_metadata=metadata,
            calibration_note=("Use 1.31 um/px from the original in-vivo filename for SomaPrint. "
                "Embedded TIFF resolution differs and is preserved, not corrected."
                if filename.startswith("in_") else "Original extracted TIFF metadata preserved; not independently calibrated.")))
    output.mkdir(parents=True, exist_ok=True)
    for filename in SOURCES:
        shutil.copy2(args.source / "Example_M1_2P_green" / filename, output / filename)
    record = Path(__file__).resolve().parent / "sample_records/01_one_plane_to_plane.json"
    record.write_text(json.dumps(dict(
        dataset="2_M1_2P_WangEtAl_Fig2",
        operation="Copy existing single-channel green extractions byte-for-byte; verify against original channels; preserve metadata",
        images=records), indent=2) + "\n", encoding="utf-8")
    print("Verified and copied:", ", ".join(SOURCES))


if __name__ == "__main__":
    main()
