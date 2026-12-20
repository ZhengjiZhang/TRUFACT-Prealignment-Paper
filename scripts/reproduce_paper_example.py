"""Rebuild the cropped somatosensory example from the public Dataset2 stacks.

Run from the source root with python -m scripts.reproduce_paper_example.
The crop recipe is input preparation. The registration itself has no access
to any expected transform or cell pairing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
import tifffile

ROOT = Path(__file__).resolve().parents[1]
MASKS = ROOT / "tests/fixtures/paper_dataset2_masks.npz"
PIXEL_HASHES = (
    "a2954838b9e0d0c24a7cf3c8e7e328f81ea5e4a90bad5924baff24f331fdc209",
    "d81edac30f9b80cbfdb65b0caf53f1ec61e56fb67b6f9c8037ed7a24252a2590",
)


def crop_coordinates():
    """Pull the 280² example from plane 33 using the recovered crop geometry."""
    angle = np.deg2rad(25.0)
    c, s = np.cos(angle), np.sin(angle)
    linear = 0.8 * np.array([[c, -s], [s, c]])
    # Estimated against the original panel input, in zero-based (row, column).
    translation = np.array([[36.86401099], [-132.56634061]])
    points = np.indices((280, 280)).reshape(2, -1)
    return np.linalg.solve(linear, points - translation).reshape(2, 280, 280)


def load_images(examples):
    folder = Path(examples) / "03_stack_to_stack_Dataset2"
    files = (folder / "in_vivo_Dataset2_z033.tif", folder / "ex_vivo_Dataset2_zstack.tif")
    if not all(p.is_file() for p in files):
        raise ValueError("Point --examples to example_data from the complete release ZIP or the separate example ZIP.")
    a = tifffile.imread(files[0])
    with tifffile.TiffFile(files[1]) as tif:
        b = tif.pages[27].asarray()
    for image, digest, path in zip((a, b), PIXEL_HASHES, files):
        if image.dtype.kind != "u" or image.itemsize != 2 or hashlib.sha256(
                image.astype("<u2", copy=False).tobytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected pixels in {path.name}. Use the unmodified example data.")
    return a, b


def prepare(examples, out):
    a, b = load_images(examples)
    coordinates = crop_coordinates()
    image = map_coordinates(a, coordinates, order=1, output=np.float32)
    with np.load(MASKS, allow_pickle=False) as f:
        # Transfer the original labels, including fragments at the crop boundary.
        am = map_coordinates(f["in_vivo"], coordinates, order=0)
        bm = f["ex_vivo"]
    out.mkdir(parents=True, exist_ok=False)
    inputs = out / "inputs"
    inputs.mkdir()
    tifffile.imwrite(inputs / "in_vivo_crop.tif", image, metadata=None)
    tifffile.imwrite(inputs / "ex_vivo_plane28.tif", b, metadata=None)
    np.save(inputs / "in_vivo_masks.npy", am, allow_pickle=False)
    np.save(inputs / "ex_vivo_masks.npy", bm, allow_pickle=False)
    settings = {"seg_invivo": {"min_area": 0}}
    (inputs / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    return inputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, default=ROOT / "desktop/src/trufact_desktop/example_data",
                        help="Extracted example_data directory containing 03_stack_to_stack_Dataset2")
    parser.add_argument("--out", type=Path, default=Path("results/paper-example"), help="A new directory")
    parser.add_argument("--backend", choices=("numba", "cuda", "auto"), default="numba")
    args = parser.parse_args(argv)
    try:
        folder = prepare(args.examples, args.out)
    except FileExistsError:
        parser.error("The output already exists. Choose another --out directory.")
    except (ValueError, OSError, IndexError) as exc:
        parser.error(str(exc))

    from run_pipeline import main as run
    results = args.out / "analysis"
    status = run(["--invivo", str(folder / "in_vivo_crop.tif"),
                  "--exvivo", str(folder / "ex_vivo_plane28.tif"),
                  "--invivo-masks", str(folder / "in_vivo_masks.npy"),
                  "--exvivo-masks", str(folder / "ex_vivo_masks.npy"),
                  "--params", str(folder / "settings.json"), "--no-cache",
                  "--backend", args.backend, "--workers", "1", "--out", str(results),
                  "--paper-overlays"])
    if status:
        return status
    report = json.loads((results / "result.json").read_text(encoding="utf-8"))
    if not report["ranking"]:
        raise SystemExit("No transform found. Review the failure record in analysis/result.json.")
    record = report["ranking"][0]
    print(f"Retained centroids: {report['n_invivo_cells']} in vivo, {record['n_ex_cells']} ex vivo")
    print(f"Selected: {record['coarse_inliers']} inliers, {record['coarse_verify']} verification pairs")
    print(f"Selected and refined overlays: {results.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
