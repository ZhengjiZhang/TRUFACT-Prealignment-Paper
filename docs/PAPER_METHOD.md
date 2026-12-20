# Automated pre-alignment in TRU-FACT

The paper edition implements the triangle search, geometric verification,
refinement and 2D SomaPrint assessment illustrated in the automated
pre-alignment figure. This document records the numerical choices needed to
run the software, including details of the figure workflow that a short
Methods description may omit. The protocol identifier is
`trufact-automated-prealignment-1`.

[Desktop guide](../desktop/README.md) · [Validation and limitations](PAPER_VALIDATION.md)

## Try it

In the desktop application, open the two M1 TIFFs under **example_data**.
Keep the original pixel scale for segmentation, **Auto-detect scale** on
and **Enable SomaPrint** checked. Under **Alignment**, use **Restore paper
search settings** if **Search · Custom** is displayed. This resets the
geometric search, leaving segmentation, calibration and SomaPrint controls
alone. Press **Run**. Inspect **Alignment**, click a candidate cell to
locate its pair, and check the rounds in **Statistics**.

With the source installed, the equivalent single-plane command from the
project root is

```powershell
python run_pipeline.py --invivo desktop/src/trufact_desktop/example_data/in_vivo_M1_2P.tif --exvivo desktop/src/trufact_desktop/example_data/ex_vivo_M1_2P.tif --out results/m1 --paper-overlays
```

Use a fresh output directory for each run. With a stack, use
`--z-range 11 15 1` for planes 11 through 15 inclusive. The GUI labels
planes from 1. The configuration field `in_plane` and channel indices start
at 0. Only one in-vivo plane is compared per run. For the supplied Dataset2
in-vivo stack choose plane 33 in the desktop or use its separately extracted
one-plane file on plane 1. Neither the recommended plane nor an expected depth
enters the score.

## Reproducible inputs

The two maps contain the centroids of retained masks in their respective
original pixel grids. For the image-based checks, the defaults are
Cellpose-SAM (`cpsam`), original image scale (no diameter specified),
1st and 99th percentile normalization, flow threshold 0.8, cell probability
threshold −1 and an inclusive area filter of 15–800 px² on each side. These
are the input preparation settings used here. The geometric method also
accepts externally supplied masks. Masks should correspond to the selected
plane and occupy the same pixel grid as its image. Keep masks along with
input pixels and settings when exact centroid identities matter. Re-segmenting
a resampled crop can give a different cell map from resampling its original
labels.

A column vector is `p = (row, column)` in zero-based pixels. In the mirrored
search first replace the in-vivo column with `width - 1 - column`. Then
`q = s R p + t` in ex-vivo pixels. Rows of an array use
`Q = s * (P @ R.T) + t`. The public translations are `Tx = t[1]` and
`Ty = t[0]`. Keep the flip flag and the original in-vivo width with the
matrix. Changing the displayed reference frame does not change this transform.

### Reuse the same labels

To revisit a completed analysis, save its `.trufact` archive. To **run
the computation again**, save the input pixels, the original integer masks
and exported JSON. In the desktop choose **Save all images…** and check
**Include original images, registered images and label masks (TIFF)**.
The label TIFFs contain integer values before area filtering. The colored
cell map and registered images serve different purposes.

The desktop mask importer and CLI accept 2D integer NPY masks. Here is a
conversion example for ex-vivo plane 17. Set `run` to the folder saved by
**Save all images…**. Change the plane number to match your data.

```python
from pathlib import Path
import numpy as np
import tifffile

run = Path("my_saved_figures")
z = 17
files = [
    (run / "inputs" / "in_vivo_labels.tif", "in_vivo.npy"),
    (run / "planes" / f"plane_{z:03d}" / "ex_vivo_labels.tif",
     f"ex_vivo_z{z:03d}.npy"),
]
out = run / f"labels_for_z{z:03d}"
arrays = [(tifffile.imread(path), name) for path, name in files]
for labels, name in arrays:
    if labels.ndim != 2 or labels.dtype.kind not in "iu" or labels.min() < 0:
        raise ValueError(f"Expected a non-negative integer label image for {name}")
out.mkdir(exist_ok=False)
for labels, name in arrays:
    with (out / name).open("xb") as f:
        np.save(f, labels, allow_pickle=False)
```

Open the original images on their original planes. Use **Add masks…** on
each side and check the assignment before running. With a single extracted
ex-vivo image, assign the matching mask to its only plane. With an intact
stack, keep the original 1-based plane number in the filename. For an
identical subset, supply all analyzed masks, restrict the search to the
same planes, and restore the same area, registration and SomaPrint settings.
Confirm the mask sources in the results. A missing mask may trigger a
cache lookup or new segmentation.

## Search per ex-vivo plane

1. Compute `s0 = sqrt(median(ex-vivo area) / median(in-vivo area))` from
   retained masks. The default candidate interval is `[0.8 s0, 1.2 s0]`.
   A manual starting scale or a ratio of calibrated pixel sizes changes the
   search prior. The tolerance is a fraction of that starting value.
2. Form triangles from each cell and every pair of its nearest neighbors,
   using 15 neighbors in vivo and 20 ex vivo when available. Remove duplicate
   vertex triples. Sort lengths as `L1 ≥ L2 ≥ L3`. Match vertices by the
   rank of the opposite edge. Exclude degenerate triangles, `L3/L1 < 0.08`
   and `(L2 − L3)/L1 < 0.12`. Equality at either ratio cutoff is retained.
   This last condition is specific to the two shorter sides. Small centroid
   changes can swap their order and therefore exchange the corresponding
   vertices. This can change orientation votes and the shortlist.
3. Find the 30 nearest ex-vivo descriptors `(L2/L1, L3/L1)` for each
   in-vivo triangle across the entire plane. The implementation stores both
   maps' ratios in the same reversed column order, which preserves Euclidean
   distances. Keep descriptor distances strictly below 0.10. The figure
   workflow checks that the ex-vivo to in-vivo longest-side ratio lies
   inside the candidate interval. Fit a least-squares similarity to the
   three corresponding vertices and apply the interval to its fitted scale
   as well.
4. Do this for the original and horizontally reflected maps. Every eligible
   transform is scored on the entire in-vivo map. Count distinct nearest
   ex-vivo cells reached at distances strictly below 12 ex-vivo pixels.
   The CPU and CUDA paths use the same candidate coverage. Spatial indices,
   caching and parallel scoring reduce work. No random hypothesis cap or
   truncated clustering pool is applied by default.
5. Let `d` be the median ex-vivo nearest-neighbor distance. Describe each
   pose by its action on two probe points, each displaced from the source
   centroid along a different axis by 0.3 times the mean row/column span.
   In descending inlier order, group nearby poses around unassigned seeds
   within a radius of `4d` in the resulting four coordinates. Use the
   highest-inlier seed as representative. **Per orientation**, verify the
   union of the ten leading groups by seed inliers and the ten leading groups
   by vote count. The union has at most 20 entries for each of the two
   independent searches. Groups present in both lists are verified once.

## Verification and refinement

For each transformed in-vivo cell consider ex-vivo centers within `1.5d`.
For each of its ten neighbor vectors, measure the error to the closest
ex-vivo neighbor vector. Average the four smallest errors. The ex-vivo
vector cache covers a radius of 1.3 times the 95th percentile of source
neighborhood radii at the upper scale bound. Keep the best target per source
when the mean error is strictly below `0.2d`. Resolve duplicate target claims
in increasing error order. These are **verification pairs**.

Select the representative with the largest number of verification pairs
across both searches. On an exact score tie the earlier tested candidate
wins, with the as-acquired orientation tested first. Save this transform as
`coarse_transform`. Recompute correspondences and refit the similarity up
to five times. Stop if fewer than three pairs remain or if all changes are
small enough (relative scale below 0.001, rotation below 0.05° and translation
below `0.01d`). Refinement is free to move the scale. Save the result as
`final_transform` and use it to initialize full 2D SomaPrint.

## Matching, assessment and depth ranking

Default SomaPrint settings use 15 initial and 10 anchor neighbors, 100 and
250 µm neighborhood parameters, a learning rate of 0.05 in both stages,
3–10 iterations and method 1. The historical runs used 1.31 µm per in-vivo
pixel as a processing parameter. For new data, check the actual calibration.
The conversion for SomaPrint distances in target coordinates is in-vivo
µm/px divided by fitted scale. Independent TIFF calibration describes the
specimen grid and may differ after tissue processing. See the
[SomaPrint implementation notes](../somaprint/README_devnotes.md).

- A completed result is **supported** if at least two valid rounds exist
  and `count[i+1] ≥ 0.90 × count[i]` for every adjacent pair of rounds.
  A single larger decrease fails this test even if counts later recover.
- Other assessed alignments are **uncertain**. An incomplete statistical
  fit has no final pair count. User cancellation, disabled matching and a
  failure to find a transform are reported separately. A missing result
  cannot be read as a measured zero. Raw historical labels remain available.
- Rank supported planes first, then completed uncertain planes, in decreasing
  order of the number of **final accepted SomaPrint pairs** within each group.
  Final verification count breaks ties, followed by original plane order.
  Incomplete SomaPrint results with a transform follow completed ones.
  Ranking uses no depth prior, adjacent-plane smoothing or manual landmarks.

The number of inliers, geometric verification pairs, pairs in the last
iteration and final statistically selected pairs can all differ. Visual
review of alignment, cell locations and neighboring planes remains essential.
False positives and false negatives are possible even for dense cell maps.

## Audit a run

Open **Plane details** to compare the selected and refined parameters. In
**Export**, include JSON. The CLI writes `result.json` and `config.json`.
The `method` record describes fixed constants and flags deviations from
default search and assessment options. Consult `pipeline_config` for
segmentation, scale, calibration, backend and full matching parameters.
A default search alone does not establish identical inputs. In each aligned
plane, `search` records the interval, counts of scored and clustered candidates,
verified groups and refits. Historical files may lack these records.

For the CLI, `--paper-overlays` adds `pose_selected_*.png` and
`pose_refined_*.png` to the planes rendered by `--figures` (top three by
default, or `--figures all`). The former corresponds to the selected
triangle transform illustrated in panels C–F. The latter shows the image
registration used for full matching. For programmatic reuse, retain the
JSON coordinates, calibrated input files and run configuration.
