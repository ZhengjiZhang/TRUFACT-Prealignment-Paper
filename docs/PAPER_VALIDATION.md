# Paper edition verification

These checks distinguish a replay of a figure, recovery of a known synthetic
transform and operation on new user inputs. They address different questions.
See the [protocol](PAPER_METHOD.md) for defaults and the
[desktop guide](../desktop/README.md) for controls and result interpretation.

## Reproduce panels C–F from the public examples

Install the analysis packages with `python -m pip install -e . -r requirements-gui.txt`
in a dedicated Python 3.11 environment. The complete source ZIP contains all inputs.
For a Git checkout, copy both numbered folders from the separate example archive
into `desktop/src/trufact_desktop/example_data` first. Run the command below
from the folder that contains `TRUFACT_GUI.py`.

```powershell
python -m scripts.reproduce_paper_example --out results/cortex
```

If you keep the examples elsewhere, add `--examples PATH_TO_EXAMPLE_DATA`.
Choose a new
output directory. This command works on CPU and does not run Cellpose.
It writes a TIFF pair and matching integer label arrays to `inputs/`,
then sends them through the same CLI as other data. Inspect
`analysis/result.json`, `analysis/pose_selected_rank01_z001.png` and
`analysis/pose_refined_rank01_z001.png`. The analysis sees single-plane
files. Their original plane numbers in Dataset2 are **33 in vivo and 28
ex vivo**.

The example uses a 280 × 280 crop of the 512 × 512 in-vivo image after
scaling by 0.8 and rotating by 25°. The input resampling geometry was
recovered from the figure input and is fixed in the script. The reconstructed
float image differed from that input by at most 0.004 intensity units in
the local comparison. This is the preparation of the in-vivo input. The
registration solver receives no known mapping to the ex-vivo image.

The source includes the two full-plane Cellpose label maps as a compressed
numeric fixture, `tests/fixtures/paper_dataset2_masks.npz`. They were
regenerated from the distributed planes with the native-scale settings below.
The script verifies the pixels before using the maps. It transfers labels
with nearest-neighbor interpolation and intensities with bilinear interpolation.
Ten of the cropped regions have fewer than 15 pixels. Retain them by setting
the **in-vivo** lower area limit to **0** for this crop only. Keep the upper
limit at 800 and the usual ex-vivo filter. If using the GUI, import both
generated masks on the corresponding sides. Re-segmenting the crop independently
or using the entire in-vivo field will change the experiment.

| Stage | Observed reference |
|---|---|
| Centroids in the crop and target | 245 in vivo and 1,038 ex vivo |
| Selected candidate shown in the figure | Scale 2.25837, Tx 390.175, Ty 112.628 px, no mirror |
| Support for this candidate | 198 coarse inliers, 169 verification pairs |
| After three geometric refits | Scale 2.24428, Tx 385.963, Ty 117.078 px, no mirror |
| Full 2D SomaPrint after refinement | 192 final pairs in this run |

The figure illustrates the selected pose. The full workflow continues with
refinement. These two poses differ by about 2.25 ex-vivo pixels at the crop
center. The caption specifies the centroid counts, not a final cell count for
this crop. Here 1.31 µm/px is a computational setting for matching.
Do not use this example to calibrate physical distances on a resampled image.

## Checks against panels G and H

On Windows x64, Cellpose 4.2.1.1 with the local `cpsam` weights ran on
an NVIDIA RTX 5070 Ti Laptop GPU. The reference environment used Python
3.11.15, PyTorch 2.12.1+cu130, NumPy 2.4.6, SciPy 1.17.1, Numba 0.66.0
and scikit-learn 1.9.0. The test used fresh segmentation caches,
no specified diameter, flow threshold 0.8, cell probability −1,
1st–99th percentiles, area 15–800 px² and the historical in-vivo setting
of 1.31 µm/px. That value reproduces the computation and is not an independent
physical measurement of each specimen. The registration used area-based scale,
both orientations, the full search and the default matching settings.
The CA1 input used single-channel TIFF pages (41 ex-vivo planes). The LFOV
input comprised 33 ex-vivo planes. The table uses original, 1-based plane
numbers. The underlying G and H recordings are separate from the three
demonstration datasets and are not included in the software downloads.

| Panel | Ex-vivo plane | Retained in vivo / ex vivo | Figure pairs | Fresh run | Fitted scale |
|---|---:|---:|---:|---:|---:|
| G, CA1 | 17 | 1,805 / 2,499 | 885 | 885 | 0.89016 |
| H, ~120 µm | 15 | 1,874 / 1,044 | 219 | 219 | 0.63719 |
| H, ~135 µm | 20 | 1,874 / 2,246 | 359 | 359 | 0.67770 |
| H, ~150 µm | 25 | 1,874 / 3,726 | 837 | 837 | 0.70635 |
| H, ~165 µm | 30 | 1,874 / 4,746 | 374 | 374 | 0.74848 |

The ordered index pairs agreed with the reference workflow in the local
comparison, including a CPU replay on fixed centroids. The published numbers
refer to the final statistical selection. For instance, the round counts at
LFOV plane 25 were 68, 165, 246, 289, 309, 330 and 331. The final selection
contained 837 pairs. The last round and final statistical selection are
different outputs.

With all planes included, CA1 plane 14 ranked first with 1,158 pairs and
plane 17 ranked second. LFOV plane 31 ranked first with 860 pairs and
plane 25 ranked second. The displayed planes in a figure are examples.
Rank depends on the planes analyzed. A large count can occur even for a
suspect orientation. Inspect the overlays and adjacent transforms.

## How much does the segmentation environment matter?

For a separate test we selected a previously installed recommended GPU
environment on the same machine (Python 3.11.16 and PyTorch 2.12.1+cu132).
Both environments used Cellpose 4.2.1.1, the same images, settings and local
`cpsam` file (SHA-256
`e1440429eb384f95afe32bcba6510f90d518eaedc917ede549bed6804004abe2`).
We ran fresh GPU segmentation with isolated, empty mask caches in each case.
The two columns below give **final pair counts**. The displacement compares
the two refined transforms at the four corners and center of the in-vivo
field, in ex-vivo pixels.

| Panel and plane | Reference masks | Second set of masks | Largest displacement at five points |
|---|---:|---:|---:|
| G, 17 | 885 | 874 | 0.15 px |
| H, 15 | 219 | 215 | 1.67 px |
| H, 20 | 359 | 307 | 70.33 px |
| H, 25 | 837 | 777 | 166.25 px |
| H, 30 | 374 | 357 | 8.53 px |

We then exchanged the **actual integer label maps** between environments.
With the reference masks imported in the second environment, all five
transforms, iteration curves and ordered final pair indices reproduced
the reference run. With the second set imported in the reference environment
and scored on CPU, all five matched the second run. Repeating segmentation
can change the cell maps enough to select a different candidate. This
comparison does not isolate a particular library or establish the cause
of each mask difference. A matching cell count alone cannot establish
identical labels. For example, the two runs on the M1 sample both returned
412 final pairs, with 1,137 and 1,138 retained ex-vivo cells respectively.

For exact replay, preserve the images, integer labels from **both** sides,
run settings, software version and environment information. See
[reusing exported masks](PAPER_METHOD.md#reuse-the-same-labels).
The public cortex replay above uses fixed labels for this reason.

## Why retain the short-side separation check?

We repeated the two complete stacks on fixed masks, toggling only
`(L2 − L3)/L1 ≥ 0.12`. Both runs kept `L3/L1 ≥ 0.08`. For each original
plane, we compared the two refined mappings at the four corners and the
center of the in-vivo field, applying each mapping's own mirror first.
The 10 px threshold below describes this comparison only.

| Comparison | CA1, 41 planes | LFOV, 33 planes |
|---|---:|---:|
| Maximum displacement above 10 ex-vivo px | 24 | 11 |
| Mirror choice changed | 13 | 4 |
| Support status changed | 8 | 3 |
| Candidates scored with separation | 45,520,187 | 29,749,052 |
| Candidates scored without separation | 68,363,580 | 43,852,250 |

With separation enabled the search scored about 33% fewer candidates.
At LFOV plane 25, removing the check changed the scale from 0.70635 to
0.64305 and the final count from 837 to 373. Only 118 pairs were shared.
Both outcomes met the support criterion. On CA1 plane 17 and LFOV planes
15, 20 and 30 the final pair sets were unchanged. Across the 39 planes
where both statistical fits completed, the pair sets differed in 14 cases.
Of those 39 planes, 25 gave the same pairs, nine had more pairs with
the check and five had more without it. Eight additional planes completed
the fit only with the check and two only without it. The remaining 25 had
no final count under either setting. The direction of change can differ
even on neighboring planes. On CA1 plane 14 the fit completed only with
the check, while on plane 15 the two results shared no final pairs.
These are sensitivity measurements. They do not establish that a cutoff of
0.12 is optimal or that every supported result is correct.

### Other triangle checks in the figure workflow

We held the 0.12 condition fixed for three additional comparisons. Each row
uses the same 74 planes, masks, orientations, fitted-scale limits, verification
and matching settings. The reference scored 75,269,239 candidates in total.

| Check removed | Candidates scored | Planes above 10 px | Mirror choice changed | Support changed |
|---|---:|---:|---:|---:|
| Shortest-side cutoff of 0.08 | 75,313,349 | 0 | 0 | 0 |
| Longest-side ratio before fitting | 93,034,091 | 22 | 11 | 10 |
| Both of these checks | 93,078,548 | 22 | 11 | 10 |

Removing the 0.08 condition alone left all refined transforms unchanged in
these stacks. Its role is to discard triangles with a very short edge.
Removing the longest-side check changed the final ordered pair lists in
6 of the 45 planes with completed fits in both runs. All six illustrated
inputs (the cortex crop and the five planes in the table above) retained
their ordered final pairs in each of these three comparisons. The full
stacks exposed differences that the illustrated examples missed.

### Sensitivity of the vertex order

We also perturbed the three in-vivo and three ex-vivo point clouds for the
cortex crop, CA1 plane 17 and LFOV plane 25. After the 0.08 shortest-side
check, we held each set of vertex triples fixed. We added independent
zero-mean Gaussian noise to both coordinates of every centroid, repeated
20 times per map. We counted how often the originally shortest edge grew
longer than the originally middle edge. Rates pool triangle observations
across the six maps. Each group was defined before adding noise.

| Standard deviation per axis in its image | Excluded by the 0.12 check (398,483 triples) | Retained (726,099 triples) |
|---|---:|---:|
| 0.5 px | 6.029% | 0.001% |
| 1 px | 11.698% | 0.049% |

This is a simulation on measured centroids. The rates describe one source
of vertex-order ambiguity. They do not measure a biological error rate.
Other errors, including a swap of the two longer sides, remain possible.

## Known answers and application exercises

From the source root run

```powershell
python -m scripts.check_paper_registration --backend numba
python -m scripts.check_paper_registration --backend cuda
```

The second command requires a working CUDA scoring environment. Each command
checks the actual backend, both orientations, a scale of 1.72, 32° rotation,
translation of 285 and 940 px, 20% missing source cells, noise and 190
unrelated targets. In the reference run all 192 true pairs were recovered
for each orientation. The mirrored case also accepted **one false pair**.
The maximum geometric error was under 0.2 target pixels in both cases.

A separate geometry-only sensitivity check used 40 seeds for each of three
loss/clutter/noise conditions, with both mirror states. Each trial used 220
source cells. Missing fractions were 20%, 45% and 62%, distractors were
0.5, 1.3 and 2.5 times the source count, and localization noise was 0.5,
1.25 and 1.75 target pixels respectively. With either separation setting,
120/120 trials recovered the orientation and had median error below 5 px.
This does not test biological correspondence under tissue deformation.

Here are example outputs from the full supplied images at the default settings.

| Exercise | Ex-vivo planes processed | First rank | Final pairs | Supported planes |
|---|---:|---:|---:|---:|
| M1 single pair | 1 | 1 | 412 | 1 |
| Single plane to stack | 22 | 12 | 161 | 13 |
| Dataset2 in-vivo plane 33 | 42 | 28 | 308 | 18 |

Every plane yielded a geometric transform. In the two stacks, respectively
9 and 24 planes did not complete statistical matching. They had no final
pair count. Dataset2 planes 29 and 30 each had 306 final pairs. Small
differences between adjacent planes warrant visual review. Counts can vary
with segmentation versions, model weights, device arithmetic and user settings.
These checks demonstrate reproducibility and operation on selected inputs.
They do not constitute independent validation of cell identities or depth.

## Performance and control checks

### What changed

The default paper search retains both orientations, all eligible candidates,
the same clustering order, verification rule, refinement and SomaPrint.
A single desktop analysis worker can prepare searches for later planes
within a memory budget. When a freshly computed mask is available, it may
start a search while Cellpose is still segmenting other images. It uses the
result only if the final validated point clouds match exactly in shape,
order and values, with the same parameters, mirror width and backend.
Each run starts a new worker. The application never substitutes an earlier
run's pose, pairs or ranking. The existing mask-cache behavior still applies.

Run preparation checks the availability of the requested packages. **Check
Environment** performs the full dependency and device tests. Use that command
if an installed package fails to load in the worker.

### Cellpose coverage

The optional fused path targets 2-D grayscale input, built-in `cpsam`,
the default evaluation settings and the same BF16 parameters. Its gates
include Cellpose 4.2.1.1, PyTorch 2.12.1+cu130 or 2.12.1+cu132, CUDA
device 0 with compute capability 12.0 and sufficient free device memory.
The required checkpoint SHA-256 is
`e1440429eb384f95afe32bcba6510f90d518eaedc917ede549bed6804004abe2`.
Other weights, unsupported settings, CPU execution and unsupported devices
use the regular Cellpose path. A failed optimization triggers a native retry.
GPU acceleration of geometric scoring is a separate choice.

For a control from PowerShell set `$env:TRUFACT_NATIVE_CELLPOSE="1"` before
launch. Set `$env:TRUFACT_SERIAL_SEARCH="1"` for sequential desktop searches
and `$env:TRUFACT_NO_PRELOAD="1"` to delay worker startup until the masks are
ready. These switches do not invalidate saved labels. To test segmentation,
use separate empty caches with identical input pixels. For registration
alone, replay the exact same label images and compare ordered matches.

### How to repeat the comparison

1. Use the same computer, compute interpreter, model file and worker settings
   for both programs. Finish setup and download the weights first. Run a
   preliminary analysis to let each build compile its kernels.
2. Run each supplied pair at paper defaults. Select in-vivo plane 33 for the
   full Dataset2 stack. Include all 22 or 42 ex-vivo planes, even where
   SomaPrint cannot finish. Keep the same CPU or GPU selections.
3. Time **Run** through completion in a new window with an empty mask
   cache, separately with a populated cache, and once more in the same
   window with valid masks in memory. Alternate the build order and use
   medians. Exclude file selection, installation and writing the export.
4. Compare both CSVs and all scientific fields of the JSON. Check the
   candidates scored per orientation, pre-refit and final transforms,
   mirror choices, ranking, failed or incomplete planes, iteration counts,
   cell IDs and coordinates. Timestamps and timings vary. Compare labels
   pixel by pixel when testing segmentation. A top-rank check alone can miss
   changes to other planes.

### Paired desktop measurements

The baseline was the earlier, unpublished paper build at revision
`6415a6f`. The two builds used the same Windows computer (Core Ultra 9
275HX, 16 GB RAM, GeForce RTX 5070 Ti Laptop GPU with 12 GB VRAM) and
the same Python 3.11 environment with Cellpose 4.2.1.1, PyTorch
2.12.1+cu130, CUDA registration and the checkpoint above. We timed
the Qt application from source with its real external workers. The
portable EXE was checked separately. Runtimes below are medians of
three runs per condition in seconds. Speedup is the ratio of the
unrounded medians. The first measured condition starts without masks.
All conditions start with the model installed and previously compiled
kernels available.

| Mask source at Run | Ex-vivo planes | Previous (s) | Accelerated (s) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| New Cellpose segmentation | 1 | 56.02 | 23.69 | 2.36× |
| New Cellpose segmentation | 22 | 100.72 | 38.89 | 2.59× |
| New Cellpose segmentation | 42 | 161.87 | 63.57 | 2.55× |
| Saved masks, new window | 1 | 35.08 | 6.67 | 5.26× |
| Saved masks, new window | 22 | 47.41 | 9.55 | 4.96× |
| Saved masks, new window | 42 | 79.01 | 21.55 | 3.67× |
| Masks in memory, same window | 1 | 20.46 | 6.61 | 3.10× |
| Masks in memory, same window | 22 | 36.37 | 10.05 | 3.62× |
| Masks in memory, same window | 42 | 64.42 | 17.17 | 3.75× |

The machine had other active work. For example, the three accelerated
42-plane runs took 56.02–69.99 s with fresh segmentation and
16.62–22.36 s with saved masks in a new window. Available memory
can limit the number of concurrent searches. On smaller runs Windows
worker startup can dominate computation. Expect different timings on
another computer, on a first launch with empty compiler caches, or with
a different number of detected cells. The GPU fast path has a limited
hardware and software range. When evaluating a build, avoid simultaneous GPU jobs
and allow enough free RAM for the stack, the model and the workers.

For the 27 matched run comparisons, both CSV exports were byte-identical
and the JSON content agreed after removing the start time, end time and
completion timings. The comparison covered 585 plane records and 43,200
final-pair rows, including repeated runs. All 206,831,616 label pixels
in the fresh comparisons agreed exactly. The three examples returned
412, 1,388 and 3,000 final pairs across their respective planes, with
top ex-vivo planes 1, 12 and 28. These totals describe this environment
and the paper defaults. Changing the segmentation model, runtime or image
preprocessing can change the labels.

A separate fixed-label replay of the 41 and 33 planes underlying panels
G and H retained both complete rankings, every plane's transform and
SomaPrint status, the iteration counts and the ordered identities of all
15,780 final pairs. SomaPrint completed on 47 of the 74 planes. These
are software reproducibility checks. They do not establish that every
cell identity is biologically correct.
