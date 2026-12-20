# Architecture of the release snapshot

The CLI and PyQt desktop call the same maintained shared core. A run reads one
in-vivo image and one or more ex-vivo planes, obtains supplied/cached/Cellpose
masks, filters cells by area, builds centroid-based transform candidates, scores
and clusters them, verifies representatives, refines a transform and runs
SomaPrint. SomaPrint matches identities on aligned coordinates; its iterations
do not re-estimate the global transform.

## Entry points and contracts

- `TRUFACT_GUI.py` launches `desktop/launch.py` from the source tree.
- `desktop/src/trufact_desktop/worker_lifecycle.py` stops the current Windows worker
  and its interpreter children. Delayed temporary file cleanup retries refer only
  to the old run and cannot block the completion signal for that run.
- `trufact_alignment/pipeline.py`: PipelineConfig, load_inputs, run_pipeline.
- `desktop/worker/alignment.py`: shared-pipeline transport for the desktop.
- `desktop/src/trufact_desktop/alignment.py`: Qt snapshots, stage updates and results.
- `desktop/src/trufact_desktop/pipeline_flow.py`: Run/Stop orchestration.
- `trufact_alignment/seg_worker.py`: isolated Cellpose execution/cache protocol.
- `somaprint/iterative.py`: iterative matching; see its implementation guide.
- `desktop/src/trufact_desktop/export_data.py`: frozen desktop CSV/JSON.

Images use (height, width). Core centroids/transforms use (row, column); public
Tx/Ty mean horizontal/vertical target-pixel translation. Apply the selected
mirror before the similarity transform. Desktop plane labels are 1-based; check
individual core/CLI fields for their index convention. Final-pair IDs are indices
into filtered centroid arrays, not necessarily segmentation labels.

Coarse inliers, neighborhood verify pairs and final SomaPrint pairs have distinct
selection rules. Default raw assessment follows completed SomaPrint. Desktop
maps correct to supported and wrong/uncertain to uncertain. Its review ranking
merges the completed uncertain categories, then uses final pairs and Final verify;
unfinished SomaPrint follows completed results. Planes without a transform (displayed as not aligned) and previews are unranked.
The CLI with the default rule uses these same primary ranking criteria. The
fixed protocol constants and run metadata are in `trufact_alignment/paper.py`.
The JSON records the selected and refined transforms separately. See the
[method and numerical conventions](PAPER_METHOD.md) and [checks](PAPER_VALIDATION.md).
Diagnostics do not change assessment.

The GUI process avoids importing Cellpose/PyTorch. Workers use a separately
selected compute environment. During a run, alignment previews can arrive before
SomaPrint; those previews are not completed cell-match results. Input/parameter
snapshots preserve the original run for review/export after edits. Browsing,
colors and display controls do not rerun matching. See the user guide for details.

## Work within one run

**Run** discovers the interpreter and installed packages first. The requested
workers import their own dependencies. **Check Environment** still exercises
the dependencies and the device. Use it to diagnose a runtime problem.

* `seg_worker.py` handles both cache hits and new labels. It can use
  `_cpsam_cuda.py` and `_cpsam_flow.py` in the tested default configuration.
  These helpers stay in the Cellpose child. They use the original weights and
  keep the model's BF16 boundaries. Unsupported configurations and failed
  optimizations use the standard library path.
* The desktop's independent analysis process can import the pipeline while
  segmentation runs. With sufficient memory it may start a stack search from a
  saved mask. The final manifest remains authoritative. The worker re-extracts
  filtered centroids and checks their exact ordered bytes, both shapes, the
  mirror width, search parameters and backend before consuming an early search.
  A miss results in a normal search. No early result is shared across runs.
* With `in_process=True, overlap_search=True`, the core can overlap independent
  searches within a memory and thread budget. CUDA scoring calls are serialized
  in the worker. The consumer delivers previews, calls SomaPrint and commits
  records in input order. The ordinary CLI pool contract stays unchanged.
  Per-plane work can overlap. Use wall time for a whole-run comparison.

See [performance checks](PAPER_VALIDATION.md#performance-and-control-checks) for controls.

## Saved-result review

The desktop result_archive.py stores the frozen report and selected image/mask
arrays in a versioned .trufact archive. result_files.py handles saving/reopening;
result_review.py opens an independent read-only review window. Reopening does
not need original image paths, Cellpose or a compute environment, and does not
resume calculation or change main-window inputs/settings.

## Snapshot scope

Only the desktop, shared core, CLI, required utilities and corresponding tests are
included. Streamlit, ctier and experiment scripts are outside this snapshot.
The GUI script and CLI use the shared registration implementation. See
[Status](STATUS.md) and [source information](../RELEASE_PROVENANCE.json) for
the version, source revision and included examples.

## Desktop presentation and review fields

`palette.py`, `plotting.py` and `result_header.py` provide shared plot colours,
chart axes/legends and assessment headers. Local navigation controls share one
plane selection; display changes do not rerun analysis. SomaPrint settings live
in the Alignment settings page.

For aligned records, `desktop/worker/alignment.py` includes transformed `xy_in`
and target `xy_ex` even without final SomaPrint pairs. If SomaPrint is incomplete,
the last valid nonempty accepted iteration can supply `candidate_id1`,
`candidate_id2`, `candidate_pairs`, and `candidate_iteration`. Candidate indexes
are checked when reopening archives. Old archives remain supported. Final-pair
fields/counts remain empty when SomaPrint did not finish; candidates do not
participate in assessment or ranking. CSV/JSON `display_assessment` uses
`not aligned` for absent transforms, while raw algorithm/status fields remain.

Score-distribution H0 tail cropping only affects rendering. The iteration curve
contains recorded iterations only, without an artificial origin point or segment;
its default view and Reset view start both axes at zero. Original data arrays and
iteration-table/export values remain unchanged. Pair-table advanced metrics remain available in JSON.

## Calibration, identities and image export

The desktop keeps float32 processing planes but retains recoverable native pixel
types for original-plane TIFF export and new review archives. Shared load_stack
defaults stay float32. PixelCalibration records confirmed per-source square-pixel
sizes; unconfirmed TIFF headers are suggestions. Selecting the calibration ratio
as starting scale uses the manual scale path. The in-vivo calibration also supplies
SomaPrint's distance conversion. Display/reference-frame selection is independent
of the stored in-vivo-to-ex-vivo transform; output metadata identifies each grid.

filtered_regions returns the same area-retained centroids and areas plus original
mask labels. Pipeline records expose in_labels, ex_labels and invivo_original;
desktop workers attach separate labels and native coordinates to each side of
final or candidate pairs. This does not change cell selection or pair identity.
ROI names fall back to the ROI entry's filename when absent. Cell-pair CSV uses
1-based filtered cell IDs/plane numbers and 0-based native X/Y pixel coordinates.
Final-pair run exports exclude candidates; current-table export identifies them.

AlignmentImage, plane_image_set and cell_map_image render on image pixel grids
without depending on viewport dimensions. Registered TIFFs distinguish display
contrast from float32 analysis intensities (NaN outside source support). Reference
pixel calibration is written into spatial TIFFs, while three-panel composites
have no specimen-wide calibration. run_figures uses an independent review window
and temporary folder, preserving the user's view and publishing only on success.
Older archives remain readable; unavailable native types/provenance cannot be
reconstructed retroactively. Whole-run exports include all plane states.

## Plane selection and example data

PlaneScatter resolves one hover/click target within eight logical screen pixels.
Matching-count series share one picking item, so competing series cannot emit
different plane selections for one click. Distance ties prefer the lower plane.
This affects inspection only; stored records, transforms and ranking are unchanged.
Inputs horizontal margins are reduced to fit the narrow settings viewport.
Three sample exercises are documented. Full-stack input still selects one in-vivo
plane per run. Large sample TIFFs are release assets; extraction/provenance records
stay in desktop/packaging/sample_records.

## Linked cell inspection

`desktop/src/trufact_desktop/pair_inspection.py` links the existing run's Alignment and Cell matches views. Image ROI/centroid picking selects the existing pair identity; switching pages transfers the viewed tissue location and magnification between the selected reference frame and ex-vivo map coordinates. Mask-aware cyan rings and selected centroid markers reflect the same selection. Cell matches can display registered pixels at the map extent. Inspection changes neither the transform nor pairing, assessments, ranking or run data. Exported cell maps remain centroid maps. Live and reopened runs use the same inspection controller.
