# TRU-FACT Pre-alignment v0.1.0 — User Guide

Python source edition · v0.1.0 · Tested on Windows x64 with Python 3.11 · Updated 2026-12-20

For installation start at [Section 1.1](#11-install-the-interface-and-launch-it).
The source folder contains TRUFACT_GUI.py. You install the interface libraries
locally and choose the computation environment from within the application.

### Reproducing the automated pre-alignment workflow

Start with the M1 pair in **example_data** (Section 1). Prepare the environment,
leave **Specify cell diameter** clear on both sides, keep **Auto-detect scale**
on and confirm **Search · Paper defaults** and **Enable SomaPrint** in
**Settings → Alignment**. Click **Run**. Inspect the overlay, select cells and
compare neighboring planes for a stack (Section 4). Save the run JSON to record
both the selected and refined transforms. Use **Export** for tabular results,
**Save all images…** for all analyzed planes or **Save image…** for the current pair.

The paper edition scores every eligible triangle-derived transform on both CPU and
GPU. A previous run with manual diameter or a limited search may return different
counts. Review old runs as saved. Use the new defaults for new comparisons.
The source package includes the protocol in `docs/PAPER_METHOD.md` and the scope
and limitations of the checks in `docs/PAPER_VALIDATION.md`.

TRU-FACT registers an in-vivo image to one or more ex-vivo planes and uses
SomaPrint to propose corresponding cells. It supports a single ex-vivo image,
a supported TIFF z-stack, or several individual plane images. The desktop
application runs locally. The desktop and command line share the same analysis
code. This guide describes the Windows desktop interface.

**Review every automated assessment.**
Both false positives and false negatives are possible. Before accepting a result,
inspect the image alignment and cell pairs. For a z-stack, also inspect transform
consistency across planes. Section 4 explains the review procedure and its limits.

The primary purpose of pre-alignment is to help find and review plausible geometric
transforms. A convincing transform is not a confirmed cell-identity assignment.
When enabled, this application also runs SomaPrint and reports its accepted pairs
under the selected settings. Before using those pairs in a final analysis, review
segmentation, calibration and SomaPrint settings for your data; adjust and rerun
where justified. Neither the default settings nor the automated label guarantee
correct identities. Do not tune parameters solely to obtain a favorable label.

**Getting help with this complete guide**

The [repository homepage](../README.md) gives the shortest route to a first run.
This six-part guide covers setup, input formats, parameters, results, export and
troubleshooting. Find it in the downloaded source under `desktop/README.md`.

For step-by-step assistance, give this entire file to an AI assistant and ask it
to read the full guide before helping you. You may request explanations in your
preferred language while keeping the interface button names in English.
Suggested prompt:

"Read this entire guide, then help me set up TRU-FACT Pre-alignment and run the
included example dataset. Ask about my computer and GPU before recommending
environment settings."

Contents:

1. Quick start — open the application and complete a first analysis.
2. Environment and requirements — Python, Cellpose, GPU, models and storage.
3. Inputs, masks and settings — prepare data and configure a run.
4. Understanding and reviewing results — views, metrics, ranking and limitations.
5. Exporting and keeping results — destinations, contents and reproducibility.
6. Troubleshooting and getting help — symptoms, checks and useful reports.

## 1. Quick start

### 1.1 Install the interface and launch it

Use the [v0.1.0 source release](https://github.com/ZhengjiZhang/TRUFACT-Prealignment-Paper/releases/tag/v0.1.0).
Extract the complete download to a short, writable folder. Open PowerShell
in the folder containing `TRUFACT_GUI.py` and `requirements-gui.txt`.
Use 64-bit Python 3.11. Install Python first if needed. With the Windows Python
launcher, run these commands once to make a dedicated GUI environment.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-gui.txt
```

Launch the interface with this command on the first and subsequent runs.

```powershell
.\.venv\Scripts\python.exe TRUFACT_GUI.py
```

If `py` is unavailable, replace `py -3.11` with your Python 3.11 executable.
The two installation steps prepare the window and image viewer. Cellpose,
PyTorch and the other analysis dependencies are installed or selected
separately in Section 1.2. An existing environment containing both sets of
packages can serve both roles. The release contains Python source and data.
It does not bundle the interpreter, Qt libraries or model weights.

### 1.2 Prepare computation

On a new installation with no selected compute Python, use the setup dialog:

- **Install Recommended Environment** is the recommended first-run path. Choose
  **Automatic GPU support / CPU fallback** or **CPU only**, then **Install**.
  Internet access is needed. Setup installs a private Python environment and
  prepares/checks the default Cellpose model. Wait for setup to finish.
- **Use an Existing Environment** is for an existing compatible Python/Cellpose
  installation. Select its `python.exe`, click **Check Environment**, inspect
  the report, then **Use This Environment**. A detected path is only a candidate;
  its presence does not establish compatibility.

When no Python environment is selected or its path is missing, **Set up…** in the
Settings header opens environment setup. You can always reopen setup through
**Segmentation → Change… → Set Up Compute Environment…**.
The application normally expects Cellpose. An environment without Cellpose is
usable for analysis only when all required masks are supplied and validated;
the analysis dependencies are still required. See Section 2 before changing an
existing environment or trying to run offline.

### 1.3 Load images and check the inputs

1. In **Settings → Inputs**, use **Open image…** for in-vivo and
   **Open image(s)…** for ex-vivo. You can also click either empty image canvas
   in **Images** to open that side's file picker. Start with a manageable image
   pair or a few selected ex-vivo planes when checking a new computer.
2. Select the correct channel on each side. Channel indices start at **0**.
   If in-vivo is a stack, select the one in-vivo plane to register. Plane labels
   in the desktop interface start at **1**.
3. In **Images**, inspect the actual images, not just filenames. Check dimensions,
   channel, orientation, contrast and the ex-vivo file/plane order.
4. If you have masks, use **Add masks…** and **Assign…** on the relevant side.
   Confirm every association. Otherwise the program can segment the images.
5. Leave **Auto-detect scale** enabled when cell areas in the two sets of masks
   provide a reasonable scale estimate. If you know both pixel sizes, confirm
   them in **Inputs → Pixel calibration** and choose **Use as starting scale** in
   **Scale** to use their ratio. You can also enter a manual scale. See Section 3.4.
6. Check the Cellpose model/diameter and cell-area limits for both sides.
   A poor segmentation is a poor starting point for alignment, even if the later
   algorithm completes successfully.

For a first test, open the M1 TIFF files under
`desktop/src/trufact_desktop/example_data`. The initial image dialogs open here.

- In the **In-vivo** section, choose **in_vivo_M1_2P.tif** (512 × 512 pixels).
- In the **Ex-vivo** section, choose **ex_vivo_M1_2P.tif** (1024 × 1024 pixels).
- Both are single-plane, single-channel 16-bit TIFFs; the default channel/plane
  selection already selects the supplied image.
  Their original green-channel intensities were extracted without resizing,
  rotation, cropping or intensity normalization; they can display as grayscale.
- Keep **Auto-detect scale** enabled and the in-vivo size in **Inputs → Pixel calibration** at **1.31 µm/px**
  for this example, then click **Run** after preparing the environment. No masks
  are supplied, so initial segmentation requires Cellpose and compatible weights.
- Review the output as in Section 4. This example has only one ex-vivo plane; it
  does not demonstrate cross-depth consistency or establish biological ground truth.

The source dataset is `2_M1_2P_WangEtAl_Fig2`, supplied by the project maintainer
as public example data. This recommended pair replaces `1_S1350_2P`: the maintainer
observed cleaner Cellpose segmentation with the usual settings, more cells and
clearer alignment. This is not a guaranteed pair count or biological benchmark.
The original green channels are in-vivo channel 0 and ex-vivo channel 1; the supplied
files have already been extracted, so no original multichannel selection is needed.

Use **1.31 µm/px** from the original in-vivo filename for this sample. Its embedded
TIFF header reports about **0.342773 µm/px**. The ex-vivo header reports about
**0.710227 µm/px** and has not been independently verified. Both files retain
their original metadata. The sample folder's README lists the source channels
and the recommended calibration for this pair.

**Practice with z-stacks.** Open both inputs from the same example subfolder.
GUI plane numbers start at 1. Use **Restrict ex-vivo planes** to try a small
range first, then expand it for **Plane results** and **Across planes**.

| Folder under `example_data` | In-vivo input | Ex-vivo input | First exercise |
|---|---|---|---|
| `02_one_plane_to_stack` | `in_vivo_single_plane.tif` | `ex_vivo_zstack_22_planes.tif` (22 planes) | Try planes 11–13 around the source's depth annotation, then compare more planes. |
| `03_stack_to_stack_Dataset2` | `in_vivo_Dataset2_zstack.tif` (121 planes) | `ex_vivo_Dataset2_zstack.tif` (42 planes) | Choose in-vivo plane **33**; try ex-vivo **26–30** and inspect the neighborhood of **28**. |

The stack-to-stack exercise selects **one in-vivo plane per run**. The same
folder also includes `in_vivo_Dataset2_z033.tif`; its only plane (1) reproduces
stack plane 33 pixel for pixel. The operator's approximate depth correspondence
helps you choose a starting range. Inspect spatial overlap, transform consistency
and SomaPrint before interpreting a plane's rank.

For example, one test of Dataset2 found 282 final pairs at ex-vivo plane 28
and 294 at plane 30, with similar transforms across planes 26–30. The distant
plane 1 also received a supported assessment with 19 pairs, but selected a
mirror and a very different angle. Compare the actual overlays before accepting
such a result. These observations use the 1.31 µm/px in-vivo software setting;
the physical calibration for Dataset2 has not been independently confirmed.

You can browse to your own folder at any time. After an image is loaded, that
side's next Open dialog starts in its current image's directory during the session.
The default sample directory is relative to the source files. **Open image**
reads the selected files on your computer.
Green identifies in-vivo and magenta identifies ex-vivo in the Open buttons,
image headings and central prompts; **Run** remains the main emphasized action.

Moving the ex-vivo preview slider does not restrict the analysis to that plane.
Use **Restrict ex-vivo planes** and its start/end/step settings to limit a run.

### Managing loaded image files

The green in-vivo and magenta ex-vivo file boxes below **Open image** show the
loaded filename. Long names are shortened in the middle; hover for the full path.
Before loading, the box shows **No image selected**. Use **×** to remove a single
image or its whole TIFF stack from this task. This does not delete files on disk.
For several ex-vivo images, **Manage...** lists the files: uncheck those to remove,
then **Apply**, or use **Clear all** followed by **Apply**. Cancel keeps all inputs.
Remaining files retain their masks with updated plane numbers. The processing range
resets to all remaining planes. The other input is retained; Run requires both inputs.
Removal is unavailable during a task. **Remove mask** is a separate action for the
current imported mask. Opening a new image still replaces the corresponding input.
After removal, existing analysis results remain available for review and export,
marked as the previous run; their images and exported parameters belong to that run.
The environment setup shortcut shares the Settings header, leaving more room for
Inputs and Scale. At a 1280 × 720 logical window size with the default layout, the
image, mask and scale controls remain visible even after loading the supplied pair.
On shorter windows, scroll the Settings panel to reach the remaining controls;
the image viewing area does not scroll with it.

### Before your first run

- **Numbering:** Plane 1 is the first plane (1-based); Channel 0 is the first
  channel read from the file (0-based), Channel 1 the second. Channel 0 does not
  necessarily mean green; check the preview and the acquisition's channel order.
- **Masks are optional.** You can run with images alone. A valid mask assigned to
  the corresponding image/plane takes priority. Where masks are missing, the app
  reuses compatible current/cached masks when available, otherwise it runs
  Cellpose with the current Segmentation settings. Providing masks for some planes
  does not skip Cellpose for every other plane.
- **Segmentation:** adjust these parameters before running, separately for in-vivo
  and ex-vivo. The defaults are a starting point; inspect the resulting masks.
- **Alignment:** keep the search defaults for your first attempt. Adjust a
  specific parameter when an identified problem calls for it.
- **Changing files:** during a run, click Stop and wait until stopping has finished
  before opening, replacing or removing inputs. After completion, change them normally.

A useful workflow is: run an initial search, inspect the likely plane and transform,
improve the segmentation if needed, then assign the improved masks and rerun alignment
and SomaPrint. Default segmentation is not automatically optimized for each dataset.
A plausible initial transform helps locate the match; it does not by itself confirm
the proposed cell identities. See Section 4 for visual and across-plane review.

### 1.4 Run and review

Click the prominent blue **Run** button. It prepares masks as needed, performs
alignment on the selected planes, and runs SomaPrint when enabled. **Stop** is
available during processing. A fixed text status at the bottom identifies
preparation, segmentation, alignment or SomaPrint. The adjacent progress bar shows
**Ready X / N images** during segmentation (including reused masks) and
**Processed X / N planes** during analysis, including failed planes already handled.
The bottom **Processing plane N** identifies the worker's current plane; each result
view's **Viewing plane N** identifies the plane you are inspecting. These may differ.
The status is not a button and stays visible even when temporary messages appear.
Environment checking shows **Checking environment…** with an activity bar, not an
invented completion percentage. After the mask check the desktop reports results in input
order. It can start independent searches for later planes in the background.
The analysis progress bar counts completed planes. A prepared transform alone
does not count as a completed plane or predict the time remaining.

In **Plane results**, **Rank (so far)** compares only the planes with ranked
results so far. More planes can change that order. A stopped run keeps its
partial ranking. The progress description reserves three lines, with longer
messages available by scrolling or hovering over the description.

After the first transform is ready, **Alignment** opens with its overlay and both
grayscale previews immediately, while SomaPrint continues in the worker. The
heading shows **Running** until the complete result arrives.
**Cell matches** and **Statistics** wait for the corresponding SomaPrint result.
Changing tabs or planes does not start another calculation. Once the initial preview
has opened, subsequent planes do not repeatedly switch your view.

The run summary is under the **Plane results** heading, above Plane details.
Normal completion shows only Alignment and SomaPrint completion counts; zero
failure/stopped counts are omitted. The bottom status stays visible when this
panel is closed; use the **Plane results** button to reopen it. A run that reaches
its end is **Completed**, in the normal color, whatever the outcome of its planes:
in a z-stack most planes are expected not to match. **Completed** means execution
finished, not that matching is biologically correct. When some planes have no
result, the second summary line counts them, for example
`1 not aligned · 1 SomaPrint incomplete` (failed and stopped SomaPrint runs are one
count), the bottom status reads **Completed · See Plane results**, and **Details…**
shows the full text. The warning color is kept for **Stopped** and **Run failed**.
The segmentation batch message uses the same word, for example
`Completed: 3/4 segmented, 1 failed, 0 unprocessed.`
A completed raw `wrong` assessment (displayed as `uncertain`) is a valid calculation outcome, not a software error.

Editing calculation settings after completion changes the bottom message to
**Settings or inputs changed · not yet run**, in a neutral color, and the line above
each result plot reads **Settings or inputs changed; showing the previous run.**
The outcome of the saved run stays in Plane results and in the bottom message's
tooltip. Current settings have not been run; the results shown and export still use
the saved run and its original settings. Restoring those settings restores the
completion message. Changing only the displayed result plane does not invalidate
the run. Loading replacement image files clears results and resets the status to
**Not run**; removing inputs can retain the previous results for review and export.
Result headings use a bold dark plane number, the assessment as a solid colored tag
(white text) and dark transform measurements, with a rule in the same color under the
heading. The color states the plane's assessment; it does not mark every displayed
quantity as supported. In Cell matches a line above the map repeats the assessment
together with the kind of pairs shown.
The assessment colors are the same everywhere: green for `supported`, orange for
`uncertain` and red for `not aligned`; a gray point in Across planes has no assessment.

If a new attempt fails or stops during preparation, the previous results remain
available and explicitly identify the previous run. Export still refers to that
previous snapshot. Stopping during SomaPrint can retain an alignment-only preview,
but it has no final pairs or assessment and is excluded from numerical result export;
the corresponding exported row is unfinished/cancelled. Completed planes remain
available for export with their original settings.

On first launch, the window opens maximized. Later launches restore your window
size and maximized state, adjusted to the current screen and taskbar area. In a
small normal window, image previews can scroll to keep their controls accessible.
Resizing the window does not reset a manually zoomed image. On smaller screens or
Windows display scaling, local scroll areas keep controls accessible; hide Settings
or Plane results when more image space is needed, and use the tab menu if tabs overflow.

The application uses one consistent **Classic Refined** appearance: light-gray and
white panels, near-black text and native Qt controls. The active tab is bold with
a thin blue underline. Result summaries emphasize the first line, with transform
details in regular text; empty image canvases show a single prompt.

The compact result list retains the selected row and complete Plane details.
An unassessed plane shows a dash; its execution icon, tooltip and details explain
its state. Appearance colors do not change the meaning of an assessment.

The **Plane results** panel starts collapsed each time the app opens, regardless
of the previous session. You can open it manually from the toolbar. It opens
automatically after analysis finishes for the current input,
including runs with failed planes. Select a plane there or use a result-view
slider. Inspect **Alignment**, **Cell matches**, **Statistics**, and, for stacks,
**Across planes**. Do not accept a plane solely because it is Rank 1 or says
`supported`; follow the checks in Section 4.2.

### 1.5 Save before closing

Use **Export** for CSV and JSON. In **Alignment** or **Cell matches**, use
**Save image… → All image types** to save full-frame PNG and TIFF files for the
currently selected in-vivo and ex-vivo planes. Choose **Single image** to save
one image or a zoomed view. Section 5.3 lists the files in a set.
Use **Save PNG…** for Statistics and Across planes. Keep the source files and masks.
CSV/JSON exports are reports. To reopen the images and result views later, also
use **File → Save results for reopening…** and keep the resulting `.trufact` file
(section 5.4).
Use the top toolbar’s **Save all images…** for all selected planes in one folder. Enable its optional TIFFs to include the original integer label masks.

## 2. Environment and requirements

### 2.1 What is included, and what is installed separately?

| Component | Where it comes from | Purpose |
|---|---|---|
| Desktop Python, Qt and image-viewing dependencies | Local GUI environment set up in Section 1.1 | Start the window and display inputs/results |
| Analysis and worker source | Source directory | Run TRU-FACT using the selected compute Python |
| Compute Python and analysis packages | Recommended setup or a checked existing environment | Alignment, SomaPrint and mask-processing tasks |
| Cellpose and its dependencies, including PyTorch | Compute environment | Generate masks when they are not supplied |
| Compatible Cellpose model weights | Existing model storage or setup download | Parameters used by the segmentation model |
| Images, imported masks and output reports | Your data locations | Inputs and records of your experiment |
| Example images and extraction notes | The `example_data` folder described in Section 1.3 | Single-plane first run and two z-stack exercises; no supplied masks or ground-truth identities |

The GUI environment needs the viewer packages in Section 1.1. Both segmentation
and analysis use the compute Python you selected. If you choose an existing
Cellpose environment, check it first for the other required packages.

### 2.2 Recommended environment and existing environments

The recommended setup creates a dedicated Python 3.11 compute environment with
the project's selected dependency versions. It runs from the working GUI
installed in Section 1.1 and leaves your system Python unchanged.

By default, managed resources are under `%LOCALAPPDATA%\TRUFACT\Compute`:

- `env-<id>`: a managed compute environment, including its Python executable;
- `python`: managed Python installations;
- `cache`: package download/install cache;
- `env-<id>.log`: the corresponding setup log.

The environment also records `requirements-installed.txt` and
`trufact-environment.json`. Keep those records when diagnosing installation issues.
Cancelling or failing setup leaves the previously selected environment unchanged;
it can leave partial installation files. A partial environment is not ready for use.

For an existing environment, select the actual `python.exe` inside that environment,
not the conda launcher, a folder, or a Windows Store shortcut. A conda environment
is one kind of Python environment; a `venv` is another. What matters is the selected
interpreter and its installed packages. The readiness check tests imports and
capabilities in a child process. Current segmentation integration targets Cellpose
4.x; an arbitrary older/newer installation is not guaranteed to work.

If compatibility would require upgrading or downgrading major packages in an
environment used for other work, prefer the dedicated environment. Selecting an
existing environment does not authorize the application to rewrite its dependency
versions. The GUI does not provide a general package-repair interface.

### 2.3 Cellpose, supplied masks and model weights

The normal image-to-result workflow requires Cellpose. Without it, the application
reports that segmentation cannot run. If valid masks cover the selected in-vivo
plane and every selected ex-vivo plane, analysis can proceed without Cellpose;
the missing segmentation capability is reported as a warning. A disk cache alone
should not be treated as a substitute for this complete-mask workflow: readiness
checks can still require Cellpose when the required masks are not loaded.

The recommended setup prepares the default `cpsam` model. Compatible weights
already present can be reused; absent weights require a download. Existing but
incompatible weights can produce an error rather than being silently replaced.
Normal analysis is not a promise to download or repair missing models for you.

Cellpose normally stores weights in `%USERPROFILE%\.cellpose\models`;
`CELLPOSE_LOCAL_MODELS_PATH` can override the location. Separate Python environments
need their own installed packages, but they can reuse compatible model files.
PyTorch and its GPU libraries usually account for much more installation space
than Cellpose's Python code. Model weights are a separate substantial download.

For a custom model, open the **Model** menu for the relevant image under
**Settings → Segmentation**, choose **Browse for model weights…**, and select
the compatible weight file. The run records the resolved model reference.

### 2.4 CPU and GPU

CPU execution is supported; a compatible GPU is optional. GPU support depends on
the hardware, driver and compute packages in the selected environment.

- **Allow GPU** in the main toolbar, beside **Save all images…**, controls GPU permission. Turn it off for
  CPU operation. Both stage controls become unavailable and retain their individual selections.
- When allowed, **Use GPU for Cellpose** and the alignment GPU control let you
  enable/disable acceleration independently. They control different computations.
- **Run** checks for the required packages without loading the entire model
  or running the GPU tests twice. Problems with a driver or binary dependency
  can first appear when its worker starts. Use **Check Environment** for
  full import and device tests. Check the actual device reported for each stage.
- Automatic alignment backend selection can fall back to CPU. A dependency,
  model, memory or driver error still needs attention; not every GPU failure is
  recoverable by an automatic fallback.
- A CPU-only environment does not gain CUDA packages when you toggle a checkbox.
  Prepare a suitable environment if GPU support is required.

Cellpose acceleration and alignment acceleration do not imply that the whole
pipeline runs on the GPU. CPU and GPU results need not be bit-for-bit identical;
review the resulting transforms and matches in either mode.

### 2.5 Internet access and storage

First-time recommended installation needs internet access to obtain Python,
packages and missing weights. Once the environment and required weights are ready,
local analysis works offline. Complete supplied masks avoid model inference, but
still need a working analysis environment. A fresh offline machine cannot use the
online installer; this version does not provide an offline-resource installation
wizard.

The seven example TIFFs total approximately 141 MB. One checked GPU-capable compute
environment occupied about **6.4 GB**, with about **1.2 GB** of model weights.
These are measured examples, not fixed requirements: versions, device support,
cached downloads and multiple environments change the total.

Allow at least roughly **10 GB of free space for initial compute setup**, plus
room for installation caches, images, masks and exports. This is a planning
allowance, not an enforced or guaranteed minimum. The installer normally uses
the system user's local storage even if the source is on another drive. Choosing an
existing environment elsewhere is possible; the current setup UI has no general
managed-install destination picker.

For RAM, 16 GB is a practical starting point for modest data, and 32 GB or more
is preferable for large stacks or parallel work. These are planning suggestions,
not validated hard limits. Compressed file size is not decoded-memory usage.
Several arrays, masks, workers and display buffers can coexist. The desktop has
no Streamlit upload limit, but available memory still limits what it can load.

### 2.6 Cache, logs, updates and moving machines

| Resource | Default location / behavior |
|---|---|
| Segmentation cache | `%USERPROFILE%\.trufact_cache\segmentation`; `TRUFACT_CACHE_DIR` overrides the base directory, with `segmentation` below it |
| JIT compilation cache | `%USERPROFILE%\.trufact_cache\jit`; can be overridden with `NUMBA_CACHE_DIR` |
| Startup log | `%LOCALAPPDATA%\TRUFACT\DesktopPreview\logs\preview.log` |
| Exports | Initially the Windows Documents folder's `TRU-FACT\Exports`; user-selectable and last successful destination remembered |

Windows Documents can be redirected to OneDrive. Check the actual selected export
path rather than assuming it is a local unsynchronized directory.

For an update, close the application and extract the newer source to a fresh
folder. Repeat Section 1.1 for the interface if needed. Keep the previous
folder until you have verified the new installation.
If you already have a compatible compute environment, reuse it. If prompted,
choose **Use an Existing Environment** and select that environment. Open prior
`.trufact` files for review. Their settings and conclusions belong to the
original run.

The external environment and model cache are separate from the application folder. A saved Python path from another computer is
not a portable environment: run setup or select an appropriate interpreter there.
Some preferences are remembered. Saved `.trufact` results reopen for review in a
separate window; they do not restore an editable calculation session or install
the original compute environment.
The product rename retains the existing settings identity, compute-environment
selection and cache locations. The startup log intentionally still uses the
`DesktopPreview/logs/preview.log` path listed above, so older troubleshooting
instructions and existing installations remain compatible.

## 3. Inputs, masks and settings

### 3.1 Accepted images and plane/channel selection

Supported image extensions are **TIFF/TIF, PNG, JPG/JPEG and BMP**. The desktop
does not currently provide a pure point-cloud or centroid-CSV input workflow.

| Side | Accepted arrangement | What is analyzed |
|---|---|---|
| In-vivo | One image file, including a supported stack | One selected channel and one selected plane |
| Ex-vivo | One image or supported TIFF stack | Selected channel and selected plane range |
| Ex-vivo | Multiple individual image files | Each file must resolve to one plane after channel selection |

Selecting several files is not a way to concatenate arbitrary multi-plane stacks.
For multiple plane images, inspect the displayed file order; numbered filenames
are naturally sorted. A displayed plane number is the input sequence index, not
necessarily the number in its filename or a physical depth in micrometers.

The TIFF loader uses the supported metadata/axis conventions, including supported
ScanImage layouts. It should not be assumed that every TIFF page is a separate Z
plane: channels can also occupy pages. If interpretation is ambiguous or a channel
is invalid, inspect the error and source metadata rather than guessing a layout.
The desktop does not expose every TIFF interpretation override available elsewhere.

Channels are 0-based: Channel 0 is the first channel, Channel 1 the second.
Plane labels and range controls are 1-based: Plane 1 is the first plane.
The channel index does not identify its fluorescence color; inspect the input.
For ordinary
PNG/JPEG/BMP inputs, the shared reader converts color to a grayscale intensity image
using the maximum color channel, with transparency composited on black; those inputs
do not provide a TIFF-style channel selector. Supported 16-bit grayscale inputs
retain their intensity precision. JPEG compression or aggressive image resizing
can affect segmentation; visually inspect transformed test images before analysis.

Use the filename/dimensions above the previews and the full-path tooltip to confirm
the input. If loading a replacement fails, the previous valid image can remain
visible; read the error and do not assume the new image was loaded.

**Restrict ex-vivo planes** controls the processing subset. **Start plane** and
**End plane** bound it; **Plane step** samples that range. The end plane is included
only when reached by the step. Restricting processing does not necessarily avoid
decoding the full selected stack/channel into memory. For files that cannot be
loaded, prepare a smaller supported input outside the application.

### 3.2 Importing and assigning existing masks

Supplied masks should contain background label 0 and positive integer cell labels.
A positive label identifies a cell. Do not assume a binary image containing many
disconnected regions under one label will automatically become separate cell IDs.
Masks must have the same pixel dimensions and geometry as the selected input plane.
If you crop, rotate or resample an image, an old mask for the original image is not
automatically transformed to match it.

Supported imports include Cellpose NPY files, supported 2D integer-label NPY masks,
and ImageJ ROI ZIP files. Only load NPY object files from sources you trust; this
format can require Python object deserialization.

For multiple masks:

1. Use **Add masks…** to select one or more supported files. Open **Assign…** to
   review the associations and add further files with **Add mask files…**.
2. Inspect the plane/image, mask filename, status and detected-cell count.
3. **Suggest matches** proposes associations using the available names/context.
   It does not establish that a mask belongs to an image. Confirm the mapping,
   especially when filenames are similar or repeat in different folders.
4. Assign files manually where needed. An unassigned-file entry can be assigned
   to the selected plane; the per-plane selector provides the available masks.
5. **No mask (use cache / Cellpose)** leaves that plane to the normal segmentation
   path. **Keep current mask** retains the existing assignment. Use
   **Clear selected assignment** when the proposed association is wrong.
6. Click **Apply** to commit the assignments. **Cancel** leaves them unapplied.

The **Remove mask** action removes the current in-memory mask assignment; it does not
delete the original mask file. A valid supplied mask takes priority over generating
a new one. To work without Cellpose, cover every plane required by the selected
run, including the selected in-vivo plane. Mask validation/import itself uses the
compute worker, so a working analysis environment is still necessary.

### 3.3 Segmentation, diameter, area filtering and cache

Set segmentation parameters before starting the task; unchanged controls use the
recommended starting defaults, not an automatically optimized setting for your data.
In-vivo and ex-vivo have separate segmentation controls. The settings describe
those images independently; do not assume both require the same apparent cell size.

| Control | Meaning and use |
|---|---|
| Model | **Cellpose-SAM (cpsam)** is preselected. Choose another locally available model or **Browse for model weights…** to use a compatible file. |
| Specify cell diameter | Off by default. Cellpose works at the input pixel scale. Check it to supply a diameter in pixels (initial value 19 px) and change the processing scale. Leaving it clear does not estimate a diameter. |
| Flow threshold | Cellpose segmentation filtering control; default 0.8 |
| Cell probability threshold | Cellpose detection control; default −1.0 |
| Filter detected cells by area | **Min** and **Max** retain detected cells within the area range, inclusive. Defaults are 15–800 px². Set Min to **0 px²** to remove the lower area cutoff or select **No upper limit** to remove the upper one. |

Each image has its own collapsed **Advanced segmentation settings**. Under
**Normalization percentiles**, **Low** and **High** are the intensity percentiles
used to normalize each input plane before Cellpose segmentation. They default to
1 and 99. **Local normalization** is off by default, so these percentiles apply
to the whole plane. Enable it for uneven illumination to apply the percentiles
in local regions. **Window** sets their side length in input pixels. Try
**Segment current plane** and inspect the outlines in bright and dim regions
before applying a change to the stack. The **Images** contrast control only
adjusts the display. Imported masks bypass Cellpose normalization.

For large cells, check both the expected diameter and **Max** area. Increasing
the diameter can improve detection while a small area cutoff still excludes
the detected cells.

The mask fill and outlines displayed in **Images** and mask-assignment previews
show cells retained after area filtering. Counts distinguish detected, retained and
excluded cells. The original mask labels are retained internally; area filtering
does not erase the source mask file. Alignment uses the retained cell centroids.
Changing only area limits can reuse the raw mask without rerunning Cellpose, but
changes the analyzed cells and requires a new analysis. Existing results are then
marked as coming from the previous run.

Segmentation can reuse a valid current mask, then a compatible disk-cache result
when cache use is enabled, and otherwise run Cellpose. A very fast segmentation
stage can therefore be normal. Cache validation includes relevant image/model and
segmentation information; a cached result is not intended to substitute for a
different input or different model.

The segmentation cache controls are shared, not separate independent caches for
the two modalities. Disabling disk-cache reuse does not remove a valid mask already
held in memory. Clearing the disk cache also does not remove an imported mask or
the current in-memory mask, and may affect other runs using that shared cache.
For an intentional fresh inference, remove a supplied mask where appropriate,
disable disk-cache reuse and use the explicit segmentation action. Read the task's
source/status to confirm whether it computed or reused masks.

For a paper replay, keep the actual integer label masks from both images.
Even with the same Cellpose version and model weights, a new segmentation
in a different environment can change which triangle transform wins.
The paper check on one CA1 plane returned 885 and 874 final pairs after
separate segmentations. Exchanging the saved masks reproduced each result
in the other environment. If you want to see exactly what a previous run
displayed, open its saved `.trufact` file.

Cellpose can reuse its loaded model within a segmentation batch. The current worker
lifecycle does not promise to keep that model loaded indefinitely across separate
manual segmentation tasks.

### 3.4 Scale and physical units

The geometric transform maps **in-vivo into ex-vivo coordinates**. A scale of 2
means that a distance in the in-vivo image becomes twice as large in ex-vivo pixels.
It is not a cell-density ratio.

**Auto-detect scale** estimates a starting scale from the retained cell areas,
approximately the square root of the ratio of the two median areas. It therefore
needs meaningful segmentation masks and can be biased by segmentation quality,
different cell populations, filtering or different apparent cell sizes. More
detected cells alone do not establish the scale. A future point-cloud-only input
would need another source of scale information; this GUI currently takes images
and masks, not bare point clouds.

Automatic and manual modes keep separate search-tolerance values. Defaults are
**±0.20** for automatic mode and **±0.05** for manual mode; the initial manual
scale value is 1.80. A tolerance of 0.20 searches from 0.80 to 1.20 times the
starting estimate. It constrains the initial candidates. Refinement re-fits
the selected point correspondences and can change the scale.

If the result's scale is implausible, first inspect segmentation and calibrations,
then choose an appropriate manual estimate/range. Broadening every search setting
is not a substitute for verifying input geometry.

**Inputs → Pixel calibration** is where you enter micrometers per **square**
pixel for the images you actually loaded. Use the pixel size after any resampling.
**Use in-vivo size** starts selected. SomaPrint requires this value to convert
distances into micrometers. The starting value is **1.31 µm/px**. Check it
against your image calibration. The fields display up to six decimal places
and omit trailing zeros.

1. Compare any **TIFF header** suggestion with your acquisition records. Enter the
   correct in-vivo value and check **Use ex-vivo size** when you know that size.
   With SomaPrint disabled you can clear **Use in-vivo size** if all selected
   ex-vivo files have a size. Otherwise the in-vivo size stays selected.
   Each selected size saves that file’s calibration for TIFF
   export with the next run. You can also supply it later in **Save image…**.
2. With multiple ex-vivo files, select a plane to set the size for its source file.
   If you have verified the same size for every open ex-vivo file, **Apply size
   to all ex-vivo files** confirms it for all of them at once.
3. When the in-vivo size and the size of every selected ex-vivo source are
   confirmed, and the ex-vivo sizes agree, **Scale** shows their ratio. It is
   **in-vivo µm/px ÷ ex-vivo µm/px**. For example, 1.30 ÷ 0.65 gives 2.00
   ex-vivo pixels per in-vivo pixel. Select **Use as starting scale** to start
   the search at this ratio. This turns off **Auto-detect scale**, uses the manual search
   tolerance and updates the starting scale when the confirmed sizes change.
   Confirming sizes alone lets you export calibrated TIFFs while continuing to
   estimate scale from cell areas.
4. To enter your own scale, clear **Use as starting scale** and edit **Scale**.
   To return to the cell-area estimate, select **Auto-detect scale**. If a
   linked calibration becomes unavailable, the interface returns to auto-detect.
   For ex-vivo files with different pixel sizes, use the cell-area estimate or
   run planes with a common confirmed size together.

After a run, open **Plane results → Plane details → Transform**. **Pixel-size ratio**
shows the ratio for that plane pair. **Search starting scale** gives the value
used and its source (cell areas, manual entry, or pixel sizes). **Final fitted scale**
is the transform used to place images and cells. A difference between the ratio
and the fit can reflect tissue deformation, calibration uncertainty or alignment error.

**SomaPrint distance reference** uses the in-vivo calibration divided by the
final fitted scale. For example, an in-vivo pitch of 1.31 µm/px and a fitted
scale of 1.80 give 0.72778 in-vivo µm per ex-vivo pixel for matching. If the
ex-vivo grid is calibrated at 0.710227 µm/px, a TIFF exported onto that grid
uses 0.710227 µm/px for measuring the ex-vivo specimen. These values describe
different physical reference frames. Saved results use the settings of their run.

### 3.5 Alignment and SomaPrint controls

Settings has three pages: **Inputs**, **Segmentation** and **Alignment**. The
SomaPrint controls are the last group on the **Alignment** page, because SomaPrint
runs on each plane directly after its alignment.

Most users should begin with the current defaults, inspect results, and adjust a
specific setting in response to an identified issue. The common alignment controls
are directly accessible; advanced controls can remain collapsed.

| Alignment control | Current default / purpose |
|---|---|
| In-vivo / ex-vivo triangle neighbors | 15 / 20; local neighborhoods used to build geometric features |
| Nearest triangle shapes | 30 nearest ex-vivo shapes for each retained in-vivo triangle |
| Also search mirrored orientation | On. Search once as acquired and once after reflecting in-vivo left to right. |
| Inlier radius (ex-vivo px) | 12. Count a nearby ex-vivo cell at most once per transform. |
| Descriptor tolerance | 0.10. Keep shape distances strictly below this value. |

**Search · Custom** signals a change to the search controls, including the starting
scale mode and tolerance in Inputs. **Restore paper search settings** resets those
controls. Check segmentation, calibration, masks, GPU and SomaPrint separately.
The reset preserves these choices. The **Paper defaults** label describes the
search settings only.

For each plane, the search uses triangles from each cell and pairs of neighbors.
With sides L1 ≥ L2 ≥ L3, it keeps triangles with L3/L1 ≥ 0.08 and
(L2 − L3)/L1 ≥ 0.12. These checks limit unstable vertex assignments. It searches
for similar triangles across the entire ex-vivo field, checks the longest-side
ratio and fitted scale, and scores all eligible transformations. CPU and GPU
use the same search coverage. Switching hardware can change numerical rounding.
Dense fields can take longer and require more memory than in a limited search.

For each orientation, the program checks up to 20 representative transforms
using a simplified neighborhood comparison (four best errors from ten neighbor
vectors). It selects the transform with the most confirmed pairs and refits it
up to five times. **Plane details** shows the selected transform before refinement
and the resulting transform. The registered images use the refined transform.

With **Enable SomaPrint** enabled, the selected alignment is followed by cell-level
matching and its statistical/iteration checks. Turning it off leaves geometric
alignment available, but removes the normal SomaPrint evidence for acceptance;
an unrun SomaPrint result is not a successful zero-pair result.

SomaPrint advanced controls include the initial and anchor-neighborhood sizes
(defaults 15 and 10), spatial distances (100 and 250 µm), LR thresholds (0.05 for
the initial and later stages), minimum/maximum iterations (3 and 10), and the
statistical reference (second-best by default, with a low-score alternative).
These affect matching/statistics. They are not whole-run probabilities of error.
Do not relax a threshold merely to obtain a `supported` label. Interpretation of the
plots and final pair count is described in Section 4.

The desktop launches one analysis process. When resources permit, this
process prepares independent transforms for several planes while segmentation
or matching continues. It still searches every selected plane and applies the
same filters, verification, refinement and SomaPrint rules. Each run checks
its own inputs. A rerun may reuse valid segmentation masks, as before.

**Comparing run times.** Time from **Run** through completion. Compare fresh
segmentation against fresh segmentation, and runs with saved masks separately.
First use can include model loading, CUDA initialization and code compilation.
Changing an image or a segmentation parameter may require new masks. Keep
the original label masks if you want to repeat exactly the same registration.

On a tested combination of GPU, software and built-in Cellpose-SAM weights,
the segmentation worker can combine several operations on the GPU. It keeps
the original image scale, model precision and tile order. Other configurations
use the regular Cellpose implementation. You can keep your existing compatible
environment. No extra package or change to your analysis settings is required.

For troubleshooting, close TRU-FACT, open PowerShell in the source root and run
the following commands to use standard Cellpose and serialize plane searches
in that session. Close the shell to restore the usual launch settings.

```powershell
$env:TRUFACT_NATIVE_CELLPOSE = "1"
$env:TRUFACT_SERIAL_SEARCH = "1"
$env:TRUFACT_NO_PRELOAD = "1"
.\.venv\Scripts\python.exe TRUFACT_GUI.py
```

These switches do not disable mask reuse. Use the same saved labels to check
registration. To compare segmentation itself, start each test with the same
original images and no existing masks or cache hits.

### 3.6 Whole runs, stage actions and changing settings

**Run** is the normal end-to-end action. The stage actions are useful for inspection:

- **Segment current plane** and **Segment selected images** prepare masks without
  completing the entire analysis.
- **Align selected planes** computes alignment without the full SomaPrint stage.
- **Analyze existing masks** analyzes the supplied/current masks using the current
  configuration; it can recompute alignment and run enabled SomaPrint. It is not
  a command to append SomaPrint to an arbitrary old saved transform.

A running task uses the input/configuration snapshot captured at its start.
Changes intended for the next run do not rewrite that snapshot. To replace inputs
during a run, click **Stop**, wait until stopping has finished, then change the files.
Results from replaced inputs must not be mistaken for the new input's results.
**Stop** requests cancellation. Allow the worker and its child processes to exit
before changing files or starting another run.
Partial or stopped output does not establish a complete analysis.

If parameters or inputs change after a run, the views can retain the old result
for inspection, accompanied by a previous-run warning. Rerun to obtain results for
the new settings. Merely selecting another result plane, zooming, changing display
contrast or switching result tabs does not require recomputing its analysis.

## 4. Understanding and reviewing results

### 4.1 Execution status and assessment answer different questions

Execution status says whether a computation completed. Assessment says what the
implemented matching rule concluded from its evidence. Neither is biological ground
truth. In the default workflow, assessment follows SomaPrint; geometric verify
counts and other diagnostics do not independently override it into acceptance.

| Display | How to interpret it |
|---|---|
| `supported` | A completed SomaPrint run supports the match under its implemented heuristic. A false positive remains possible. |
| `uncertain` | Alignment found a transform, but the run did not support the match, evidence was inconclusive, or enabled SomaPrint did not complete. Hover the heading or open **Plane details** to distinguish these cases. A false negative remains possible. |
| `not aligned` | Pre-alignment did not produce a usable transform, so there is no overlay to inspect. Read the execution reason; this is not a biological mismatch verdict. The label was `failed` in earlier versions; a SomaPrint run that cannot finish is `uncertain`, not `not aligned`. |
| `Running` / `Not run` / `Stopped` / `Incomplete` | Processing is ongoing, has not run, was cancelled by the user, or did not return a completed result. These are process states, not match assessments. |
| `SomaPrint off` | SomaPrint was disabled; no SomaPrint assessment was performed. |
| `Aligned` / SomaPrint `completed` (`done` in technical fields) | That stage completed. Completion alone does not mean the match is correct. |
| Missing pair count (`—` / blank) | The relevant result is unavailable, not a measured zero. |

The desktop maps raw `correct` to `supported` and raw `wrong` and `uncertain`
to `uncertain`. Raw assessments remain available in Plane details and exports.
For a completed SomaPrint calculation, support requires at least two valid
rounds. In every consecutive pair of rounds, the later count must be at least
90% of the preceding count. Equality qualifies. A larger drop anywhere in the
curve, even if followed by recovery, gives `uncertain`. A statistical abort
(for example, too few anchors or no cutoff) also gives `uncertain`. A user
cancellation is reported separately.

This heuristic concerns pre-alignment. It cannot establish individual cell
identities or supply a probability of correctness. False-positive and
false-negative rates have not been established across new datasets.

If final statistics fail, a previously growing iteration curve cannot substitute
for a completed final result. Read the failure message in Statistics/Plane details.
For example, failure to find a cutoff means the statistical selection did not
complete; it does not by itself prove that the geometric transform is wrong.

### 4.2 Strongly recommended review before accepting a match

**Use visual inspection as a final acceptance check, including for `supported` and
Rank 1 results.** For a z-stack, also review neighboring planes and transform
consistency. These checks can reveal errors, but are not an independent guarantee
of every matched cell's identity.

1. **Check Images first.** Confirm the intended channels and plane, sharp enough
   image information, sensible segmentation, and retained/excluded-cell counts.
   A blurred, cropped or incorrectly segmented input can undermine all later steps.
2. **Inspect Alignment at several locations.** Compare the overlay and the two
   grayscale views. Choose **Reference frame → In-vivo** to check where the
   ex-vivo structures fall in the original in-vivo field of view. Zoom into
   widely separated structures, including the center and edges of the overlap.
   Look for corresponding patterns and coherent geometry, not just a few nearby
   bright spots. Partial field-of-view overlap is allowed; nonoverlapping regions
   are not automatically a failure.
3. **Inspect Cell matches.** Look at several proposed pairs and their distribution
   across the overlap. Check that the display is not supported only by one small
   dense patch or a few implausible correspondences. Counts alone cannot establish
   the correct identities.
4. **Read Statistics and failures.** A convincing-looking overlay does not make a
   failed statistical run complete. Conversely, an `uncertain` label can
   accompany a plausible transform. Retain that distinction in your interpretation.
5. **For a related z-stack, inspect Across planes.** Compare the leading plane with
   nearby input planes, including lower-ranked or uncertain ones. Investigate an
   isolated jump in scale, orientation, translation or mirror selection. Check the
   images to decide whether the jump is plausible.
6. **Keep the evidence.** Export the run and useful comparison plots. Where a
   biological conclusion depends on exact identity, use the appropriate independent
   experimental evidence; visual checks and these metrics are not its replacement.

If the label and your image inspection disagree, do not hide the disagreement by
changing a threshold solely to obtain the desired label. Check inputs, masks,
scale assumptions and search coverage, and record unresolved cases.

Across-plane consistency is useful when planes come from a coherent acquisition.
It is not an automatic acceptance rule. Several wrong solutions can be mutually
consistent, and genuine changes, deformation or unrelated images can produce
discontinuities. A transition from −180° to +180° can be angle wrapping rather
than a large physical rotation. Thick projections can plausibly overlap several
depths: a leading plane does not establish an exact biological depth by itself.

### 4.3 Layout and plane navigation

**Settings** on the left and **Plane results** on the right can be shown/hidden and
resized. Settings starts open. Its toolbar button is the first item at the upper left,
above the panel (the program name is in the window title bar); **Plane
results** is at the far right. Between them, **Run** and **Stop** form one group and
**Export** follows after a divider. Before the first run, the right end of the bottom
status bar says what Run needs next. Each panel has an **×** button in its upper-right
corner to hide it without clearing inputs, settings or results. Use its toolbar
button to reopen it; the button stays selected while the panel is visible. The
saved-result review window also places **Plane results** at the upper right.
The compact result list shows **Rank, Plane,
Assessment and SomaPrint pairs**. Open **Plane details** for transform parameters,
other counts, device, execution status and errors. Alignment, Cell matches,
Statistics and Across planes share a header: **Plane → assessment → SomaPrint
status**. An `uncertain` plane is a normal outcome and shows no notice; hover its
heading for the reason. A `not aligned`, stopped or incomplete plane has a short
explanation and **Details**, which opens the selected plane's details in the
right pane. Known reasons are shown as a plain sentence, for example "Only 2 cells
remained on this plane after the area filter; alignment needs at least 4. Check the
masks or the cell area range." The sentence is chosen by keywords in the program's
own message; an unrecognized message gets a general sentence. The reason appears first,
followed by Result, Transform, and Execution and technical details, where **Raw
message** holds the program's original text (the CSV `display_reason` also keeps it)
and **Raw assessment** preserves the original algorithm output. Selecting a different plane updates all
these views; it does not run analysis again.

Switch between ranking order and plane-number order according to the task: ranking
helps inspect leading candidates; plane order helps compare neighboring depths.
Plane identity is retained when switching views. The ex-vivo sliders in the relevant
views and the result list share the selected plane. Clicking a slider position
jumps to that plane; dragging and the left/right buttons allow continuous or
single-plane browsing. The in-vivo input-plane selector is separate.

The right-hand tab menu provides access to all result pages if the window is too
narrow to display every tab. Display navigation does not start a new analysis.
The plane slider sits directly below the relevant plot. On **Cell matches**, select
a **Pair** below the slider to inspect its two cell IDs and score. **Highlight pairs**,
**Unmatched cells**, **Pair lines** and **Display…** control the appearance of the map.
At the bottom, **Reset view** fits all cells and **Fit pairs** fits all pairs in the
plane. **Save image…** opens the save dialog on both Cell matches and Alignment.
Statistics and Across planes offer **Save PNG…** for their plots. The plane slider, its number box,
arrows and rank share one row when the page is wide enough and use two rows in a
narrow window. A colored dot before a visibility switch is the color of the layer
it shows: green in-vivo and magenta ex-vivo on Alignment (with the in-vivo opacity
slider in the same row); yellow for matched pairs and green plus magenta for
unmatched cells on Cell matches. The selected pair is marked in white.

Before the first run, each result page shows one light sentence in the middle of
its canvas, for example **Select Run to see matched cells.**, and nothing else above
it. After inputs are replaced, the same place reads **Inputs changed; select Run
again.** When a plane of a finished run has no score distribution, the reason is
shown in the same place on Statistics.
An unfinished or failed plane cannot display a final result that was never produced.

### 4.4 What each view shows

| View | What to inspect | Important interpretation |
|---|---|---|
| **Images** | Original in-vivo/ex-vivo images; mask fills, outlines and cell information; channel/plane and contrast | Each image uses its own original coordinates. Displayed masks reflect the current area filters. |
| **Alignment** | Color overlay and two grayscale images on a shared pixel grid | **Reference frame** selects the grid for all three views. Green identifies in-vivo and magenta identifies ex-vivo. |
| **Cell matches** | SomaPrint cell locations, matched/unmatched visibility, pair lines and selected pair; a **Pair details** subtab | Green/magenta dim points represent unmatched in-vivo/ex-vivo cells; yellow marks pairs at the ex-vivo position; white identifies selection. An aligned plane always shows both sets of cell positions under its transform. When SomaPrint did not finish, the pairs accepted in its last valid iteration are drawn as **candidate pairs** in the same yellow style; they are not final pairs. A line above the data area of the map states the assessment and the kind of pairs: `SUPPORTED · N final pairs`, `UNCERTAIN · N candidate pairs from iteration k`, or `no pairs`. The exported map records the assessment and pair source in file metadata. |
| **Statistics** | **Score distribution** (default) and **Iterations**, with an expandable iteration table | Statistical diagnostics concern the matching procedure. They are not a calibrated whole-run confidence score. |
| **Across planes** | Transform consistency first, with matching-count comparisons also available | Shows relationships across input planes, including gaps for unavailable results. It supplements, rather than replaces, image inspection. In Matching counts, SomaPrint final pairs is a solid orange square and Final verify an open blue ring; equal counts show the square inside the ring. On both plots, hovering highlights the nearest point in screen pixels and shows its plane and value. Click to select that plane. An exact distance tie selects the lower plane number. |

Each image/result view keeps common visibility switches and **Reset view** near
its canvas. **Display...** opens a movable, modeless settings window without shrinking the image.
Only one display window is shown at a time; its title identifies the image/view.
Opening another Display button switches that window to the corresponding controls.
You can continue inspecting images while it is open. Close it or press Escape to
hide it; your display choices remain. On small screens it may overlap the image,
so move it aside as needed.
The ex-vivo slider and arrows remain directly below the image and synchronize the
selected plane across views.

In **Images**, **Image** hides only the underlying pixels: masks and outlines can
remain visible. **Display** contains image color, contrast with **Auto**, and
**Mask opacity** with **Auto** to restore the default 26%. This is a display reset,
not an automatic segmentation estimate. Opacity changes the mask fill; outlines
remain fully visible.
Area filtering still determines which labels are shown. These controls also work
in mask-assignment previews and never change original pixels or mask labels.

In **Alignment**, choose the **Reference frame** that matches the image you
want to inspect. The upper grayscale preview always shows in-vivo and the lower
one shows ex-vivo.

| Reference frame | Upper grayscale preview | Lower grayscale preview |
| --- | --- | --- |
| **Ex-vivo** (default) | In-vivo transformed into ex-vivo coordinates | Original ex-vivo plane |
| **In-vivo** | Original in-vivo plane | Ex-vivo transformed into in-vivo coordinates |

Both choices use the same registration result. The reported scale, angle, Tx,
Ty and flip describe the forward **in-vivo → ex-vivo** transform in either view.
Drag or scroll in any of the three images to pan or zoom them together. Switching
frames while zoomed keeps the corresponding location in view. **Reset view** fits
the selected reference image. The **In-vivo** and **Ex-vivo** checkboxes and
**In-vivo opacity** control the color overlay. Under **Display**, each contrast
slider affects its image in both the overlay and its grayscale preview.

Click a cell in the **Alignment** overlay or either grayscale preview to select its
SomaPrint pair. Each grayscale image circles its own cell. The cyan locators
follow the measured mask in image coordinates, with a 6% margin. Doubling the
image magnification doubles the circle diameter. The stroke thickens gradually
as the circle grows. The overlay shows separate rings for distant centers.
For a more compact locator, turn off **Enclose full ROI** in Alignment's
**Display**. Without a measured mask the ring marks the centroid.
Use **Clear selection**, press **Esc**, click empty space, or click the same
cell endpoint twice to clear the pair. Clicking its other endpoint keeps the
pair selected. Drag to pan and use the wheel to zoom.
If a click is ambiguous, zoom in or click the relevant grayscale image.

Switch between **Alignment** and **Cell matches** to retain the selected pair,
tissue center and magnification. The map uses ex-vivo axes, including when
Alignment shows the inverse frame. On the map, **Image overlay** switches the
same canvas to the registered pixels. It is a viewing aid. Cell map exports
continue to contain centroids. Switching off **Highlight pairs** keeps the
selected pair visible and both colored endpoints selectable. The map shows
compact pixel ticks. Enable **Show axis titles** under **Display** for X/Y units.

In **Cell matches**, **Display** controls **Point size** and **Unmatched visibility**.
With **Adapt point size to zoom** on (the default), points follow the zoom part of the
way, in both directions: their size changes with the square root of the on-screen
distance between neighboring cells, so when the view grows fourfold the points grow
about twofold. The size stays within the slider's range (3 to 13 px at the default
setting). It depends only on the current view: the same zoom always gives the same
size, however you got there. Point size then sets the size at a comfortable spacing.
Turn the option off to use exactly the chosen size at every zoom.
Point size scales both matched and unmatched dots. The selected pair has a heavier
white ring, at least 10 px wider than the dots, so it is easy to find among
hundreds of pairs. The Cell matches heading is one line; the pair count is on the
line above the map. Unmatched visibility affects only the green/magenta background dots; it
does not change which cells were paired.

Display choices stay in the current session when switching tabs or planes. Contrast
is relative to each displayed image's automatically estimated intensity range;
**Auto** restores its 100% setting. Display controls do not rerun analysis, mark
results stale, or alter CSV/JSON data. Zoom and pan stay in place during display
adjustments; resizing panels may change the visible extent to retain equal X/Y scale.
PNG exports reflect the current displayed appearance.

In **Cell matches**, **Highlight pairs** shows each pair once in yellow. Turn it
off to see both centroids at their measured positions in ex-vivo coordinates.
Both colored markers have the same diameter as the yellow marker at the same zoom.
Where the green and magenta disks overlap, their shared area is white. Zoom in
to inspect small offsets between their centers. **Unmatched cells** independently controls unpaired cells.
Thin pair lines show the displacement toward the corresponding
transformed in-vivo cell. Equal X/Y scaling preserves geometry. A very wide, short
panel can consequently have horizontal empty space; resize the work area or use
the fit controls rather than interpreting this as a change in physical scale.
Missing final pairs after a failed run are not successful matches hidden by a
display toggle. Candidate pairs of an unfinished run are a review aid from its last
valid iteration: they are not counted as SomaPrint pairs, they do not change the
assessment or the ranking, and **Plane results** keeps showing no final pairs for
that plane. A run without any valid iteration has no candidate pairs.

Open **Cell matches → Pair details** for the sortable pair table: final pairs, or
candidate pairs for an unfinished run (the line above the table says which). Its columns
are Pair, In-vivo ID, Ex-vivo ID and Score (three decimals). Select a row and
use **Show in plot** to inspect its highlighted pair. Cell IDs are **1-based positions
in the filtered analysis lists**, not necessarily the original segmentation labels.
Choose **Save table…** to export the current plane in its displayed sort order. Candidate
tables identify the source iteration. The **Export → CSV (final cell pairs)** report
includes only final pairs from the run. Both CSVs use the same columns. Each side has
its own image source, plane (1-based), filtered Cell ID (1-based), integer mask label,
and centroid X/Y (column/row, 0-based pixels on that side's original image).
The in-vivo centroid precedes mirroring and registration. A centroid can be outside
an irregular ROI; use the label to identify its pixels. For imported masks, each
side also records the mask source file, mask plane and **ROI label**: the original
integer value for NPY, or the original ROI text for ImageJ ZIP (entry name if unnamed).
ZIP raster labels follow the entry order. For Cellpose or cached segmentation the
mask label identifies the generated region and the imported ROI label is empty.
Older saved runs may lack native coordinates or label mappings; unrecorded values
are left empty. Pair scores, posterior, LR and p-value are included when available
in the pair CSV and JSON (`soma.pairs`).
Posterior refers to the fitted low-score component; p-value is a right-tail
probability under H0. These quantities are different and are not probabilities
that the whole image is correct.
In the plots, plane, iteration and pair-count axes have ticks at whole numbers only.

### 4.5 Metrics and ranking

| Field | Meaning |
|---|---|
| Scale | Final geometric scale from in-vivo to ex-vivo pixels |
| Angle (°) | Reported rotation of the selected similarity transform; interpret together with Flip |
| Tx / Ty (px) | Horizontal / vertical translation in the ex-vivo pixel coordinate frame |
| Flip | Whether the selected mirror operation is applied before the similarity transform |
| Coarse inliers | Proximity-based support for the coarse transform |
| Coarse verify | Neighborhood-confirmed geometric support used in selecting the coarse transform |
| Final inliers | Proximity-based support after geometric refinement |
| Final verify | Neighborhood-confirmed geometric support after refinement |
| SomaPrint pairs | Final accepted cell pairs from a completed SomaPrint result |
| Assessment | Desktop display label; original algorithm label is retained as Raw assessment |
| Device | Reported execution backend; inspect stage information when distinguishing segmentation from alignment |

Plane details omits the four geometric counts (Coarse inliers, Coarse verify,
Final inliers and Final verify); CSV/JSON retain them. Across planes retains its
Final verify comparison. **Alignment state: Transform found** means a geometric
transform was computed, not that the match is correct. A preview is marked explicitly;
queued, stopped, incomplete and failed execution states remain distinguishable.

These counts have different selection rules and need not be equal or monotonic.
A large inlier count can fall sharply under verify's neighborhood test. SomaPrint
uses its own iterative scoring and statistical selection, so its final count can
be substantially different from final verify. Neither count is a substitute for
checking the actual transform and correspondences. “Final” means after that stage,
not scientifically confirmed truth.

Desktop ranking groups results in this order:

1. **supported** with completed SomaPrint;
2. **uncertain** with completed SomaPrint (raw `wrong` and `uncertain` share one group);
3. completed alignment with SomaPrint unfinished/failed; no final pair count is assumed.

Within each completed SomaPrint group, higher final pair count comes first, then
higher Final verify. The unfinished SomaPrint group uses Final verify only.
Exact ties use ascending original plane number. Missing counts are not zeros.
Failed alignment and preview-only/unfinished planes have no numerical rank.
Turning SomaPrint off still disables the matching ranking. Raw assessment remains
in Plane details and export. The desktop JSON names this order
`desktop_display_pairs_verify_v1`. The CLI uses the same support and count
priorities with the paper defaults.
CSV/JSON rank fields match the UI; exported rows remain in input-plane order.
A plane lower in the list can have more pairs than a higher assessment group. Rank is not a
confidence percentage. During incomplete/stopped runs, the available results do not
represent a completed comparison of all requested planes.

Runner-up verify, excess and historical composite rules may appear in technical
data or older reports. They are not the current default desktop acceptance rule.
Do not apply an old rule simply because an exported diagnostic is present.

### 4.6 Reading the SomaPrint plots

Statistics opens on **Score distribution**. Switch to **Iterations** for the
pair-count curve; expand **Iteration table** only when you need the individual
values. **Cell matches → Pair details** remains the separate final-pair table.
These views reuse the existing run's data and do not refit the statistical model.
In the score plot both axes start at zero, the histogram and its mixture fit
share orange, and the blue H0 fit is drawn around its peak only (where it exceeds
0.1 % of the peak), not along the axis.
The header separately reports **Last iteration (N): X pairs** and **Final pairs: Y**.
An unavailable or failed final result is shown as **not available**, even when an
earlier iteration has valid pairs. The final count is not added as another iteration
point. The Iterations page has one plot, the number of pairs each iteration accepted,
with (0, 0) in the lower-left corner. Each iteration's score cutoff is listed in the
Iteration table and has no plot of its own; the last iteration's cutoff is the dotted
line on Score distribution. The pair curve contains only recorded iterations:
no artificial (0, 0) point or connecting segment is added. The default view and
Reset view start both axes at zero. The score plot expands with the window; compact windows scroll within the
statistics page, keeping the main tabs and Reset view accessible.

The iteration plot tracks accepted-pair counts and available statistical quantities
over matching iterations. Later iterations use the evolving anchor correspondences.
Stopping after limited growth does not necessarily make that iteration's accepted
count identical to the final pair count: final selection uses its final statistical
criterion on the retained scoring result. This is not a restart from raw unanchored
scores solely because the count changes.

The score-distribution view shows the **last retained iteration**, not a selectable
distribution for every iteration or a separate final-filter fit. Its legend includes
the **Best scores** histogram, **H0 · second-best fit**, and combined double-Gaussian
**H + S · mixture fit** curve when available. The dotted vertical line is explicitly
the **iteration cutoff**, not the final-pair cutoff. Expand **Fit details** for
the low/high mixture component means and weights. It does not draw a separate raw
second-best histogram or separate low/high curves.

In the default reference mode, first-best scores are modeled with low- and high-score
components; second-best scores provide the basis for the fitted H0 reference.
**The fitted H0 density is not identical to the raw second-best samples.** The
low-score component and H0 are also not interchangeable by definition: they arise
from different selected score samples. An alternative low-score reference is
available in advanced settings, so read the actual run's configuration and legend.

Likelihood-ratio quantities compare fitted densities; posterior quantities describe
membership under the fitted mixture. They answer different questions. A threshold
value is not a measured probability of a false image alignment. The final statistical
filter can differ from intermediate iteration filtering. If a fit or cutoff is
unavailable, inspect its reason instead of interpreting placeholder values as a
valid distribution. Use **Reset view** on the distribution or **Reset view** for
the Statistics page if you lose the full extent. The iteration curve has interactive
zoom/pan disabled to keep its whole trajectory visible.

In **Across planes**, matching counts and transform parameters are plotted by input
plane rather than result rank. Click/select a plane to inspect its detailed views.
Only use physical Z units when the input provides reliable depth information; the
plane index alone does not imply a particular spacing in micrometers.

## 5. Exporting and keeping results

### 5.1 Choose a destination

When an analysis snapshot is available and processing is idle, click **Export**.
In the dialog, the blue **Export** button is on the left of **Cancel**.
Export is the default action; Escape closes the dialog when it is not saving.
Choose the plane summary CSV, final cell pairs CSV and/or full JSON, a result name, and the destination folder with **Browse…**.
The initial default is the Windows Documents folder under `TRU-FACT\Exports`;
subsequent exports use the remembered successful destination. You can change it
for each export and use the folder-opening action to locate the saved files.

Existing files require overwrite confirmation. Input paths are protected from
being overwritten by report export. Cancel if the destination is wrong, or select
a different folder/name. A failed write is not a successful export: check the
reported error and whether the files exist.

### 5.2 What CSV and JSON contain

Per-plane CSV/JSON records include **display_assessment** (the desktop label; a plane
without a transform is `not aligned`, written as `failed` by earlier versions) and
**display_reason** (the available explanation). The existing **assessment** field
retains `correct` / `uncertain` / `wrong` as produced by the algorithm; it is not
renamed or overwritten. These are additive fields in desktop schema version 1.
Execution status and scientific values remain unchanged. Rank uses the desktop
review policy in section 4.5, recorded in JSON's **ranking_policy** field. Use
display_assessment to reproduce the UI and assessment for existing analysis scripts.
Missing final pairs remain null/blank rather than zero. JSON carries the candidate
pairs of an unfinished run under separate keys (`soma.candidate_id1`, `candidate_id2`,
`candidate_pairs`, `candidate_iteration`); its final-pair keys stay empty.

| Export | Contents and intended use |
|---|---|
| CSV (final cell pairs) | One row per final SomaPrint pair across the selected planes, in `<result name>_cell_pairs.csv` |
| CSV (plane summary) | Per-selected-plane records for comparison in a spreadsheet, including failed/uncompleted states and available metrics |
| JSON | Structured run settings, input/provenance information, selected planes, statuses, results and available SomaPrint/pair details |
| PNG | A view of a particular plot or image comparison, useful for reviewing or sharing that view |

Missing measurements remain missing rather than being reported as zero successful
pairs. Read status and error fields alongside numeric columns.
`run_status=completed_with_warnings` means alignment completed but at least one
enabled SomaPrint did not (the window calls such a run **Completed** when SomaPrint
finished on at least one plane; the exported field keeps its definition); the per-plane `sp_status` and reason describe why. The JSON carries
mask provenance/metadata where applicable, **not complete mask pixel arrays**.
It also does not embed the original image files.

The reports describe the **captured run**, including its effective settings. If you
edit settings after the run, the old report does not acquire those new settings.
The previous-run warning makes this distinction visible. Rerun before exporting
results meant to represent the changed settings.

Desktop exports have their own schema. Do not assume that desktop JSON, a Streamlit
export and CLI parameter JSON are interchangeable without checking the receiving
entry point. JSON alone cannot restore all views: use the separate `.trufact`
review archive described in section 5.4.

### 5.3 Save figures and preserve reproducibility

**Save all images…** in the top toolbar, next to **Export**, saves every selected
ex-vivo plane from the completed or stopped run to a new folder. Choose its parent
folder and name once. The same command is available when reviewing a saved run.
Figures use the full frame and default display settings of the saved analysis.
Your current plane, zoom and layer selections are preserved.

- At the top level, `plane_summary.csv` records all selected planes and their statuses,
  `cell_pairs.csv` contains one row per final pair, and `results.json` holds the run report.
- `planes/plane_001/` and subsequent folders use the original selected plane numbers.
  Each aligned plane has overlay and three-panel comparison PNGs in both reference frames.
  The cell map and the two Statistics plots (score distribution and iteration pair counts)
  are saved when available. A candidate map is named `cell_matches_candidates.png`.
  Failed and unfinished planes are listed in the summary.
- `across_planes/` contains the transform-consistency and matching-count plots once
  for the run when any plane aligned.
- Select **Include original images, registered images and label masks (TIFF)** to add
  the shared in-vivo input once under `inputs/`, each selected ex-vivo input in its
  plane folder, available integer label masks before area filtering, and both
  directions of each available registration as float32 analysis TIFFs. Spatial TIFFs
  carry the confirmed calibration of their output grid when available.
- Cancelling the export or encountering a write error discards the incomplete output.
  Choose a new subfolder name if a previous export already exists.

On **Images**, **Save image…** under either preview saves a full-resolution PNG of that
plane with its displayed color, contrast, image, mask fill and outline settings.
It is available as soon as an image loads, including before running the analysis.

Select the ex-vivo plane you want to keep, then click **Save image…** in
**Alignment** or **Cell matches**. Check the in-vivo and ex-vivo plane numbers
in the dialog before saving. These are the plane numbers used for that result.

**Single image** is the default when opening **Save image…** from Alignment or Cell matches.
Switch to **All image types** to save the complete current plane-pair set. Pick a destination
folder and check the suggested subfolder name. The dialog lists the files it will
create. Each available image type has a PNG and a TIFF. The set uses the full
reference frame for each alignment image and the ex-vivo image bounds for the cell map,
even when you have zoomed in. Both reference frames are included for the overlay
and the three-panel comparison. A complete set contains 18 files, or 16 when
there is no exportable cell match map. Each save covers **one in-vivo plane and
one ex-vivo plane**. To save images for another ex-vivo plane, select that plane
and repeat. Whole-run CSV/JSON reports are available under **Export**.

For example, `M1_2P_in-z001_ex-z001` identifies plane 1 on each side.
Inside it, `03_in-vivo_aligned-to_ex-vivo.tif` uses the ex-vivo grid, while
`04_ex-vivo_aligned-to_in-vivo.tif` uses the in-vivo grid. Each has a PNG
with the same stem so you can quickly inspect the corresponding image.
Files 05 and 06 are the overlays in the ex-vivo and in-vivo frames, respectively.
Files 07 and 08 are the three-panel comparisons in the same order. File 09 is
`09_cell_matches`. Its metadata identifies final pairs or candidates and, for
candidates, the source iteration when available.

| Full-frame image | PNG | TIFF |
| --- | --- | --- |
| Original in-vivo and original ex-vivo | Grayscale for viewing at the displayed contrast | Selected channel's pixel values at the original dimensions and available pixel type |
| In-vivo aligned to ex-vivo | Registered grayscale for viewing | Display contrast by default, or resampled in-vivo intensities on the ex-vivo grid |
| Ex-vivo aligned to in-vivo | Registered grayscale for viewing | Display contrast by default, or resampled ex-vivo intensities on the in-vivo grid |
| Color overlay and three-panel comparison in each reference frame | Display RGB | Display RGB |
| Cell match map, when available | RGB centroid map on the ex-vivo pixel grid | The same RGB map, with spatial calibration when confirmed |

**Single image** offers the same image choices from both tabs. Starting in
**Alignment** selects the overlay in the displayed frame. Starting in **Cell
matches** selects the cell map when available. Choose an image, format, area and filename. The thumbnail shows
the selected output and the dimensions below it give the saved size in pixels.
For the bundled M1 2P pair, the individual alignment choices are:

| Image | What the file contains | Full-frame width × height |
| --- | --- | --- |
| Color overlay in the ex-vivo frame | Aligned in-vivo in green plus original ex-vivo in magenta, using the displayed contrast, visibility and opacity | 1024 × 1024 |
| Color overlay in the in-vivo frame | Original in-vivo in green plus aligned ex-vivo in magenta, using the same display settings | 512 × 512 |
| In-vivo aligned to ex-vivo | In-vivo intensities resampled onto the ex-vivo grid | 1024 × 1024 |
| Ex-vivo aligned to in-vivo | Ex-vivo intensities resampled onto the in-vivo grid with the inverse transform | 512 × 512 |
| Original in-vivo plane | Selected in-vivo plane and channel in their original coordinates | 512 × 512 |
| Original ex-vivo plane | Selected ex-vivo plane and channel in their original coordinates | 1024 × 1024 |
| Three-panel comparison in the ex-vivo frame | Overlay, aligned in-vivo, original ex-vivo | 3072 × 1024 |
| Three-panel comparison in the in-vivo frame | Overlay, original in-vivo, aligned ex-vivo | 1536 × 512 |
| Cell matches | Matched and unmatched cell locations rendered in the ex-vivo frame | 1024 × 1024 |

**Area.** The default uses the full reference frame. **Both images (uncropped)**
extends the overlay or comparison canvas to include both complete image footprints.
**Current view** saves the visible region at the reference image's pixel spacing.
This choice is available when the export grid matches the **Reference frame** in
Alignment. To crop in the other grid, switch reference frames in Alignment first.

**Format.** PNG is lossless for displayed colors. JPG uses lossy compression and
is suitable for sharing a visual check. Both use the current display contrast.
For **original** 16-bit unsigned planes, an extra PNG option preserves the 16-bit
values. Original TIFF planes retain their available pixel type. For registered
grayscale images, the default display TIFF stores the same 8-bit contrast and
native-grid dimensions as its PNG. Use this version for a figure or a standard
image viewer. For intensity measurements, choose the **float32** TIFF option
in **Single image**, or choose **Analysis intensities (float32)** under
**Registered TIFFs** in **All image types**. This affects files 03 and 04.
These quantitative TIFFs retain bilinearly resampled intensities and use NaN
outside the source footprint; a general-purpose viewer can display them as
solid white. Use a viewer with adjustable floating-point display range, such
as Fiji, to inspect them. Color
overlays and three-panel TIFFs contain display RGB. TIFF descriptions include
the source filenames, planes, channels, forward transform, reference grid and
crop origin in pixels. Each file represents one selected plane.

**Physical measurements in TIFFs.** For **In-vivo aligned to ex-vivo**, the output
uses the selected ex-vivo file's µm/px. For **Ex-vivo aligned to in-vivo**, it
uses the in-vivo file's µm/px. Original planes and plain color overlays also use
the calibration of their own output grid. Cropping or including both images keeps
that pixel spacing. For example, if the in-vivo pixels measure 1.30 µm and the
ex-vivo pixels measure 0.50 µm, a 10-pixel line measures 13 µm in the in-vivo
frame and 5 µm in the ex-vivo frame.

The **TIFF pixel size (µm/px)** row in **Save image…** shows the run's confirmed
values. For an older saved run, or if a value needs correction, enter it here.
The change applies to this export. Leave a field blank if the size is unknown.
In **All image types**, the two fields apply independently. For a single spatial
TIFF, the dialog shows the target field. Fiji/ImageJ reads the TIFF resolution
tags for calibrated images. The TIFF description also records the physical
pixel size and whether it came from the run or an export override. The cell map
uses the ex-vivo calibration. Three-panel comparisons span separate views and
have no specimen-wide calibration.

The default overlay is a plain image. For a presentation PNG or JPG, select
**Add transform parameters above image** to add a separate band with scale,
angle, Tx, Ty and flip for **in-vivo → ex-vivo**. The resulting filename ends in `_with-params`.
The dialog remembers the last successful folder and asks before replacing a file.

- For a **Cell matches** image, **Full map** has exactly one output pixel per
  original ex-vivo pixel. Choose **Current view** to save the region you zoomed into or selected
  with **Fit pairs**. Marker colors and unmatched-cell visibility follow the map.
  Pair lines default to **As displayed** and can be included or omitted for export.
  The saved raster contains only cell markers and the requested lines on a dark
  background. Axes, assessment text, legends and the selection ring stay in the GUI.
  RGB values encode marker colors. Use original image TIFFs for fluorescence
  intensities and the full results JSON for numerical pair data.
- **Statistics** and **Across planes** save the selected plot at its displayed range.

Keep the original images, masks and numerical results for further analysis.

For a useful run record, keep together:

- original images and their order, channels, plane choices and physical calibration;
- original imported masks, when used, and the intended mask-to-plane mapping;
- CSV and JSON from the run, plus relevant screenshots/PNGs;
- the source version or commit and the selected compute environment/version
  information, especially for comparisons across machines;
- model identity/path and any preprocessing, resizing or cropping applied before
  importing the images.

**Save all images…** can include the label masks as TIFF files. A saved `.trufact`
result does include the original mask arrays used for its analyzed planes, along
with the area filters needed to reproduce their display. CSV/JSON reports do not
include those arrays. Keep original acquisitions and imported masks separately;
the segmentation cache is a performance resource, not a backup.

To recompute with these labels, use the integer arrays from
`inputs/in_vivo_labels.tif` and `planes/plane_NNN/ex_vivo_labels.tif`.
For **Add masks…**, first convert each label TIFF to a 2D integer NPY without
rescaling, binarizing or renumbering. The source guide
`docs/PAPER_METHOD.md` includes a conversion example. Verify the plane
assignment on each side and reuse the original area limits. A mask TIFF
can be absent when the run has no corresponding segmentation.

Save results before closing the application or replacing a run you need to retain.
Moving the source folder does not move your data, external environment, caches or
exports automatically. Exported records can contain local paths and experimental
metadata; review those before sharing and share image data only with permission.

### 5.4 Save and reopen a run for review

After processing stops, choose **File → Save results for reopening…**
(**Ctrl+Shift+S**). Select a folder and filename; the extension is `.trufact`.
A progress dialog stays open while the file is written. Wait for **Results saved**
before closing the program. Existing files require confirmation before replacement;
a failed save does not replace a previously saved file.

Open it with **File → Open saved results…** (**Ctrl+O**). This opens a separate,
read-only result window without replacing the main window's inputs or settings.
It provides Images, Alignment, Cell matches, Statistics and Across planes, with
linked plane navigation, ranking and Plane details. **Run settings…** displays the
original configuration. **Export reports…**, **Save image…** and the plot **Save PNG…**
buttons work from the archived data. Cellpose, a GPU and the original source paths are not required
for reviewing this file. If first-use environment setup appears before you open
it, close that setup dialog and use the File menu; prepare computation later if needed.

The file contains:

- the exported run report, including original settings, transforms, ranking,
  cell pairs, retained score distributions and iteration statistics;
- the selected in-vivo and ex-vivo intensity planes, with their decoded pixel types,
  channel/plane labels and display metadata. Older archives store the analyzed
  float32 planes and export those available values;
- available original mask arrays for those planes and the run's area filters;
- the selected result plane and top-level tab at the time of saving.

Only selected channels/planes are included, not all channels/pages of the original
acquisition. There is no lossy image conversion. Source filenames/paths remain as
provenance, but the viewer uses embedded pixels even if those sources were moved.
File size depends mainly on included images and masks; reserve enough disk space.
Sharing the file shares these images, masks and source metadata too.

A stopped or partly failed run retains its original missing/failed states and
provisional ranks. An alignment-only live preview is not promoted to a completed
result, and saving does not finish an interrupted computation. Changes made to
inputs or parameters after analysis do not change the saved run's data.

This is a review archive, not a checkpoint for resuming computation or an editable
project. Zoom, layer visibility, selected cell pair and other temporary display
choices reopen at their defaults. To run a different analysis, use the main window
with the appropriate inputs and settings. Older CSV/JSON reports cannot recreate
all image views by themselves; save a `.trufact` file while the run is available.

### 5.5 Use a transform in downstream analysis

For reproducibility, keep **JSON**. The `method` record identifies the algorithm,
its fixed thresholds and any deviations from the default search or assessment.
Check the submitted settings for calibration, channels, masks, segmentation and
SomaPrint details. In an aligned plane's data, `coarse_transform` is the selected
triangle transform before refinement. Use `final_transform` for the refined
mapping. The `search` record reports the scale interval, counts by orientation
and number of refits. A historical result may lack these fields.

For a quick inspection, select a plane and read **Scale, Angle, Tx, Ty and Flip**
above the Alignment image, or open **Plane results → Plane details → Transform**.
For precise reuse, export **JSON**: UI values are rounded for readability and should
not be transcribed from a screenshot. CSV includes `scale`, `theta`, `tx`, `ty` and
`flip` for each available plane; `theta` is in degrees, and translations are in
ex-vivo pixels. It is a result summary, not the full run configuration.

In JSON, select the matching `planes` entry by its **plane** number, not by its
list position or rank. Rows stay in input-plane order; plane numbers are 1-based.
Use `scale`, `R`, `t` and `flip` together, with the `coordinates` description:

- Direction: in-vivo coordinates → ex-vivo coordinates.
- Core point coordinates: `(row, column)`, with the origin at the top-left pixel
  center; row increases downward and column increases rightward.
- If `flip` is true, first mirror the in-vivo column:
  `column = in_vivo_width - 1 - column`.
- Then, for a column vector, apply `q = scale * R @ p + t`.
  For an N×2 row-vector array, use `Q = scale * (P @ R.T) + t`.
- `t = [ty, tx]`; `tx` is horizontal/right-positive and `ty` is vertical/down-positive.
  Both are expressed in ex-vivo pixels. Do not apply an additional mirror afterward.

Prefer the saved rotation matrix to reconstructing a rotation from `theta` in
another application's coordinate system. Image-warp tools may expect the inverse
mapping, `(x, y)` ordering, a different origin, or a rotation about image center;
convert explicitly rather than pasting the displayed numbers blindly. The above
point mapping does not itself resample an image. Check several known positions
when transferring it to another tool. Resizing/cropping either input changes the
coordinate relationship and needs an appropriate conversion or a new alignment.

Review the geometry before treating it as an input to final cell-identity analysis.
The in-app SomaPrint result is a real result under that run's parameters, but not
independently confirmed biological ground truth. Review suitable neighborhood,
statistical, segmentation and calibration settings for your experiment. The current
**Analyze existing masks** operation recomputes alignment and enabled SomaPrint;
it does not accept an arbitrary saved transform and only rerun SomaPrint with it.
Use the appropriate downstream workflow if you need that fixed-transform behavior.

## 6. Troubleshooting and getting help

First identify the failing stage: **launch → environment setup → image/mask loading
→ segmentation → alignment → SomaPrint → display/export**. A problem in an earlier
stage can explain later poor results. Preserve the exact error and the run's
settings before experimenting; change one relevant setting at a time.

### 6.1 Launch, installation and environment problems

| Symptom | What to check or do |
|---|---|
| The GUI will not open or a module is missing | Open PowerShell in the folder containing `TRUFACT_GUI.py`. Follow Section 1.1 with the same interpreter for installation and startup. Check that `.\.venv\Scripts\python.exe -m pip check` succeeds. |
| Windows or an organization blocks launching/installing | Verify the package's source and follow the organization's approved installation procedure. Preserve the exact message; a dependency installation error and an operating-system restriction need different fixes. |
| Python is missing or `py` is unrecognized | Install Python 3.11 for Windows x64 or use the path to an existing Python 3.11 interpreter. Conda is optional. The in-app installer becomes available after the GUI starts. |
| Recommended setup fails | Read the shown reason and installation log. Check internet access, free space under the reported installation/cache locations, write permission and any proxy restrictions. Retry only after addressing the reported cause. |
| Setup was cancelled | Wait for it to stop. The previous environment selection remains; the new partial folder is not ready. The reported failed-install folder may be cleaned up when no task uses it, but do not delete the active environment or shared model/cache roots indiscriminately. |
| An existing environment appears in the list but cannot be used | Select its actual `python.exe`, run **Check Environment**, and read the missing/import-failure report. Detection of a path is not validation. Use a dedicated environment if repairing dependencies would disrupt other work. |
| The environment worked on another computer | A copied path is not a transferred installation. Set up or select the environment on this computer and check compatible packages/drivers. |
| No network is available | An already prepared environment with the required local model can run offline. A fresh installation or missing model cannot be fetched offline by this GUI. Complete valid masks avoid Cellpose inference, not the analysis environment. |
| A model is missing, incompatible, or cannot load | Confirm the selected model and absolute path, selected Python/Cellpose version, and model directory. Recommended setup prepares the default model; it does not make every custom checkpoint compatible. Do not rename unrelated weights to bypass the error. |
| The model is found from one launch method but not another | Check the selected compute environment. For a local model, use **Browse for model weights…** to reselect the file by its full path. |
| GPU was requested but CPU is used | Check the master GPU permission, stage-specific control, selected environment and capability report. CPU-only packages or unavailable hardware cannot be changed by a checkbox. Confirm the actual reported stage device. |
| GPU execution fails or runs out of memory | Read the stage-specific error. Try CPU to separate hardware/runtime issues from data issues; reduce workload if needed. Check compatible drivers/packages in the selected environment rather than changing the GUI environment. |

The startup log is normally at
`%LOCALAPPDATA%\TRUFACT\DesktopPreview\logs\preview.log`.
Recommended-install logs are under `%LOCALAPPDATA%\TRUFACT\Compute`.
The startup log is not a guaranteed record of every analysis error; retain the
visible error and exported per-plane reasons too.

### 6.2 Images, masks and segmentation

| Symptom | What to check or do |
|---|---|
| A new image appears not to have loaded | Check the error, filename and dimensions. The previous valid image can remain after a failed replacement. |
| The TIFF has unexpected channels/planes | Verify acquisition metadata and channel selection. Do not equate TIFF page count with Z depth. Read the loader error; prepare an unambiguous supported image/stack if necessary while preserving calibration and geometry. |
| Multiple ex-vivo files are rejected | Each selected file must resolve to one image plane after channel selection. Multiple independent stacks are not concatenated by this input mode. |
| Plane order looks wrong | Inspect the naturally sorted filenames and input sequence. Plane 12 means the twelfth input plane, not necessarily a filename containing 12 or Z = 12 µm. |
| Loading a large stack exhausts memory | The selected data can be decoded before the processing range is applied. Close unnecessary workloads or prepare a smaller supported stack externally; compressed file size understates RAM needs. |
| A mask cannot be imported | Confirm its supported format, integer labels, input dimensions, selected plane/channel and compute environment. A raw image is not a label mask. A mask from before cropping/resizing does not automatically fit. |
| A mask is attached to the wrong plane | Open **Assign…**, inspect the mapping, correct it manually and Apply. Suggested names are proposals, not verified image identity. |
| Segmentation is skipped or completes immediately | A valid supplied/current mask or disk-cache result may have been reused. Inspect the source/status before assuming Cellpose ran. |
| I disabled/cleared the cache but the old mask remains | Disk-cache controls do not erase imported or in-memory masks. Remove the supplied assignment if appropriate and use the explicit segmentation action for a fresh inference. |
| Too few or no cells are retained | Compare detected and retained counts. Many detections but few retained cells suggests area filtering; few detections suggests image/channel/model/diameter/Cellpose thresholds. Check image quality before changing alignment parameters. |
| Large cells disappear from the mask display | Increase the maximum retained cell area or select **No upper limit**, if appropriate for those cells. Diameter and area filtering are separate controls. |
| Masks changed after changing area limits | This is the filtered display. Raw labels remain internally/source files remain unchanged. The changed retained cells require rerunning analysis. |
| The diameter field is disabled | Enable **Specify cell diameter** to enter a value. Clearing it processes the input at its original pixel scale. |
| Cellpose is unavailable despite having some masks | All required in-vivo/ex-vivo masks must be valid and available for a mask-only run. Unassigned required planes still need segmentation. Disk-cache availability alone is not a reliable way around readiness checks. |
| The transformed test image segments poorly | Inspect blur, clipping and resampling. Severe downscaling can remove cell information; a later alignment algorithm cannot recover image detail that is absent. |

### 6.3 Alignment, SomaPrint and interpretation

| Symptom | What to check or do |
|---|---|
| Run is unavailable or will not start | Read its readiness/status message. Check both inputs, valid plane range, ongoing tasks and the compute environment. Wait for loading or stopping to finish. |
| A plane fails before SomaPrint | Read **Plane details**. Too few retained cells, invalid geometry or failure to find a usable transform can prevent analysis; this is different from a completed negative assessment displayed as `uncertain`. |
| All planes fail | Inspect the shared cause and per-plane reasons. An environment failure, uniformly poor masks or invalid settings can affect all planes. Completion of a batch does not mean any plane was successfully aligned. |
| The recovered scale/flip/translation looks implausible | Check correct images/channels, mask assignment and filtered areas first. Inspect auto-scale assumptions or supply a reasonable manual scale range. Confirm flipped-orientation search if the data were mirrored. |
| Inliers, verify and SomaPrint counts disagree substantially | They use different correspondence rules and stages. See Section 4.5. Inspect geometry and pair locations; the largest count is not automatically the most truthful measure. |
| SomaPrint reports no cutoff / final statistics failed | Read the exact statistical error and inspect its plots, geometry and candidate data. A growing earlier pair count cannot replace the failed final filter. It can occur without proving that the geometric transform itself is wrong. |
| A visually plausible transform is `uncertain` | A false negative or incomplete statistical result is possible. Inspect segmentation, physical calibration, geometry and the failure reason. Keep the visual evidence and automated label separate. |
| A `supported` result looks wrong | A false positive is possible. Do not accept it because of the label. Check widely separated image structures and proposed identities; preserve a reproducible case for investigation. |
| Rank 1 looks worse than a lower-ranked plane | Ranking follows category, final SomaPrint count and final verify, not visual judgement or biological certainty. Review several leading and neighboring planes. |
| Across-plane transforms jump | Check angle wrapping, flip, input ordering, images and masks. Isolated changes can reveal bad solutions, but real geometry changes are also possible. Consistency is supporting evidence, not a proof. |
| The best depth seems imprecise | Plane sampling, projection thickness and overlapping structures can support several depths. A ranked plane is not automatically an exact depth measurement. |
| Processing is slower on this computer | Compare actual devices, plane/cell counts, search settings, cache source and first-time model/JIT overhead. When comparing to CLI/Streamlit, also check their worker settings; the desktop uses one analysis process with bounded background searches. Broader searches add work. |
| Stop was pressed partway through | Wait for cancellation and inspect which records actually completed. Intermediate anchors or partial counts are not final accepted pairs. Do not compare a partial ranking as though every requested plane ran. |

### 6.4 Display and export

| Symptom | What to check or do |
|---|---|
| Settings/Plane results or a tab is missing | Reopen the relevant panel from the toolbar; use the tab menu in a narrow window and resize the panels. |
| Results say settings or inputs changed | The displayed result is from the previous run. Rerun for the new configuration. Its export intentionally keeps the old run's settings. |
| A plot seems empty or is zoomed too far | Check the selected plane's status, layer/opacity controls and reset/fit controls. A failed or unrun stage may have no final data to show. |
| A rectangular region disappears or a view seems stale | Switch/reset views and compare the original Images/masks and per-plane status. If persistent, record the package revision, plane, screenshot and exact navigation steps. Do not infer a numerical cell loss solely from a display artifact. |
| Cell points occupy a small part of a wide plot | Equal spatial scaling can leave empty horizontal space. Resize the view or use **Reset view / Fit pairs**; do not stretch geometry to judge distances. |
| Progress bars vanished after completion | This is intentional. Read the global summary and the selected plane's status/details. |
| Export is disabled | Wait until processing is idle and an analysis snapshot is available. Loading images alone does not create an analysis report. |
| Export fails | Check destination permission, free space, file locks/synchronization and overwrite confirmation. Choose a different writable path if needed, then verify the saved files. |
| Export shows settings from before I edited them | It records the analyzed snapshot. Rerun to produce an export for the new settings. |
| JSON contains mask information but no mask image | JSON records mask provenance. Choose **Save all images…** and include TIFFs to save the label arrays. |
| I cannot reopen views from JSON | Use File → Open saved results with a `.trufact` file. JSON is a report without image/mask arrays; it cannot restore all views alone. See section 5.4. |
| A saved-result file will not open | Check that it is a complete `.trufact` file, not a renamed CSV/JSON/ZIP. Use a compatible app version; retain the original file and the error message. An unsuccessful open does not replace the current run. |

### 6.5 Reporting a problem

For a useful report, include as many of the following as are available:

1. The release number and any local changes. For Git users, include the commit.
2. Windows version, CPU/GPU, chosen device mode, compute Python path and environment
   check output. Include the setup log for installation failures.
3. Exact steps from launch to the issue, the complete error text, input/selected
   plane identifiers, and a screenshot of the affected view.
4. CSV/JSON for the affected run and the relevant image/statistics comparisons.
   Include both failing and nearby successful planes where useful.
5. Input formats, dimensions, channels, calibration, mask source/mapping, and any
   preprocessing or parameter changes. State what you expected and what happened.
6. A small permitted reproduction dataset, if one can be shared. A JSON export
   alone does not contain the images or complete masks needed to reproduce all
   numerical results.

Distinguish a reproducible software failure from an implausible algorithmic result
or a disagreement with biological ground truth. All deserve investigation, but
they need different evidence. Automated/synthetic tests and successful installation
checks do not establish biological matching accuracy on a new experiment.

**Contact**

If you are interested in TRU-FACT Pre-alignment, have questions, encounter problems,
or would like to discuss your application, please contact Zhengji Zhang at
zhjzhang@stanford.edu. Feedback and suggestions are welcome. For troubleshooting,
include the information listed in Section 6.5 where available.
