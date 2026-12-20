# Developer setup and technical reference

For the desktop GUI alone, follow the [quick start](../README.md).
The separate [manual](../desktop/README.md) covers input selection, calibration,
computation, inspection and export.

## Run from source

For the CLI, tests or figure reproduction, use a dedicated Python 3.11
environment. Run the following from the source root with that environment active.

```powershell
python -m pip install -e ".[test]" -e ./desktop -r requirements-gui.txt
python -m scripts.check_paper_registration --backend numba
python TRUFACT_GUI.py
```

The known-transform check runs both orientations without downloading a model.
To require actual CUDA execution, use `--backend cuda`.
The figure replay with the supplied masks also runs without Cellpose.

For fresh CLI segmentation, install Cellpose in the interpreter that will perform
the analysis. The reference run used `python -m pip install cellpose==4.2.1.1`
with a compatible PyTorch installation. Check drivers and PyTorch support for
your GPU. The desktop lets you install or reuse a separate compute interpreter.
Its recommended dependencies are listed in
`desktop/src/trufact_desktop/environment_install.py`.

```powershell
python run_pipeline.py --help
python run_pipeline.py --invivo IN.tif --exvivo STACK.tif --out results/run1
```

Replace the example input paths with your files. Use `--paper-overlays` to
save both the selected and refined registrations. CLI and desktop exports
use different schemas. Both prioritize supported alignments and then final
SomaPrint pair counts with the paper settings.

## Optional larger example inputs

The complete [release ZIP](https://github.com/ZhengjiZhang/TRUFACT-Prealignment-Paper/releases/download/v0.1.0/TRUFACT-Prealignment-Paper-v0.1.0.zip)
includes all seven TIFFs. For a Git clone or GitHub's automatic archives,
extract [TRUFACT-Example-Data.zip](https://github.com/ZhengjiZhang/TRUFACT-Prealignment-Paper/releases/download/v0.1.0/TRUFACT-Example-Data.zip)
and copy the two numbered subfolders of `example_data` directly into
`desktop/src/trufact_desktop/example_data` next to the M1 pair.

```powershell
python -m scripts.reproduce_paper_example --out results/cortex
```

Use a new output directory each time. The [figure guide](PAPER_VALIDATION.md)
gives the counts, transform parameters and limitations.

## Source map

- `trufact_alignment/` loads images, runs segmentation workers and estimates transforms.
- `somaprint/` performs cell matching and statistical filtering. See the [implementation guide](../somaprint/README_devnotes.md).
- `desktop/` contains the Qt interface, worker scripts, sample records and desktop tests.
- `run_pipeline.py` invokes the shared CLI pipeline. `analyze_shortlist.py` inspects CLI results.
- [Architecture](ARCHITECTURE.md) · [Status](STATUS.md) · [Tests](../tests/README.md) · [Validation](../VALIDATION.md)

For a bug report, include the release version, OS, device, input dimensions,
settings and steps to reproduce the issue. Avoid posting private images as public attachments.
