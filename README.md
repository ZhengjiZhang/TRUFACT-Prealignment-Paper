# TRU-FACT Pre-alignment v0.1.0

English · [简体中文](README.zh-CN.md)

Register one in-vivo microscopy plane against one or more ex-vivo planes, inspect the alignment, and review candidate cell identities with SomaPrint. This repository accompanies the TRU-FACT paper.

**[Download the source, desktop GUI and all three examples in one ZIP](https://github.com/ZhengjiZhang/TRUFACT-Prealignment-Paper/releases/download/v0.1.0/TRUFACT-Prealignment-Paper-v0.1.0.zip)**

[One-minute setup guide](Read_Me_To_Start_1min.txt) · [Complete manual](desktop/README.md) · [Method](docs/PAPER_METHOD.md) · [Reproduction and validation](docs/PAPER_VALIDATION.md)

## Start the desktop GUI

The tested setup is **Windows x64 with 64-bit Python 3.11**. Install Python if needed. Allow internet access and at least **10 GB of free space**, plus room for your data and outputs. The download contains source code. Python, PyQt6 and the analysis dependencies are installed locally.

1. Extract the entire ZIP to a short, writable path. In the folder containing `TRUFACT_GUI.py`, open PowerShell.
2. Run these commands once to create an isolated environment for the interface.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-gui.txt
```

3. Launch the application. For later sessions, only this command is needed.

```powershell
.\.venv\Scripts\python.exe TRUFACT_GUI.py
```

4. Choose **Install Recommended Environment** for computation, or **Use an Existing Environment** and check its Python interpreter. Compatible environments can be reused. CPU is supported. A compatible GPU can speed up segmentation and registration.
5. In **Settings → Inputs**, open `in_vivo_M1_2P.tif` on the in-vivo side and `ex_vivo_M1_2P.tif` on the ex-vivo side. Keep **Auto-detect scale** on and use **1.31 µm/px** for this in-vivo example. Leave **Specify cell diameter** clear. Click **Run**.

If the Python launcher is missing, substitute the path to Python 3.11 for `py -3.11`. See the [installation guide](desktop/README.md#11-install-the-interface-and-launch-it) for troubleshooting and the [developer guide](docs/DEVELOPMENT.md) for the CLI.

## Try the examples

The first file dialog opens `desktop/src/trufact_desktop/example_data`. Each run uses one selected in-vivo plane. The GUI numbers planes from 1.

| Exercise | In vivo | Ex vivo |
|---|---|---|
| M1 single pair | `in_vivo_M1_2P.tif` | `ex_vivo_M1_2P.tif` |
| Single plane to stack | `02_one_plane_to_stack/in_vivo_single_plane.tif` | `ex_vivo_zstack_22_planes.tif` in the same folder. Try planes 11–13 first. |
| Two stacks | In `03_stack_to_stack_Dataset2`, select plane 33 of `in_vivo_Dataset2_zstack.tif` or plane 1 of `in_vivo_Dataset2_z033.tif`. | `ex_vivo_Dataset2_zstack.tif` in the same folder. Start with planes 26–30. |

A Git clone or the automatic GitHub **Source code** archive includes the M1 pair. For the stack exercises and the cropped figure example, use the complete ZIP above or [add the stack files](docs/DEVELOPMENT.md#optional-larger-example-inputs). [Example details and calibration](desktop/src/trufact_desktop/example_data/README.txt)

## Review and reproduce a result

- Check **Images** for segmentation quality. **Alignment** displays the overlay and individual transformed images. Select a cell to inspect its pair in **Cell matches**. Compare neighboring planes in **Across planes**.
- **Supported** is an automated assessment. False positives and false negatives are possible. Review the overlap and cell assignments before using the results in a final analysis.
- **Export** writes CSV or JSON results. JSON distinguishes the selected candidate from the refined transform. **Save image…** covers the current plane pair. **Save all images…** covers analyzed planes. Save a `.trufact` archive to reopen results.
- For repeatable analysis, keep the original images, both actual label maps and run settings. Repeating segmentation can change the result. [Reproduce panels C–F on CPU](docs/PAPER_VALIDATION.md#reproduce-panels-cf-from-the-public-examples) with the supplied Dataset2 labels.

The cell-matching implementation is adapted from the lab's [Soma-print project](https://github.com/schnitzer-lab/Soma-print_v1.34). See [SomaPrint implementation notes](somaprint/README_devnotes.md).

[Release v0.1.0](https://github.com/ZhengjiZhang/TRUFACT-Prealignment-Paper/releases/tag/v0.1.0) · [Changelog](CHANGELOG.md) · [Test instructions](tests/README.md) · [Contact Zhengji Zhang](mailto:zhjzhang@stanford.edu)
