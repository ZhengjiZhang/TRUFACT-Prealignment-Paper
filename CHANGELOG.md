# Changelog

## v0.1.0 — 2026-12-20

### TRU-FACT paper edition

The complete ZIP includes the Python desktop GUI, command-line workflow, tests,
manual and three example datasets. Extract it and open `Read_Me_To_Start_1min.txt`.
Use 64-bit Python 3.11 on Windows x64. Install the GUI dependencies locally,
then launch `TRUFACT_GUI.py`. Choose the recommended compute environment or
reuse a compatible installation. Allow internet access and at least 10 GB free
for a new setup, plus room for data.

- Start with the M1 pair. Try the 22-plane stack, then Dataset2 in-vivo plane
  33 against ex-vivo planes 26–30. Each run uses one selected in-vivo plane.
- The GUI and CLI use the same registration core. Paper defaults use native-scale
  segmentation, an area-based starting scale, both orientations and full candidate
  scoring on CPU or CUDA. The desktop can overlap work across planes.
- Stopping a run also stops the Python interpreter behind a Windows virtual
  environment launcher. Temporary file locks no longer block the stop notification.
- Review the overlay, SomaPrint pairs and neighboring planes. A supported
  pre-alignment still requires inspection. Keep the actual masks and settings
  with the raw inputs when repeating an analysis.
- The supplied Dataset2 label maps let you reproduce the cropped cortex example
  on CPU without rerunning Cellpose. See `docs/PAPER_VALIDATION.md` for the
  procedure, reference values and scope of the other figure checks.
