TRU-FACT Pre-alignment v0.1.0 | Start here

1. Use 64-bit Python 3.11 on Windows x64. Extract the whole download.
   Open PowerShell in the folder containing TRUFACT_GUI.py.

2. Install the interface once. Internet access is required.

   py -3.11 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements-gui.txt

3. Start the GUI. Repeat only this command when you return.

   .\.venv\Scripts\python.exe TRUFACT_GUI.py

4. For computation, select Install Recommended Environment or use an
   existing compatible environment. Reserve at least 10 GB plus data space
   for a new setup. Installation and the first run can take several minutes.

5. Open both single-plane files in the initial example_data folder.

   In-vivo    in_vivo_M1_2P.tif       (use 1.31 um/px)
   Ex-vivo    ex_vivo_M1_2P.tif

   Leave Auto-detect scale on. Click Run. Check segmentation in Images,
   compare the aligned images in Alignment, then inspect Cell matches.
   A supported result can still contain errors. Check neighboring planes
   for stacks. Each run uses one selected in-vivo plane.

Full manual                 desktop/README.md
Reproduce panels C-F         docs/PAPER_VALIDATION.md
All three sets of images    https://github.com/ZhengjiZhang/TRUFACT-Prealignment-Paper/releases/tag/v0.1.0
