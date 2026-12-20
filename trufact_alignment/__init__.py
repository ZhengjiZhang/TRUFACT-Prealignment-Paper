# -*- coding: utf-8 -*-
"""trufact_alignment -- the TRU-FACT pre-alignment core: in-vivo -> ex-vivo
cell-centroid registration, Streamlit-free, importable from any front end.

See docs/ARCHITECTURE.md for the module map, call chain and coordinate contracts;
docs/STATUS.md records the checked baseline and experimental scope.
The entry is pipeline: load_inputs / run_pipeline (or run_from_sources).

Nothing is imported here on purpose: `import trufact_alignment.seg_cache` must stay light
(no numba, no matplotlib), so every caller names the module it needs, e.g.

    from trufact_alignment.pipeline import PipelineConfig, load_inputs, run_pipeline
    from trufact_alignment import asterism

Install with `pip install -e .` in a dedicated environment, then run
`python run_pipeline.py --help`. For the desktop also install `pip install -e ./desktop`.
The sibling somaprint/ package is maintained here; see its README_devnotes.md.
"""
__version__ = "0.1.0"
