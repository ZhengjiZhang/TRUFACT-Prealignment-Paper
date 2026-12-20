# Tests in the release snapshot

After [installing the source and test dependencies](../docs/DEVELOPMENT.md), run these commands from the repository root.

```powershell
python -m pytest tests somaprint/tests
python -m pytest -c desktop/pyproject.toml desktop/tests
```

Core/SomaPrint tests use synthetic fixtures. Desktop tests use real Qt widgets
with an offscreen platform and synthetic/shared-core cases; some exercise external
worker processes. Optional GPU, Cellpose/model and real-data tests may skip when
the required resource is absent. Collection success is not execution evidence.
See [validation](../VALIDATION.md) for checks of the identified build, and
[paper checks](../docs/PAPER_VALIDATION.md) for image-based comparisons.
Run `python -m scripts.check_paper_registration --backend numba` for
a fast known-transform check without a segmentation environment.

For acceleration, run `tests/test_paper_acceleration.py`, `tests/test_align_planes.py`
and `tests/test_seg_worker.py`. Check `desktop/tests/test_pipeline_flow.py` for
cancellation and fallback, and `desktop/tests/test_appearance.py` for incremental
ranking. See [performance checks](../docs/PAPER_VALIDATION.md#performance-and-control-checks)
for a paired test with real inputs.

Tests specific to excluded Streamlit interfaces, research scripts and historical
repository layout are omitted. Synthetic regressions and GUI checks do not
establish biological cell-identity accuracy.
