# -*- coding: utf-8 -*-
"""pytest configuration: the golden fixtures, shared by the tests. (The repo root and
tests/ are put on sys.path by `pythonpath = . tests` in pytest.ini, not here -- Issue 10.)

Numba's threading layer is pinned to its own `workqueue` (no OpenMP / TBB) for the test
process, BEFORE numba is imported anywhere: every native library in the environment (numba,
scikit-learn, pyarrow, ...) shares one process here, and the OpenMP runtime is the one
piece numba would otherwise share with scikit-learn (Issue 8b; a one-off native crash after
a Windows update, tests/diag_native_libs.py). None of the project's own kernels are
parallel, so this changes nothing in the results or the timings."""
from __future__ import annotations
import os
from pathlib import Path

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
# Figure tests and Streamlit AppTest run in different threads. Use a headless
# canvas so desktop GUI backends do not create windows or retain GUI event loops.
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np                      # noqa: E402
import pytest                           # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures"


def _load(name):
    path = FIX / name
    if not path.exists():
        pytest.skip(f"missing fixture {path.name}: run `python tests/make_golden.py` first")
    return np.load(path, allow_pickle=False)


@pytest.fixture(scope="session")
def synthetic_pairs():
    return _load("synthetic_pairs.npz")


@pytest.fixture(scope="session")
def golden_confirmed():
    return _load("golden_confirmed.npz")


@pytest.fixture(scope="session")
def golden_topk():
    return _load("golden_topk.npz")


@pytest.fixture(scope="session")
def golden_select():
    return _load("golden_select.npz")


@pytest.fixture(scope="session")
def golden_refine():
    return _load("golden_refine.npz")
