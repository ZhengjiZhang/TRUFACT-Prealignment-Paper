# -*- coding: utf-8 -*-
"""Issue 7: the CUDA scoring backend equals the njit one, integer for integer.

* on a GPU-less machine the kernel runs through numba's CUDA SIMULATOR (in a subprocess,
  because the simulator must be enabled before numba is imported) on a small case;
* with a real CUDA device (`backend_cuda.is_available()`), the full golden fixtures:
  count_inliers(backend="cuda") == the golden inlier counts, and select_pose with
  backend="cuda" == a CPU selection with full candidate coverage. A count that differs is accepted only if some
  transformed point lies within 1e-9 px of the radius (the boundary-margin rule) -- the
  GPU may fuse a multiply-add the CPU does not.
* resolve_backend / AlignParams.backend semantics.
"""
from __future__ import annotations
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial import cKDTree

from trufact_alignment import asterism
from trufact_alignment import backend_cuda
from trufact_alignment.verify_select import select_pose, AlignParams
from _synth import mirror, FIXTURE_SPECS
from make_golden import GUI, PRIOR_ERR, band_for, select_dict

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [s for s, _ in FIXTURE_SPECS]
HAS_CUDA = backend_cuda.is_available()

_SIM_SCRIPT = r'''
import os, sys
os.environ["NUMBA_ENABLE_CUDASIM"] = "1"
import numpy as np
from trufact_alignment import asterism, backend_cuda
asterism.CUDA_SCORE_BATCH_SIZE = 17  # exercise multiple batches and an incomplete tail
from _synth import make_pair
assert backend_cuda.is_available() and asterism.resolve_backend("auto") == "cuda"
A, B, truth = make_pair(0, n_a=150, field=(320, 320), min_sep=10.0, clutter=1.0, flip=False)
cand, meta = asterism.generate_candidates(A, B, truth["s"] * 1.05, 0.15, 10, 14, 12, 0.10, 0.08, 0.12, 120, 42)
cn = asterism.count_inliers(cand, A, B, 12.0, backend="numba"); cc = asterism.count_inliers(cand, A, B, 12.0, backend="cuda")
assert cn.max() > 60 and np.array_equal(cn, cc), (cn, cc)
rng = np.random.default_rng(0); n = 30
th = rng.uniform(0, 2 * np.pi, n)
rnd = dict(s=rng.uniform(0.8, 1.2, n), R=np.stack([np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) for a in th]),
           t=rng.random((n, 2)) * 200)
assert np.array_equal(asterism.count_inliers(rnd, A, B, 12.0, backend="numba"), asterism.count_inliers(rnd, A, B, 12.0, backend="cuda"))
# an empty candidate set goes through the same code path
assert asterism.count_inliers(dict(s=np.empty(0), R=np.empty((0, 2, 2)), t=np.empty((0, 2))), A, B, 12.0, backend="cuda").size == 0
print("CUDASIM OK", len(cn), int(cn.max()))
'''


def test_cuda_kernel_equals_numba_in_simulator():
    code = _SIM_SCRIPT
    env = dict(os.environ, NUMBA_ENABLE_CUDASIM="1", PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "tests")]))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "CUDASIM OK" in r.stdout


def test_backend_resolution():
    assert asterism.resolve_backend("numba") == "numba"
    assert asterism.resolve_backend("auto") in ("numba", "cuda")
    assert asterism.resolve_backend("auto") == ("cuda" if HAS_CUDA else "numba")
    if not HAS_CUDA:
        with pytest.raises(RuntimeError):
            asterism.resolve_backend("cuda")
    with pytest.raises(ValueError):
        asterism.resolve_backend("opencl")
    with pytest.raises(ValueError):
        AlignParams(scale_prior=1.0, scale_band_abs=0.1, inlier_radius=5.0, backend="gpu")
    p = AlignParams(scale_prior=1.0, scale_band_abs=0.1, inlier_radius=5.0)
    assert p.backend == "auto" and AlignParams.from_dict(p.to_dict()).backend == "auto"


def _boundary_ok(cand, i, A, B, radius):
    """True if candidate i has a transformed point within 1e-9 of `radius` from its nearest
    B point -- the only situation in which two float64 kernels may legitimately disagree."""
    X = cand["s"][i] * (A @ cand["R"][i].T) + cand["t"][i]
    d, _ = cKDTree(B).query(X, k=1)
    return bool(np.any(np.abs(d - radius) < 1e-9))


@pytest.mark.skipif(not HAS_CUDA, reason="no CUDA device")
@pytest.mark.parametrize("seed", SEEDS)
def test_cuda_counts_match_golden(synthetic_pairs, golden_topk, seed):
    A = synthetic_pairs[f"A{seed}"]; B = synthetic_pairs[f"B{seed}"]
    A_src = mirror(A) if bool(synthetic_pairs[f"flip{seed}"]) else A
    prior = float(synthetic_pairs[f"s{seed}"]) * (1.0 + PRIOR_ERR)
    cand, meta = asterism.generate_candidates(A_src, B, prior, band_for(prior), GUI["k"], GUI["k_b"], GUI["n_neighbors"],
                                        GUI["code_tol"], 0.08, 0.12, GUI["max_hyp"], GUI["seed"])
    radius = float(GUI["inlier_thr"])
    cpu = asterism.count_inliers(cand, A_src, B, radius, backend="numba")
    gpu = asterism.count_inliers(cand, A_src, B, radius, backend="cuda")
    assert len(gpu) == len(cpu)
    bad = np.where(cpu != gpu)[0]
    for i in bad:
        assert abs(int(cpu[i]) - int(gpu[i])) == 1 and _boundary_ok(cand, i, A_src, B, radius), \
            f"seed {seed}: candidate {i} cpu {cpu[i]} gpu {gpu[i]} and no point on the radius boundary"
    # the golden counts (cKDTree, pre-refactor) in shape-distance order == the CPU counts
    order = np.argsort(-cpu, kind="stable")
    assert np.array_equal(cpu[order], golden_topk[f"inliers{seed}"])


@pytest.mark.skipif(not HAS_CUDA, reason="no CUDA device")
@pytest.mark.parametrize("seed", SEEDS[:3])
def test_cuda_select_matches_full_cpu_search(synthetic_pairs, seed):
    A = synthetic_pairs[f"A{seed}"]; B = synthetic_pairs[f"B{seed}"]
    prior = float(synthetic_pairs[f"s{seed}"]) * (1.0 + PRIOR_ERR)
    r = select_dict(A, B, prior, backend="cuda", max_hyp=1, cluster_top=500)
    g = select_dict(A, B, prior, backend="numba", max_hyp=10**9, cluster_top=500)
    assert r is not None and g is not None
    assert r["used_flip"] == g["used_flip"] and r["verify"] == g["verify"]
    assert np.isclose(r["s"], g["s"], rtol=1e-9, atol=0)
    assert np.allclose(r["R"], g["R"], rtol=0, atol=1e-9) and np.allclose(r["t"], g["t"], rtol=0, atol=1e-6)


@pytest.mark.skipif(not HAS_CUDA, reason="no CUDA device")
def test_cuda_timing_report(synthetic_pairs, capsys):
    """Not an assertion, a number for the PR: cuda vs numba count_inliers on the largest pair."""
    import time
    A = synthetic_pairs["A2"]; B = synthetic_pairs["B2"]
    prior = float(synthetic_pairs["s2"]) * (1.0 + PRIOR_ERR)
    cand, _ = asterism.generate_candidates(A, B, prior, band_for(prior), GUI["k"], GUI["k_b"], GUI["n_neighbors"],
                                     GUI["code_tol"], 0.08, 0.12, GUI["max_hyp"], GUI["seed"])
    out = {}
    for be in ("numba", "cuda"):
        asterism.count_inliers(cand, A, B, 12.0, backend=be)                 # warm-up / compile
        t0 = time.perf_counter()
        for _ in range(3):
            asterism.count_inliers(cand, A, B, 12.0, backend=be)
        out[be] = (time.perf_counter() - t0) / 3
    with capsys.disabled():
        print(f"\n[count_inliers {len(cand['s'])} candidates x {len(A)} pts] "
              f"numba {out['numba']*1000:.1f} ms  cuda {out['cuda']*1000:.1f} ms")
