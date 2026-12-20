# -*- coding: utf-8 -*-
"""CUDA backend for the candidate scoring kernels (Issue 7). The ONLY module that imports
numba.cuda; everything else asks `is_available()` and calls the `*_cuda` functions.

count_inliers_cuda(A, cs, cR, ct, B, radius, grid) -> int64 (n_cand,)
    Same definition as asterism._count_inliers_kernel (distinct B points that are the
    nearest neighbour within `radius` of some transformed A point). A block scores
    one pose in parallel over A and marks distinct targets in a bitset. float64
    throughout, so the counts equal the njit ones except for a point whose distance to a
    B point lies within ~1e-12 of `radius` (the GPU may fuse a multiply-add the CPU does
    not) -- the boundary-margin rule of the golden tests.

Set NUMBA_ENABLE_CUDASIM=1 before importing numba to run the kernel through numba's CUDA
simulator on a machine without a GPU (slow: pure Python per thread; used by the tests).
"""
from __future__ import annotations
from threading import Lock
import warnings
import numpy as np
from .backend_errors import ScoringBackendError
from ._inlier_grid import ScoreGrid, make_point_counter, scoring_grid

try:                                    # importing numba.cuda without a GPU is fine
    from numba import cuda, uint32
except Exception:                       # numba built without CUDA support
    cuda = None

_AVAILABLE = None


def is_available():
    """True when numba can use a CUDA device (or the CUDA simulator is enabled)."""
    global _AVAILABLE
    if _AVAILABLE is None:
        try:
            _AVAILABLE = cuda is not None and bool(cuda.is_available())
        except Exception:
            _AVAILABLE = False
    return _AVAILABLE


if cuda is not None:
    @cuda.jit(device=True, inline=True)
    def _claim(bits, bj):
        # Exactly one lane observes a clear bit, even for coincident points.
        mask = np.uint32(np.uint32(1) << np.uint32(bj & 31))
        old = cuda.atomic.or_(bits, bj >> 5, mask)
        return (old & mask) == 0

    _count_points = cuda.jit(device=True, inline=True)(make_point_counter(_claim))

    # `cuda` must be a module GLOBAL of the kernel (not a closure): the CUDA simulator swaps
    # the kernel's global named `cuda` for its fake module while the kernel runs.
    @cuda.jit(cache=True)
    def _count_inliers_kernel(A, cs, cR, ct, B, radius, inv, cutoff, xmin, ymin,
                              nx, ny, off, idx, stride, nwords, spill, out):
        c = cuda.blockIdx.x
        lane = cuda.threadIdx.x
        step = cuda.blockDim.x
        bits = cuda.shared.array(0, dtype=uint32)
        if spill.shape[0] > 0:
            bits = spill[c]
        total = cuda.shared.array(1, dtype=np.int32)
        if lane == 0:
            total[0] = 0
        for w in range(lane, nwords, step):
            bits[w] = 0
        cuda.syncthreads()
        cnt = _count_points(A, cs, cR, ct, B, radius, xmin, ymin, nx, ny, off, idx,
                            stride, inv, cutoff, bits, c, lane, step)
        if cnt:
            cuda.atomic.add(total, 0, np.int32(cnt))
        cuda.syncthreads()
        if lane == 0:
            out[c] = total[0]


# Adjacent desktop planes may prepare geometry on different threads.
# Allow only one live scoring batch and one active warning filter at a time.
_scoring_lock = Lock()


def count_inliers_cuda(A, cs, cR, ct, B, radius, grid, threads=128):
    """Translate only identified CUDA environment/resource errors for CPU fallback."""
    if cuda is None:
        raise ScoringBackendError("numba has no CUDA support in this environment")
    from numba import config
    if config.ENABLE_CUDASIM:
        return _count_inliers_cuda(A, cs, cR, ct, B, radius, grid, threads)
    from numba.cuda.cudadrv.error import (CudaDriverError, CudaRuntimeError, CudaSupportError,
                                         NvvmSupportError, NvrtcSupportError)
    try:
        with _scoring_lock:
            return _count_inliers_cuda(A, cs, cR, ct, B, radius, grid, threads)
    except (CudaDriverError, CudaRuntimeError, CudaSupportError, NvvmSupportError, NvrtcSupportError) as exc:
        raise ScoringBackendError(f"{type(exc).__name__}: {exc}") from exc


def _count_inliers_cuda(A, cs, cR, ct, B, radius, grid, threads=128):
    """GPU inlier counts. Use shared memory for up to 262144 targets."""
    from numba import config
    if config.ENABLE_CUDASIM:
        threads = 1  # avoid creating a Python thread per GPU lane in the simulator
    if cuda is None:
        raise RuntimeError("numba has no CUDA support in this environment")
    if not isinstance(grid, ScoreGrid):
        grid = scoring_grid(B, float(radius), grid)
    xmin, ymin, nx, ny, off, idx, stride, inverse, cutoff = grid
    n = int(cs.shape[0])
    if n == 0:
        return np.empty(0, np.int64)
    dA = cuda.to_device(np.ascontiguousarray(A, np.float64))
    dcs = cuda.to_device(np.ascontiguousarray(cs, np.float64))
    dcR = cuda.to_device(np.ascontiguousarray(cR, np.float64))
    dct = cuda.to_device(np.ascontiguousarray(ct, np.float64))
    dB = cuda.to_device(np.ascontiguousarray(B, np.float64))
    doff = cuda.to_device(off)
    didx = cuda.to_device(idx)
    nwords = (len(B) + 31) // 32
    shared_bytes = 4 * nwords if nwords <= 8192 else 0
    spill = cuda.device_array((0 if shared_bytes else n, nwords), np.uint32)
    dout = cuda.device_array(n, np.int64)
    with warnings.catch_warnings():
        # a few hundred candidates (the 2D explorer, tiny clouds) launch a "small" grid; that
        # is the workload, not a mistake worth a warning on every call
        # Some Numba builds prepend an ANSI color sequence to this message.
        warnings.filterwarnings("ignore", message=r".*Grid size \d+ .*low occupancy\.")
        _count_inliers_kernel[n, threads, 0, shared_bytes](
            dA, dcs, dcR, dct, dB, float(radius), inverse, cutoff, float(xmin), float(ymin),
            int(nx), int(ny), doff, didx, int(stride), nwords, spill, dout)
    return dout.copy_to_host()
