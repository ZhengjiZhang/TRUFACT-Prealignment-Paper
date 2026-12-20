"""Accelerate 2-D flow integration and per-label consistency in the CPSAM worker.

For the pinned Cellpose version only. Seed detection, mask formation and
cleanup remain in Cellpose. Nothing is patched globally.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache

import numpy as np


KERNEL = r"""
using U64 = unsigned long long;

// Integrate one trajectory per lane. Pixel centers in grid_sample's
// align_corners=false geometry, zero beyond the image. Preserve the
// rounding steps in PyTorch's float32 bilinear sampler and Euler update.
extern "C" __global__ void qc_trace(const float *flow, float *pt,
                              int n, int h, int w, int iters) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    float y = pt[k], x = pt[k+n];
    for (int iter = 0; iter < iters; ++iter) {
        float rx = __fmaf_rn(x+1.f, (float)w, -1.f)*.5f;
        float ry = __fmaf_rn(y+1.f, (float)h, -1.f)*.5f;
        int l = __float2int_rd(rx), t = __float2int_rd(ry);
        int r = l+1, b = t+1;
        float u[4] = {(r-rx)*(b-ry), (rx-l)*(b-ry),
                      (r-rx)*(ry-t), (rx-l)*(ry-t)};
        float dy = 0.f, dx = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int yy = t + (j>>1), xx = l + (j&1);
            if ((unsigned)xx < w && (unsigned)yy < h) {
                int p = yy*w + xx;
                dy = __fmaf_rn(u[j], flow[p], dy);
                dx = __fmaf_rn(u[j], flow[p+h*w], dx);
            }
        }
        x = fminf(1.f, fmaxf(-1.f, x+dx));
        y = fminf(1.f, fmaxf(-1.f, y+dy));
    }
    pt[k] = y;
    pt[k+n] = x;
}

// Pixels are indices into a padded, row-major image. Accumulate integer
// areas, first moments and bounds without an array per label.
extern "C" __global__ void qc_stats(const int* mask, const int* pixel, U64* stats, int n, int w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int p = pixel[i], y = p/w, x = p-y*w;
    U64* s = stats + 7*mask[p];
    atomicAdd(s, 1ull);
    atomicAdd(s+1, (U64)y);
    atomicAdd(s+2, (U64)x);
    atomicMax(s+3, (U64)(32768-y));
    atomicMax(s+4, (U64)(32768-x));
    atomicMax(s+5, (U64)y);
    atomicMax(s+6, (U64)x);
}

extern "C" __global__ void qc_bounds(const U64* stats, int* mid, int* steps, int count) {
    int label = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (label > count) return;
    const U64* s = stats + 7*label;
    int n = s[0];
    if (!n) {
        atomicMax(steps, 2147483647);
        return;
    }
    // Round in local bounding-box coordinates, including nearest-even ties.
    int top = 32768-s[3], left = 32768-s[4];
    mid[2*label] = top + __double2int_rn(double(s[1]-(U64)top*n)/n);
    mid[2*label+1] = left + __double2int_rn(double(s[2]-(U64)left*n)/n);
    int extent = s[5]-top+s[6]-left+4;
    atomicMax(steps, 2*extent);
}

extern "C" __global__ void qc_nearest(const int* mask, const int* pixel, const int* mid,
                                     U64* centers, int* flags, int n, int w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int p = pixel[i], label = mask[p], y = p/w, x = p-y*w;
    int dy = y-mid[2*label], dx = x-mid[2*label+1];
    // Pick the first row-major member at the minimum squared distance.
    atomicMin(centers+label, ((U64)(dy*dy+dx*dx)<<32) | (unsigned)p);
    int offsets[8] = {-w,w,-1,1,-w-1,-w+1,w-1,w+1};
    int f = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) f |= (mask[p+offsets[j]] == label)<<j;
    flags[i] = f;
}

extern "C" __global__ void qc_init(const int* mask, const int* pixel, const U64* centers,
                                  int* flags, double* heat, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && (unsigned)centers[mask[pixel[i]]] == (unsigned)pixel[i]) {
        flags[i] |= 256;
        heat[pixel[i]] = 1.;
    }
}

extern "C" __global__ void qc_step(const int* pixel, const int* flags, const double* src,
                                  double* dst, int n, int w, int more) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int p = pixel[i], f = flags[i];
    int offsets[8] = {-w,w,-1,1,-w-1,-w+1,w-1,w+1};
    double a[9];
    a[0] = src[p];
    #pragma unroll
    for (int j = 0; j < 8; ++j) a[j+1] = ((f>>j)&1) ? src[p+offsets[j]] : 0.;
    // Match the four accumulators of the nine-row FP64 reduction. Rounding
    // before adding the next unit impulse matters at symmetric centers.
    double u = (a[0]+a[4]+a[8]) + (a[1]+a[5]) + (a[2]+a[6]) + (a[3]+a[7]);
    dst[p] = __dmul_rn(u, 1./9.) + ((more && (f&256)) ? 1. : 0.);
}

extern "C" __global__ void qc_error(const int* mask, const int* pixel, const double* heat,
                                   const float* flow, double* error, int n, int w, int area) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int p = pixel[i], j = p - 2*(p/w) - w + 1;
    // The final gradient takes both neighbors, even across label boundaries.
    double y = heat[p+w]-heat[p-w], x = heat[p+1]-heat[p-1];
    double norm = sqrt(__dmul_rn(y,y) + __dmul_rn(x,x)) + 1.e-60;
    y = y/norm - (double)(flow[j]/5.f);
    x = x/norm - (double)(flow[j+area]/5.f);
    atomicAdd(error+mask[p], __dmul_rn(y,y) + __dmul_rn(x,x));
}
"""


@lru_cache(maxsize=1)
def _kernels(device):
    from cuda.bindings import driver
    from ._cpsam_cuda import _compile, _check
    module, _, _ = _compile(device)
    return {k: _check(driver.cuModuleGetFunction(module, ("qc_"+k).encode()))
            for k in ("stats", "bounds", "nearest", "init", "step", "error", "trace")}


@lru_cache(maxsize=1)
def _same_reduction(device):
    """Skip fusion if local PyTorch sums this layout in another order."""
    import torch

    rng = np.random.default_rng(811)
    for size in (2048, 2049):
        a = rng.random((9, size))
        expected = ((a[0]+a[4]+a[8])+(a[1]+a[5])+(a[2]+a[6])+(a[3]+a[7]))*(1./9.)
        result = torch.from_numpy(a).to(device).sum(dim=0) / 9
        if not np.array_equal(result.cpu().numpy(), expected):
            return False
    return True


def _args(*items):
    return (tuple(x if isinstance(x, int) else x.data_ptr() for x in items),
            tuple(ctypes.c_int if isinstance(x, int) else ctypes.c_void_p for x in items))


def _trace(flow, indices, iters, device):
    """Return the same (row, column) endpoints as 2-D steps_interp."""
    import torch
    from cuda.bindings import driver
    from ._cpsam_cuda import _check

    h, w = flow.shape[1:]
    n = len(indices[0])
    pt = torch.from_numpy(np.stack(indices).astype(np.float32)).to(device)
    field = torch.from_numpy(np.ascontiguousarray(flow)).to(device)
    # Matching the library's scalar normalization matters at integer
    # endpoints. Only the repeated sampling loop runs in a custom kernel.
    for axis, size in enumerate((h-1., w-1.)):
        pt[axis] /= size
        field[axis] *= 2./size
    pt *= 2
    pt -= 1
    stream = driver.CUstream(torch.cuda.current_stream().cuda_stream)
    args = _args(field, pt, n, h, w, iters)
    _check(driver.cuLaunchKernel(_kernels(device.index)["trace"],
                                 (n+127)//128, 1, 1, 128, 1, 1, 0, stream, args, 0))
    pt += 1
    pt *= .5
    pt[0] *= h-1.
    pt[1] *= w-1.
    return pt


@lru_cache(maxsize=1)
def _same_interpolation(device):
    """An unfused multiply-add or a different sampler can change trajectories."""
    import torch
    from cellpose import dynamics

    rng = np.random.default_rng(799)
    field = rng.normal(0, 1.2, (2, 77, 91)).astype(np.float32)
    indices = np.nonzero(np.ones(field.shape[1:], bool))
    reference = dynamics.steps_interp(field, indices, 17, device=device)
    return torch.equal(_trace(field, indices, 17, device), reference)


def _initial_masks(flow, probability, options, device):
    """Run 2-D trajectories, then use Cellpose's original seed and label rules."""
    import torch
    from cellpose import dynamics

    iters = options["niter"]
    cutoff = options["cellprob_threshold"]
    fraction = options["max_size_fraction"]
    if (device.type == "cuda" and device.index == torch.cuda.current_device()
            and flow.dtype == np.float32 and type(iters) is int and 0 < iters <= 512
            and min(probability.shape) > 1 and max(probability.shape) <= 16384
            and probability.size <= 16_000_000 and np.isfinite(flow).all()):
        foreground = probability > cutoff
        if 1024 <= np.count_nonzero(foreground) <= 4_000_000 and _same_interpolation(device):
            indices = np.nonzero(foreground)
            points = _trace(flow*foreground/5., indices, iters, device)
            labels = dynamics.get_masks_torch(points.int(), indices, probability.shape,
                                              max_size_fraction=fraction)
            if labels.dtype != np.uint16 and labels.max() < 65536:
                labels = labels.astype(np.uint16)
            return labels
    return dynamics.compute_masks(flow, probability, flow_threshold=None, device=device,
                                  niter=iters, cellprob_threshold=cutoff, max_size_fraction=fraction)


def _errors(mask, flow, device):
    """Return the per-label mean errors, or None for the library implementation."""
    import torch
    from cuda.bindings import driver
    from ._cpsam_cuda import _check

    # Match the FP64 range in Cellpose and bound squared distances, image
    # offsets, moments, and the padded workspace before launching raw kernels.
    if (device.type != "cuda" or device.index != torch.cuda.current_device()
            or mask.ndim != 2 or not mask.size or mask.dtype not in (np.uint16, np.uint32)
            or flow.shape != (2, *mask.shape) or flow.dtype != np.float32
            or max(mask.shape) > 16384 or (mask.shape[0]+2)*(mask.shape[1]+2) > 40_000_000):
        return None
    count, width = int(mask.max()), mask.shape[1]+2
    if not 0 < count < 65536 or not _same_reduction(device):
        return None
    kernels = _kernels(device.index)
    stream = driver.CUstream(torch.cuda.current_stream().cuda_stream)

    def run(key, length, args):
        _check(driver.cuLaunchKernel(kernels[key], (length+255)//256, 1, 1, 256, 1, 1, 0, stream, args, 0))

    padded = np.zeros((mask.shape[0]+2, width), np.int32)
    padded[1:-1, 1:-1] = mask
    labels = torch.from_numpy(padded).to(device)
    pixel = labels.flatten().nonzero().flatten().int()
    n = pixel.numel()
    if n < 1024:
        return None
    stats = torch.zeros((count+1, 7), dtype=torch.int64, device=device)
    mid = torch.empty((count+1, 2), dtype=torch.int32, device=device)
    steps = torch.zeros(1, dtype=torch.int32, device=device)
    run("stats", n, _args(labels, pixel, stats, n, width))
    run("bounds", count, _args(stats, mid, steps, count))
    iterations = int(steps.item())
    if not 0 < iterations <= 4096 or iterations % 2:
        return None
    centers = torch.full((count+1,), -1, dtype=torch.int64, device=device)
    flags = torch.empty_like(pixel)
    first = torch.zeros_like(labels, dtype=torch.float64)
    second = torch.zeros_like(first)
    run("nearest", n, _args(labels, pixel, mid, centers, flags, n, width))
    run("init", n, _args(labels, pixel, centers, flags, first, n))
    even = _args(pixel, flags, first, second, n, width, 1)
    odd = _args(pixel, flags, second, first, n, width, 1)
    last = _args(pixel, flags, second, first, n, width, 0)
    for k in range(0, iterations, 2):
        run("step", n, even)
        run("step", n, last if k+2 == iterations else odd)
    errors = torch.zeros(count+1, dtype=torch.float64, device=device)
    flow_gpu = torch.from_numpy(np.ascontiguousarray(flow)).to(device)
    run("error", n, _args(labels, pixel, first, flow_gpu, errors, n, width, mask.size))
    return (errors[1:]/stats[1:, 0]).cpu().numpy()


def _filter(mask, flow, device, threshold):
    import fastremap
    from cellpose import dynamics

    errors = _errors(mask, flow, device)
    # Positive squared errors sum in a different order. Even 40M FP64
    # additions have a worst-case relative roundoff below 1e-8. Recheck
    # the entire image on the native path near any decision boundary.
    if (errors is None or not np.isfinite(errors).all()
            or np.any(np.abs(errors-threshold) <= 1.e-7*max(1., abs(threshold)))):
        return dynamics.remove_bad_flow_masks(mask, flow, threshold=threshold, device=device)
    fastremap.mask(mask, 1+np.flatnonzero(errors > threshold), in_place=True)
    fastremap.renumber(mask, in_place=True)
    return mask


def compute_masks(device, shape, vectors, probability, options):
    """Intercept only a single, unresized 2D frame with flow checks on."""
    from cellpose import utils

    if (set(options) != {"flow_threshold", "cellprob_threshold", "min_size", "max_size_fraction",
                         "niter", "stitch_threshold", "do_3D"}
            or options["do_3D"] or options["stitch_threshold"]
            or not options["flow_threshold"] or not 0 < options["flow_threshold"] < np.inf
            or len(shape) != 4 or shape[0] != 1 or probability.shape != shape[:3]
            or vectors.shape != (2, *shape[:3])):
        return None
    flow = vectors[:, 0]
    mask = _initial_masks(flow, probability[0], options, device)
    if mask.max() > 0:
        mask = _filter(mask, flow, device, options["flow_threshold"])
        if mask.max() < 65536 and mask.dtype != np.uint16:
            mask = mask.astype(np.uint16)
    return utils.fill_holes_and_remove_small_masks(mask, min_size=options["min_size"])
