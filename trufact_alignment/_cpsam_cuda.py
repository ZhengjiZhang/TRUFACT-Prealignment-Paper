"""Guarded, worker-only inference for the 32 x 32 BF16 encoder of built-in CPSAM.

Use Cellpose's own weights, projections, relative-position interpolation,
tile bounds and mask rules. Merge tiles on-device, fuse 2-D flow integration,
mask consistency checks, position terms and softmax. Newer devices also
fuse both projections and the attention score computation. Explicit
BF16 rounding after each addition matters for the stability of cell boundaries.

All runtime compilation inputs are constants or numeric device attributes.
Import this module only in the isolated Cellpose worker.
"""
from __future__ import annotations

import ctypes
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, wraps
from pathlib import Path


_KERNEL = r"""
using U = unsigned short;
__device__ inline float fp(U a) {
    return __uint_as_float((unsigned int)(a) << 16);
}
__device__ inline U bf(float a) {
    U v;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(v) : "f"(a));
    return v;
}

// One warp handles the 32 x 32 key grid of a single query. Lane k
// owns key column k. Grid dimensions are exact multiples of the warp.
extern "C" __global__ void addsoft(U* __restrict__ a,
                                  const U* __restrict__ h,
                                  const U* __restrict__ w) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int r = tid / 32, k = tid & 31;
    float b = fp(w[r*32+k]);
    float m = -__int_as_float(0x7f800000);
    float buf[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float t = fp(a[r*1024+i*32+k]);
        float x = fp(bf(fp(bf(t + fp(h[r*32+i]))) + b));
        buf[i] = x;
        m = fmaxf(m, x);
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1)
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float y = expf(buf[i] - m);
        buf[i] = y;
        s += y;
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1)
        s += __shfl_xor_sync(0xffffffffu, s, d);
    #pragma unroll
    for (int i = 0; i < 32; ++i)
        a[r*1024+i*32+k] = bf(buf[i] / s);
}
"""


# MMA on 16 queries at a time avoids materializing the large, unnormalized
# logits tensor. SM 9+ supports packed BF16 addition with explicit rounding.
# Keep the value projection in cuBLAS to preserve its reduction order.
_QUERY_KEY = r"""
using Pair = unsigned int;

__device__ inline Pair pair(float lo, float hi) {
    Pair v;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(v) : "f"(hi), "f"(lo));
    return v;
}

__device__ inline Pair add(Pair a, Pair b) {
    Pair v;
    asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(v) : "r"(a), "r"(b));
    return v;
}

// Per head: Q and K [1024, 64], H and V [1024, 32], output [1024, 1024].
// Pair holds two consecutive BF16 elements. Each of four warps owns
// 8 of the 32 key columns. All warps visit key rows in ascending order.
extern "C" __global__ void query_key(const Pair* __restrict__ q,
                                    const Pair* __restrict__ k,
                                    const U* __restrict__ h,
                                    const Pair* __restrict__ v,
                                    Pair* __restrict__ out) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int group = lane / 4, col = lane % 4;
    int query = blockIdx.x * 16 + group;
    int key = (blockIdx.x / 64) * 1024 + warp * 8 + group;

    // m16n8k16: the four lanes of a group own adjacent pairs of
    // columns in two rows, separated by eight. K is used transposed.
    float buf[32][2][2];
    float peak[2] = {-__int_as_float(0x7f800000), -__int_as_float(0x7f800000)};
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float dot[2][2] = {};
        #pragma unroll
        for (int j = 0; j < 32; j += 8) {
            int a = query * 32 + j + col;
            int b = (key + i*32) * 32 + j + col;
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(dot[0][0]), "+f"(dot[0][1]), "+f"(dot[1][0]), "+f"(dot[1][1])
                : "r"(q[a]), "r"(q[a+256]), "r"(q[a+4]), "r"(q[a+260]), "r"(k[b]), "r"(k[b+4]));
        }
        #pragma unroll
        for (int z = 0; z < 2; ++z) {
            int row = query + z*8;
            Pair u = h[row*32 + i];
            Pair bias = v[row*16 + warp*4 + col];
            Pair logits = pair(dot[z][0], dot[z][1]);
            Pair score = add(add(logits, u | (u << 16)), bias);
            buf[i][z][0] = fp((U)score);
            buf[i][z][1] = fp((U)(score >> 16));
            peak[z] = fmaxf(peak[z], fmaxf(buf[i][z][0], buf[i][z][1]));
        }
    }

    __shared__ float peaks[4][16];
    #pragma unroll
    for (int z = 0; z < 2; ++z) {
        peak[z] = fmaxf(peak[z], __shfl_xor_sync(0xffffffff, peak[z], 2));
        peak[z] = fmaxf(peak[z], __shfl_xor_sync(0xffffffff, peak[z], 1));
        if (col == 0) peaks[warp][group+8*z] = peak[z];
    }
    __syncthreads();

    // Reduce over columns in exactly the 16, 8, 4, 2, 1 order of
    // addsoft. Splitting the sums differently can change cell masks.
    __shared__ float sums[4][16][4][2];
    #pragma unroll
    for (int z = 0; z < 2; ++z) {
        int r = group+8*z;
        float m = fmaxf(fmaxf(peaks[0][r], peaks[2][r]), fmaxf(peaks[1][r], peaks[3][r]));
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float s = 0.f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                float y = expf(buf[i][z][j]-m);
                buf[i][z][j] = y;
                s += y;
            }
            sums[warp][r][col][j] = s;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int z = 0; z < 2; ++z) {
        int r = group+8*z;
        float part[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float s = (sums[0][r][col][j] + sums[2][r][col][j])
                    + (sums[1][r][col][j] + sums[3][r][col][j]);
            s += __shfl_xor_sync(0xffffffff, s, 2);
            s += __shfl_xor_sync(0xffffffff, s, 1);
            part[j] = s;
        }
        float norm = part[0]+part[1];
        #pragma unroll
        for (int i = 0; i < 32; ++i)
            out[(query+8*z)*512 + i*16 + warp*4 + col] = pair(buf[i][z][0]/norm, buf[i][z][1]/norm);
    }
}

__device__ inline Pair scale_query(Pair p) {
    return pair(fp((U)p)*.125f, fp((U)(p >> 16))*.125f);
}

// [batch, 1024, 3, 16, 64] -> [3, batch*16, 1024, 64] plus two
// per-head position projections [1024, 32]. Offsets count BF16 pairs.
// 32 blocks of four warps cover two sets of 64 strips per head.
extern "C" __global__ void relpack(const Pair* __restrict__ inq,
                                  const Pair* __restrict__ rows,
                                  const Pair* __restrict__ cols,
                                  Pair* __restrict__ qkv,
                                  Pair* __restrict__ row,
                                  Pair* __restrict__ col) {
    // Two sets of 16-token strips. The horizontal strip shares one row
    // kernel. The vertical strip shares a column kernel.
    int w = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    int lane = threadIdx.x & 31;
    bool vertical = w & 1;
    w /= 2;
    int head = w / 64;
    int strip = w % 64;
    int common = strip >> 1;
    int m = (strip&1)*16 + lane/4;
    int delta = vertical ? 32 : 1;
    int index = common*(vertical ? 1 : 32) + delta*m;
    int dx = lane & 3;
    int base = ((head/16*1024+index)*48+(head&15))*32;
    int size = (gridDim.x/32)*1024*32;
    const Pair *cr = (vertical ? cols : rows) + common*1024;
    float dot[4][2][2] = {};
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        int a = base+j+dx;
        int shift = 8*delta*1536;
        Pair q0 = inq[a], q1 = inq[a+shift], q2 = inq[a+4], q3 = inq[a+4+shift];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            int b = (t*8+lane/4)*32 + j+dx;
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(dot[t][0][0]), "+f"(dot[t][0][1]), "+f"(dot[t][1][0]), "+f"(dot[t][1][1])
                : "r"(q0), "r"(q1), "r"(q2), "r"(q3), "r"(cr[b]), "r"(cr[b+4]));
        }
    }
    Pair* result = vertical ? col : row;
    #pragma unroll
    for (int z=0;z<2;++z) {
        #pragma unroll
        for (int t=0;t<4;++t) {
            int dest = (head*1024+index+z*8*delta)*16+t*4+dx;
            result[dest] = pair(dot[t][z][0],dot[t][z][1]);
        }
    }

    // Move sixteen consecutive tokens once per strip. Only this copy of
    // the query receives 1/sqrt(64). Both projections used unscaled Q.
    if (!vertical) {
       int j = lane>>3;
       int a = ((head/16*1024 + strip*16 + j)*48 + (head&15))*32 + (lane&7)*4;
       int dst = (head*1024+strip*16+j)*32+(lane&7)*4;
       #pragma unroll
       for (int v=0;v<4;++v) {
          int ia = a+v*4*1536;
          int o = dst+v*4*32;
          uint4 q=*reinterpret_cast<const uint4*>(inq+ia);
          uint4 k=*reinterpret_cast<const uint4*>(inq+ia+512);
          uint4 u=*reinterpret_cast<const uint4*>(inq+ia+1024);
          *reinterpret_cast<uint4*>(qkv+o)=make_uint4(
              scale_query(q.x), scale_query(q.y), scale_query(q.z), scale_query(q.w));
          *reinterpret_cast<uint4*>(qkv+o+size)=k;
          *reinterpret_cast<uint4*>(qkv+o+2*size)=u;
       }
    }
}
"""


def _inference(fn):
    @wraps(fn)
    def run(*args, **kw):
        import torch
        with torch.no_grad():
            return fn(*args, **kw)
    return run


def _check(response):
    if int(response[0]):
        raise RuntimeError(f"CPSAM CUDA call failed ({response[0]})")
    if len(response) == 2:
        return response[1]


@lru_cache(maxsize=1)
def _binary(major, minor):
    """Compile constant CUDA source. Does not require a current device context."""
    from cuda.bindings import nvrtc
    from ._cpsam_flow import KERNEL as flow_check
    if major < 8:
        raise RuntimeError("Fused CPSAM requires a BF16-capable CUDA device (SM 8.0+)")
    src = _KERNEL + (_QUERY_KEY if major >= 9 else "") + flow_check
    prog = _check(nvrtc.nvrtcCreateProgram(src.encode(), b"position.cu", 0, [], []))
    try:
        options = [f"--gpu-architecture=sm_{major}{minor}".encode(), b"--std=c++17"]
        result = nvrtc.nvrtcCompileProgram(prog, len(options), options)
        if int(result[0]):
            log = bytearray(_check(nvrtc.nvrtcGetProgramLogSize(prog)))
            _check(nvrtc.nvrtcGetProgramLog(prog, log))
            raise RuntimeError(log.decode(errors="replace"))
        binary = bytearray(_check(nvrtc.nvrtcGetCUBINSize(prog)))
        _check(nvrtc.nvrtcGetCUBIN(prog, binary))
    finally:
        _check(nvrtc.nvrtcDestroyProgram(prog))
    return binary


@lru_cache(maxsize=1)
def _compile(device):
    """Load once on the owning thread with its primary CUDA context current."""
    import torch
    from cuda.bindings import driver
    capability = torch.cuda.get_device_capability(device)
    binary = _binary(*capability)
    module = _check(driver.cuModuleLoadData(binary))
    fused = _check(driver.cuModuleGetFunction(module, b"query_key")) if capability[0] >= 9 else None
    return module, _check(driver.cuModuleGetFunction(module, b"addsoft")), fused


def _position_softmax(logits, horizontal, vertical):
    import torch
    from cuda.bindings import driver
    n = logits.shape[0]
    # Bound all signed 32-bit launch indices. This operation writes only
    # to the freshly allocated q @ k.T tensor. No broadcasting or padding.
    if (not 0 < n < 2048 or logits.shape != (n, 1024, 1024) or not logits.is_contiguous()
            or horizontal.shape != (n, 32, 32, 32) or vertical.shape != horizontal.shape):
        raise ValueError("Unexpected CPSAM attention tensor dimensions")
    device = torch.cuda.current_device()
    if any(not x.is_cuda or x.device.index != device or x.dtype != torch.bfloat16
           for x in (logits, horizontal, vertical)):
        raise ValueError("Fused CPSAM needs BF16 tensors on the current CUDA device")
    h, w = horizontal.contiguous(), vertical.contiguous()
    _, kernel, _ = _compile(device)
    args = ((logits.data_ptr(), h.data_ptr(), w.data_ptr()), (ctypes.c_void_p,)*3)
    stream = driver.CUstream(torch.cuda.current_stream().cuda_stream)
    _check(driver.cuLaunchKernel(kernel, n*256, 1, 1, 128, 1, 1, 0, stream, args, 0))
    return logits


def _query_key(query, key, horizontal, vertical):
    """Scaled queries, keys and the two relative-position terms to probabilities."""
    import torch
    from cuda.bindings import driver

    n = len(query)
    if (not 0 < n < 2048 or query.shape != (n, 1024, 64) or key.shape != query.shape
            or horizontal.shape != (n, 32, 32, 32) or vertical.shape != horizontal.shape):
        raise ValueError("Unexpected CPSAM query/key dimensions")
    device = torch.cuda.current_device()
    parts = (query, key, horizontal, vertical)
    if any(not x.is_cuda or x.device.index != device or x.dtype != torch.bfloat16 for x in parts):
        raise ValueError("Fused CPSAM needs BF16 tensors on the current CUDA device")
    _, _, kernel = _compile(device)
    # A contiguous view can still start halfway through a packed BF16 pair.
    # Realign the affected buffers. An unaligned bmm can also select a different
    # reduction on SM8, changing the last bit even with identical input values.
    if any(x.data_ptr() % 16 for x in parts):
        parts = tuple(x.clone(memory_format=torch.contiguous_format) if x.data_ptr() % 16 else x
                      for x in parts)
        query, key, horizontal, vertical = parts
    if kernel is None:
        return _position_softmax(torch.bmm(query, key.transpose(1, 2)), horizontal, vertical)

    buffers = [x.contiguous() for x in parts]
    weights = torch.empty((n, 1024, 1024), dtype=query.dtype, device=query.device)
    args = (tuple(x.data_ptr() for x in (*buffers, weights)), (ctypes.c_void_p,)*5)
    stream = driver.CUstream(torch.cuda.current_stream().cuda_stream)
    _check(driver.cuLaunchKernel(kernel, n*64, 1, 1, 128, 1, 1, 0, stream, args, 0))
    return weights


@lru_cache(maxsize=1)
def _projection_kernel(device):
    from cuda.bindings import driver
    module, _, mma = _compile(device)
    return _check(driver.cuModuleGetFunction(module, b"relpack")) if mma is not None else None


def _project(packed, rows, cols, scale):
    """Use vector loads only for the exact inference layout. Keep the general path."""
    import torch

    b = len(packed)
    n = b * 16
    if (b == 0 or packed.shape != (b, 32, 32, 3072)
            or rows.shape != (32, 32, 64) or cols.shape != rows.shape):
        raise ValueError("Unexpected CPSAM projection dimensions")
    inputs = (packed, rows, cols)
    device = torch.cuda.current_device()
    if any(not x.is_cuda or x.device.index != device or x.dtype != torch.bfloat16 for x in inputs):
        raise ValueError("CPSAM projections need BF16 on the current CUDA device")
    if (b <= 8 and scale == .125 and all(x.is_contiguous() and not x.data_ptr() % 16 for x in inputs)
            and (kernel := _projection_kernel(device)) is not None):
        from cuda.bindings import driver

        qkv = packed.new_empty((3, n, 1024, 64))
        row = packed.new_empty((n, 32, 32, 32))
        col = torch.empty_like(row)
        args = (tuple(x.data_ptr() for x in (*inputs, qkv, row, col)), (ctypes.c_void_p,)*6)
        stream = driver.CUstream(torch.cuda.current_stream().cuda_stream)
        _check(driver.cuLaunchKernel(kernel, n*32, 1, 1, 128, 1, 1, 0, stream, args, 0))
        return (*qkv.unbind(), row, col)

    parts = packed.reshape(b, 1024, 3, 16, 64)
    q, k, v = parts.permute(2, 0, 3, 1, 4).reshape(3, n, 1024, 64).unbind()
    field = q.view(n, 32, 32, 64)
    row = torch.einsum("bhwc,hkc->bhwk", field, rows)
    col = torch.einsum("bhwc,wkc->bhwk", field, cols)
    return q*scale, k, v, row, col


class _Attention:
    """Only attached to the worker's private, inference-only model instance."""

    def __init__(self, layer):
        from segment_anything.modeling.image_encoder import get_rel_pos

        if not layer.use_rel_pos or layer.num_heads != 16:
            raise RuntimeError("Unexpected CPSAM attention layout")
        self.qkv = layer.qkv
        self.proj = layer.proj
        self.scale = layer.scale
        self.heads = layer.num_heads
        self.rows = get_rel_pos(32, 32, layer.rel_pos_h).contiguous()
        self.cols = get_rel_pos(32, 32, layer.rel_pos_w).contiguous()

    def __call__(self, x):
        import torch
        if torch.is_grad_enabled() or x.shape[1:] != (32, 32, 1024):
            raise ValueError("Fused CPSAM is only for inference on 256-pixel tiles")
        q, k, v, row, col = _project(self.qkv(x), self.rows, self.cols, self.scale)
        weights = _query_key(q, k, row, col)
        blocks = torch.bmm(weights, v).view(len(x), self.heads, 32, 32, 64)
        return self.proj(blocks.permute(0, 2, 3, 1, 4).reshape_as(x))


def _pack_blocks(blocks):
    """Keep per-token channels together across the private encoder's 24 blocks.

    Patch embedding yields a view of NCHW storage. Residual additions
    preserve that stride, forcing both LayerNorms to recopy every block.
    Restore NCHW storage before the convolutional neck so its layout and
    convolution selection stay unchanged. A worker runs one batch at a time.
    """
    packed = False

    def enter(module, args):
        nonlocal packed
        x = args[0]
        packed = (not x.is_contiguous() and x.permute(0, 3, 1, 2).is_contiguous())
        if packed:
            return (x.contiguous(),)

    def leave(module, args, output):
        if packed:
            return output.permute(0, 3, 1, 2).contiguous().permute(0, 2, 3, 1)

    blocks[0].register_forward_pre_hook(enter)
    blocks[-1].register_forward_hook(leave)


@_inference
def prepare(model):
    """Change no shared class, cache entry or checkpoint."""
    import torch
    from cellpose.vit import CPSAM

    net = model.net
    if (not model.gpu or not isinstance(net, CPSAM) or net.ps != 8
            or net.W2.device.type != "cuda" or net.W2.device.index != torch.cuda.current_device()
            or net.W2.dtype != torch.bfloat16 or len(net.encoder.blocks) != 24):
        raise RuntimeError("Fused CPSAM requires the supported BF16 SAM ViT-L model on CUDA")
    _compile(net.W2.device.index)
    net.eval()
    bindings = [(b.attn, _Attention(b.attn)) for b in net.encoder.blocks]
    for attn, function in bindings:
        attn.forward = function
    if not getattr(model, "_trufact_fused", False):
        _pack_blocks(net.encoder.blocks)
    model._trufact_fused = True
    return model


def _load_encoder(path, device):
    """Allocate only the populated checkpoint tensors, never a random ViT-L.

    This exact Cellpose version defines two constant diameter tensors absent
    from older built-in weights. Require every other key, dtype and shape.
    Rounding to BF16 on the GPU matches Cellpose's final conversion.
    """
    import torch
    from cellpose.vit import CPSAM

    with torch.device("meta"):
        net = CPSAM(dtype=torch.bfloat16)
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    for name in ("diam_labels", "diam_mean"):
        if name not in state:
            state[name] = torch.tensor([30.])
    template = net.state_dict()
    if (state.keys() != template.keys()
            or any(not isinstance(v, torch.Tensor) or v.shape != template[k].shape
                   or v.layout != torch.strided or v.dtype not in (torch.float32, torch.bfloat16)
                   for k, v in state.items())):
        raise RuntimeError("Expected the complete supported CPSAM checkpoint")
    weights = {k: v.to(device=device, non_blocking=True).bfloat16() for k, v in state.items()}
    net.load_state_dict(weights, strict=True, assign=True)
    return net.eval()


@_inference
def _predict_tiles(model, x, scale):
    """Fold 2-D outputs on the GPU in Cellpose 4.2.1.1 tile order.

    Keep its resize, padding, bounds and FP64 taper. Round the three
    accumulated signal channels to FP32 after *each* overlap. Only the
    final cropped field crosses the bus. Styles are unused in mask mode.
    """
    import numpy as np
    import torch
    from cellpose import transforms as t

    def library():
        return model._run_net(x, rescale=scale, anisotropy=None)

    if x.ndim != 4 or len(x) != 1 or not 1 <= x.shape[3] <= 3:
        return library()
    h, w = int(x.shape[1] * scale), int(x.shape[2] * scale)
    if h < 1 or w < 1:
        return library()
    top, bottom, left, right = t.get_pad_yx(h, w, min_size=(256, 256))
    pixels = (h + top + bottom) * (w + left + right)
    # Reserve space for the encoder and allow 32 bytes per padded pixel
    # for accumulators and cropping. Keep large mosaics on the host.
    if pixels > 16_000_000 or torch.cuda.mem_get_info(model.device)[0] < 2*1024**3 + 32*pixels:
        return library()
    frame = x[0] if scale == 1. else t.resize_image(x[0], rsz=[scale, scale])
    if frame.shape != (h, w, x.shape[3]):
        return library()
    src = np.pad(frame.transpose(2, 0, 1), ((0, 0), (top, bottom), (left, right)))
    tiles, ys, xs, height, width = t.make_tiles(src, bsize=256, tile_overlap=.1, augment=False)
    batch = tiles.reshape(-1, src.shape[0], 256, 256)
    if ((height, width) != src.shape[-2:] or not len(batch) == len(ys) == len(xs)
            or batch.dtype != np.float32):
        return library()
    taper = torch.as_tensor(t._taper_mask(256, 256), device=model.device)
    if taper.dtype != torch.float64:
        return library()
    field = torch.zeros((3, height, width), device=model.device, dtype=torch.float32)
    norm = torch.zeros((height, width), device=model.device, dtype=torch.float64)
    for start in range(0, len(batch), 8):
        image = torch.as_tensor(batch[start:start+8], device=model.device, dtype=torch.bfloat16)
        values = model.net(image)[0]
        if values.dtype != torch.bfloat16 or values.shape != (len(image), 3, 256, 256):
            raise RuntimeError("Unexpected CPSAM tile output")
        for i, tile in enumerate(values.unbind(), start):
            a, b = slice(*ys[i]), slice(*xs[i])
            field[:, a, b].add_(tile * taper)
            norm[a, b].add_(taper)
    field.div_(norm)
    cropped = field[:, top:top+h, left:left+w].contiguous().cpu().numpy()
    prediction = cropped.transpose(1, 2, 0)[None]
    if scale != 1.:
        prediction = t.resize_image(prediction, x.shape[1], x.shape[2])
    return prediction[..., :2].transpose(3, 0, 1, 2), prediction[..., 2], None


def _mask_only(model, image, settings, predict=None):
    """Run the pinned 2-D eval steps without its unused RGB visualization."""
    from cellpose import models, transforms

    frame = transforms.convert_image(image, do_3D=False)
    if frame.ndim == 3:
        frame = frame[None]
    options = {**models.normalize_default, **settings["normalize"]}
    if options["normalize"]:
        frame = transforms.normalize_img(frame, **options)
    scale = 30. / settings["diameter"] if settings["diameter"] else 1.
    if predict is None:
        flow, prob, _ = model._run_net(frame, rescale=scale, anisotropy=None)
    else:
        flow, prob, _ = predict(model, frame, scale)
    labels = model._compute_masks(
        frame.shape, flow, prob, flow_threshold=settings["flow_threshold"],
        cellprob_threshold=settings["cellprob_threshold"], min_size=15,
        max_size_fraction=.4, niter=int(200/scale), stitch_threshold=0., do_3D=False)
    return labels.squeeze()


def _prime_blas(device):
    """Overlap Windows' first BF16 matmul with imports and weight loading.

    Use no model, image, RNG or shared stream. The BLAS workspace is
    per stream, so this is only worthwhile with enough spare device RAM.
    """
    import torch

    try:
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream), torch.inference_mode():
            x = torch.zeros((16, 16), dtype=torch.bfloat16, device=device)
            torch.mm(x, x)
        stream.synchronize()
    except RuntimeError as exc:
        # Only the actual network calls determine support for its shapes.
        import warnings
        warnings.warn(f"Skipping optional CPSAM matmul warmup: {exc}", RuntimeWarning)


@_inference
def load_fused(version):
    """Construct the private 4.2.1.1 inference wrapper and overlap NVRTC with loading."""
    import torch
    if (version != "4.2.1.1" or not torch.cuda.is_available() or torch.cuda.current_device() != 0
            or (free := torch.cuda.mem_get_info()[0]) < 3 * 1024**3):
        raise RuntimeError("Fused CPSAM needs Cellpose 4.2.1.1, CUDA device 0 and at least 3 GiB free")
    device = torch.device("cuda:0")
    capability = torch.cuda.get_device_capability(device)
    if capability != (12, 0):
        raise RuntimeError("This GPU uses the native Cellpose path")
    with ThreadPoolExecutor(max_workers=2) as startup:
        binary = startup.submit(_binary, *capability)
        primed = None
        if sys.platform == "win32" and capability[0] >= 8 and free >= 4 * 1024**3:
            primed = startup.submit(_prime_blas, device)
        from cellpose import models
        path = models.MODEL_DIR / "cpsam"
        if not path.is_file() or (Path("cpsam").exists() and not Path("cpsam").samefile(path)):
            raise RuntimeError("Install the built-in cpsam checkpoint before enabling fusion")

        from .model_identity import model_identity
        if model_identity(path) != "sha256:e1440429eb384f95afe32bcba6510f90d518eaedc917ede549bed6804004abe2":
            raise RuntimeError("This checkpoint uses the native Cellpose path")

        class LoadedCPSAM(models.CellposeModel):
            # These are the complete instance fields in this pinned version.
            # Inherit the real evaluation, tiling, reconstruction and dynamics.
            def __init__(self):
                self.device = device
                self.gpu = True
                self.pretrained_model = str(path)
                self.backbone = "sam_vitl"
                self.net = _load_encoder(path, device)

            def _trufact_masks(self, image, params):
                return _mask_only(self, image, params.eval_kwargs(), predict=_predict_tiles)

            def _compute_masks(self, shape, dP, cellprob, *args, **options):
                if not args:
                    from ._cpsam_flow import compute_masks
                    result = compute_masks(self.device, shape, dP, cellprob, options)
                    if result is not None:
                        return result
                return super()._compute_masks(shape, dP, cellprob, *args, **options)

        model = LoadedCPSAM()
        binary.result()
        if primed is not None:
            primed.result()
    return prepare(model)
