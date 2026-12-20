# -*- coding: utf-8 -*-
"""
segmentation.py -- Cellpose segmentation: SegParams, segment_array, masks, centroids
(smart_mask_pipeline.py until Issue 10)
================================================================
The path-based loader (kept for scripts and the real-data golden; the pipeline itself
takes arrays, see Issue 8b below) -- smart_load_masks, a 3-level fallback per image file:
   Level 1: 已有 {tif}_seg.npy   → 直接读
   Level 2: 已有 {tif}_rois.zip  → 反向重建 mask + 保存 seg.npy
   Level 3: 都没有              → 跑 Cellpose + 保存两个文件

设计意图:
   - 优先信任已有的 Fiji 手工标注 / 旧 Cellpose 输出
   - 避免参数瞎猜重跑 Cellpose

(Issue 10: the stand-alone CLI with its hard-coded input folder was removed; the command
line is run_pipeline.py.)

复用(在其他脚本里 import):
    from trufact_alignment.segmentation import smart_load_masks, extract_filtered_centroids

Issue 8b -- the array-in / masks-out segmentation API (what the GUI, the CLI and the
tests use; the path-based smart_load_masks above is kept for scripts that work on files):

    params = SegParams(diameter=19, flow_threshold=0.8, cellprob_threshold=-1.0,
                       min_area=15, max_area=800, model="cpsam", gpu=True)
    masks  = segment_array(img2d, params)              # Cellpose on an in-memory image
    cents, areas = centroids_from_masks(masks, params) # + the area filter

    get_model(model, gpu)   -- the Cellpose model, built once per process and reused
                               (this is the cache the GUI used to monkey-patch in)
    masks_for(img, params, given=..., cache=SegCache())  -- Issue 8c: masks from the user's
                               file, else the segmentation cache, else Cellpose (+ cache put);
                               returns (masks, "masks" | "cache" | "cellpose")
    release_models()        -- drop the model(s) inside this process (weights + PyTorch's
                               cached GPU blocks only; the libraries and the CUDA context
                               stay -- which is why the GUI runs Cellpose in seg_worker's
                               separate process instead)

SegParams is ONE object = one reproducible segmentation: every Cellpose eval setting and
the area filter, no hidden defaults elsewhere; to_dict()/from_dict() round-trip it through
an export; it is frozen and hashable (a cache key). scikit-image, roifile and Cellpose are
imported inside the functions that need them, so importing this module is cheap and pulls
no native library into the process until segmentation actually happens.
================================================================
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Mapping, Optional, Tuple
from pathlib import Path
import numpy as np
import tifffile as tiff
from .model_identity import model_identity, resolve_model_reference


# The one Cellpose normalisation recipe in use (SegParams' default; the GUI and the tests
# refer to it by this name).
CELLPOSE_NORMALIZE = {
    "normalize": True, "percentile": [1.0, 99.0], "norm3D": False,
    "sharpen_radius": 0, "smooth_radius": 0,
    "tile_norm_blocksize": 0, "tile_norm_smooth3D": 1, "invert": False,
}


# ════════════════════════════════════════════════════════════════
# 辅助 2: 获取 TIF 形状 (不加载全图)
# ════════════════════════════════════════════════════════════════
def get_tif_shape(tif_path):
    """读图像 shape (H, W),支持 TIF / PNG / JPG / BMP。不加载全图(快)。"""
    ext = tif_path.suffix.lower()
    if ext in (".tif", ".tiff"):
        with tiff.TiffFile(str(tif_path)) as tf:
            page = tf.pages[0]
            H, W = page.shape[-2:]
        return H, W
    # PNG / JPG / BMP: 用 PIL 只读 header
    from PIL import Image
    with Image.open(str(tif_path)) as im:
        W, H = im.size      # PIL 返 (width, height)
    return H, W


# ════════════════════════════════════════════════════════════════
# 辅助 3: TIF → 单通道图(给 Cellpose / 显示用)
# ════════════════════════════════════════════════════════════════
def load_as_2d(tif_path, channel):
    """加载图像并强制压成单通道 2D float32。
    - TIF: 按 channel 参数选通道
    - PNG/JPG/BMP: 共享强度读取（展开调色板、RGB 最大分量、透明度合成到黑色）
    """
    ext = tif_path.suffix.lower()

    # ─── PNG / JPG / BMP 分支 ───
    if ext in (".png", ".jpg", ".jpeg", ".bmp"):
        from .image_io import read_intensity_image
        return read_intensity_image(tif_path)

    # ─── TIF 分支 (原逻辑) ───
    img = np.squeeze(tiff.imread(str(tif_path)))
    while img.ndim > 3:
        img = img[0]
    if img.ndim == 2:
        return img.astype(np.float32)
    if img.shape[-1] in (2, 3, 4):
        ch_axis = -1; n_ch = img.shape[-1]
    elif img.shape[0] in (2, 3, 4):
        ch_axis = 0; n_ch = img.shape[0]
    else:
        return img[0].astype(np.float32)
    if isinstance(channel, (int, np.integer)):
        # Clamp instead of raising: if the requested channel exceeds what's available
        # (e.g. a single-channel image), fall back to the last available channel.
        channel = min(max(int(channel), 0), n_ch - 1)
        return (img[..., channel] if ch_axis == -1 else img[channel]).astype(np.float32)
    raise ValueError(f"channel 必须是 int: {channel!r}")


# ════════════════════════════════════════════════════════════════
# 辅助 3.5: 找伴随文件 (companion seg.npy / rois.zip)
# ════════════════════════════════════════════════════════════════
IN_VIVO_KEYS = (
    "invivo", "in_vivo", "in-vivo",
    "2p_", "_2p", "2photon", "twophoton",
    "intravital", "gcamp", "calcium",
)
EX_VIVO_KEYS = (
    "exvivo", "ex_vivo", "ex-vivo",
    "fish", "merfish", "confocal", "hcr", "fixed", "fixedslice",
)


def _name_has_any(stem_lower, keys):
    return any(k in stem_lower for k in keys)


def find_companion_file(tif_path, kind, suffix_patterns, verbose=True):
    """
    找 TIF 的伴随文件 (seg.npy 或 rois.zip),3 级优先级:

       1. 精确同名: {tif_stem}{suffix}   ← 最严格
       2. 关键词匹配: 同文件夹里任何 {suffix} 文件,文件名含 kind 关键词
                       (kind="invivo" → 含 invivo/2p/... 关键词的文件)
                       要排除其它 kind 关键词,避免错配
       3. 文件夹唯一: 同文件夹只有一个 {suffix} 文件 → 用它

    Args:
        tif_path:        Path to TIF
        kind:            "invivo" | "exvivo"
        suffix_patterns: 后缀模式列表,如 ["_seg.npy"] 或 ["_rois.zip", ".zip"]
        verbose:         打印调试信息

    Returns:
        Path | None     (None 表示完全找不到)
    """
    folder = tif_path.parent
    tif_stem = tif_path.stem

    # —— Level 1: 精确同名 ——
    for sfx in suffix_patterns:
        cand = folder / (tif_stem + sfx)
        if cand.exists():
            return cand

    # —— Level 2: 关键词匹配 ——
    if kind == "invivo":
        match_keys, exclude_keys = IN_VIVO_KEYS, EX_VIVO_KEYS
    elif kind == "exvivo":
        match_keys, exclude_keys = EX_VIVO_KEYS, IN_VIVO_KEYS
    else:
        match_keys, exclude_keys = (), ()

    # 收集所有符合 suffix 的文件
    candidates = []
    for sfx in suffix_patterns:
        # glob 模式: *_seg.npy 或 *_rois.zip 或 *.zip
        candidates.extend(folder.glob(f"*{sfx}"))
    # 去重 & 排除 _seg.npy 不参与 .zip 匹配
    candidates = list(set(candidates))

    # 过滤: 文件名含 match_keys 之一,且不含 exclude_keys 任何一个
    matched = []
    for c in candidates:
        nm = c.stem.lower()
        if _name_has_any(nm, match_keys) and not _name_has_any(nm, exclude_keys):
            matched.append(c)

    if len(matched) == 1:
        if verbose:
            print(f"      [关键词匹配] {matched[0].name}  (TIF {tif_stem!r} 同名版本不存在)")
        return matched[0]
    elif len(matched) > 1:
        # 多个候选: 优先选含 tif_stem 部分子串的;否则用最长公共子串最长的
        best = max(matched, key=lambda p: _common_substr_len(p.stem.lower(), tif_stem.lower()))
        if verbose:
            print(f"      [关键词匹配, 多候选] 选 {best.name}  (从 {len(matched)} 个)")
        return best

    # —— Level 3: 文件夹唯一 fallback ——
    # ★★★ 关键修复: 必须排除"含反向关键词"的候选,不然会拿错 kind 的文件
    if len(candidates) == 1:
        only = candidates[0]
        nm = only.stem.lower()
        if exclude_keys and _name_has_any(nm, exclude_keys):
            if verbose:
                print(f"      [拒绝唯一回退] {only.name} 含反向关键词 "
                      f"({[k for k in exclude_keys if k in nm]}),跳过")
            return None
        # 还要排除"含其它反向关键词的衍生文件"(如 _seg.npy 是从 invivo zip 反推来的)
        # 通过读 seg.npy 的 source 字段判断
        if only.suffix == ".npy":
            try:
                meta = np.load(str(only), allow_pickle=True).item()
                src = str(meta.get("source", "")).lower()
                if exclude_keys and _name_has_any(src, exclude_keys):
                    if verbose:
                        print(f"      [拒绝唯一回退] {only.name} 的 source 含反向关键词 "
                              f"({src!r}),跳过")
                    return None
            except Exception:
                pass
        if verbose:
            print(f"      [唯一回退] {only.name}")
        return only

    return None


def _common_substr_len(a, b):
    """最长公共子串长度 (粗略相似度)"""
    if not a or not b:
        return 0
    n, m = len(a), len(b)
    dp = [0] * (m + 1)
    best = 0
    for i in range(1, n + 1):
        prev = 0
        for j in range(1, m + 1):
            cur = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev + 1
                if dp[j] > best:
                    best = dp[j]
            else:
                dp[j] = 0
            prev = cur
    return best


# ════════════════════════════════════════════════════════════════
# 辅助 4: ★★★ ROI zip → mask (反推核心)
# ════════════════════════════════════════════════════════════════
def roi_zip_to_mask(zip_path, image_shape):
    """
    从 ROI zip 反向重建 mask。每个 ROI 一个 label。
    返回: (H, W) uint16 array, 0=background, 1..N = cell labels
    """
    import roifile as roifile_lib
    from trufact_alignment.masks_io import rasterize_rois              # one rasteriser for files and uploads
    rois = roifile_lib.roiread(str(zip_path))
    if not isinstance(rois, list):
        rois = [rois]
    return rasterize_rois(rois, image_shape)


# ════════════════════════════════════════════════════════════════
# 辅助 5: mask → ROI zip
# ════════════════════════════════════════════════════════════════
def save_masks_as_roi_zip(masks, zip_path):
    import roifile as roifile_lib
    from skimage import measure
    from skimage.measure import regionprops
    rois = []
    for prop in regionprops(masks):
        minr, minc, maxr, maxc = prop.bbox
        local = prop.image.astype(np.uint8)
        local = np.pad(local, 1, mode="constant", constant_values=0)
        contours = measure.find_contours(local, 0.5)
        if not contours:
            continue
        contour = max(contours, key=len)
        coords = contour[:, ::-1].astype(np.float32)
        coords[:, 0] += minc - 1
        coords[:, 1] += minr - 1
        try:
            rois.append(roifile_lib.ImagejRoi.frompoints(coords))
        except Exception:
            pass
    roifile_lib.roiwrite(str(zip_path), rois)
    return len(rois)


# ════════════════════════════════════════════════════════════════
# 辅助 6: mask → seg.npy
# ════════════════════════════════════════════════════════════════
def save_masks_as_seg(masks, tif_path, seg_path, source="reconstructed"):
    """保存 mask 成 seg.npy (跟 Cellpose 输出兼容)"""
    data = {
        "masks": masks,
        "filename": str(tif_path),
        "source": source,
    }
    np.save(str(seg_path), data, allow_pickle=True)


# ════════════════════════════════════════════════════════════════
# Issue 8b: SegParams + the Cellpose model cache + array-in / masks-out segmentation
# ════════════════════════════════════════════════════════════════
DEFAULT_NORMALIZE = dict(CELLPOSE_NORMALIZE)          # SegParams' default (a copy)


def _freeze(d: Mapping) -> tuple:
    """dict -> hashable, order-independent tuple of pairs (lists become tuples)."""
    return tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in d.items()))


@dataclass(frozen=True)
class SegParams:
    """One reproducible segmentation: the Cellpose model, every eval setting, and the
    area filter applied to its masks. Frozen (hashable -> usable as a cache key)."""
    diameter: Optional[int] = None        # Preserve native scale as for the paper cell maps.
    flow_threshold: float = 0.8
    cellprob_threshold: float = -1.0
    min_area: int = 15                    # masks smaller than this (px^2) are dropped
    max_area: Optional[int] = 800         # ... and larger than this; None = no upper bound
    model: str = "cpsam"                  # Cellpose name or resolved local weights path
    gpu: bool = True
    normalize: tuple = field(default_factory=lambda: _freeze(DEFAULT_NORMALIZE))

    def __post_init__(self):
        if self.diameter is not None and int(self.diameter) < 1:
            raise ValueError(f"diameter must be None or >= 1, got {self.diameter!r}")
        if self.flow_threshold < 0:
            raise ValueError(f"flow_threshold must be >= 0, got {self.flow_threshold!r}")
        if int(self.min_area) < 0:
            raise ValueError(f"min_area must be >= 0, got {self.min_area!r}")
        if self.max_area is not None and int(self.max_area) <= int(self.min_area):
            raise ValueError(f"max_area ({self.max_area!r}) must exceed min_area ({self.min_area!r})")
        if not isinstance(self.model, str) or not self.model:
            raise ValueError("model must be a non-empty Cellpose model name")
        # Freeze local references before cache lookup, export or worker dispatch.
        object.__setattr__(self, "model", resolve_model_reference(self.model))
        if isinstance(self.normalize, Mapping):               # allow a dict at construction
            object.__setattr__(self, "normalize", _freeze(self.normalize))

    @property
    def normalize_dict(self) -> Dict[str, Any]:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.normalize}

    def eval_kwargs(self) -> Dict[str, Any]:
        """The keyword arguments handed to CellposeModel.eval."""
        return dict(diameter=(None if self.diameter is None else int(self.diameter)),
                    flow_threshold=float(self.flow_threshold),
                    cellprob_threshold=float(self.cellprob_threshold),
                    normalize=self.normalize_dict, do_3D=False)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self); d["normalize"] = self.normalize_dict
        return d

    @classmethod
    def from_dict(cls, d: Mapping) -> "SegParams":
        return cls(**dict(d))

    @classmethod
    def from_legacy(cls, cellpose_params: Mapping, min_area=15, max_area=800) -> "SegParams":
        """From the pre-8b dict (gpu, diameter, flow_threshold, cellprob_threshold,
        normalize_params) + the area filter that used to travel separately."""
        cp = dict(cellpose_params)
        return cls(diameter=cp.get("diameter"), flow_threshold=cp.get("flow_threshold", 0.8),
                   cellprob_threshold=cp.get("cellprob_threshold", -1.0), min_area=min_area,
                   max_area=max_area, model=cp.get("model", "cpsam"), gpu=bool(cp.get("gpu", True)),
                   normalize=cp.get("normalize_params", DEFAULT_NORMALIZE))


_MODELS: Dict[Tuple[str, bool, str], Any] = {}


def get_model(model: str = "cpsam", gpu: bool = True):
    """The Cellpose model for (name, gpu), built once per process and reused: weights are
    loaded (and GPU memory taken) a single time, however many images are segmented. Raises
    RuntimeError with a plain message when Cellpose is not installed."""
    model = resolve_model_reference(model)
    if Path(model).is_absolute() and not Path(model).is_file():
        raise FileNotFoundError(f"Model weights are not available locally: {model}")
    key = (str(model), bool(gpu), model_identity(model))
    # Release obsolete objects for the same file/device instead of accumulating
    # every revision of a retrained model in a long-lived process.
    for old_key in list(_MODELS):
        if old_key[:2] == key[:2] and old_key != key:
            del _MODELS[old_key]
    m = _MODELS.get(key)
    if m is None:
        try:
            from cellpose import models
        except ImportError as e:
            raise RuntimeError("Cellpose is not installed in this environment (pip install cellpose); "
                               f"cannot segment. ({e})") from e
        t = time.perf_counter()
        m = models.CellposeModel(gpu=bool(gpu), pretrained_model=str(model))
        _MODELS[key] = m
        print(f"      Cellpose model {model!r} (gpu={gpu}) loaded in {time.perf_counter() - t:.1f}s")
    return m


def clear_model_cache():
    _MODELS.clear()


def segment_array(arr, params: SegParams, model=None, return_flows=False):
    """Segment ONE 2D image held in memory with Cellpose. Returns the label mask (H, W),
    or (masks, flows, styles) with return_flows=True. `model` = a Cellpose model to use
    instead of get_model(params.model, params.gpu). No files are read or written.

    Equivalent to the pre-8b path (write the array as a float32 TIF, smart_load_masks ->
    run_cellpose -> load_as_2d -> eval): the same float32 array reaches the same eval call
    with the same settings.

    The caller's array is never modified: Cellpose normalises a float32 input IN PLACE
    (transforms.normalize_img keeps a float32 image instead of copying it), so eval gets
    its own copy whenever the conversion to float32 did not already make one."""
    img = np.asarray(arr, dtype=np.float32)
    if img.ndim != 2:
        raise ValueError(f"segment_array expects a 2D image, got shape {img.shape}")
    if np.shares_memory(img, arr):
        img = img.copy()
    if model is None:
        model = get_model(params.model, params.gpu)
    masks, flows, styles = model.eval(img, channels=[0, 0], **params.eval_kwargs())
    masks = np.asarray(masks)
    return (masks, flows, styles) if return_flows else masks


def centroids_from_masks(masks, params: SegParams):
    """(centroids (N, 2) [row, col], areas (N,)) of the masks that pass the area filter."""
    c, a, _ = extract_filtered_centroids(np.asarray(masks), min_area=int(params.min_area),
                                         max_area=params.max_area, verbose=False)
    return np.asarray(c, float), np.asarray(a, float)


def masks_for(arr, params: SegParams, *, given=None, cache=None, model=None, source_name=None):
    """The masks of one image, from the first available of: `given` (masks the user
    supplied for this image -- shape-checked), the segmentation `cache` (seg_cache.SegCache,
    keyed by the image's content + params), or Cellpose (segment_array; the result is put
    in the cache). Returns (masks, source) with source in {"masks", "cache", "cellpose"}."""
    img = np.asarray(arr, dtype=np.float32)
    if given is not None:
        m = np.asarray(given)
        if tuple(m.shape) != tuple(img.shape):
            raise ValueError(f"given masks are {m.shape[1]}x{m.shape[0]} px but the image is "
                             f"{img.shape[1]}x{img.shape[0]} px")
        return m, "masks"
    key = cache.key(img) if cache is not None else None        # the image's key, computed ONCE,
    identity = model_identity(params.model)
    if cache is not None:                                      # before anything can touch the pixels
        m = cache.get(img, params, key=key, model_identity=identity)
        if m is not None:
            return m, "cache"
    m = segment_array(img, params, model=model)
    if cache is not None:
        cache.put(img, params, m, source_name=source_name, key=key, model_identity=identity)
    return m, "cellpose"


def release_models():
    """Drop the cached Cellpose model(s) and give back what can be given back inside this
    process: the weights (host + GPU), PyTorch's cached GPU blocks, garbage. The CUDA
    context PyTorch created and its libraries stay until the process ends -- a full
    release needs segmentation in a separate process (the PyQt stage). Returns the number
    of models dropped."""
    import gc
    n = len(_MODELS)
    _MODELS.clear()
    gc.collect()
    try:
        import sys
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:                                   # noqa: BLE001
        pass
    return n


# ════════════════════════════════════════════════════════════════
# 辅助 7: Cellpose 跑 (Level 3 用) -- now a thin wrapper over segment_array
# ════════════════════════════════════════════════════════════════
def run_cellpose(tif_path, channel, gpu, diameter,
                  flow_threshold, cellprob_threshold, normalize_params, model="cpsam"):
    from cellpose import io
    img = load_as_2d(tif_path, channel=channel)
    print(f"      img shape={img.shape}, range=[{int(img.min())}, {int(img.max())}]")
    params = SegParams(diameter=diameter, flow_threshold=flow_threshold,
                       cellprob_threshold=cellprob_threshold, model=model, gpu=gpu,
                       normalize=normalize_params, min_area=0, max_area=None)
    t = time.perf_counter()
    masks, flows, styles = segment_array(img, params, return_flows=True)
    print(f"      Cellpose eval: {time.perf_counter() - t:.1f}s -> {int(masks.max())} cells")
    # 还需要 io.masks_flows_to_seg 来保存 cellpose 风格的 _seg.npy
    io.masks_flows_to_seg([img], [masks], [flows], [str(tif_path)], channels=[[0, 0]])
    return masks


# ════════════════════════════════════════════════════════════════
# ★★★ 主接口: 3 级优先级 smart load
# ════════════════════════════════════════════════════════════════
def smart_load_masks(tif_path, channel, cellpose_params,
                       kind=None, force_rerun=False, verbose=True):
    """
    3 级优先级加载 mask。

    Args:
        cellpose_params: a SegParams (Issue 8b) or the legacy dict
              (gpu, diameter, flow_threshold, cellprob_threshold, normalize_params)
        kind: "invivo" | "exvivo" | None (None = 只允许精确同名匹配)
              指定 kind 后会用关键词匹配同文件夹里其它名字的 zip/npy

    Returns:
        masks: (H, W) uint16 array
        source: "seg_npy" | "zip_reconstructed" | "cellpose_fresh"
    """
    # ─ Level 1: 找 seg.npy ─
    # 优先精确同名;若指定 kind,也可关键词匹配
    seg_found = None
    seg_exact = tif_path.parent / (tif_path.stem + "_seg.npy")
    if seg_exact.exists():
        seg_found = seg_exact
    elif kind is not None:
        seg_found = find_companion_file(
            tif_path, kind, ["_seg.npy"], verbose=verbose
        )

    if seg_found is not None and not force_rerun:
        if verbose:
            print(f"  [LEVEL 1: SEG-NPY] {seg_found.name}  ← 直接读")
        data = np.load(str(seg_found), allow_pickle=True).item()
        return data["masks"], "seg_npy"

    # ─ Level 2: 找 rois.zip ─
    zip_found = None
    # 先试精确同名 (_rois.zip 或 .zip)
    for sfx in ["_rois.zip", ".zip"]:
        cand = tif_path.parent / (tif_path.stem + sfx)
        if cand.exists():
            zip_found = cand
            break
    # 没有精确同名 → 关键词匹配
    if zip_found is None and kind is not None:
        zip_found = find_companion_file(
            tif_path, kind, ["_rois.zip", ".zip"], verbose=verbose
        )

    if zip_found is not None and not force_rerun:
        if verbose:
            print(f"  [LEVEL 2: ZIP → MASK] {zip_found.name}")
        H, W = get_tif_shape(tif_path)
        if verbose:
            print(f"      TIF 形状: {H} × {W}")
        masks, n_ok, n_failed = roi_zip_to_mask(zip_found, (H, W))
        if verbose:
            print(f"      ROI 反推: {n_ok} 个成功, {n_failed} 个失败")
        # 仍保存为和 TIF 同名的 _seg.npy(后续 Level 1 加速,不污染原 zip 名)
        seg_out = tif_path.parent / (tif_path.stem + "_seg.npy")
        if verbose:
            print(f"      → 保存为 {seg_out.name}(下次直接 Level 1)")
        save_masks_as_seg(masks, tif_path, seg_out, source=f"zip_reconstructed:{zip_found.name}")
        return masks, "zip_reconstructed"

    # ─ Level 3: 全无,跑 Cellpose ─
    if verbose:
        print(f"  [LEVEL 3: CELLPOSE 从头跑]")
    if isinstance(cellpose_params, SegParams):
        cp = cellpose_params
        cellpose_params = dict(gpu=cp.gpu, diameter=cp.diameter, flow_threshold=cp.flow_threshold,
                               cellprob_threshold=cp.cellprob_threshold,
                               normalize_params=cp.normalize_dict, model=cp.model)
    masks = run_cellpose(tif_path, channel, **cellpose_params)
    # Cellpose 自己存了 _seg.npy;额外存一个 _rois.zip
    zip_out = tif_path.parent / (tif_path.stem + "_rois.zip")
    if verbose:
        n_rois = save_masks_as_roi_zip(masks, zip_out)
        print(f"      → 保存 seg.npy + roi.zip ({n_rois} ROIs)")
    else:
        save_masks_as_roi_zip(masks, zip_out)
    return masks, "cellpose_fresh"


# ════════════════════════════════════════════════════════════════
# 辅助 8: mask → 过滤后的 centroids
# ════════════════════════════════════════════════════════════════
def extract_filtered_centroids(masks, min_area=20, max_area=None, verbose=True):
    """
    从 mask 提取 centroids,做面积过滤。

    Returns:
        centroids: (N, 2) [y, x]
        areas:     (N,)
        n_removed: int
    """
    centers, areas, labels, n_removed = filtered_regions(masks, min_area, max_area)
    n_kept = len(labels)
    n_raw = n_kept + n_removed
    if verbose:
        print(f"      原始 {n_raw} cells → 过滤后 {n_kept} ({n_removed} removed; "
              f"area ∈ [{min_area}, {max_area or '∞'}])")
    return centers, areas, n_removed


def filtered_regions(masks, min_area, max_area):
    """Return native (row, col), area, input label and removed count in analysis order."""
    maximum = masks.max()
    if maximum == 0:
        return np.empty((0, 2)), np.empty(0), np.empty(0, dtype=int), 0
    if (masks.ndim == 2 and masks.dtype.kind in "iu" and 0 < maximum <= 1_048_576
            and masks.size <= 4096**2 and masks.size * max(masks.shape) <= 2**53):
        # Positive labels, including disconnected pieces, in ascending ID order.
        # Pixel counts and both integer first moments are exact in float64.
        flat = masks.ravel()
        pos = np.flatnonzero(flat > 0)
        ids = flat[pos].astype(np.intp, copy=False)
        counts = np.bincount(ids)
        labels = np.flatnonzero(counts)
        areas = counts[labels].astype(np.float64)
        rows = np.bincount(ids, weights=pos // masks.shape[1])[labels]
        cols = np.bincount(ids, weights=pos % masks.shape[1])[labels]
        centers = np.column_stack((rows, cols)) / areas[:, None]
    else:
        from skimage.measure import regionprops_table
        props = regionprops_table(masks, properties=["label", "centroid", "area"])
        centers = np.column_stack([props["centroid-0"], props["centroid-1"]])
        areas = np.asarray(props["area"], dtype=np.float64)
        labels = props["label"]
    n_raw = len(centers)
    keep = np.ones(len(areas), dtype=bool)
    if min_area > 0:
        keep &= areas >= min_area
    if max_area is not None:
        keep &= areas <= max_area
    n_kept = int(keep.sum())
    n_removed = n_raw - n_kept
    return centers[keep], areas[keep], labels[keep], n_removed
