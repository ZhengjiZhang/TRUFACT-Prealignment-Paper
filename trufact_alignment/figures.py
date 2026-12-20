# -*- coding: utf-8 -*-
"""figures.py -- the run's figures as matplotlib Figures, Streamlit-free (Issue 8c-2).

    alignment_panel(r)      one plane: in-vivo, ex-vivo, in-vivo warped into the plane, overlay
    transforms_vs_z(table)  theta / s / tx / ty / flip against the plane index, coloured by verdict
    score_vs_z(table)       final verify and completed SomaPrint pair counts, per plane

`r` is a per-plane result dict of pipeline.PipelineResult (keys R_final, t_final, s_final,
used_flip, invivo_image, slice_image, ...); `table` is PipelineResult.table. The GUI shows
the figures with st.pyplot, run_pipeline.py saves them. Modality colours follow the lab's
display convention and live here only (Issue 9a): in-vivo GREEN, ex-vivo MAGENTA, matched
gold -- the image overlay, the 2D explorer and sim_1p_thickness all take them from here.
Callers close the figures.
"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.ndimage import affine_transform

VERDICT_COLOR = {"correct": "#4caf50", "uncertain": "#ff9800", "wrong": "#f44336", "n/a": "#888"}
# the lab's display convention for the two modalities (scatter plots) ...
INVIVO_COLOR = "#2ca02c"                                # green
EXVIVO_COLOR = "magenta"
MATCH_COLOR = "gold"
# ... and for an RGB image overlay: in-vivo on G, ex-vivo on R + B (magenta); overlap = white


def normalize_for_display(img, pct_lo=1, pct_hi=99):
    """Stretch finite pixels to [0, 1]; invalid pixels display as black, input intact."""
    values = np.asarray(img)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros(values.shape, dtype=float)
    lo, hi = np.percentile(values[finite], [pct_lo, pct_hi])
    if hi <= lo:
        hi = lo + 1
    normalized = np.zeros(values.shape, dtype=float)
    normalized[finite] = np.clip((values[finite].astype(float) - lo) / (hi - lo), 0, 1)
    return normalized


def warp_invivo(r, in_norm=None):
    """The (normalised) in-vivo image warped into the plane's space with the plane's pose
    (x' = s R x + t; mirrored first when the flipped orientation won)."""
    R = np.asarray(r["R_final"], float); t = np.asarray(r["t_final"], float); s = float(r["s_final"])
    if in_norm is None:
        in_norm = normalize_for_display(r["invivo_image"])
    matrix_inv = R.T / s                               # affine_transform maps OUTPUT -> INPUT
    offset_inv = -matrix_inv @ t
    src = in_norm[:, ::-1].copy() if r.get("used_flip") else in_norm
    return affine_transform(src, matrix_inv, offset=offset_inv, output_shape=np.asarray(r["slice_image"]).shape,
                            order=1, cval=0, mode="constant")


def overlay_rgb(invivo_norm, exvivo_norm):
    """The two normalised images as one RGB overlay in the lab's colours: in-vivo green,
    ex-vivo magenta, so a matched structure is white."""
    rgb = np.zeros((*np.asarray(exvivo_norm).shape, 3), np.float32)
    rgb[..., 1] = invivo_norm
    rgb[..., 0] = exvivo_norm
    rgb[..., 2] = exvivo_norm
    return np.clip(rgb, 0, 1)


def pose_overlays(r):
    """Unannotated RGB on the ex-vivo grid, before and after refitting.

    The selected pose illustrates the triangle search. Only the refined pose
    goes into the full 2D SomaPrint pass. Neither image changes the run.
    """
    source = normalize_for_display(r["invivo_image"])
    target = normalize_for_display(r["slice_image"])
    for stage, pose in (("selected", r["select"].coarse_transform),
                        ("refined", r["select"].final_transform)):
        record = dict(r, s_final=pose.s, R_final=pose.R, t_final=pose.t)
        rgb = overlay_rgb(warp_invivo(record, source), target)
        yield stage, np.rint(rgb * 255).astype(np.uint8)


def alignment_panel(r, title=None):
    """2 x 2: originals, warped in-vivo and overlay; green/magenta throughout."""
    iv, ex = r["invivo_image"], r["slice_image"]
    in_norm, ex_norm = normalize_for_display(iv), normalize_for_display(ex)
    warped = warp_invivo(r, in_norm)
    R = np.asarray(r["R_final"], float); s = float(r["s_final"])
    theta = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    fig, ax = plt.subplots(2, 2, figsize=(12, 10))
    ax[0, 0].imshow(overlay_rgb(in_norm, np.zeros_like(in_norm)))
    ax[0, 0].set_title(f"Original in-vivo  ({iv.shape[1]}×{iv.shape[0]})")
    ax[0, 1].imshow(overlay_rgb(np.zeros_like(ex_norm), ex_norm))
    ax[0, 1].set_title(f"Original ex-vivo slice  ({ex.shape[1]}×{ex.shape[0]})")
    ax[1, 0].imshow(overlay_rgb(warped, np.zeros_like(warped)))
    ax[1, 0].set_title(f"In-vivo warped to ex-vivo space  (θ={theta:.2f}°, s={s:.3f}"
                       + (", flipped)" if r.get("used_flip") else ")"))
    ax[1, 1].imshow(overlay_rgb(warped, ex_norm))
    ax[1, 1].set_title("Overlay  (green = in-vivo,  magenta = ex-vivo,  white = match)")
    for a in ax.ravel():
        a.axis("off")
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig


def _x_of(table):
    """Plane positions (1-based) and the axis label for a ranking table."""
    return table["z_idx"].to_numpy() + 1, ("plane index (1-based)" if "z" in table.columns
                                             else "plane (input order, 1-based)")


def transforms_vs_z(table):
    """Final θ, s, tx, ty and selected mirror orientation, ordered by plane.

    Continuous axes autoscale to the measured values, not the search bounds.
    Flip is categorical: 0 = normal, 1 = horizontally mirrored in-vivo.
    """
    df = table.sort_values("z_idx").reset_index(drop=True)
    x, xlabel = _x_of(df)
    colors = [VERDICT_COLOR.get(v, "#888") for v in df["assessment"]]
    fig = plt.figure(figsize=(11, 8))
    grid = fig.add_gridspec(3, 2, height_ratios=(1, 1, 0.55))
    axes = [fig.add_subplot(grid[row, col]) for row in range(2) for col in range(2)]
    for ax, col, label in zip(axes, ["theta_deg", "s", "tx", "ty"],
                              ["Rotation θ (deg)", "Scale s", "Translation x / column (px)", "Translation y / row (px)"]):
        ax.scatter(x, df[col], c=colors, s=40, edgecolor="k", linewidth=0.5)
        ax.set_xlabel(xlabel); ax.set_ylabel(label); ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    flip_ax = fig.add_subplot(grid[2, :], sharex=axes[0])
    flip_ax.scatter(x, df["orientation"].map({"normal": 0, "flipped": 1}),
                    c=colors, s=40, edgecolor="k", linewidth=0.5)
    flip_ax.set_yticks([0, 1], labels=["No flip", "Flipped"])
    flip_ax.set_ylim(-0.4, 1.4)
    flip_ax.set_xlabel(xlabel); flip_ax.set_ylabel("Flip")
    flip_ax.grid(True, alpha=0.3)
    flip_ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle("Per-plane transform and flip  (green=correct, orange=uncertain, red=wrong)", fontsize=11)
    fig.tight_layout()
    return fig


def score_vs_z(table):
    """Final pair counts by plane; incomplete SomaPrint runs appear as gaps, not zeros.

    The two counts use different matching criteria, not a shared acceptance threshold.
    """
    df = table.sort_values("z_idx").reset_index(drop=True)
    x, xlabel = _x_of(df)
    sp_counts = df["sp_n_final"].where(df["sp_status"] == "done", np.nan)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(x, df["final_verify"], "o-", color="#2196f3", label="Final verify (shape-confirmed pairs)")
    ax.plot(x, sp_counts, "s-", color="#ff9800", label="SomaPrint final pairs (completed runs)")
    ax.set_ylabel("Matched pair count"); ax.set_xlabel(xlabel)
    ax.grid(True, alpha=0.3); ax.legend(loc="upper left", fontsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title("Final matching counts per plane")
    fig.tight_layout()
    return fig


def save(fig, path, dpi=120):
    fig.savefig(str(path), dpi=dpi)
    plt.close(fig)
    return path


__all__ = ["alignment_panel", "transforms_vs_z", "score_vs_z", "normalize_for_display", "warp_invivo",
           "overlay_rgb", "save", "VERDICT_COLOR", "INVIVO_COLOR", "EXVIVO_COLOR", "MATCH_COLOR"]
