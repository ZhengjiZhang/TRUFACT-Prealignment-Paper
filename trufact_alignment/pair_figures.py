"""Pair residual diagnostics as Matplotlib figures, independent of any GUI.

All groups describe the same fixed final transform. Coordinates and residuals in
the diagnostic payload are (row, column); plots use x=column and y=row, downwards.
No fit, assessment, or matching operation is performed here. Callers close figures.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


_GROUPS = (
    ("inliers", "Final inliers", "#2196f3"),
    ("verify", "Final verify", "#e69f00"),
    ("somaprint", "SomaPrint final", "#9c55b8"),
)


def _units(diagnostics, unit):
    if unit == "px":
        return 1.0, "px"
    if unit in ("um", "µm"):
        value = diagnostics.get("target_pixel_um")
        if value is None or not np.isfinite(value) or value <= 0:
            raise ValueError("Micrometre plots require a positive target_pixel_um.")
        return float(value), "µm"
    raise ValueError("unit must be 'px' or 'um'.")


def _available(group):
    return group["status"] == "done" and group["n_pairs"] > 0


def _unavailable_text(group):
    return "No pairs" if group["status"] == "done" else f"Unavailable ({group['status']})"


def residual_distributions(diagnostics, unit="px"):
    """Distance ECDF and dx/dy scatter for completed, nonempty pair groups.

    ``unit='um'`` uses the ex-vivo pixel calibration in the diagnostic payload.
    Incomplete groups are labelled, never drawn as a measured zero distribution.
    """
    factor, label = _units(diagnostics, unit)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    unavailable = []
    max_delta = 0.0
    for key, title, color in _GROUPS:
        group = diagnostics["groups"][key]
        if not _available(group):
            unavailable.append(f"{title}: {_unavailable_text(group)}")
            continue
        distances = np.sort(np.asarray(group["distance_px"], float)) * factor
        fraction = np.arange(1, len(distances) + 1) / len(distances)
        legend = f"{title} (n={group['n_pairs']})"
        axes[0].step(distances, fraction, where="post", color=color, marker=".",
                     markersize=3, label=legend)
        delta = np.asarray(group["residual_rc"], float) * factor
        axes[1].scatter(delta[:, 1], delta[:, 0], color=color, s=14, alpha=.55, label=legend)
        max_delta = max(max_delta, float(np.max(np.abs(delta))))

    radius = float(diagnostics["inlier_radius_px"]) * factor
    axes[0].axvline(radius, color="#777777", linestyle="--", linewidth=1,
                    label=f"Inlier radius ({radius:g} {label})")
    axes[0].set(title="Pair distances", xlabel=f"Pair distance ({label})",
                ylabel="Fraction of pairs at or below distance", ylim=(0, 1.03), xlim=(0, None))
    axes[0].legend(fontsize=8, loc="lower right")
    if unavailable:
        axes[0].text(.02, .98, "\n".join(unavailable), transform=axes[0].transAxes,
                     va="top", fontsize=8)

    bound = max_delta * 1.08 if max_delta else max(radius, factor)
    axes[1].set(title="Residual components", xlabel=f"Δx = column difference ({label})",
                ylabel=f"Δy = row difference ({label}; positive down)",
                xlim=(-bound, bound), ylim=(bound, -bound))
    axes[1].set_aspect("equal", adjustable="box")
    axes[1].axhline(0, color="#777777", linewidth=.7)
    axes[1].axvline(0, color="#777777", linewidth=.7)
    if axes[1].collections:
        axes[1].legend(fontsize=8, loc="best")
    else:
        axes[1].text(.5, .5, "No completed pair groups", transform=axes[1].transAxes,
                     ha="center", va="center")
    for ax in axes:
        ax.grid(True, alpha=.2)
    fig.suptitle("Same final transform · residual = aligned in-vivo − ex-vivo", fontsize=11)
    fig.tight_layout()
    return fig


def residual_vectors(diagnostics, unit="px"):
    """Spatial residual arrows with common axes and actual, unscaled lengths.

    Arrows start at each ex-vivo target and end at its aligned in-vivo partner.
    Unavailable groups stay blank; coordinates in all panels share one frame.
    """
    factor, label = _units(diagnostics, unit)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharex=True, sharey=True)
    extents = []
    for ax, (key, title, color) in zip(axes, _GROUPS):
        group = diagnostics["groups"][key]
        ax.set_title(f"{title} (n={group['n_pairs']})" if _available(group) else title)
        if _available(group):
            target = np.asarray(group["target_rc"], float) * factor
            aligned = np.asarray(group["aligned_rc"], float) * factor
            delta = np.asarray(group["residual_rc"], float) * factor
            extents.extend((target, aligned))
            ax.scatter(target[:, 1], target[:, 0], color=color, alpha=.4, s=7)
            ax.quiver(target[:, 1], target[:, 0], delta[:, 1], delta[:, 0], color=color,
                      angles="xy", scale_units="xy", scale=1, units="width", width=.004,
                      minlength=0, alpha=.8)
        else:
            ax.text(.5, .5, _unavailable_text(group), transform=ax.transAxes,
                    ha="center", va="center")
        ax.set_xlabel(f"Ex-vivo x / column ({label})")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=.2)

    if extents:
        points = np.concatenate(extents)
        low, high = points.min(axis=0), points.max(axis=0)
        padding = max(float(np.max(high - low)) * .05, factor)
        axes[0].set_xlim(low[1] - padding, high[1] + padding)
        axes[0].set_ylim(high[0] + padding, low[0] - padding)
    else:
        axes[0].set_xlim(0, factor)
        axes[0].set_ylim(factor, 0)
    axes[0].set_ylabel(f"Ex-vivo y / row ({label}; positive down)")
    fig.suptitle("Ex-vivo → aligned in-vivo · arrows at actual distance · same final transform", fontsize=11)
    fig.tight_layout()
    return fig


__all__ = ["residual_distributions", "residual_vectors"]
