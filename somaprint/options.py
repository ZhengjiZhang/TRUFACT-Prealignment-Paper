# -*- coding: utf-8 -*-
"""
somaprint.options
=================

Configuration dataclass for the SomaPrint algorithm.

This module mirrors the MATLAB `GetDefaultOption.m` helper.  All physical
distance parameters (σ) are stored in **micrometers** and converted to
**pixels** on demand via :py:meth:`SomaprintOptions.scaled`.  Every downstream
function in this package accepts either the raw :class:`SomaprintOptions`
(and calls ``.scaled()`` internally) or the derived
:class:`SomaprintScaledOptions`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict, fields
from typing import Literal

# ---------------------------------------------------------------------------
# Scaled companion class — σ values in pixels, ready to plug into distance math
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SomaprintScaledOptions:
    """
    Options with all length parameters converted from μm to pixels.

    Produced by :py:meth:`SomaprintOptions.scaled`; never constructed by hand.
    """
    # --- distance penalty σ (px) ---
    sigma_px: float                    # round 1 spatial penalty
    sigma2_px: float                   # round 2+ spatial penalty
    anchorsigma_px: float              # anchor-to-current-cell distance penalty
    # --- passthrough (unchanged from SomaprintOptions) ---
    nitermax: int
    nitermin: int
    n_vec1: int
    n_vec2: int
    n_vec3: int
    p_sum1: float
    p_sum2: float
    foldexvivo: float
    lr_first: float
    lr_rest: float
    method: int
    lambda_reg: float
    gmm_filter: float
    pixellength_um: float
    posterior_cut_final: float
    backend: str
    num_comparisons: int


# ---------------------------------------------------------------------------
# Main configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class SomaprintOptions:
    """
    All tunable parameters for the SomaPrint algorithm.

    Attributes are grouped by role:

    * **Iteration control** — how many rounds to run and when to stop
    * **SomaPrint construction** — how many neighbors define each cell's fingerprint
    * **Distance penalties** — σ values controlling spatial-decay weighting
    * **Matching statistics** — Gaussian/GMM fitting and acceptance thresholds
    * **Runtime** — pixel calibration and backend selection

    Notes on units
    --------------
    σ parameters are in *micrometers*.  You **must** set ``pixellength_um`` to
    match your imaging data (μm per pixel).  Everything is converted to
    pixel units at compute time via :py:meth:`scaled`.
    """

    # ---- Iteration control ------------------------------------------------
    nitermax: int = 10
    """Maximum number of iterations. MATLAB default: 10."""

    nitermin: int = 3
    """Minimum number of iterations before allowing convergence-based early stop."""

    # ---- SomaPrint construction ------------------------------------------
    n_vec1: int = 15
    """Round 1: number of nearest neighbors used to build each cell's SomaPrint."""

    n_vec2: int = 10
    """Round 2: number of anchor cells reused as SomaPrint reference points."""

    n_vec3: int = 10
    """Round 3+: same role as ``n_vec2``. MATLAB default: equal to ``n_vec2``."""

    p_sum1: float = 0.66
    """Round 1: fraction of top-similar vector pairs kept when averaging (0.66 →
    take ~10 of 15 pairs).  Robust to per-cell noise."""

    p_sum2: float = 1.0
    """Round 2+: fraction kept when averaging.  Default 1.0 because vectors are
    already one-to-one aligned via anchor indices."""

    foldexvivo: float = 1.0
    """Ex-vivo pool multiplier for round 1: ex-vivo cell uses
    ``round(foldexvivo * n_vec1)`` neighbors.  Set > 1 if ex-vivo density is
    substantially higher than in-vivo."""

    # ---- Distance penalties (μm) -----------------------------------------
    sigma_um: float = 100.0
    """Round 1 spatial distance penalty σ (μm).  Score is multiplied by
    Gaussian(‖c1 − c2‖ / σ)."""

    sigma2_um: float = 100.0
    """Round 2+ spatial distance penalty σ (μm)."""

    anchorsigma_um: float = 250.0
    """Anchor-distance penalty σ (μm).  Round 2+ only.  Down-weights cells whose
    mean distance to their anchors is large."""

    # ---- Matching statistics ---------------------------------------------
    lr_first: float = 0.05
    """LR threshold for the leftmost score cutoff in round 1."""

    lr_rest: float = 0.05
    """LR threshold for the leftmost score cutoff in round 2+."""

    posterior_cut_final: float = 0.05
    """Posterior threshold for the leftmost final score cutoff after the last
    iteration. It need not produce a more conservative cutoff than LR."""

    method: int = 1
    """H₀ (null) distribution choice:
    * 1 = fit Gaussian to 2nd-best score distribution (MATLAB default)
    * 2 = use low-mode of the 2-component GMM as H₀
    """

    lambda_reg: float = 0.001
    """GMM covariance regularization (sklearn ``reg_covar``).  Small positive
    number to keep the fit numerically stable."""

    gmm_filter: float = 0.0
    """Pre-filter threshold when fitting GMM. Scores at or below
    ``mean + gmm_filter * std`` of the full score matrix are excluded from the
    fit when this value is nonnegative. The default 0 filters at the full-matrix
    mean; a negative value disables filtering. Increase for noisy datasets
    with many unmatched cells."""

    # ---- Runtime ---------------------------------------------------------
    pixellength_um: float = 1.31
    """μm per pixel.  ★ Critical: you MUST set this for your dataset.
    MATLAB default 1.31 corresponds to typical 2-photon in-vivo data."""

    backend: Literal["cpu", "cuda"] = "cpu"
    """Compute backend.  Only ``"cpu"`` is implemented in v0.  ``"cuda"`` is
    reserved for a future PyTorch/CuPy port of the inner loop."""

    num_comparisons: int = 100
    """Sparse candidate cap: score each in-vivo cell against only its
    ``k = num_comparisons`` nearest ex-vivo cells (KDTree).  Large speedup with
    negligible effect, since far-apart pairs have ~0 spatial weight and are
    never matched.  Set to a value >= N_ex to score all pairs (dense)."""

    # ------------------------------------------------------------------
    # Post-init validation
    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        problems: list[str] = []

        if self.nitermax < 1:
            problems.append(f"nitermax must be ≥ 1 (got {self.nitermax})")
        if self.nitermin < 1:
            problems.append(f"nitermin must be ≥ 1 (got {self.nitermin})")
        if self.nitermin > self.nitermax:
            problems.append(
                f"nitermin ({self.nitermin}) cannot exceed nitermax ({self.nitermax})"
            )
        for name in ("n_vec1", "n_vec2", "n_vec3"):
            if getattr(self, name) < 2:
                problems.append(f"{name} must be ≥ 2 (got {getattr(self, name)})")
        for name in ("p_sum1", "p_sum2"):
            v = getattr(self, name)
            if not (0.0 < v <= 1.0):
                problems.append(f"{name} must be in (0, 1] (got {v})")
        if self.foldexvivo <= 0:
            problems.append(f"foldexvivo must be > 0 (got {self.foldexvivo})")
        for name in ("sigma_um", "sigma2_um", "anchorsigma_um"):
            if getattr(self, name) <= 0:
                problems.append(f"{name} must be > 0 (got {getattr(self, name)})")
        for name in ("lr_first", "lr_rest", "posterior_cut_final"):
            v = getattr(self, name)
            if not (0.0 < v < 1.0):
                problems.append(f"{name} must be in (0, 1) (got {v})")
        if self.method not in (1, 2):
            problems.append(f"method must be 1 or 2 (got {self.method})")
        if self.lambda_reg < 0:
            problems.append(f"lambda_reg must be ≥ 0 (got {self.lambda_reg})")
        if self.pixellength_um <= 0:
            problems.append(f"pixellength_um must be > 0 (got {self.pixellength_um})")
        if self.num_comparisons < 2:
            problems.append(f"num_comparisons must be >= 2 (got {self.num_comparisons})")
        if self.backend not in ("cpu", "cuda"):
            problems.append(f"backend must be 'cpu' or 'cuda' (got {self.backend!r})")

        if problems:
            raise ValueError(
                "Invalid SomaprintOptions:\n  - " + "\n  - ".join(problems)
            )

    # ------------------------------------------------------------------
    # Derived views
    # ------------------------------------------------------------------
    def scaled(self) -> SomaprintScaledOptions:
        """
        Convert all μm parameters to pixels using ``pixellength_um`` and return
        a frozen :class:`SomaprintScaledOptions` view suitable to pass into the
        compute functions in :mod:`somaprint.scoring`.
        """
        p = self.pixellength_um
        return SomaprintScaledOptions(
            sigma_px=self.sigma_um / p,
            sigma2_px=self.sigma2_um / p,
            anchorsigma_px=self.anchorsigma_um / p,
            nitermax=self.nitermax,
            nitermin=self.nitermin,
            n_vec1=self.n_vec1,
            n_vec2=self.n_vec2,
            n_vec3=self.n_vec3,
            p_sum1=self.p_sum1,
            p_sum2=self.p_sum2,
            foldexvivo=self.foldexvivo,
            lr_first=self.lr_first,
            lr_rest=self.lr_rest,
            method=self.method,
            lambda_reg=self.lambda_reg,
            gmm_filter=self.gmm_filter,
            pixellength_um=self.pixellength_um,
            posterior_cut_final=self.posterior_cut_final,
            backend=self.backend,
            num_comparisons=self.num_comparisons,
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        """JSON-friendly dict of all fields (for logging / GUI export)."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SomaprintOptions":
        """Rebuild from a dict (e.g., loaded from JSON).  Unknown keys are
        ignored so we're forward-compatible with newer config files."""
        # Use dataclasses.fields() (the official API) instead of accessing the
        # dunder attribute — same result, but lint-tool friendly.
        known = {f.name for f in fields(cls)}
        clean = {k: v for k, v in d.items() if k in known}
        return cls(**clean)

    # ------------------------------------------------------------------
    # Presets  (mirror MATLAB GetDefaultOption's varagin==3 / varagin==4)
    # ------------------------------------------------------------------
    @classmethod
    def preset_2p_standard(cls) -> "SomaprintOptions":
        """
        Standard 2-photon in-vivo + confocal ex-vivo.
        Corresponds to MATLAB default (no ``varagin`` argument).
        """
        return cls()  # dataclass defaults are already this preset

    @classmethod
    def preset_grin(cls) -> "SomaprintOptions":
        """
        GRIN-lens dataset preset (curved focal plane, higher pixel density).
        Mirrors MATLAB ``GetDefaultOption(3)``.
        """
        return cls(
            pixellength_um=0.66,
            sigma_um=100.0,
            sigma2_um=150.0,
            anchorsigma_um=75.0,      # tighter anchors for smaller FOV
            lambda_reg=1.0,           # more GMM regularization
        )

    @classmethod
    def preset_lfov(cls) -> "SomaprintOptions":
        """
        Large-field-of-view / low-density preset.
        Mirrors MATLAB ``GetDefaultOption(4)``.
        """
        return cls(
            nitermin=5,
            n_vec2=5,
            lr_first=0.2,             # relaxed round-1 cutoff
            pixellength_um=0.75,
            sigma_um=50.0,
            sigma2_um=50.0,
            anchorsigma_um=50.0,
            lambda_reg=1.0,
        )


# ---------------------------------------------------------------------------
# Convenience module-level factory
# ---------------------------------------------------------------------------

def default_options() -> SomaprintOptions:
    """Return a fresh :class:`SomaprintOptions` with MATLAB-default values."""
    return SomaprintOptions()
