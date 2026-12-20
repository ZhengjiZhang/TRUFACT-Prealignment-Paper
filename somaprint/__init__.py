# -*- coding: utf-8 -*-
"""
SomaPrint: cross-modal cell registration via geometric fingerprints.

Python port of the MATLAB Soma-print v1.33 algorithm from the Schnitzer Lab
TRU-FACT pipeline (Wang, Jiang, Sun et al.).

See ``somaprint/README_devnotes.md`` for the current implementation and data flow.
"""

__version__ = "0.0.1-dev"

# ---- v0.0.1: options ---------------------------------------------------
from .options import (
    SomaprintOptions,
    SomaprintScaledOptions,
    default_options,
)

# ---- v0.0.2: centroid extraction ---------------------------------------
from .centroids import (
    mass_centroid_from_labeled_mask,
    bbox_center_from_mask_stack,
    bbox_center_from_labeled_mask,
    rowcol_to_xy,
    xy_to_rowcol,
    drop_empty_centroids,
)

# ---- v0.0.3: greedy one-to-one matching -------------------------------
from .matching import (
    greedy_one_to_one_match,
    MatchingResult,
)

# ---- v0.0.4: result containers ----------------------------------------
from .result import (
    IterationRecord,
    SomaprintResult,
)

# ---- v0.0.5: scoring (round 1 + round 2+) -----------------------------
from .scoring import (
    compute_somaprint_round1,
    compute_somaprint_round2plus,
)

# ---- v0.0.6: statistics (GMM + LR + posterior + cutoff) --------------
from .statistics import (
    match_statistics_and_accept,
    MatchStatisticsResult,
)

# ---- v0.0.7: iterative orchestrator ----------------------------------
from .iterative import (
    run_somaprint,
)

# ---- v0.0.8: validation (precision/recall against fiducials) --------
from .validation import (
    validate_with_fiducials,
    ValidationResult,
)

# ---- v0.0.9: visualization (matplotlib plots) -----------------------
# Alignment workers return data without plotting. Keep the public plots
# attribute while deferring the Matplotlib backend until it is first used.
def __getattr__(name):
    if name in ("plots", "visualization"):
        from importlib import import_module
        visualization = import_module(".visualization", __name__)
        globals()["plots"] = visualization
        return visualization
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | {"plots", "visualization"})

__all__ = [
    # options
    "SomaprintOptions",
    "SomaprintScaledOptions",
    "default_options",
    # centroids
    "mass_centroid_from_labeled_mask",
    "bbox_center_from_mask_stack",
    "bbox_center_from_labeled_mask",
    "rowcol_to_xy",
    "xy_to_rowcol",
    "drop_empty_centroids",
    # matching
    "greedy_one_to_one_match",
    "MatchingResult",
    # result
    "IterationRecord",
    "SomaprintResult",
    # scoring
    "compute_somaprint_round1",
    "compute_somaprint_round2plus",
    # statistics
    "match_statistics_and_accept",
    "MatchStatisticsResult",
    # iterative
    "run_somaprint",
    # validation
    "validate_with_fiducials",
    "ValidationResult",
    # visualization (submodule)
    "plots",
]
