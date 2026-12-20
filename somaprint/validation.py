# -*- coding: utf-8 -*-
"""
somaprint.validation
====================

Ground-truth validation of SomaPrint output against fiducial cells.

Port of MATLAB ``Core_function/Somaprint_Validation.m``.

Usage context
-------------
In the TRU-FACT paper, tdTomato+ neurons served as fiducials — they were
identifiable both in vivo (red fluorescence) and ex vivo, and could be
matched by hand.  Given that sparse ground truth, one can validate the
SomaPrint output on the DENSE population (GFP+ or all cells) by checking
that fiducials are matched to fiducials and non-fiducials to non-fiducials.

Concretely: given
    * accepted match list (id_output_1, id_output_2)
    * per-cell fiducial mask on each side (fiducial_mask_1, fiducial_mask_2)

we count four outcomes for each accepted pair:

+---------------------------+-----------------------+------------------+
| in-vivo cell is fiducial? | ex-vivo cell fiducial | outcome          |
+---------------------------+-----------------------+------------------+
|      True                 |     True              | hit              |
|      False                |     True              | false alarm (FA) |
|      True                 |     False             | miss             |
|      False                |     False             | correct rej (CR) |
+---------------------------+-----------------------+------------------+

Precision  = hit / (hit + FA)   × 100%
Recall     = hit / (hit + miss) × 100%

Interpretation
--------------
* **Precision** — of accepted pairs whose ex-vivo endpoint is a known
  fiducial, how often is the in-vivo endpoint also a fiducial?  A low
  precision means the algorithm is incorrectly matching non-fiducial
  in-vivo cells to fiducial ex-vivo cells.
* **Recall** — of accepted pairs whose in-vivo endpoint is a known
  fiducial, how often is the ex-vivo endpoint also a fiducial?  A low
  recall means the algorithm is failing to identify the fiducial
  correspondence.

In a fully correct alignment, both approach 100%.  The paper reports
precision = 96 ± 1 %, recall = 96 ± 1 % on their densely labeled cortex
imaging data.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class ValidationResult:
    """
    Output of :func:`validate_with_fiducials`.

    Attributes
    ----------
    precision : float
        Percentage 0-100 (``hit / (hit + false_alarm) * 100``).  NaN if
        there are no fiducial-endpoint ex-vivo cells.
    recall : float
        Percentage 0-100 (``hit / (hit + miss) * 100``).  NaN if there
        are no fiducial-endpoint in-vivo cells.
    hit : int
        Both endpoints are fiducial.
    false_alarm : int
        Only ex-vivo endpoint is fiducial.
    miss : int
        Only in-vivo endpoint is fiducial.
    correct_rejection : int
        Neither endpoint is fiducial.
    n_accepted : int
        Total accepted pairs used for validation
        (= hit + false_alarm + miss + correct_rejection).
    """
    precision: float
    recall: float
    hit: int
    false_alarm: int
    miss: int
    correct_rejection: int
    n_accepted: int

    def to_dict(self) -> dict:
        """JSON-friendly dict."""
        return asdict(self)

    def summary(self) -> str:
        """Human-readable one-line summary."""
        return (
            f"precision = {self.precision:.1f}%, recall = {self.recall:.1f}%"
            f"  (hit={self.hit}, FA={self.false_alarm}, "
            f"miss={self.miss}, CR={self.correct_rejection})"
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def validate_with_fiducials(
    id_output_1: np.ndarray,
    id_output_2: np.ndarray,
    fiducial_mask_1: np.ndarray,
    fiducial_mask_2: np.ndarray,
) -> ValidationResult:
    """
    Compute precision, recall, and confusion counts against fiducial cells.

    Parameters
    ----------
    id_output_1 : ndarray, shape (K,)
        In-vivo cell indices of the K accepted matches.
    id_output_2 : ndarray, shape (K,)
        Ex-vivo cell indices, paired element-wise with ``id_output_1``.
    fiducial_mask_1 : ndarray, shape (N_in,)
        Boolean or 0/1 mask.  ``fiducial_mask_1[i]`` is True if
        in-vivo cell ``i`` is a fiducial (e.g., tdTomato+).
    fiducial_mask_2 : ndarray, shape (N_ex,)
        Same for ex-vivo cells.

    Returns
    -------
    ValidationResult

    Raises
    ------
    ValueError
        If ``id_output_1`` and ``id_output_2`` have different lengths,
        or if indices are out of range.

    Notes
    -----
    Ported directly from MATLAB ``Somaprint_Validation.m``.  Semantics
    match the paper's usage of sparse tdTomato+ cells as ground truth.
    """
    id_output_1 = np.asarray(id_output_1, dtype=np.int64).ravel()
    id_output_2 = np.asarray(id_output_2, dtype=np.int64).ravel()
    fiducial_mask_1 = np.asarray(fiducial_mask_1).astype(bool).ravel()
    fiducial_mask_2 = np.asarray(fiducial_mask_2).astype(bool).ravel()

    if len(id_output_1) != len(id_output_2):
        raise ValueError(
            f"id_output_1 and id_output_2 must have the same length "
            f"(got {len(id_output_1)} vs {len(id_output_2)})"
        )
    K = len(id_output_1)

    if K == 0:
        return ValidationResult(
            precision=float("nan"), recall=float("nan"),
            hit=0, false_alarm=0, miss=0, correct_rejection=0,
            n_accepted=0,
        )

    # Bounds check
    if fiducial_mask_1.size == 0 or id_output_1.max() >= len(fiducial_mask_1):
        raise ValueError(
            f"id_output_1 out of range (max={id_output_1.max()}, "
            f"fiducial_mask_1 length={fiducial_mask_1.size})"
        )
    if fiducial_mask_2.size == 0 or id_output_2.max() >= len(fiducial_mask_2):
        raise ValueError(
            f"id_output_2 out of range (max={id_output_2.max()}, "
            f"fiducial_mask_2 length={fiducial_mask_2.size})"
        )

    # Element-wise fiducial status of each accepted match
    is_fid_1 = fiducial_mask_1[id_output_1]
    is_fid_2 = fiducial_mask_2[id_output_2]

    hit = int(np.sum(is_fid_1 & is_fid_2))
    false_alarm = int(np.sum(~is_fid_1 & is_fid_2))
    miss = int(np.sum(is_fid_1 & ~is_fid_2))
    correct_rejection = int(np.sum(~is_fid_1 & ~is_fid_2))

    prec_denom = hit + false_alarm
    recall_denom = hit + miss
    precision = (hit / prec_denom * 100.0) if prec_denom > 0 else float("nan")
    recall = (hit / recall_denom * 100.0) if recall_denom > 0 else float("nan")

    return ValidationResult(
        precision=precision, recall=recall,
        hit=hit, false_alarm=false_alarm, miss=miss,
        correct_rejection=correct_rejection,
        n_accepted=K,
    )
