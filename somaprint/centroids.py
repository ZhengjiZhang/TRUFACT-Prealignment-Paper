# -*- coding: utf-8 -*-
"""
somaprint.centroids
===================

Centroid extraction from cell masks.

Two conventions are supported:

1. **Mass centroid** (recommended default) — the true center-of-mass computed
   from a labeled mask ``[H, W]`` (each pixel value = cell ID).  This is the
   most accurate representation of "where the cell is" and matches what
   ``scipy.ndimage.center_of_mass`` and skimage's ``regionprops`` produce.

2. **Bbox center** (MATLAB-compat) — the midpoint of each cell's bounding-box,
   rounded to integer pixels.  This is what ``Somaprint_ComputePeak.m``
   returns.  It is **less accurate** than the mass centroid for irregular
   shapes (differs by a few pixels), but it is the only way to reproduce
   MATLAB numerics bit-for-bit for validation.

All returned centroid arrays follow the ``(row, col)`` convention (i.e.,
``(y, x)`` in Cartesian terms), matching the MATLAB code base.  Helpers
``rowcol_to_xy`` and ``xy_to_rowcol`` are provided when you need to swap.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import center_of_mass


# ---------------------------------------------------------------------------
# Mass centroid (recommended)
# ---------------------------------------------------------------------------

def mass_centroid_from_labeled_mask(
    labeled_mask: np.ndarray,
    max_cells: int | None = None,
) -> np.ndarray:
    """
    Extract mass centroids from a labeled 2D mask.

    Parameters
    ----------
    labeled_mask : np.ndarray, shape (H, W), integer dtype
        Pixel value 0 = background.  Pixel value k = cell k (k >= 1).
        The number of cells is ``labeled_mask.max()``.
    max_cells : int, optional
        If given, only process labels 1..max_cells.  Useful when the mask
        was truncated but the label numbering was preserved.

    Returns
    -------
    centroids : np.ndarray, shape (N, 2), dtype float64
        Row-col coordinates, in the same coordinate system as ``labeled_mask``.
        Row 0 is the top-left corner.  Order: centroid of cell 1 in row 0,
        centroid of cell 2 in row 1, etc.  If some cell IDs are missing
        (e.g., filtered out), those rows contain NaN.
    """
    if labeled_mask.ndim != 2:
        raise ValueError(
            f"labeled_mask must be 2D, got shape {labeled_mask.shape}"
        )

    n_cells = int(labeled_mask.max()) if max_cells is None else int(max_cells)
    if n_cells == 0:
        return np.empty((0, 2), dtype=np.float64)

    labels = np.arange(1, n_cells + 1)
    coms = center_of_mass(labeled_mask > 0, labels=labeled_mask, index=labels)
    # center_of_mass returns list of (row, col) tuples, each entry may be NaN
    # if the label is absent.  Convert to a float array.
    centroids = np.asarray(coms, dtype=np.float64)
    if centroids.ndim == 1:
        # Only 1 label: reshape to (1, 2)
        centroids = centroids.reshape(1, 2)
    return centroids


# ---------------------------------------------------------------------------
# Bounding-box center (MATLAB compat)
# ---------------------------------------------------------------------------

def bbox_center_from_mask_stack(
    mask_stack: np.ndarray,
    threshold: float = 0.3,
) -> np.ndarray:
    """
    MATLAB-compat centroid extraction from a 3D mask stack.

    Exact port of ``Core_function/Somaprint_ComputePeak.m``:

    * For each cell ``i`` in the stack:
        - Find rows where any pixel > ``threshold``
        - Row center = round( (min_row + max_row) / 2 )
        - Same for columns
    * Cells with no pixels above threshold get ``[0, 0]``.

    Parameters
    ----------
    mask_stack : np.ndarray, shape (H, W, N_cells)
        Each slice ``mask_stack[:, :, i]`` is one cell's mask (float, boolean,
        or int).
    threshold : float
        Pixel value strictly greater than this is considered "inside" the
        cell.  MATLAB default: 0.3.

    Returns
    -------
    centroids : np.ndarray, shape (N, 2), dtype int64
        Integer (row, col) coordinates.  Empty cells get ``[0, 0]``
        (matching MATLAB behavior — the caller is responsible for filtering
        these out).
    heights : np.ndarray, shape (N,)
        Number of rows containing pixels > threshold (MATLAB ``lx``).
    widths : np.ndarray, shape (N,)
        Number of columns containing pixels > threshold (MATLAB ``ly``).
    """
    if mask_stack.ndim != 3:
        raise ValueError(
            f"mask_stack must be 3D (H, W, N), got shape {mask_stack.shape}"
        )
    H, W, N = mask_stack.shape

    centroids = np.zeros((N, 2), dtype=np.int64)
    heights = np.zeros(N, dtype=np.int64)
    widths = np.zeros(N, dtype=np.int64)

    for i in range(N):
        m = mask_stack[:, :, i]

        # Rows containing at least one pixel > threshold
        row_has = np.max(m, axis=1) > threshold
        row_idx = np.flatnonzero(row_has)
        if row_idx.size > 0:
            r = int(round((row_idx.min() + row_idx.max()) / 2.0))
            centroids[i, 0] = r
            heights[i] = row_idx.size

        # Columns containing at least one pixel > threshold
        col_has = np.max(m, axis=0) > threshold
        col_idx = np.flatnonzero(col_has)
        if col_idx.size > 0:
            c = int(round((col_idx.min() + col_idx.max()) / 2.0))
            centroids[i, 1] = c
            widths[i] = col_idx.size

    return centroids, heights, widths


def bbox_center_from_labeled_mask(
    labeled_mask: np.ndarray,
    max_cells: int | None = None,
) -> np.ndarray:
    """
    Bounding-box centers computed from a labeled 2D mask.

    This is a convenience wrapper: same semantics as
    :func:`bbox_center_from_mask_stack` but operates on a labeled mask
    without materializing the 3D stack.  Useful when the labeled mask is
    what your segmentation pipeline naturally produces (e.g., Cellpose,
    scipy.ndimage.label).

    Parameters
    ----------
    labeled_mask : np.ndarray, shape (H, W), integer dtype
        Pixel value 0 = background.  Pixel value k = cell k (k >= 1).
    max_cells : int, optional
        Only process labels 1..max_cells.

    Returns
    -------
    centroids : np.ndarray, shape (N, 2), dtype int64
        Integer (row, col) coordinates.  Absent labels get ``[0, 0]``.
    """
    if labeled_mask.ndim != 2:
        raise ValueError(
            f"labeled_mask must be 2D, got shape {labeled_mask.shape}"
        )
    n_cells = int(labeled_mask.max()) if max_cells is None else int(max_cells)
    centroids = np.zeros((n_cells, 2), dtype=np.int64)

    for k in range(1, n_cells + 1):
        rows, cols = np.where(labeled_mask == k)
        if rows.size == 0:
            continue
        centroids[k - 1, 0] = int(round((rows.min() + rows.max()) / 2.0))
        centroids[k - 1, 1] = int(round((cols.min() + cols.max()) / 2.0))

    return centroids


# ---------------------------------------------------------------------------
# Coordinate-convention helpers
# ---------------------------------------------------------------------------

def rowcol_to_xy(centroids_rc: np.ndarray) -> np.ndarray:
    """
    Swap (row, col) to (x, y) = (col, row).

    Useful when plugging centroids into libraries that expect Cartesian
    coordinates (matplotlib scatter, most CV libraries).  Returns a copy —
    the input is not modified.
    """
    centroids_rc = np.asarray(centroids_rc)
    if centroids_rc.ndim != 2 or centroids_rc.shape[1] != 2:
        raise ValueError(
            f"Expected (N, 2) array, got shape {centroids_rc.shape}"
        )
    return centroids_rc[:, [1, 0]].copy()


def xy_to_rowcol(centroids_xy: np.ndarray) -> np.ndarray:
    """
    Swap (x, y) to (row, col) = (y, x).  Symmetric partner of
    :func:`rowcol_to_xy`.  Returns a copy.
    """
    centroids_xy = np.asarray(centroids_xy)
    if centroids_xy.ndim != 2 or centroids_xy.shape[1] != 2:
        raise ValueError(
            f"Expected (N, 2) array, got shape {centroids_xy.shape}"
        )
    return centroids_xy[:, [1, 0]].copy()


# ---------------------------------------------------------------------------
# Utility: filter out "empty" centroids
# ---------------------------------------------------------------------------

def drop_empty_centroids(
    centroids: np.ndarray,
    empty_value: tuple[float, float] = (0, 0),
) -> tuple[np.ndarray, np.ndarray]:
    """
    Remove rows equal to ``empty_value`` (defaults to (0, 0)).

    ``bbox_center_*`` functions leave a ``[0, 0]`` marker for cells that
    had no pixels above threshold — matching MATLAB.  This helper filters
    them out and returns a boolean mask of which rows were kept.

    Returns
    -------
    filtered_centroids : np.ndarray, shape (M, 2), M <= N
    kept_mask : np.ndarray, shape (N,), bool
        ``kept_mask[i]`` is True if centroids[i] survived the filter.
    """
    centroids = np.asarray(centroids)
    ev = np.asarray(empty_value)
    kept_mask = ~np.all(centroids == ev, axis=1)
    return centroids[kept_mask], kept_mask
