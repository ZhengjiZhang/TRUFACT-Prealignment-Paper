"""Internal candidate-indexed scores; omitted matrix entries are exactly zero."""
from dataclasses import dataclass

import numpy as np


@dataclass
class CandidateScores:
    """Rectangular candidate lists with unique column indices within each row.

    ``columns`` and ``values`` have shape (n_rows, k), while ``shape`` describes
    the full matrix. Scoring owns this internal representation; public scoring
    functions and retained diagnostic records still return ordinary arrays.
    """

    columns: np.ndarray
    values: np.ndarray
    shape: tuple[int, int]
    ndim = 2

    def to_dense(self):
        result = np.zeros(self.shape, dtype=np.float64)
        result[np.arange(self.shape[0])[:, None], self.columns] = self.values
        return result

    def max(self):
        # Scoring produces nonnegative values, including implicit zeros.
        return self.values.max(initial=0.)

    def finite_mean_std(self):
        """Full-matrix moments, including implicit zeros, excluding nonfinite values."""
        finite = self.values[np.isfinite(self.values)]
        implicit = self.shape[0] * self.shape[1] - self.values.size
        count = len(finite) + implicit
        if not count:
            return float('nan'), float('nan')
        mean = np.sum(finite) / count
        variance = (np.sum((finite - mean) ** 2) + implicit * mean ** 2) / count
        return float(mean), float(np.sqrt(variance))
