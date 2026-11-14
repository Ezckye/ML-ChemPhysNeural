"""Standardize inputs and targets. Fit on the training split only."""
from __future__ import annotations

import numpy as np


class Scaler:
    """Optional log10 on chosen columns, then zero mean and unit variance. NaN-aware."""

    def __init__(self, log_cols: list[int] | None = None):
        self.log_cols = list(log_cols or [])

    def _log(self, a: np.ndarray) -> np.ndarray:
        a = np.array(a, dtype=np.float64, copy=True)
        if self.log_cols:
            if np.nanmin(a[:, self.log_cols]) <= 0:
                raise ValueError("Log-transformed columns must be strictly positive.")
            a[:, self.log_cols] = np.log10(a[:, self.log_cols])
        return a

    def fit(self, a: np.ndarray) -> "Scaler":
        a = self._log(a)
        self.mean = np.nanmean(a, axis=0)
        std = np.nanstd(a, axis=0)
        self.std = np.where(std > 0, std, 1.0)
        return self

    def transform(self, a: np.ndarray) -> np.ndarray:
        return (self._log(a) - self.mean) / self.std

    def inverse(self, z: np.ndarray) -> np.ndarray:
        a = z * self.std + self.mean
        if self.log_cols:
            a[:, self.log_cols] = 10.0 ** a[:, self.log_cols]
        return a
