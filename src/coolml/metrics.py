"""Mean absolute error per property, and coverage of the stated 90% range."""
from __future__ import annotations

import numpy as np

Z90 = 1.6449  # half-width of a 90% Gaussian range, in standard deviations


def mae_per_target(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """In whatever units y is given. NaN labels are skipped."""
    return np.nanmean(np.abs(y_true - y_pred), axis=0)


def coverage90(z_true: np.ndarray, z_mean: np.ndarray, z_std: np.ndarray) -> np.ndarray:
    """Fraction of existing labels inside mean ± 1.645 std, per property (scaled space)."""
    inside = np.abs(z_true - z_mean) <= Z90 * z_std
    have = ~np.isnan(z_true)
    return (inside & have).sum(axis=0) / have.sum(axis=0).clip(min=1)
