"""Split by family so no chemical or formulation family sits on both sides."""
from __future__ import annotations

import numpy as np


def group_split(groups: np.ndarray, train: float = 0.70, val: float = 0.15, seed: int = 0):
    """Return (train_idx, val_idx, test_idx). Whole groups go to one split.

    Fractions are targets by row count; with few groups the result is approximate.
    """
    uniq, counts = np.unique(groups, return_counts=True)
    if len(uniq) < 3:
        raise ValueError(f"Need at least 3 families to make three splits, got {len(uniq)}.")
    order = np.random.default_rng(seed).permutation(len(uniq))
    uniq, counts = uniq[order], counts[order]

    # give each family to the split that is furthest below its target share of rows
    targets = np.array([train, val, 1.0 - train - val]) * counts.sum()
    filled = np.zeros(3)
    assign: dict[str, int] = {}
    for g, c in zip(uniq, counts):
        k = int(np.argmax((targets - filled) / targets))
        assign[g] = k
        filled[k] += c

    which = np.array([assign[g] for g in groups])
    parts = tuple(np.flatnonzero(which == k) for k in range(3))
    if any(len(p) == 0 for p in parts):
        raise ValueError("A split came out empty; check the family labels.")
    return parts
