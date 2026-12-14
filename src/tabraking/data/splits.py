"""Deterministic, disjoint fitting and holdout row indices."""

from __future__ import annotations

import numpy as np


def split_indices(rows: int, data: dict, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Take holdout rows first, skip the reserve, and use the rest for fitting."""
    test = float(data.get("test_fraction", 0.2))
    reserve = float(data.get("reserve_fraction", 0.0))
    if not 0 < test < 1 or not 0 <= reserve < 1 - test:
        raise ValueError("test_fraction must be positive and both fractions must sum to less than 1")

    test_rows = max(1, int(rows * test))
    reserve_rows = max(1, int(rows * reserve)) if reserve else 0
    if test_rows + reserve_rows >= rows:
        raise ValueError(f"The split leaves no fitting rows from {rows} source rows")

    for key in ("max_train_rows", "max_test_rows"):
        limit = data.get(key)
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError(f"data.{key} must be a positive integer")

    indices = np.random.default_rng(seed).permutation(rows)
    train_indices = indices[test_rows + reserve_rows :][: data.get("max_train_rows")]
    test_indices = indices[:test_rows][: data.get("max_test_rows")]
    return train_indices, test_indices
