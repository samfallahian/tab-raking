"""Dtype-insensitive value comparison for ingestion and constraints.

Numeric category codes may read as integers or as floats when a column contains
missing values. Use a canonical key when their spellings differ.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["canonical_key", "values_equal"]


def canonical_key(value: object) -> str:
    """A comparison key under which ``13``, ``13.0`` and ``"13"`` are the same value.

    Text is stripped but never case-folded: ``"no"`` and ``"No"`` stay distinct
    categories, because collapsing them would merge vocabulary entries that a
    dataset may legitimately separate.
    """

    if value is None or value is pd.NA:
        return ""
    number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.notna(number):
        as_float = float(number)
        return str(int(as_float)) if as_float.is_integer() else repr(as_float)
    if pd.isna(value):
        return ""
    return str(value).strip()


def values_equal(left: pd.Series, right: pd.Series) -> pd.Series:
    """Element-wise equality that compares numerics as numbers and text as text.

    Missing on both sides counts as equal, missing on one side as unequal, so this is
    usable directly as a mismatch predicate.
    """

    left_numeric = pd.to_numeric(left, errors="coerce")
    right_numeric = pd.to_numeric(right, errors="coerce")
    both_numeric = left_numeric.notna() & right_numeric.notna()
    numeric_equal = both_numeric & np.isclose(
        left_numeric.fillna(0.0).astype(float),
        right_numeric.fillna(0.0).astype(float),
        rtol=0.0,
        atol=1e-9,
    )
    left_text = left.map(canonical_key)
    right_text = right.map(canonical_key)
    text_equal = ~both_numeric & (left_text == right_text)
    return numeric_equal | text_equal
