"""Mixed-type association measures and structured-pair retention.

Pearson correlation measures numeric pairs, Cramér's V measures discrete pairs,
and the correlation ratio measures mixed pairs. Bias correction is available for
Pearson and the correlation ratio and is used when ranking sampling parents.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tabraking.data.dates import numeric_values
from tabraking.schema import DatasetSchema

MAX_CATEGORIES = 100
STRUCTURE_THRESHOLD = 0.2


def compress_categories(series: pd.Series, max_categories: int = MAX_CATEGORIES) -> pd.Series:
    """Bound the contingency table so a high-cardinality column cannot dominate."""

    values = series.fillna("<MISSING>").astype(str)
    if values.nunique() <= max_categories:
        return values
    retained = set(values.value_counts().nlargest(max_categories - 1).index)
    return values.where(values.isin(retained), "<OTHER>")


def absolute_pearson(left: pd.Series, right: pd.Series, bias_corrected: bool = False) -> float:
    valid = left.notna() & right.notna()
    count = int(valid.sum())
    if count < 2:
        return 0.0
    first = left[valid].to_numpy(dtype=np.float64)
    second = right[valid].to_numpy(dtype=np.float64)
    if np.std(first) == 0 or np.std(second) == 0:
        return 0.0
    value = float(abs(np.corrcoef(first, second)[0, 1]))
    if not bias_corrected:
        return value
    if count < 3:
        return 0.0
    # Adjusted r-squared: E[r^2] = 1/(n-1) under independence maps to ~0.
    adjusted = 1.0 - (1.0 - value**2) * (count - 1) / (count - 2)
    return float(np.sqrt(max(0.0, adjusted)))


def cramers_v(left: pd.Series, right: pd.Series) -> float:
    """Bias-corrected Cramér's V between two categorical columns."""

    table = pd.crosstab(compress_categories(left), compress_categories(right))
    observed = table.to_numpy(dtype=np.float64)
    total = observed.sum()
    rows, columns = observed.shape
    if total <= 1 or rows < 2 or columns < 2:
        return 0.0
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / total
    chi_squared = float(np.sum((observed - expected) ** 2 / np.maximum(expected, 1e-12)))
    phi_squared = chi_squared / total
    corrected_phi = max(0.0, phi_squared - ((columns - 1) * (rows - 1)) / (total - 1))
    corrected_rows = rows - ((rows - 1) ** 2) / (total - 1)
    corrected_columns = columns - ((columns - 1) ** 2) / (total - 1)
    denominator = min(corrected_rows - 1, corrected_columns - 1)
    return float(np.sqrt(corrected_phi / denominator)) if denominator > 0 else 0.0


def correlation_ratio(
    categories: pd.Series, values: pd.Series, bias_corrected: bool = False
) -> float:
    """Between-group share of variance for a categorical against a numeric column.

    With ``bias_corrected`` the between-group sum of squares is reduced by its
    expectation under independence, (k-1) times the within-group mean square
    (epsilon-squared), so the result no longer grows with the number of groups per row.
    """

    valid = categories.notna() & values.notna()
    count = int(valid.sum())
    if count < 2:
        return 0.0
    groups = compress_categories(categories[valid]).reset_index(drop=True)
    numeric = values[valid].astype(float).reset_index(drop=True)
    mean = float(np.mean(numeric))
    denominator = float(np.sum((numeric.to_numpy() - mean) ** 2))
    if denominator == 0:
        return 0.0
    grouped = pd.DataFrame({"category": groups, "value": numeric}).groupby(
        "category", observed=True
    )["value"]
    sizes = grouped.size().to_numpy(dtype=np.float64)
    means = grouped.mean().to_numpy(dtype=np.float64)
    numerator = float(np.sum(sizes * (means - mean) ** 2))
    if not bias_corrected:
        return float(np.sqrt(numerator / denominator))
    groups_count = len(sizes)
    if count <= groups_count:
        return 0.0
    within_mean_square = (denominator - numerator) / (count - groups_count)
    corrected = (numerator - (groups_count - 1) * within_mean_square) / denominator
    return float(np.sqrt(max(0.0, corrected)))


def association_matrix(
    frame: pd.DataFrame, schema: DatasetSchema, bias_corrected: bool = False
) -> np.ndarray:
    """Symmetric pairwise association matrix in schema column order.

    ``bias_corrected`` applies the small-sample corrections described in the module
    docstring to the correlation ratio and |Pearson|; Cramér's V is always corrected.
    """

    features = schema.features
    columns = {
        feature.name: numeric_values(frame[feature.name], feature)
        if feature.is_date else frame[feature.name]
        for feature in features
    }
    count = len(features)
    matrix = np.eye(count, dtype=np.float64)
    for left_index, left_feature in enumerate(features):
        for right_index in range(left_index + 1, count):
            right_feature = features[right_index]
            left = columns[left_feature.name]
            right = columns[right_feature.name]
            if left_feature.is_numeric and right_feature.is_numeric:
                value = absolute_pearson(left, right, bias_corrected)
            elif not left_feature.is_numeric and not right_feature.is_numeric:
                value = cramers_v(left, right)
            elif left_feature.is_numeric:
                value = correlation_ratio(right, left, bias_corrected)
            else:
                value = correlation_ratio(left, right, bias_corrected)
            matrix[left_index, right_index] = value
            matrix[right_index, left_index] = value
    return matrix


def structured_pairs(
    real: np.ndarray, threshold: float = STRUCTURE_THRESHOLD
) -> tuple[tuple[int, int], ...]:
    """Column pairs whose *real* association is strong enough to be worth scoring.

    Averaging over the whole matrix is what makes ``associations.quality_score``
    uninformative: most pairs carry no association in either dataset, so the mean is
    dominated by cells that are correctly near zero and cannot move.
    """

    size = real.shape[0]
    return tuple(
        (i, j) for i in range(size) for j in range(i + 1, size) if real[i, j] > threshold
    )


def retention(
    real: np.ndarray,
    candidate: np.ndarray,
    pairs: tuple[tuple[int, int], ...],
) -> float:
    """Mean share of each pair's real association that the candidate reproduces.

    Capped at 1 per pair, so overshooting an association is not rewarded.
    """

    if not pairs:
        return float("nan")
    return float(
        np.mean([min(candidate[i, j], real[i, j]) / real[i, j] for i, j in pairs])
    )


def mean_absolute_error(
    real: np.ndarray,
    candidate: np.ndarray,
    pairs: tuple[tuple[int, int], ...],
) -> float:
    """Mean absolute association error over ``pairs``. Lower is better, so this is the
    form that can enter a minimized selection score."""

    if not pairs:
        return 0.0
    return float(np.mean([abs(candidate[i, j] - real[i, j]) for i, j in pairs]))
