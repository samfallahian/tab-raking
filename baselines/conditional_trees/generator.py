"""Autoregressive tabular sampling with leaf-empirical conditional trees.

Each column is a target in a train-derived ordering. A regularized tree ensemble
predicts quantile classes (numeric targets) or categories, and generation samples an
observed target value from the selected tree leaf rather than taking a point estimate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from tabraking.canonical import canonical_key
from tabraking.data.dates import numeric_values
from tabraking.schema import DatasetSchema, FeatureSpec


def _category_key(value: Any) -> tuple[bool, str]:
    if pd.isna(value):
        return True, ""
    return False, canonical_key(value)


def _encode_categories(values: pd.Series) -> tuple[np.ndarray, dict[tuple[bool, str], int]]:
    lookup: dict[tuple[bool, str], int] = {}
    codes = np.empty(len(values), dtype=np.int64)
    for row, value in enumerate(values.to_numpy(dtype=object)):
        key = _category_key(value)
        if key not in lookup:
            lookup[key] = len(lookup)
        codes[row] = lookup[key]
    return codes, lookup


def _numeric_array(values: pd.Series, feature: FeatureSpec) -> np.ndarray:
    if feature.is_date and pd.api.types.is_numeric_dtype(values.dtype):
        converted = pd.to_numeric(values, errors="coerce")
    else:
        converted = numeric_values(values, feature)
    return pd.to_numeric(converted, errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan, copy=True
    )


def _quantile_classes(values: np.ndarray) -> np.ndarray:
    missing = np.isnan(values)
    observed = values[~missing]
    labels = np.zeros(len(values), dtype=np.int64)
    if not len(observed):
        return labels

    bins = min(16, max(2, int(np.sqrt(len(observed)))))
    quantiles = np.linspace(0.0, 1.0, bins + 1)[1:-1]
    cutpoints = np.unique(np.quantile(observed, quantiles))
    offset = int(missing.any())
    labels[~missing] = np.searchsorted(cutpoints, observed, side="right") + offset
    return labels


def _entropy(labels: np.ndarray) -> float:
    counts = np.bincount(labels)
    probabilities = counts[counts > 0] / len(labels)
    return float(-np.sum(probabilities * np.log(probabilities)))


def _prepare_frame(frame: pd.DataFrame, schema: DatasetSchema) -> pd.DataFrame:
    missing = [name for name in schema.column_names if name not in frame.columns]
    if missing:
        raise ValueError(f"Training frame is missing schema columns: {missing}")
    if frame.empty:
        raise ValueError("Training frame must contain at least one row")

    prepared = frame.loc[:, schema.column_names].copy()
    for feature in schema.features:
        if feature.is_numeric:
            prepared[feature.name] = _numeric_array(prepared[feature.name], feature)
    return prepared.reset_index(drop=True)


def _column_order(frame: pd.DataFrame, schema: DatasetSchema) -> list[FeatureSpec]:
    scored: list[tuple[int, float, int, FeatureSpec]] = []
    for position, feature in enumerate(schema.features):
        if feature.is_discrete:
            labels, _ = _encode_categories(frame[feature.name])
        else:
            labels = _quantile_classes(_numeric_array(frame[feature.name], feature))
        # High-entropy non-target columns provide broad context first. The declared
        # utility target is last so it can condition on every other generated column.
        scored.append(
            (
                int(feature.role.value == "target"),
                -_entropy(labels),
                position,
                feature,
            )
        )
    return [item[-1] for item in sorted(scored, key=lambda item: item[:-1])]


@dataclass
class _PrefixColumn:
    feature: FeatureSpec
    lookup: dict[tuple[bool, str], int] | None = None
    encoder: OneHotEncoder | None = None
    median: float | None = None


class _PrefixEncoder:
    def __init__(self, frame: pd.DataFrame, features: list[FeatureSpec]):
        self.columns: list[_PrefixColumn] = []
        for feature in features:
            if feature.is_discrete:
                codes, lookup = _encode_categories(frame[feature.name])
                encoder = OneHotEncoder(
                    handle_unknown="ignore", sparse_output=True, dtype=np.float32
                )
                encoder.fit(codes.reshape(-1, 1))
                self.columns.append(
                    _PrefixColumn(feature=feature, lookup=lookup, encoder=encoder)
                )
            else:
                values = _numeric_array(frame[feature.name], feature)
                observed = values[~np.isnan(values)]
                median = float(np.median(observed)) if len(observed) else 0.0
                self.columns.append(_PrefixColumn(feature=feature, median=median))

    def transform(self, frame: pd.DataFrame) -> csr_matrix:
        if not self.columns:
            return csr_matrix((len(frame), 1), dtype=np.float32)

        blocks = []
        for column in self.columns:
            name = column.feature.name
            if column.encoder is not None:
                assert column.lookup is not None
                codes = np.fromiter(
                    (
                        column.lookup.get(_category_key(value), -1)
                        for value in frame[name].to_numpy(dtype=object)
                    ),
                    dtype=np.int64,
                    count=len(frame),
                )
                blocks.append(column.encoder.transform(codes.reshape(-1, 1)))
            else:
                values = _numeric_array(frame[name], column.feature)
                missing = np.isnan(values)
                values[missing] = float(column.median or 0.0)
                blocks.append(
                    csr_matrix(
                        np.column_stack((values, missing.astype(np.float64))).astype(
                            np.float32
                        )
                    )
                )
        return hstack(blocks, format="csr", dtype=np.float32)


@dataclass
class _ConditionalColumn:
    feature: FeatureSpec
    prefix_encoder: _PrefixEncoder
    trees: list[DecisionTreeClassifier]
    leaf_rows: list[dict[int, np.ndarray]]
    outcomes: np.ndarray


class ConditionalTreeGenerator:
    """Train-only autoregressive synthesizer for heterogeneous tabular schemas."""

    def __init__(
        self,
        schema: DatasetSchema,
        *,
        n_estimators: int = 12,
        max_depth: int = 5,
        min_samples_leaf: int = 20,
        bootstrap_fraction: float = 0.8,
        random_state: int = 17,
    ) -> None:
        if n_estimators < 1:
            raise ValueError("n_estimators must be at least 1")
        if max_depth < 1 or min_samples_leaf < 1:
            raise ValueError("max_depth and min_samples_leaf must be positive")
        if not 0.0 < bootstrap_fraction <= 1.0:
            raise ValueError("bootstrap_fraction must be in (0, 1]")
        self.schema = schema
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.bootstrap_fraction = bootstrap_fraction
        self.random_state = random_state
        self.column_order: list[str] = []
        self.training_rows = 0
        self._columns: list[_ConditionalColumn] = []

    def fit(self, frame: pd.DataFrame) -> ConditionalTreeGenerator:
        """Fit every conditional using only the supplied training frame."""
        train = _prepare_frame(frame, self.schema)
        order = _column_order(train, self.schema)
        rng = np.random.default_rng(self.random_state)
        fitted: list[_ConditionalColumn] = []

        for position, feature in enumerate(order):
            prefix_features = order[:position]
            prefix_encoder = _PrefixEncoder(train, prefix_features)
            inputs = prefix_encoder.transform(train)

            if feature.is_discrete:
                target_labels, _ = _encode_categories(train[feature.name])
                outcomes = np.fromiter(
                    (
                        pd.NA if pd.isna(value) else str(value)
                        for value in train[feature.name].to_numpy(dtype=object)
                    ),
                    dtype=object,
                    count=len(train),
                )
            else:
                outcomes = _numeric_array(train[feature.name], feature)
                target_labels = _quantile_classes(outcomes)

            sample_size = max(1, round(len(train) * self.bootstrap_fraction))
            trees: list[DecisionTreeClassifier] = []
            leaf_rows: list[dict[int, np.ndarray]] = []
            for _ in range(self.n_estimators):
                rows = rng.choice(len(train), size=sample_size, replace=True)
                tree = DecisionTreeClassifier(
                    max_depth=self.max_depth,
                    min_samples_leaf=self.min_samples_leaf,
                    random_state=int(rng.integers(0, np.iinfo(np.int32).max)),
                )
                tree.fit(inputs[rows], target_labels[rows])
                leaves = tree.apply(inputs[rows])
                leaf_lookup = {
                    int(leaf): rows[leaves == leaf] for leaf in np.unique(leaves)
                }
                trees.append(tree)
                leaf_rows.append(leaf_lookup)

            fitted.append(
                _ConditionalColumn(
                    feature=feature,
                    prefix_encoder=prefix_encoder,
                    trees=trees,
                    leaf_rows=leaf_rows,
                    outcomes=outcomes,
                )
            )

        self.column_order = [feature.name for feature in order]
        self.training_rows = len(train)
        self._columns = fitted
        return self

    def sample(self, rows: int, *, seed: int | None = None) -> pd.DataFrame:
        """Generate rows by sampling empirical outcomes from conditional tree leaves."""
        if not self._columns:
            raise RuntimeError("Call fit() before sample()")
        if rows < 1:
            raise ValueError("rows must be at least 1")

        rng = np.random.default_rng(self.random_state if seed is None else seed)
        generated = pd.DataFrame(index=np.arange(rows))
        for conditional in self._columns:
            inputs = conditional.prefix_encoder.transform(generated)
            leaves = [tree.apply(inputs) for tree in conditional.trees]
            selected_trees = rng.integers(len(conditional.trees), size=rows)
            sampled = np.empty(rows, dtype=object)

            for tree_index, leaf_ids in enumerate(leaves):
                output_rows = np.flatnonzero(selected_trees == tree_index)
                if not len(output_rows):
                    continue
                row_leaves = leaf_ids[output_rows]
                for leaf in np.unique(row_leaves):
                    positions = output_rows[row_leaves == leaf]
                    source_rows = conditional.leaf_rows[tree_index][int(leaf)]
                    selected_rows = rng.integers(len(source_rows), size=len(positions))
                    sampled[positions] = conditional.outcomes[source_rows[selected_rows]]

            if conditional.feature.is_numeric:
                generated[conditional.feature.name] = sampled.astype(np.float64)
            else:
                generated[conditional.feature.name] = sampled

        return generated.loc[:, self.schema.column_names]

    def parameters(self) -> dict[str, int | float | list[str]]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "bootstrap_fraction": self.bootstrap_fraction,
            "random_state": self.random_state,
            "column_order": list(self.column_order),
        }
