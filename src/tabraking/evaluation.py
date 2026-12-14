"""Schema-aware quality evaluation for synthetic tabular data."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from tabraking.association import (
    STRUCTURE_THRESHOLD,
    association_matrix,
    mean_absolute_error,
    retention,
    structured_pairs,
)
from tabraking.canonical import canonical_key
from tabraking.constraints import ConstraintEngine
from tabraking.data.dates import date_strings, numeric_values
from tabraking.schema import DatasetSchema, FeatureRole, FeatureSpec


@dataclass(frozen=True)
class EvaluationReport:
    """Structured output from :func:`evaluate_data`."""

    overview: dict[str, Any]
    aggregate: dict[str, float | int | None]
    columns: list[dict[str, Any]]
    associations: dict[str, Any]
    detection: dict[str, Any]
    utility: dict[str, Any] | None
    constraints: dict[str, Any]
    privacy: dict[str, Any]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the report."""

        return _json_safe(asdict(self))


def evaluate_data(
    real: pd.DataFrame,
    candidate: pd.DataFrame,
    schema: DatasetSchema,
    *,
    target: str | None = None,
    seed: int = 17,
    max_detection_rows: int = 20_000,
    detection_repeats: int = 1,
) -> EvaluationReport:
    """Compare synthetic data with real reference data.

    ``detection_repeats`` above 1 repeats the linear detector on that many draws of
    candidate rows and reports their mean and spread under ``detection.resampled``,
    with ``aggregate.overall_quality_resampled`` built from the mean. The headline
    ``roc_auc`` and ``overall_quality`` are not changed by it.
    """

    if not schema.features:
        raise ValueError("schema must contain at least one modeled feature")
    if max_detection_rows < 4:
        raise ValueError("max_detection_rows must be at least 4")
    if detection_repeats < 1:
        raise ValueError("detection_repeats must be at least 1")
    candidate_source = candidate.copy()
    real = _normalize_frame(real, schema, "real")
    candidate = _normalize_frame(candidate, schema, "candidate")
    if real.empty or candidate.empty:
        raise ValueError("real and candidate data must each contain at least one row")

    warnings: list[str] = []
    if len(real) < 100 or len(candidate) < 100:
        warnings.append(
            "Fewer than 100 rows were supplied in at least one dataset; estimates may be noisy."
        )

    associations = _evaluate_associations(real, candidate, schema, seed=seed)
    constraints = _evaluate_constraints(candidate, candidate_source, schema)
    privacy = _evaluate_exact_matches(real, candidate)
    _convert_date_columns(real, schema)
    _convert_date_columns(candidate, schema)
    column_metrics = [
        _evaluate_column(real[feature.name], candidate[feature.name], feature)
        for feature in schema.features
    ]
    fidelity = float(np.mean([metric["quality_score"] for metric in column_metrics]))

    detection = _evaluate_detection(
        real,
        candidate,
        schema,
        seed=seed,
        max_rows=max_detection_rows,
        boosted=True,
    )
    if detection.get("status") != "ok":
        warnings.append(str(detection["reason"]))
    elif detection_repeats > 1:
        detection["resampled"] = _resample_detection(
            real, candidate, schema, seed=seed, max_rows=max_detection_rows,
            repeats=detection_repeats, first=float(detection["roc_auc"]),
        )

    selected_target = target or _default_target(schema)
    utility = None
    if selected_target is not None:
        if selected_target not in schema.column_names:
            raise ValueError(f"Unknown target column: {selected_target!r}")
        utility = _evaluate_utility(real, candidate, schema, selected_target, seed)
        if utility.get("status") != "ok":
            warnings.append(str(utility["reason"]))

    if privacy["exact_match_rate"] > 0:
        warnings.append(
            "Some candidate rows exactly match real rows. This is a screening signal, not a "
            "formal privacy or membership-inference assessment."
        )

    valid_constraint_rate = 1.0 - float(constraints["rows_with_any_violation_rate"])
    aggregate: dict[str, float | int | None] = {
        "univariate_fidelity": fidelity,
        "association_fidelity": associations["quality_score"],
        "detection_quality": detection.get("quality_score"),
        "constraint_validity": valid_constraint_rate,
    }
    available = [
        float(value)
        for value in aggregate.values()
        if value is not None and isinstance(value, (int, float)) and np.isfinite(value)
    ]
    aggregate["overall_quality"] = float(np.mean(available)) if available else None
    resampled = detection.get("resampled")
    if isinstance(resampled, dict):
        # Same four terms, with the detection term taken from the mean of the repeated
        # draws instead of from one. Added after ``available`` was collected, so it is
        # not itself averaged into anything.
        steadier = [
            float(resampled["quality_score"]) if key == "detection_quality" else float(value)
            for key, value in aggregate.items()
            if key != "overall_quality" and value is not None
            and isinstance(value, (int, float)) and np.isfinite(value)
        ]
        aggregate["overall_quality_resampled"] = float(np.mean(steadier))

    return EvaluationReport(
        overview={
            "dataset": schema.name,
            "real_rows": len(real),
            "candidate_rows": len(candidate),
            "columns": len(schema.features),
            "target": selected_target,
            "seed": seed,
        },
        aggregate=aggregate,
        columns=column_metrics,
        associations=associations,
        detection=detection,
        utility=utility,
        constraints=constraints,
        privacy=privacy,
        warnings=warnings,
    )


def _normalize_frame(frame: pd.DataFrame, schema: DatasetSchema, label: str) -> pd.DataFrame:
    duplicates = frame.columns[frame.columns.duplicated()].astype(str).tolist()
    if duplicates:
        raise ValueError(f"{label} data contains duplicate columns: {duplicates}")
    required = set(schema.column_names)
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{label} data is missing schema columns: {missing}")
    normalized = frame.loc[:, schema.column_names].copy().reset_index(drop=True)
    for feature in schema.features:
        if feature.is_date:
            normalized[feature.name] = date_strings(
                numeric_values(normalized[feature.name], feature), feature.date_format
            )
        elif feature.is_numeric:
            normalized[feature.name] = pd.to_numeric(normalized[feature.name], errors="coerce")
        else:
            values = normalized[feature.name]
            normalized[feature.name] = pd.Series(
                np.where(values.isna(), np.nan, values.astype(str)),
                index=normalized.index,
                dtype=object,
            )
    return normalized


def _convert_date_columns(frame: pd.DataFrame, schema: DatasetSchema) -> None:
    for feature in schema.features:
        if feature.is_date:
            frame[feature.name] = numeric_values(frame[feature.name], feature)


def _evaluate_column(real: pd.Series, candidate: pd.Series, feature: FeatureSpec) -> dict[str, Any]:
    real_missing = float(real.isna().mean())
    candidate_missing = float(candidate.isna().mean())
    missing_similarity = 1.0 - abs(real_missing - candidate_missing)
    common: dict[str, Any] = {
        "column": feature.name,
        "kind": feature.kind.value,
        "real_missing_rate": real_missing,
        "candidate_missing_rate": candidate_missing,
        "missing_rate_difference": candidate_missing - real_missing,
        "missing_similarity": missing_similarity,
    }
    if feature.is_numeric:
        if feature.is_date:
            common["value_unit"] = "days_since_1970-01-01"
        real_values = real.dropna().to_numpy(dtype=np.float64)
        candidate_values = candidate.dropna().to_numpy(dtype=np.float64)
        ks = _ks_statistic(real_values, candidate_values)
        wasserstein = _normalized_wasserstein(real_values, candidate_values)
        distribution_quality = 1.0 - ks
        common.update(
            {
                "metric": "kolmogorov_smirnov",
                "statistic": ks,
                "normalized_wasserstein": wasserstein,
                "real_mean": _safe_mean(real_values),
                "candidate_mean": _safe_mean(candidate_values),
                "real_std": _safe_std(real_values),
                "candidate_std": _safe_std(candidate_values),
                "real_median": _safe_median(real_values),
                "candidate_median": _safe_median(candidate_values),
                # Exact zeros use ALL rows as the denominator, matching missing
                # rates. Near-zero positive values do not count as point mass.
                "real_zero_rate": float(np.count_nonzero(real_values == 0) / len(real)),
                "candidate_zero_rate": float(np.count_nonzero(candidate_values == 0) / len(candidate)),
                "real_p99": float(np.quantile(real_values, .99)) if len(real_values) else None,
                "candidate_p99": float(np.quantile(candidate_values, .99)) if len(candidate_values) else None,
                # Tail mass uses the real 1/256 and 255/256 quantiles.
                # A ratio of 1.0 means both datasets have the same tail mass.
                "std_ratio": _std_ratio(real_values, candidate_values),
                "outer_bin_mass_ratio": _outer_bin_mass_ratio(real_values, candidate_values),
            }
        )
    else:
        tv, js = _categorical_distances(real, candidate)
        distribution_quality = 1.0 - tv
        declared = set(feature.categories)
        observed = candidate.dropna().astype(str)
        unknown_rate = (
            float((~observed.isin(declared)).mean()) if declared and len(observed) else 0.0
        )
        common.update(
            {
                "metric": "total_variation",
                "statistic": tv,
                "jensen_shannon_distance": js,
                "real_distinct": int(real.nunique(dropna=True)),
                "candidate_distinct": int(candidate.nunique(dropna=True)),
                "unknown_category_rate": unknown_rate,
            }
        )
    common["distribution_quality"] = distribution_quality
    common["quality_score"] = 0.8 * distribution_quality + 0.2 * missing_similarity
    return common


def _std_ratio(real: np.ndarray, candidate: np.ndarray) -> float | None:
    if len(real) < 2 or len(candidate) < 2:
        return None
    real_std = float(np.std(real))
    if real_std == 0.0:
        return None
    return float(np.std(candidate) / real_std)


OUTER_BIN_PROBABILITY = 1.0 / 256.0


def _outer_bin_mass_ratio(real: np.ndarray, candidate: np.ndarray) -> float | None:
    """Candidate mass beyond the real outer quantile knots, relative to the real mass."""

    if len(real) < 2 or len(candidate) == 0:
        return None
    lower, upper = np.quantile(real, [OUTER_BIN_PROBABILITY, 1.0 - OUTER_BIN_PROBABILITY])
    if lower >= upper:
        return None
    real_share = float(np.mean((real < lower) | (real > upper)))
    if real_share == 0.0:
        return None
    candidate_share = float(np.mean((candidate < lower) | (candidate > upper)))
    return candidate_share / real_share


def _ks_statistic(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) == 0 and len(right) == 0:
        return 0.0
    if len(left) == 0 or len(right) == 0:
        return 1.0
    left = np.sort(left)
    right = np.sort(right)
    support = np.sort(np.concatenate((left, right)))
    left_cdf = np.searchsorted(left, support, side="right") / len(left)
    right_cdf = np.searchsorted(right, support, side="right") / len(right)
    return float(np.max(np.abs(left_cdf - right_cdf)))


def _normalized_wasserstein(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) == 0 and len(right) == 0:
        return 0.0
    if len(left) == 0 or len(right) == 0:
        return 1.0
    quantiles = np.linspace(0.0, 1.0, min(1001, max(len(left), len(right))))
    distance = float(np.mean(np.abs(np.quantile(left, quantiles) - np.quantile(right, quantiles))))
    iqr = float(np.subtract(*np.percentile(left, [75, 25])))
    scale = max(iqr, float(np.std(left)), 1e-12)
    return distance / scale


def _categorical_distances(left: pd.Series, right: pd.Series) -> tuple[float, float]:
    left_values = left.dropna().astype(str)
    right_values = right.dropna().astype(str)
    categories = sorted(set(left_values) | set(right_values))
    if not categories:
        return 0.0, 0.0
    if left_values.empty or right_values.empty:
        return 1.0, 1.0
    p = left_values.value_counts(normalize=True).reindex(categories, fill_value=0).to_numpy()
    q = right_values.value_counts(normalize=True).reindex(categories, fill_value=0).to_numpy()
    tv = 0.5 * float(np.abs(p - q).sum())
    midpoint = 0.5 * (p + q)
    positive_p = p > 0
    positive_q = q > 0
    kl_p = np.sum(p[positive_p] * np.log2(p[positive_p] / midpoint[positive_p]))
    kl_q = np.sum(q[positive_q] * np.log2(q[positive_q] / midpoint[positive_q]))
    return tv, float(np.sqrt(0.5 * (kl_p + kl_q)))


def _evaluate_associations(
    real: pd.DataFrame,
    candidate: pd.DataFrame,
    schema: DatasetSchema,
    *,
    seed: int,
    max_rows: int = 20_000,
) -> dict[str, Any]:
    real_sample = real.sample(min(len(real), max_rows), random_state=seed)
    candidate_sample = candidate.sample(min(len(candidate), max_rows), random_state=seed)
    real_matrix = association_matrix(real_sample, schema)
    candidate_matrix = association_matrix(candidate_sample, schema)
    if len(schema.features) < 2:
        mean_error = 0.0
        maximum_error = 0.0
    else:
        upper = np.triu_indices(len(schema.features), k=1)
        differences = np.abs(real_matrix[upper] - candidate_matrix[upper])
        mean_error = float(np.mean(differences))
        maximum_error = float(np.max(differences))
    pairs = structured_pairs(real_matrix)
    return {
        "metric": "mixed_type_association_difference",
        "structure_threshold": STRUCTURE_THRESHOLD,
        "structured_pair_count": len(pairs),
        "retention": retention(real_matrix, candidate_matrix, pairs) if pairs else None,
        "structured_pair_mae": (
            mean_absolute_error(real_matrix, candidate_matrix, pairs) if pairs else None
        ),
        "quality_score": 1.0 - mean_error,
        "mean_absolute_error": mean_error,
        "maximum_absolute_error": maximum_error,
        "real_rows": len(real_sample),
        "candidate_rows": len(candidate_sample),
        "column_order": schema.column_names,
        "real_matrix": real_matrix.tolist(),
        "candidate_matrix": candidate_matrix.tolist(),
    }


def _feature_transformer(
    schema: DatasetSchema, excluded: set[str] | None = None
) -> ColumnTransformer:
    excluded = excluded or set()
    numeric = [
        feature.name
        for feature in schema.features
        if feature.is_numeric and feature.name not in excluded
    ]
    categorical = [
        feature.name
        for feature in schema.features
        if not feature.is_numeric and feature.name not in excluded
    ]
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(
                                strategy="median",
                                add_indicator=True,
                                keep_empty_features=True,
                            ),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(
                                strategy="constant",
                                fill_value="<MISSING>",
                                keep_empty_features=True,
                            ),
                        ),
                        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(transformers)


def _evaluate_detection(
    real: pd.DataFrame,
    candidate: pd.DataFrame,
    schema: DatasetSchema,
    *,
    seed: int,
    max_rows: int,
    boosted: bool = False,
) -> dict[str, Any]:
    """Measure distinguishability with linear and optionally boosted classifiers.

    The boosted detector can pick up interactions that a linear model misses.
    Only the linear AUC contributes to aggregate quality.
    """

    rows_per_class = min(len(real), len(candidate), max_rows // 2)
    folds = min(5, rows_per_class)
    if folds < 2:
        return {
            "status": "skipped",
            "reason": "Detection requires at least two rows from each dataset.",
        }
    real_sample = real.sample(rows_per_class, random_state=seed)
    candidate_sample = candidate.sample(rows_per_class, random_state=seed)
    features = pd.concat((real_sample, candidate_sample), ignore_index=True)
    labels = np.concatenate((np.ones(rows_per_class), np.zeros(rows_per_class)))
    pipeline = Pipeline(
        [
            ("preprocess", _feature_transformer(schema)),
            ("classifier", LogisticRegression(max_iter=1_000, random_state=seed)),
        ]
    )
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    probabilities = cross_val_predict(
        pipeline,
        features,
        labels,
        cv=splitter,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    auc = float(roc_auc_score(labels, probabilities))
    distinguishability = abs(2.0 * auc - 1.0)
    report = {
        "status": "ok",
        "model": "cross_validated_logistic_regression",
        "rows_per_class": rows_per_class,
        "folds": folds,
        "roc_auc": auc,
        "distinguishability": distinguishability,
        "quality_score": 1.0 - distinguishability,
        "interpretation": "ROC AUC near 0.5 means the datasets are difficult to distinguish.",
    }
    if boosted:
        # Histogram gradient boosting rejects sparse input; the one-hot block can make
        # the shared transformer emit a sparse matrix, so force a dense one here.
        dense_features = _feature_transformer(schema).set_params(sparse_threshold=0.0)
        boosted_pipeline = Pipeline(
            [
                ("preprocess", dense_features),
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        max_iter=200, learning_rate=0.1, max_leaf_nodes=31, random_state=seed
                    ),
                ),
            ]
        )
        boosted_probabilities = cross_val_predict(
            boosted_pipeline, features, labels, cv=splitter, method="predict_proba", n_jobs=1,
        )[:, 1]
        report["roc_auc_boosted"] = float(roc_auc_score(labels, boosted_probabilities))
        report["boosted_model"] = "cross_validated_hist_gradient_boosting"
    return report


def _resample_detection(
    real: pd.DataFrame,
    candidate: pd.DataFrame,
    schema: DatasetSchema,
    *,
    seed: int,
    max_rows: int,
    repeats: int,
    first: float,
) -> dict[str, Any]:
    """Include the headline AUC and repeat detection with successive seeds."""

    values = [first]
    for offset in range(1, repeats):
        report = _evaluate_detection(
            real, candidate, schema, seed=seed + offset, max_rows=max_rows, boosted=False,
        )
        values.append(float(report["roc_auc"]))
    aucs = np.asarray(values, dtype=np.float64)
    mean = float(aucs.mean())
    return {
        "repeats": int(repeats),
        "roc_auc_mean": mean,
        "roc_auc_sd": float(aucs.std(ddof=1)),
        "roc_auc_min": float(aucs.min()),
        "roc_auc_max": float(aucs.max()),
        "quality_score": 1.0 - abs(2.0 * mean - 1.0),
    }


def _discrete_keys(series: pd.Series) -> pd.Series:
    """Canonical comparison keys for discrete cells; missing reads as ``<MISSING>``."""

    lookup = {value: canonical_key(value) for value in pd.unique(series.dropna())}
    return series.map(lambda value: lookup[value] if pd.notna(value) else "<MISSING>")


def _default_target(schema: DatasetSchema) -> str | None:
    return next(
        (feature.name for feature in schema.features if feature.role is FeatureRole.TARGET),
        None,
    )


def _evaluate_utility(
    real: pd.DataFrame,
    candidate: pd.DataFrame,
    schema: DatasetSchema,
    target: str,
    seed: int,
) -> dict[str, Any]:
    feature = schema.feature(target)
    real_valid = real.loc[real[target].notna()].copy()
    candidate_valid = candidate.loc[candidate[target].notna()].copy()
    if len(real_valid) < 10 or len(candidate_valid) < 5:
        return {
            "status": "skipped",
            "target": target,
            "reason": "Utility requires at least 10 labeled real rows and 5 candidate rows.",
        }
    predictor_columns = [name for name in schema.column_names if name != target]
    if not predictor_columns:
        return {
            "status": "skipped",
            "target": target,
            "reason": "Utility requires at least one predictor column.",
        }
    stratify = real_valid[target] if not feature.is_numeric else None
    if stratify is not None and stratify.value_counts().min() < 2:
        return {
            "status": "skipped",
            "target": target,
            "reason": "Every real target class needs at least two rows for utility evaluation.",
        }
    test_size: float | int = 0.25
    if stratify is not None:
        test_size = max(int(np.ceil(len(real_valid) * 0.25)), stratify.nunique())
    train_real, test_real = train_test_split(
        real_valid,
        test_size=test_size,
        random_state=seed,
        stratify=stratify,
    )
    transformer = _feature_transformer(schema, excluded={target})
    if feature.is_numeric:
        baseline = Pipeline([("preprocess", transformer), ("model", Ridge(alpha=1.0))])
        synthetic = Pipeline(
            [("preprocess", _feature_transformer(schema, {target})), ("model", Ridge(alpha=1.0))]
        )
        baseline.fit(train_real[predictor_columns], train_real[target].astype(float))
        synthetic.fit(candidate_valid[predictor_columns], candidate_valid[target].astype(float))
        truth = test_real[target].astype(float)
        baseline_prediction = baseline.predict(test_real[predictor_columns])
        candidate_prediction = synthetic.predict(test_real[predictor_columns])
        baseline_rmse = float(np.sqrt(mean_squared_error(truth, baseline_prediction)))
        candidate_rmse = float(np.sqrt(mean_squared_error(truth, candidate_prediction)))
        return {
            "status": "ok",
            "task": "regression",
            "target": target,
            "test_rows": len(test_real),
            "metric": "rmse",
            "real_train_score": baseline_rmse,
            "candidate_train_score": candidate_rmse,
            "relative_score": baseline_rmse / max(candidate_rmse, 1e-12),
            "real_train_r2": float(r2_score(truth, baseline_prediction)),
            "candidate_train_r2": float(r2_score(truth, candidate_prediction)),
        }

    target_counts = {
        "real_target_counts": {str(k): int(v) for k, v in real_valid[target].astype(str).value_counts().items()},
        "candidate_target_counts": {str(k): int(v) for k, v in candidate_valid[target].astype(str).value_counts().items()},
    }
    real_classes = set(real_valid[target].astype(str))
    candidate_classes = set(candidate_valid[target].astype(str))
    # Absolute marginal error can hide a missing rare class. Compare rates,
    # rather than counts, because real and synthetic table sizes often differ.
    target_counts["target_prevalence"] = {}
    for label in sorted(real_classes | candidate_classes):
        real_rate = target_counts["real_target_counts"].get(label, 0) / len(real_valid)
        candidate_rate = target_counts["candidate_target_counts"].get(label, 0) / len(candidate_valid)
        target_counts["target_prevalence"][label] = {
            "real_rate": real_rate,
            "candidate_rate": candidate_rate,
            "candidate_to_real_ratio": candidate_rate / real_rate if real_rate else None,
        }
    if len(real_classes) < 2 or len(candidate_classes) < 2:
        return {
            "status": "skipped",
            "target": target,
            "reason": "Classification utility requires at least two target classes in each dataset.",
            **target_counts,
        }
    baseline = Pipeline(
        [
            ("preprocess", transformer),
            (
                "model",
                LogisticRegression(max_iter=1_000, class_weight="balanced", random_state=seed),
            ),
        ]
    )
    synthetic = Pipeline(
        [
            ("preprocess", _feature_transformer(schema, {target})),
            (
                "model",
                LogisticRegression(max_iter=1_000, class_weight="balanced", random_state=seed),
            ),
        ]
    )
    baseline.fit(train_real[predictor_columns], train_real[target].astype(str))
    synthetic.fit(candidate_valid[predictor_columns], candidate_valid[target].astype(str))
    truth = test_real[target].astype(str)
    baseline_prediction = baseline.predict(test_real[predictor_columns])
    candidate_prediction = synthetic.predict(test_real[predictor_columns])
    baseline_balanced = float(balanced_accuracy_score(truth, baseline_prediction))
    candidate_balanced = float(balanced_accuracy_score(truth, candidate_prediction))
    labels = sorted(real_classes | candidate_classes)
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, candidate_prediction, labels=labels, average=None, zero_division=0,
    )
    _, baseline_recall, _, _ = precision_recall_fscore_support(
        truth, baseline_prediction, labels=labels, average=None, zero_division=0,
    )
    per_class = {label: {"test_support": int(support[i]),
                         "candidate_precision": float(precision[i]),
                         "candidate_recall": float(recall[i]),
                         "candidate_f1": float(f1[i]),
                         "real_train_recall": float(baseline_recall[i])}
                 for i, label in enumerate(labels)}

    return {
        "status": "ok",
        "task": "classification",
        **target_counts,
        "per_class": per_class,
        "target": target,
        "test_rows": len(test_real),
        "metric": "balanced_accuracy",
        "real_train_score": baseline_balanced,
        "candidate_train_score": candidate_balanced,
        "relative_score": candidate_balanced / max(baseline_balanced, 1e-12),
        "real_train_macro_f1": float(
            f1_score(truth, baseline_prediction, average="macro", zero_division=0)
        ),
        "candidate_train_macro_f1": float(
            f1_score(truth, candidate_prediction, average="macro", zero_division=0)
        ),
    }


def _evaluate_constraints(
    candidate: pd.DataFrame,
    candidate_source: pd.DataFrame,
    schema: DatasetSchema,
) -> dict[str, Any]:
    masks = ConstraintEngine(schema).violation_masks(candidate)
    source = candidate_source.loc[:, schema.column_names].reset_index(drop=True)
    for feature in schema.features:
        if feature.is_numeric:
            parsed = numeric_values(source[feature.name], feature)
            kind = "date" if feature.is_date else "numeric"
            masks[f"{feature.name}_{kind}_parse"] = source[feature.name].notna() & parsed.isna()
    row_violation = pd.Series(False, index=candidate.index)
    counts: dict[str, int] = {}
    rates: dict[str, float] = {}
    for name, mask in masks.items():
        normalized = mask.fillna(False).astype(bool)
        counts[name] = int(normalized.sum())
        rates[name] = float(normalized.mean())
        row_violation |= normalized
    return {
        "rows_with_any_violation": int(row_violation.sum()),
        "rows_with_any_violation_rate": float(row_violation.mean()),
        "violation_counts": counts,
        "violation_rates": rates,
    }


def _evaluate_exact_matches(real: pd.DataFrame, candidate: pd.DataFrame) -> dict[str, Any]:
    real_hashes = set(pd.util.hash_pandas_object(real, index=False).astype("uint64"))
    candidate_hashes = pd.util.hash_pandas_object(candidate, index=False).astype("uint64")
    matches = candidate_hashes.isin(real_hashes)
    duplicate_rate = float(candidate.duplicated(keep=False).mean())
    return {
        "exact_real_matches": int(matches.sum()),
        "exact_match_rate": float(matches.mean()),
        "candidate_duplicate_row_rate": duplicate_rate,
        "interpretation": (
            "Exact matches and duplicates are privacy screening signals only; low values do not "
            "prove privacy."
        ),
    }


def _safe_mean(values: np.ndarray) -> float | None:
    return float(np.mean(values)) if len(values) else None


def _safe_std(values: np.ndarray) -> float | None:
    return float(np.std(values)) if len(values) else None


def _safe_median(values: np.ndarray) -> float | None:
    return float(np.median(values)) if len(values) else None


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value
