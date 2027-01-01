"""Shared binned query workload and nonlinear train-synthetic/test-real scores."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, balanced_accuracy_score, root_mean_squared_error

from tabraking.evaluation import _convert_date_columns, _feature_transformer, _normalize_frame
from tabraking.schema import FeatureRole


class Workload:
    """Compare all low-order marginals, with training-defined bins and SQL-like groups."""

    def __init__(self, train, test, schema, *, bins=8):
        self.schema = schema
        self.encoders = []
        self.dimensions = []
        train = _normalize_frame(train, schema, "fit")
        _convert_date_columns(train, schema)
        for feature in schema.features:
            col = train[feature.name]
            if feature.is_discrete:
                counts = col.dropna().astype(str).value_counts()
                levels = counts.rename("count").reset_index()
                levels.columns = ["level", "count"]
                levels = levels.sort_values(["count", "level"], ascending=[False, True])
                self.encoders.append({key: i for i, key in enumerate(levels["level"].head(12))})
                self.dimensions.append(len(self.encoders[-1]) + 2)
            else:
                number = col.dropna().to_numpy(dtype=float)
                cuts = np.unique(np.quantile(number, np.arange(1, bins) / bins)) if len(number) else []
                self.encoders.append(np.asarray(cuts))
                self.dimensions.append(len(cuts) + 2)
        self.queries = {}
        for degree in (1, 2, 3):
            combos = list(combinations(range(len(schema.features)), degree))
            if degree == 3 and len(combos) > 128:
                ids = np.random.default_rng(2027).choice(len(combos), 128, replace=False)
                combos = [combos[i] for i in sorted(ids)]
            self.queries[degree] = combos
        self.reference = self.distributions(test)

    def distributions(self, frame):
        data = _normalize_frame(frame, self.schema, "query")
        _convert_date_columns(data, self.schema)
        encoded = []
        for feature, encoder, size in zip(
            self.schema.features, self.encoders, self.dimensions, strict=True
        ):
            col = data[feature.name]
            if feature.is_discrete:
                codes = col.astype("string").map(encoder).fillna(size - 2).to_numpy(dtype=int)
            else:
                codes = np.searchsorted(encoder, col.to_numpy(dtype=float, na_value=np.nan))
            codes[col.isna().to_numpy()] = size - 1
            encoded.append(codes)
        return {
            degree: [
                np.bincount(
                    np.ravel_multi_index([encoded[i] for i in query],
                                         tuple(self.dimensions[i] for i in query)),
                    minlength=int(np.prod([self.dimensions[i] for i in query])),
                ) / len(data)
                for query in queries
            ]
            for degree, queries in self.queries.items()
        }

    def measure(self, frame):
        distributions = self.distributions(frame)
        return {f"tv{degree}": np.mean(
            [np.abs(left - right).sum() / 2
             for left, right in zip(self.reference[degree], vectors, strict=True)]
        ) for degree, vectors in distributions.items()}


def utility(fit, test, schema):
    target = next(feature for feature in schema.features if feature.role == FeatureRole.TARGET)
    fit, test = [_normalize_frame(frame, schema, "utility") for frame in (fit, test)]
    for data in (fit, test):
        _convert_date_columns(data, schema)
    fit, test = (frame.dropna(subset=[target.name]) for frame in (fit, test))
    target_fit, target_test = fit[target.name], test[target.name]
    preprocessor = _feature_transformer(schema, excluded={target.name}).set_params(sparse_threshold=0.0)
    x_fit = preprocessor.fit_transform(fit)
    x_test = preprocessor.transform(test)
    params = dict(max_iter=125, max_leaf_nodes=15, min_samples_leaf=5, random_state=17)
    if not target.is_discrete:
        model = HistGradientBoostingRegressor(**params).fit(x_fit, target_fit)
        return "rmse", root_mean_squared_error(target_test, model.predict(x_test))
    target_fit, target_test = target_fit.astype(str), target_test.astype(str)
    if target_fit.nunique() < 2:
        if schema.name == "creditcard_fraud":
            return "average_precision", target_test.eq("1").mean()
        return "balanced_accuracy", balanced_accuracy_score(
            target_test, np.repeat(target_fit.iloc[0], len(target_test))
        )
    model = HistGradientBoostingClassifier(**params).fit(x_fit, target_fit)
    if schema.name == "creditcard_fraud":
        positive = "1"
        if positive not in model.classes_ or positive not in set(target_test):
            raise ValueError(f"Missing expected fraud label {positive!r}")
        scores = model.predict_proba(x_test)[:, list(model.classes_).index(positive)]
        return "average_precision", average_precision_score(target_test.eq(positive), scores)
    return "balanced_accuracy", balanced_accuracy_score(target_test, model.predict(x_test))
