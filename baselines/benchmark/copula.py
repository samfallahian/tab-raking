"""Full-covariance Gaussian rank copula with empirical back-transforms."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata
from sklearn.covariance import LedoitWolf

from .matched import original_config, score
from .scoring import Workload
from tabraking.workflow import _load_split


def sample_copula(train, schema, rows, seed):
    rng = np.random.default_rng(seed)
    normal = np.empty(train.shape)
    inverse = []
    for j, feature in enumerate(schema.features):
        series = train[feature.name].reset_index(drop=True)
        # Categories and ISO dates are ordered lexically. Missingness is a terminal atom.
        order = series.sort_values(kind="stable", na_position="last").index.to_numpy()
        inverse.append(series.iloc[order].reset_index(drop=True))
        sorted_series = inverse[-1]
        codes, _ = pd.factorize(sorted_series, use_na_sentinel=False)
        # Midranks handle tied values while preserving the rank of each distinct level.
        ranks = rankdata(codes, method="average")
        normal[order, j] = ndtri((ranks - 0.5) / len(train))
    standardized = normal - normal.mean(axis=0)
    scales = standardized.std(axis=0)
    standardized /= np.where(scales > 0, scales, 1)
    covariance = LedoitWolf().fit(standardized).covariance_
    scales = np.sqrt(np.maximum(np.diag(covariance), 1e-12))
    covariance /= np.outer(scales, scales)
    np.fill_diagonal(covariance, 1)
    draw = ndtr(rng.multivariate_normal(np.zeros(train.shape[1]), covariance, size=rows))
    indices = (draw * len(train)).astype(int).clip(0, len(train) - 1)
    return pd.DataFrame({col: values.iloc[indices[:, j]].reset_index(drop=True)
                         for j, (col, values) in enumerate(zip(schema.column_names, inverse))})


def compare(dataset, archive):
    config, _ = original_config(dataset, archive)
    schema, train, test, manifest = _load_split(config)
    start = perf_counter()
    sample = sample_copula(train[schema.column_names], schema, rows=5000, seed=17)
    time = perf_counter() - start
    metrics = score(sample, Workload(train, test, schema), schema, test)
    return dict(dataset=dataset, method="copula", fit_rows=len(train), test_rows=len(test),
                train_indices_sha256=manifest["train_indices_sha256"],
                test_indices_sha256=manifest["test_indices_sha256"],
                sample_rows=len(sample), wall_seconds=time, **metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("datasets", nargs="+")
    args = parser.parse_args()
    pd.DataFrame(compare(dataset, args.archive.resolve()) for dataset in args.datasets).to_csv(
        args.output, index=False
    )
