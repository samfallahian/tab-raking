"""Compare calibration on a frozen real prefix and on each generated prefix."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from tabraking.constraints import ConstraintEngine
from tabraking.config import load_config
from tabraking.data.csv_loader import load_csv_dataset
from tabraking.data.metadata import load_metadata
from tabraking.data.splits import split_indices
from tabraking.generator import RakingGenerator, _encode
from tabraking.raking import infer_parents

from .scoring import Workload


class InstrumentedRaking(RakingGenerator):
    """Mirror the production update to audit expected and sampled margins."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.factors = {}
        self.errors = []
        self.floors = []

    def projection(self, name, prefix, groups, fixed=None):
        column = self.columns[name]
        n = len(prefix)
        p = np.tile(column.marginal, (n, 1))
        if name in self.support:
            p *= self.support[name](prefix, column.values)
        edges = []
        for key, table in column.conditionals.items():
            ids = groups[key]
            if key == self.stratum:
                p *= table[ids] > 0
            target = table * np.bincount(ids, minlength=len(table))[:, None]
            group_sum = csr_matrix((np.ones(n), (ids, np.arange(n))), shape=(len(table), n))
            edges.append((ids, group_sum, target))
        if (p.sum(axis=1) == 0).any():
            raise ValueError(f"No feasible outcome for {name}")
        factors = [np.ones_like(target) for _, _, target in edges]
        if fixed is None:
            for _ in range(self.iterations):
                for edge, (ids, group_sum, target) in enumerate(edges):
                    ratio = np.clip(target / np.maximum(group_sum @ p, 1e-12), 0.05, 20)
                    factors[edge] *= ratio
                    p *= ratio[ids]
                    p /= p.sum(axis=1, keepdims=True)
        else:
            for factor, (ids, _, _) in zip(fixed, edges, strict=True):
                p *= factor[ids]
            p /= p.sum(axis=1, keepdims=True)
        return p, edges, factors

    def fit_fixed(self, frame, seed):
        indices = frame.sample(min(len(frame), 5000), random_state=seed).index.to_numpy()
        calibration = frame.iloc[indices].reset_index(drop=True)
        groups = {}
        # Match the first-occurrence codebook by encoding the entire fit set.
        for name, column in self.columns.items():
            if len(column.conditionals) > 1:
                _, _, self.factors[name] = self.projection(name, calibration, groups)
            codes, _, _, _ = _encode(frame[name], self.schema.feature(name), self.bins)
            groups[name] = column.groups[codes[indices]]

    def _rake(self, name, prefix, groups, rng):
        p, edges, _ = self.projection(name, prefix, groups, self.factors.get(name))
        codes = self._draw(name, p, groups, rng)
        targets = [target.sum(axis=0) / len(prefix) for _, _, target in edges]
        floor = np.mean([np.abs(a - b).sum() / 4 for a, b in combinations(targets, 2)])
        self.floors.extend([floor] * len(edges))
        n = len(prefix)
        variance = 1 - np.square(p).sum() / n
        for ids, group_sum, target in edges:
            expected = group_sum @ p - target
            counts = np.bincount(ids * p.shape[1] + codes, minlength=target.size)
            sampled = counts.reshape(target.shape) - target
            self.errors.append((
                np.abs(expected).sum() / (2 * n), np.abs(sampled).sum() / (2 * n),
                np.square(sampled).sum() / n, np.square(expected).sum() / n + variance,
            ))
        return codes


def audit(dataset, config_path, output, seeds, rows, retrospective):
    if rows < 1024:
        raise ValueError("The audit requires a complete proposal batch (at least 1024 rows)")
    config = load_config(config_path)
    data = config["data"]
    metadata = load_metadata(data["metadata_path"])
    schema = metadata.schema
    frame = load_csv_dataset(data["csv_path"], metadata)
    results = []
    for seed in seeds:
        fit_ids, test_ids = split_indices(len(frame), data, seed)
        train = frame.iloc[fit_ids].reset_index(drop=True)
        test = frame.iloc[test_ids].reset_index(drop=True)
        work = Workload(train, test, schema)
        selection_start = perf_counter()
        automatic = infer_parents(train, schema, 6)
        selection_time = perf_counter() - selection_start
        comparisons = [("fixed", automatic, False), ("batch", automatic, False)]
        if retrospective:
            comparisons += [("independent", {k: [] for k in automatic}, False),
                            ("single", infer_parents(train, schema, 1), False)]
        else:
            comparisons += [("fixed", automatic, True), ("batch", automatic, True)]
        invalid = ConstraintEngine(schema)
        for mode, parents, balanced in comparisons:
            started = perf_counter()
            model = InstrumentedRaking(schema, parents, balanced=balanced).fit(train)
            if mode == "fixed":
                model.fit_fixed(train, seed)
            fit_time = perf_counter() - started
            for draw in ([17] if retrospective else [17, 42, 123]):
                model.errors.clear()
                model.floors.clear()
                started = perf_counter()
                sample = model.sample(rows, seed=draw)
                sample_time = perf_counter() - started
                if mode == "batch" and seed == seeds[0] and draw == 17:
                    production = RakingGenerator(schema, parents, balanced=balanced).fit(train)
                    pd.testing.assert_frame_equal(production.sample(rows, seed=draw), sample)
                result = dict(dataset=dataset, seed=seed, draw=draw, method=mode, balanced=balanced,
                              fit_rows=len(train), test_rows=len(test), sample_rows=len(sample),
                              fit_seconds=fit_time, sample_seconds=sample_time,
                              selection_seconds=selection_time, **work.measure(sample))
                if model.errors:
                    result["floor_margin_tv"] = np.mean(model.floors)
                    keys = ["expected_margin_tv", "sampled_margin_tv", "count_mse", "iid_risk"]
                    result.update(zip(keys, np.mean(model.errors, axis=0), strict=True))
                violations = invalid.violation_masks(sample)
                result["hard_validity"] = 1 - invalid.hard_violation_rows(violations, len(sample)).mean()
                results.append(result)
                print(json.dumps(result), flush=True)
    pd.DataFrame(results).to_csv(output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[301, 302, 303])
    parser.add_argument("--retrospective", action="store_true")
    parser.add_argument("--rows", type=int, default=5000)
    args = parser.parse_args()
    audit(args.config.stem, args.config, args.output, args.seeds, args.rows, args.retrospective)
