"""Adapt antithetic Gumbel sampling to heterogeneous rows and fit a Chow-Liu tree."""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .ablation import InstrumentedRaking
from . import STUDY
from .scoring import Workload
from tabraking.config import load_config
from tabraking.data.csv_loader import load_csv_dataset
from tabraking.data.metadata import load_metadata
from tabraking.data.splits import split_indices
from tabraking.generator import RakingGenerator, _encode
from tabraking.raking import infer_parents


class DirichletRace(InstrumentedRaking):
    """CARMS Algorithm 2, Dirichlet copula, with row-specific logits."""

    def _draw(self, name, probabilities, groups, rng):
        order = np.lexsort([groups[k] for k in self.parents[name][::-1]])
        out = np.empty(len(order), dtype=int)
        stop = len(order) // 32 * 32
        for idx in (order[:stop].reshape(-1, 32), order[stop:][None, :]):
            if not idx.size:
                continue
            p = probabilities[idx]
            b = idx.shape[1]
            if b == 1:
                u = rng.random(p.shape)
            else:
                e = rng.exponential(size=p.shape)
                d = e / e.sum(axis=1, keepdims=True)
                u = -np.expm1((b - 1) * np.log1p(-d))
            t = -np.log(np.clip(u, np.finfo(float).tiny, np.nextafter(1., 0.)))
            t[p == 0] = np.inf
            np.divide(t, p, out=t, where=p > 0)
            out[idx] = t.argmin(axis=2)
        return out


def joint(x, y):
    width = int(y.max()) + 1
    return np.bincount(x * width + y, minlength=(x.max() + 1) * width).reshape(-1, width)


def tree(train, schema, root):
    """Maximum empirical mutual information spanning tree on unpooled outcome codes."""
    codes = {k: _encode(train[k], schema.feature(k), 24)[0] for k in schema.column_names}
    scores = {}
    for x, y in combinations(codes, 2):
        p = joint(codes[x], codes[y]) / len(train)
        base = np.outer(p.sum(axis=1), p.sum(axis=0))
        nz = p > 0
        scores[x, y] = scores[y, x] = np.sum(p[nz] * np.log(p[nz] / base[nz]))
    # Prim's algorithm, iterating in fixed order even for ties.
    parents = {root: []}
    while len(parents) < len(codes):
        edges = ((x, y) for x in parents for y in codes if y not in parents)
        x, y = max(edges, key=scores.get)
        parents[y] = [x]
    model = RakingGenerator(schema, parents).fit(train)
    for y, keys in parents.items():
        column = model.columns[y]
        column.groups = np.arange(len(column.marginal))
        if keys:
            x = keys[0]
            counts = joint(codes[x], codes[y])
            column.conditionals[x] = counts / counts.sum(axis=1, keepdims=True)
    return model


def run():
    for dataset in STUDY:
        config = load_config(Path("configs") / f"{dataset}.yaml")["data"]
        metadata = load_metadata(config["metadata_path"])
        schema = metadata.schema
        frame = load_csv_dataset(config["csv_path"], metadata)
        for seed in (301, 302, 303):
            fit, holdout = split_indices(len(frame), config, seed)
            train = frame.iloc[fit].reset_index(drop=True)
            work = Workload(train, frame.iloc[holdout].reset_index(drop=True), schema)
            parents = infer_parents(train, schema, 6)
            for mode, model in [("tree", tree(train, schema, next(iter(parents)))),
                                ("dirichlet", DirichletRace(schema, parents).fit(train))]:
                for draw in (17, 42, 123):
                    if mode == "dirichlet":
                        model.errors.clear()
                    proposal = model.sample(5000, seed=draw)
                    row = dict(dataset=dataset, seed=seed, draw=draw, mode=mode, rows=5000,
                               **work.measure(proposal))
                    if mode == "dirichlet":
                        row.update(zip(["expected", "sampled", "risk", "iid"],
                                       np.mean(model.errors, axis=0), strict=True))
                    yield row
            print(dataset, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pd.DataFrame(run()).to_csv(args.output, index=False)
