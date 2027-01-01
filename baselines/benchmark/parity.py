"""Controlled test with identical pair marginals and varying three-way signal."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from tabraking.generator import RakingGenerator
from tabraking.schema import DatasetSchema, FeatureKind, FeatureSpec


def benchmark():
    schema = DatasetSchema(name="parity", features=tuple(
        FeatureSpec(name=name, kind=FeatureKind.CATEGORICAL) for name in ("A", "B", "Y")
    ))
    cells = np.array(list(product(range(2), repeat=3)))
    parity = cells[:, 0] ^ cells[:, 1] == cells[:, 2]
    counts = lambda x: np.bincount(x @ np.array([4, 2, 1]), minlength=8)
    pair_counts = lambda x: np.stack([
        np.bincount(x[:, i] * 2 + x[:, j], minlength=4) for i, j in ((0, 1), (0, 2), (1, 2))
    ])
    for strength in np.linspace(0, 1, 5):
        mass = (1 + np.where(parity, strength, -strength)) / 8
        train = pd.DataFrame(np.repeat(cells, np.rint(mass * 8000).astype(int), axis=0),
                             columns=schema.column_names)
        rake = RakingGenerator(schema, {"A": (), "B": (), "Y": ("A", "B")}).fit(train)
        for seed in (17, 42, 123, 2026, 31415):
            rng = np.random.default_rng(seed)
            pairwise = rake.sample(5000, seed=seed).to_numpy()
            joint = cells[rng.choice(len(cells), 5000, p=counts(train.to_numpy()) / len(train))]
            for name, rows in (("raking", pairwise), ("joint", joint)):
                yield {"strength": strength, "seed": seed, "method": name,
                       "pair_tv": np.abs(pair_counts(rows) / len(rows) - 0.25).sum(axis=1).mean()/2,
                       "joint_tv": np.abs(counts(rows) / len(rows) - mass).sum() / 2,
                       "parity_query": counts(rows)[parity].sum() / len(rows),
                       "reference_query": (1 + strength) / 2}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pd.DataFrame(benchmark()).to_csv(args.output, index=False)
