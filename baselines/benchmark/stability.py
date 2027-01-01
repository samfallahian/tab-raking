"""Stress-test pair-TV rankings across draws from the fixed archive partition."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .matched import METHODS, archived_sample, original_config
from .scoring import Workload
from tabraking.raking import generate_raking
from tabraking.workflow import _load_split


SEEDS = (17, 42, 123, 2026, 31415)


def compare(dataset, archive, tree_dir=None):
    config, _ = original_config(dataset, archive)
    schema, train, test, _ = _load_split(config)
    workload = Workload(train, test, schema)
    for name, balanced in (("raking", False), ("balanced", True)):
        for seed in SEEDS:
            sample, _ = generate_raking(
                train, schema, 5000, seed=seed, balanced=balanced, **config["raking"]
            )
            yield dict(dataset=dataset, method=name, seed=seed, draws=5, **workload.measure(sample))
    for method in METHODS:
        source = archived_sample(archive, method, dataset, schema, len(train), tree_dir)
        if source is None:
            continue
        archived, _ = source
        seeds = SEEDS if len(archived) > 5000 else SEEDS[:1]
        for seed in seeds:
            sample = archived.sample(5000, random_state=seed) if len(archived) > 5000 else archived
            yield dict(dataset=dataset, method=method, seed=seed, draws=len(seeds),
                       **workload.measure(sample))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("datasets", nargs="+")
    parser.add_argument("--tree-dir", type=Path, help="Additional original-runner tree exports")
    args = parser.parse_args()
    records = [record for dataset in args.datasets
               for record in compare(dataset, args.archive.resolve(), args.tree_dir)]
    pd.DataFrame(records).to_csv(args.output, index=False)
