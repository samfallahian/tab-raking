"""Post-hoc alternatives on the factorial splits. No screening or hyperparameter search."""
from __future__ import annotations

import argparse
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
from tabraking.generator import _encode
from tabraking.raking import infer_parents


def stratify(q, order, size, rng, *, cdf=False):
    """Latin hypercube within each block. The CDF control needs one axis per block."""
    out = np.empty(len(q), dtype=int)
    stop = len(order) // size * size
    for idx in (order[:stop].reshape(-1, size), order[stop:][None, :]):
        if not idx.size:
            continue
        p = q[idx]
        b = idx.shape[1]
        shape = (*idx.shape, 1 if cdf else p.shape[-1])
        grid = np.broadcast_to(np.arange(b)[None, :, None], shape)
        u = (rng.permuted(grid, axis=1) + rng.random(shape)) / b
        u = np.clip(u, np.finfo(float).tiny, np.nextafter(1., 0.))
        if cdf:
            cumulative = p.cumsum(axis=2)
            cumulative[:, :, -1] = 1.
            out[idx] = (cumulative <= u).sum(axis=2)
        else:
            t = -np.log(u)
            t[p == 0] = np.inf
            np.divide(t, p, out=t, where=p > 0)
            out[idx] = t.argmin(axis=2)
    return out


class Control(InstrumentedRaking):
    mode = "race32"

    def _draw(self, name, probabilities, groups, rng):
        if self.mode in ("iid", "full"):
            return super()._draw(name, probabilities, groups, rng)
        keys = [groups[k] for k in self.parents[name]]
        order = (rng.permutation(len(probabilities)) if self.mode == "random"
                 else np.lexsort(keys[::-1]))
        size = {"race8": 8, "race128": 128}.get(self.mode, 32)
        return stratify(probabilities, order, size, rng, cdf=self.mode == "cdf")

    def freeze_all(self, train):
        groups = {}
        for name, column in self.columns.items():
            if len(column.conditionals) > 1:
                _, _, self.factors[name] = self.projection(name, train, groups)
            codes, _, _, _ = _encode(train[name], self.schema.feature(name), self.bins)
            groups[name] = column.groups[codes]


def run(dataset):
    config = load_config(Path("configs") / f"{dataset}.yaml")["data"]
    metadata = load_metadata(config["metadata_path"])
    schema = metadata.schema
    frame = load_csv_dataset(config["csv_path"], metadata)
    for seed in (301, 302, 303):
        fit, test = split_indices(len(frame), config, seed)
        train = frame.iloc[fit].reset_index(drop=True)
        work = Workload(train, frame.iloc[test].reset_index(drop=True), schema)
        model = Control(schema, infer_parents(train, schema, 6)).fit(train)
        for n, modes in [(1024, ("iid", "race32")), (20000, ("iid", "race32")),
                         (5000, ("cdf", "random", "race8", "race128", "race32", "full"))]:
            for mode in modes:
                model.mode = mode
                if mode == "full":
                    model.freeze_all(train)
                else:
                    model.factors.clear()
                for draw in (17, 42, 123):
                    model.errors.clear()
                    model.floors.clear()
                    proposal = model.sample(n, seed=draw)
                    expected, sampled, risk, iid = np.mean(model.errors, axis=0)
                    yield dict(dataset=dataset, seed=seed, draw=draw, mode=mode, rows=n,
                               expected=expected, sampled=sampled, risk=risk, iid=iid,
                               **work.measure(proposal))
        print(dataset, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=STUDY)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pd.DataFrame(run(args.dataset)).to_csv(args.output, index=False)
