"""Lower bound on the gain in conditional squared count risk, on actual race prefixes."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .ablation import InstrumentedRaking
from . import STUDY
from tabraking.config import load_config
from tabraking.data.csv_loader import load_csv_dataset
from tabraking.data.metadata import load_metadata
from tabraking.data.splits import split_indices
from tabraking.raking import infer_parents


def gain(q, groups, order, width=32):
    """Sum over ordered distinct pairs in each block/level, then divide by n."""
    n = len(q)
    out = np.zeros(len(groups))
    stop = n // width * width
    for idx, b in [(order[:stop], width), (order[stop:], n - stop)]:
        if b <= 1 or not idx.size:
            continue
        blocks = np.arange(len(idx)) // b
        sums = []
        for key in groups:
            labels = blocks * (int(key.max()) + 1) + key[idx]
            _, codes = np.unique(labels, return_inverse=True)
            sums.append(csr_matrix((np.ones(len(idx)), (codes, np.arange(len(idx))))))
        # h_ikr = P(row i chooses k | stratum r of k) - q_ik.
        # Chunk the outcomes to limit temporary memory.
        for start in range(0, q.shape[1], 24):
            p = q[idx, start:start + 24, None]
            exponent = np.divide(1., p, out=np.ones_like(p), where=p > 0)
            powers = (np.arange(b + 1) / b) ** exponent
            h = (p * (b * np.diff(powers, axis=-1) - 1)).reshape(len(idx), -1)
            diagonal = np.square(h).sum()
            for j, aggregate in enumerate(sums):
                pairs = np.square(aggregate @ h).sum() - diagonal
                out[j] += pairs / (b * (b - 1))
    return out / n


def cdf_risk(q, groups, order, width=32):
    """Exact variance gain (possibly negative) for each parent-level/outcome cell."""
    n, k = q.shape
    cdf = q.cumsum(axis=1)
    cdf[:, -1] = 1.
    variance = []
    gains = []
    for key in groups:
        agg = csr_matrix((np.ones(n), (key, np.arange(n))))
        variance.append(agg @ (q * (1 - q)))
        gains.append(np.zeros_like(variance[-1]))
    stop = n // width * width
    for idx, b in [(order[:stop], width), (order[stop:], n - stop)]:
        if b <= 1 or not idx.size:
            continue
        blocks = np.arange(len(idx)) // b
        sums = []
        for key in groups:
            levels = int(key.max()) + 1
            labels, codes = np.unique(blocks * levels + key[idx], return_inverse=True)
            agg = csr_matrix((np.ones(len(idx)), (codes, np.arange(len(idx)))))
            sums.append((agg, labels % levels))
        for start in range(0, k, 24):
            sl = slice(start, start + 24)
            p = q[idx, sl, None]
            end = cdf[idx, sl, None]
            grid = np.arange(b)
            h = (np.clip(b * end - grid, 0., 1.) -
                 np.clip(b * (end - p) - grid, 0., 1.) - p)
            diagonal = np.square(h).sum(axis=2)
            for target, (agg, levels) in zip(gains, sums, strict=True):
                total = (agg @ h.reshape(len(idx), -1)).reshape(len(levels), -1, b)
                pairs = np.square(total).sum(axis=2) - agg @ diagonal
                np.add.at(target[:, sl], levels, pairs / (b * (b - 1)))
    return list(zip(variance, gains, strict=True))


class Audit(InstrumentedRaking):
    def _draw(self, name, probabilities, groups, rng):
        keys = [groups[k] for k in self.parents[name]]
        order = np.lexsort(keys[::-1])
        self.lower.extend(gain(probabilities, keys, order))
        self.cdf.extend(cdf_risk(probabilities, keys, order))
        return super()._draw(name, probabilities, groups, rng)


def run():
    for dataset in STUDY:
        config = load_config(Path("configs") / f"{dataset}.yaml")["data"]
        metadata = load_metadata(config["metadata_path"])
        schema = metadata.schema
        frame = load_csv_dataset(config["csv_path"], metadata)
        for seed in (301, 302, 303):
            fit, _ = split_indices(len(frame), config, seed)
            train = frame.iloc[fit].reset_index(drop=True)
            model = Audit(schema, infer_parents(train, schema, 6), balanced=True).fit(train)
            model.lower = []
            model.cdf = []
            model.sample(5000, seed=17)
            observed, iid = np.asarray(model.errors)[:, 2:].T
            bound = np.asarray(model.lower)
            if not np.all((bound >= -1e-10) & (bound <= iid + 1e-10)):
                raise ValueError("Invalid gain bound")
            ratios = np.concatenate([-delta[v >= 1.] / v[v >= 1.] for v, delta in model.cdf])
            cdf_gain = np.mean([delta.sum() / 5000 for _, delta in model.cdf])
            print(dataset, seed, len(ratios), (ratios > .01).sum(), ratios.max(), flush=True)
            yield dict(dataset=dataset, seed=seed, draw=17, edges=len(bound), lower=bound.mean(),
                       observed=observed.mean(), iid=iid.mean(), cdf_gain=cdf_gain,
                       cells=len(ratios), harm_1pct=(ratios > .01).sum(),
                       harm_10pct=(ratios > .10).sum(), worst=ratios.max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pd.DataFrame(run()).to_csv(args.output, index=False)
