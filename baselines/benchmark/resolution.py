"""Post-hoc sensitivity of the same releases to bin resolution and graph membership."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .matched import archived_sample, original_config
from .scoring import Workload
from tabraking.raking import generate_raking
from tabraking.workflow import _load_split


def compare(dataset, archive):
    config, _ = original_config(dataset, archive)
    schema, train, test, _ = _load_split(config)
    sample, report = generate_raking(train, schema, 5000, seed=17, balanced=True, **config["raking"])
    edges = {frozenset((child, p)) for child, parents in report["parents"].items() for p in parents}
    samples = {"balanced": sample}
    for method in ("tabsyn", "tabularargn"):
        frame, _ = archived_sample(archive, method, dataset, schema, len(train))
        samples[method] = frame.sample(5000, random_state=17) if len(frame) > 5000 else frame
    for bins in (4, 8, 16, 32):
        work = Workload(train, test, schema, bins=bins)
        selected = np.array([frozenset(schema.column_names[i] for i in pair) in edges
                             for pair in work.queries[2]])
        for method, frame in samples.items():
            tv = np.array([np.abs(p - q).sum() / 2 for p, q in zip(
                work.reference[2], work.distributions(frame)[2], strict=True
            )])
            yield dict(dataset=dataset, method=method, bins=bins, pairs=len(tv),
                       edges=selected.sum(), tv2=tv.mean(), edge_tv=tv[selected].mean(),
                       nonedge_tv=tv[~selected].mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("datasets", nargs="+")
    args = parser.parse_args()
    pd.DataFrame(r for d in args.datasets for r in compare(d, args.archive.resolve())).to_csv(
        args.output, index=False
    )
