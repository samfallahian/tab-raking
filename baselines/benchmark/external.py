"""Verify archived neural exports or prepare and score an external seed-17 release."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import BENCHMARK, NAMES, RESULTS, ROOT
from .matched import archived_file
from .scoring import Workload
from tabraking.workflow import _load_split, _sha256, load_config, read_candidate

NEURAL = ("ctgan", "tabsyn", "tabularargn")
METRICS = ("tv1", "tv2", "tv3")


def records(dataset):
    frame = pd.read_csv(RESULTS / f"matched-{dataset}.csv")
    if not frame.dataset.eq(dataset).all():
        raise ValueError(f"Unexpected dataset in matched-{dataset}.csv")
    return frame.set_index("method", verify_integrity=True)


def split(dataset, data_dir=None):
    config = load_config(ROOT / "configs" / f"{dataset}.yaml")
    data = config["data"]
    if data_dir:
        data["csv_path"] = data_dir / data["csv_path"].name
    schema, train, test, manifest = _load_split(config)
    hashes = {Path(name).name: digest for digest, name in
              (line.split() for line in (BENCHMARK / "sources.sha256").read_text().splitlines())}
    reference = records(dataset).loc["balanced"]
    if manifest["source_sha256"] != hashes[data["csv_path"].name]:
        raise ValueError(f"{dataset}: source CSV differs from the benchmark variant")
    for key in ("train_indices_sha256", "test_indices_sha256"):
        if manifest[key] != reference[key]:
            raise ValueError(f"{dataset}: mismatched {key}")
    return schema, train, test, manifest


def verify(dataset, archive, rescore=False, data_dir=None):
    expected = records(dataset)
    if rescore:
        schema, train, test, _ = split(dataset, data_dir)
        workload = Workload(train, test, schema)
    for method in NEURAL:
        row = expected.loc[method]
        file = archived_file(archive, method, dataset, row.fit_rows)
        if file is None:
            raise FileNotFoundError(f"Missing {method}/{dataset} export")
        path, size = file
        if size != row.original_count or _sha256(path) != row.archive_sha256:
            raise ValueError(f"{method}/{dataset}: export size or SHA-256 mismatch")
        if rescore:
            release = read_candidate(path, schema)
            if len(release) != size or list(release.columns) != schema.column_names:
                raise ValueError(f"Wrong dimensions or columns in {path}")
            sample = release.sample(5000, random_state=17) if size > 5000 else release
            metrics = workload.measure(sample)
            for metric in METRICS:
                np.testing.assert_allclose(metrics[metric], row[metric], atol=1e-12, rtol=0,
                                           err_msg=f"{method}/{dataset}: {metric}")
    print(f"{dataset}: 3 exports verified" + (", all TV scores matched" if rescore else ""))


def prepare(dataset, folder, data_dir=None):
    schema, train, _, manifest = split(dataset, data_dir)
    folder.mkdir(exist_ok=False, parents=True)
    path = folder / "fit.csv"
    train.to_csv(path, index=False)
    settings = dict(dataset=dataset, rows=5000, seed=17, fit_rows=len(train),
                    fit_csv_sha256=_sha256(path), source_sha256=manifest["source_sha256"],
                    train_indices_sha256=manifest["train_indices_sha256"],
                    columns={f.name: f.kind.value for f in schema.features})
    (folder / "protocol.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Wrote {len(train)} fitting rows to {path}. Keep the fitting data local.")


def score(dataset, candidate, data_dir=None):
    schema, train, test, manifest = split(dataset, data_dir)
    frame = read_candidate(candidate, schema)
    if len(frame) != 5000 or set(frame.columns) != set(schema.column_names):
        raise ValueError("Expected 5,000 rows with exactly the modeled column names")
    result = Workload(train, test, schema).measure(frame[schema.column_names])
    print(json.dumps(dict(dataset=dataset, sample_rows=len(frame), sample_sha256=_sha256(candidate),
                          test_indices_sha256=manifest["test_indices_sha256"], **result), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("verify", help="check saved outputs, optionally recompute TV")
    check.add_argument("--archive", type=Path, default=ROOT, help="root containing baselines/output")
    check.add_argument("--rescore", action="store_true", help="requires the original data")
    check.add_argument("--datasets", nargs="+", choices=list(NAMES), default=list(NAMES))
    export = commands.add_parser("prepare", help="write only the training rows to a new directory")
    export.add_argument("folder", type=Path)
    evaluate = commands.add_parser("score", help="score a new synthetic release against the holdout")
    evaluate.add_argument("candidate", type=Path)
    for command in (export, evaluate):
        command.add_argument("--dataset", required=True, choices=list(NAMES))
    for command in (check, export, evaluate):
        command.add_argument("--data-dir", type=Path, help="optional directory for source CSVs")
    args = parser.parse_args()
    if args.command == "verify":
        for dataset in args.datasets:
            verify(dataset, args.archive, args.rescore, args.data_dir)
    elif args.command == "prepare":
        prepare(args.dataset, args.folder, args.data_dir)
    else:
        score(args.dataset, args.candidate, args.data_dir)


if __name__ == "__main__":
    main()
