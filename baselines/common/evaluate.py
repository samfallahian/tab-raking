"""Score a baseline's synthetic CSV with the *same* evaluator TabJEPA-Flow uses.

This deliberately calls `tabjepa.evaluation.evaluate_data` rather than reimplementing
anything, and defaults `--real` to the same `artifacts/<dataset>/holdout.csv` that
`scripts/run_benchmarks.sh` passes. Same reference rows, same metric code, same seed
-- so a number here is directly comparable to a number in a TabJEPA run summary.

    python -m baselines.common.evaluate \
        --dataset bank_marketing \
        --generated baselines/output/ctgan/bank_marketing.csv \
        --output    baselines/output/ctgan/bank_marketing.eval.json

It also reports association retention over the pairs with real association above 0.2,
which is the metric this project treats as the headline for joint structure -- the
whole-matrix `association_fidelity` averages over a mostly-empty matrix and hides
exactly the failures that matter.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ._paths import ensure_tabjepa_importable

ensure_tabjepa_importable()

from .datasets import REPO_ROOT, load_dataset, verify_against_holdout  # noqa: E402,F401

from tabjepa.association import (  # noqa: E402
    association_matrix,
    mean_absolute_error,
    retention,
    structured_pairs,
)
from tabjepa.data.metadata import CsvOptions  # noqa: E402
from tabjepa.evaluation import evaluate_data  # noqa: E402


def read_csv(path: Path, options: CsvOptions) -> pd.DataFrame:
    """Mirror `tabjepa.evaluate._read_csv` so both sides parse identically."""
    return pd.read_csv(
        path,
        sep=options.delimiter,
        encoding=options.encoding,
        header=0 if options.header else None,
        quotechar=options.quotechar,
        escapechar=options.escapechar,
        comment=options.comment,
        skiprows=options.skiprows,
        skipinitialspace=options.skipinitialspace,
        na_values=list(options.null_values),
        keep_default_na=options.keep_default_na,
        decimal=options.decimal,
        thousands=options.thousands,
        on_bad_lines="error",
    )


def association_report(
    real: pd.DataFrame, generated: pd.DataFrame, schema, threshold: float
) -> dict:
    real_matrix = association_matrix(real, schema)
    candidate_matrix = association_matrix(generated, schema)
    pairs = structured_pairs(real_matrix, threshold)
    if not len(pairs):
        return {
            "threshold": threshold,
            "pairs": 0,
            "retention": None,
            "assoc_error": None,
            "note": (
                "no column pair has a real association above the threshold, so "
                "retention is undefined for this dataset"
            ),
        }
    names = schema.column_names
    weakest = sorted(
        pairs, key=lambda p: min(candidate_matrix[p], real_matrix[p]) / real_matrix[p]
    )[:8]
    return {
        "threshold": threshold,
        "pairs": int(len(pairs)),
        "retention": float(retention(real_matrix, candidate_matrix, pairs)),
        "assoc_error": float(mean_absolute_error(real_matrix, candidate_matrix, pairs)),
        "weakest_pairs": [
            {
                "columns": [names[i], names[j]],
                "real": float(real_matrix[i, j]),
                "synthetic": float(candidate_matrix[i, j]),
                "kept": float(
                    min(candidate_matrix[i, j], real_matrix[i, j]) / real_matrix[i, j]
                ),
            }
            for i, j in weakest
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Registry name, e.g. bank_marketing")
    parser.add_argument("--generated", required=True, help="Baseline synthetic CSV")
    parser.add_argument(
        "--real",
        help="Reference CSV; defaults to the dataset's artifacts/<name>/holdout.csv",
    )
    parser.add_argument("--output", help="Evaluation JSON path")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-detection-rows", type=int, default=20_000)
    parser.add_argument("--association-threshold", type=float, default=0.2)
    parser.add_argument(
        "--target",
        help="Utility target column; defaults to the metadata's `role: target` column",
    )
    arguments = parser.parse_args()

    dataset = load_dataset(arguments.dataset)
    real_path = Path(arguments.real) if arguments.real else dataset.holdout_path
    if not real_path.is_file():
        raise SystemExit(
            f"Reference not found: {real_path}\n"
            "It is written by `tabjepa-train --config "
            f"{dataset.config_path.relative_to(REPO_ROOT)}`. Baselines must be scored "
            "against the same held-out rows as TabJEPA-Flow, so train it first."
        )

    options = dataset.metadata.csv
    real = read_csv(real_path, options)
    generated = read_csv(Path(arguments.generated), options)

    report = evaluate_data(
        real,
        generated,
        dataset.schema,
        target=arguments.target,
        seed=arguments.seed,
        max_detection_rows=arguments.max_detection_rows,
    )
    payload = report.to_dict()
    payload["associations_over_threshold"] = association_report(
        real, generated, dataset.schema, arguments.association_threshold
    )
    payload["reference"] = {
        "real_csv": str(real_path),
        "generated_csv": str(arguments.generated),
        "dataset": dataset.name,
        "seed": arguments.seed,
    }

    output = Path(arguments.output) if arguments.output else Path(arguments.generated).with_suffix(
        ".eval.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    aggregate = payload.get("aggregate") or {}
    utility = payload.get("utility") or {}
    detection = payload.get("detection") or {}
    over = payload["associations_over_threshold"]

    def fmt(value):
        return f"{value:.4f}" if isinstance(value, (int, float)) else "n/a"

    print(
        f"dataset={dataset.name} real_rows={len(real):,} candidate_rows={len(generated):,} "
        f"overall={fmt(aggregate.get('overall_quality'))} "
        f"univariate={fmt(aggregate.get('univariate_fidelity'))} "
        f"associations={fmt(aggregate.get('association_fidelity'))} "
        f"roc_auc={fmt(detection.get('roc_auc'))} "
        f"utility={fmt(utility.get('relative_score'))} "
        f"constraints={fmt(aggregate.get('constraint_validity'))} "
        f"retention={fmt(over.get('retention'))} over {over.get('pairs')} pairs"
    )
    print(f"output={output}")


if __name__ == "__main__":
    main()
