"""Score a baseline CSV against the holdout defined by its Tab Raking recipe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from tabraking.association import (
    association_matrix,
    mean_absolute_error,
    retention,
    structured_pairs,
)
from tabraking.evaluation import evaluate_data
from tabraking.workflow import protect_inputs, read_candidate

from .datasets import load_dataset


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
        help="Reference CSV; defaults to the holdout reconstructed from the recipe",
    )
    parser.add_argument("--output", help="Evaluation JSON path")
    parser.add_argument("--seed", type=int, help="Evaluation seed; defaults to the recipe seed")
    parser.add_argument("--max-detection-rows", type=int, default=20_000)
    parser.add_argument("--association-threshold", type=float, default=0.2)
    parser.add_argument(
        "--target",
        help="Utility target column; defaults to the metadata's `role: target` column",
    )
    arguments = parser.parse_args()

    dataset = load_dataset(arguments.dataset)
    seed = dataset.seed if arguments.seed is None else arguments.seed
    real_path = Path(arguments.real).expanduser() if arguments.real else None
    generated_path = Path(arguments.generated).expanduser()
    output = Path(arguments.output).expanduser() if arguments.output else generated_path.with_suffix(
        ".eval.json"
    )
    data = dataset.config["data"]
    inputs = [generated_path, dataset.config["_config_path"], data["csv_path"], data["metadata_path"]]
    if real_path is None:
        _, real = dataset.splits()
    else:
        inputs.append(real_path)
        real = read_candidate(real_path, dataset.schema)
    protect_inputs(output, inputs)
    generated = read_candidate(generated_path, dataset.schema)

    report = evaluate_data(
        real,
        generated,
        dataset.schema,
        target=arguments.target,
        seed=seed,
        max_detection_rows=arguments.max_detection_rows,
    )
    payload = report.to_dict()
    payload["associations_over_threshold"] = association_report(
        real, generated, dataset.schema, arguments.association_threshold
    )
    payload["reference"] = {
        "real_csv": str(real_path) if real_path is not None else None,
        "generated_csv": str(arguments.generated),
        "dataset": dataset.name,
        "seed": seed,
    }
    if real_path is None:
        payload["reference"].update(
            config=str(dataset.config["_config_path"]),
            source_csv=str(data["csv_path"]),
            split_seed=dataset.seed,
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
