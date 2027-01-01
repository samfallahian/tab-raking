"""Fit and sample the train-only conditional-tree baseline.

Run from the repository root with ``python -m baselines.conditional_trees.run_conditional_trees``.
Scoring is a separate ``baselines.common.evaluate`` command so model generation and
evaluation remain independently reproducible.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from baselines import BASELINES_ROOT
from baselines.common import postprocess
from baselines.common.datasets import load_dataset
from tabraking.constraints import ConstraintEngine
from tabraking.schema import DatasetSchema
from tabraking.workflow import protect_inputs

from .generator import ConditionalTreeGenerator


def finalize_output(
    generated: pd.DataFrame, schema: DatasetSchema, reference: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, object]]:
    formatted, formatting_report = postprocess.finalize(generated, schema)
    engine = ConstraintEngine(schema)
    before = {name: int(mask.sum()) for name, mask in engine.violation_masks(formatted).items()}
    repaired, _ = postprocess.finalize(formatted, schema, clip_to_bounds=True)
    for rule in schema.constraints:
        parameters = rule.parameters
        if rule.kind == "derived_mapping":
            expected = repaired[parameters["source"]].map(parameters["mapping"])
            mapped = expected.notna()
            repaired.loc[mapped, parameters["target"]] = expected[mapped]
        elif rule.kind == "conditional_missing":
            condition = parameters["if"]
            triggered = repaired[condition["column"]].eq(condition["equals"])
            repaired.loc[triggered, parameters["target"]] = pd.NA
    after = {name: int(mask.sum()) for name, mask in engine.violation_masks(repaired).items()}
    hard_constraints = engine.hard_constraint_names()
    unresolved = {name: count for name, count in after.items() if count and name in hard_constraints}
    finalized, alignment_report = postprocess.finalize(repaired, schema, reference=reference)
    repair_summary = {
        "violations_before_repair": before,
        "violations_after_repair": after,
        "repairs": {name: max(0, count - after[name]) for name, count in before.items()},
        "unresolved_hard_violations": unresolved,
        "is_valid": not unresolved,
    }
    return finalized, {
        "schema_postprocess": {
            "formatting": formatting_report,
            "reference_dtype_alignment": alignment_report,
        },
        "constraint_repair": repair_summary,
    }


def run(
    dataset_name: str,
    *,
    rows: int | None = None,
    seed: int = 17,
    n_estimators: int = 12,
    max_depth: int = 5,
    min_samples_leaf: int = 20,
    bootstrap_fraction: float = 0.8,
    output: Path | None = None,
) -> tuple[Path, Path]:
    dataset = load_dataset(dataset_name)
    output_path = output or BASELINES_ROOT / "output" / "conditional_trees" / f"{dataset.name}.csv"
    output_path = output_path.expanduser()
    run_path = output_path.with_suffix(".run.json")
    data = dataset.config["data"]
    inputs = (dataset.config["_config_path"], data["csv_path"], data["metadata_path"])
    protect_inputs(output_path, inputs)
    protect_inputs(run_path, (*inputs, output_path))

    train = dataset.train_frame()
    generator = ConditionalTreeGenerator(
        dataset.schema,
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        bootstrap_fraction=bootstrap_fraction,
        random_state=seed,
    ).fit(train)

    row_count = dataset.rows if rows is None else rows
    generated = generator.sample(row_count, seed=seed)
    finalized, reports = finalize_output(generated, dataset.schema, reference=train)

    postprocess.write_csv(finalized, output_path)
    run_payload = {
        "dataset": dataset.name,
        "training_rows": len(train),
        "generated_rows": row_count,
        "seed": seed,
        "reference_split_seed": dataset.seed,
        "parameters": generator.parameters(),
        "postprocess": reports["schema_postprocess"],
        "constraint_repair": reports["constraint_repair"],
        "training_reference": "configured train split only",
    }
    run_path.parent.mkdir(parents=True, exist_ok=True)
    run_path.write_text(json.dumps(run_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[conditional_trees] {dataset.name}: generated {row_count:,} rows from "
        f"{len(train):,} training rows -> {output_path}"
    )
    print(f"[conditional_trees] train-derived order: {', '.join(generator.column_order)}")
    return output_path, run_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Dataset registry name")
    parser.add_argument("--rows", type=int, help="Generated rows; defaults to the benchmark count")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--estimators", type=int, default=12)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--min-samples-leaf", type=int, default=20)
    parser.add_argument("--bootstrap-fraction", type=float, default=0.8)
    parser.add_argument("--output", type=Path, help="Generated CSV path")
    arguments = parser.parse_args()
    run(
        arguments.dataset,
        rows=arguments.rows,
        seed=arguments.seed,
        n_estimators=arguments.estimators,
        max_depth=arguments.max_depth,
        min_samples_leaf=arguments.min_samples_leaf,
        bootstrap_fraction=arguments.bootstrap_fraction,
        output=arguments.output,
    )


if __name__ == "__main__":
    main()
