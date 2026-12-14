"""Console commands for generating and evaluating CSVs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from tabraking.data.csv_loader import load_csv_dataset
from tabraking.data.metadata import load_metadata
from tabraking.evaluation import evaluate_data
from tabraking.workflow import (
    generate_csv,
    protect_inputs,
    read_candidate,
    verified_evaluation_inputs,
)


def generate_main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic rows with tabular raking.")
    parser.add_argument("--config", type=Path, required=True, help="Dataset recipe YAML")
    parser.add_argument("--output", type=Path, required=True, help="Destination CSV")
    parser.add_argument("--rows", type=int, default=5_000, help="Number of rows (default: 5000)")
    parser.add_argument("--seed", type=int, default=17, help="Sampling seed (default: 17)")
    args = parser.parse_args()
    if args.rows < 1 or args.seed < 0:
        parser.error("--rows must be positive and --seed must be nonnegative")

    try:
        report = generate_csv(args.config, args.output, args.rows, args.seed)
    except (OSError, ValueError, TypeError, RuntimeError, yaml.YAMLError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    print(f"Generated {report['rows']:,} rows for {report['dataset']} in {args.output}")
    print(f"Run manifest: {args.output.with_suffix('.run.json')}")


def evaluate_main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a synthetic CSV against real data.")
    parser.add_argument("--generated", type=Path, required=True, help="Synthetic CSV")
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--config", type=Path, help="Override the recipe path from the manifest")
    reference.add_argument("--real", type=Path, help="Explicit reference CSV (requires --metadata)")
    parser.add_argument("--metadata", type=Path, help="Metadata YAML for the explicit reference")
    parser.add_argument("--output", type=Path, required=True, help="Destination JSON report")
    parser.add_argument("--target", help="Utility target (defaults to the schema target)")
    parser.add_argument("--seed", type=int, default=17, help="Evaluation seed (default: 17)")
    parser.add_argument("--max-detection-rows", type=int, default=20_000)
    parser.add_argument("--detection-repeats", type=int, default=1)
    args = parser.parse_args()
    if (args.real is None) != (args.metadata is None):
        parser.error("--real and --metadata must be supplied together")
    if args.seed < 0 or args.max_detection_rows < 4 or args.detection_repeats < 1:
        parser.error(
            "--seed must be nonnegative, --max-detection-rows at least 4, "
            "and --detection-repeats at least 1"
        )

    output = args.output.expanduser()
    try:
        if args.real is None:
            schema, real, candidate, run = verified_evaluation_inputs(
                args.generated, args.config, output=output
            )
            reference_name = f"{schema.name} verified holdout"
        else:
            protect_inputs(output, (
                args.real, args.metadata, args.generated, args.generated.with_suffix(".run.json")
            ))
            metadata = load_metadata(args.metadata)
            schema = metadata.schema
            real = load_csv_dataset(args.real, metadata)
            candidate = read_candidate(args.generated, schema)
            reference_name = str(args.real)
            run = None

        report = evaluate_data(
            real, candidate, schema, target=args.target, seed=args.seed,
            max_detection_rows=args.max_detection_rows, detection_repeats=args.detection_repeats,
        )
        payload = report.to_dict()
        payload["overview"]["reference"] = reference_name
        if run is not None:
            payload["generation"] = run
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError, TypeError, yaml.YAMLError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    print(f"Evaluated {len(candidate):,} synthetic rows against {len(real):,} rows ({reference_name})")
    print(f"Overall quality: {report.aggregate['overall_quality']:.4f}")
    print(f"Constraint validity: {report.aggregate['constraint_validity']:.4f}")
    print(f"Evaluation report: {output}")
