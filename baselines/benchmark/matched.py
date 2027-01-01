"""Rescore archived generators at equal effective sample counts on the original split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import pandas as pd
import yaml

from tabraking.constraints import ConstraintEngine
from tabraking.evaluation import evaluate_data
from tabraking.raking import generate_raking
from tabraking.workflow import _load_split, _sha256, load_config, read_candidate

from .scoring import Workload, utility


METHODS = ("ctgan", "tabsyn", "tabularargn", "conditional_trees")


def archived_file(archive, method, dataset, fit_rows, tree_dir=None):
    root = archive / "baselines" / "output" / method
    path = root / f"{dataset}.csv"
    if method == "conditional_trees" and not path.exists() and tree_dir is not None:
        path = tree_dir / path.name
    run = path.with_suffix(".prep.json" if method == "tabsyn" else ".run.json")
    if not path.exists() and not (method == "tabularargn" and run.exists()):
        print(f"No archived sample: {method}/{dataset}.csv", flush=True)
        return None
    provenance = json.loads(run.read_text())
    fit_count = provenance.get("train_rows", provenance.get("training_rows", provenance.get("rows")))
    if fit_count != fit_rows:
        raise ValueError(f"{method}/{dataset}: expected {fit_rows} fitting rows, got {fit_count}")
    if method != "conditional_trees" and (provenance["dataset"], provenance["seed"]) != (dataset, 17):
        raise ValueError(f"Incorrect {method} manifest for {dataset}")
    if method == "conditional_trees":
        if (provenance["dataset"], provenance["reference_split_seed"], provenance["seed"]) != (
            dataset, 17, 17
        ):
            raise ValueError(f"Incorrect tree baseline provenance for {dataset}")
    size = None if method == "conditional_trees" else provenance.get("generated_rows")
    if not path.exists():
        # The SDK retained a completed export even when the outer CSV was not written.
        exports = root / "mostlyai_home" / "synthetic-datasets"
        matches = []
        for meta in exports.glob("*/synthetic-dataset.json"):
            info = json.loads(meta.read_text())
            if (info["generatorId"] == provenance["generator_id"]
                    and info["generationStatus"] == "DONE" and info["randomState"] == 17):
                matches.append((meta.parent / "ZIP" / "synthetic-csv-data.zip",
                                info["tables"][0]["configuration"]["sampleSize"]))
        if len(matches) != 1:
            raise ValueError(f"{dataset}: expected one completed seed-17 export, got {len(matches)}")
        path, size = matches[0]
    return path, size


def archived_sample(archive, method, dataset, schema, fit_rows, tree_dir=None):
    source = archived_file(archive, method, dataset, fit_rows, tree_dir)
    if source is None:
        return None
    path, size = source
    frame = read_candidate(path, schema)
    if len(frame) < 5000 or (size is not None and (
        len(frame) != size or list(frame) != schema.column_names
    )):
        raise ValueError(f"Invalid archive dimensions for {method}/{dataset}: {frame.shape}")
    return frame, _sha256(path)


def original_config(dataset, archive):
    path = Path("configs") / f"{dataset}.yaml"
    old = yaml.safe_load((archive / path).read_text())
    old_data = old["data"]
    if "reserve_fraction" in old_data:
        # Local recipes resolve paths relative to the YAML, unlike the original archive.
        local = load_config(archive / path)
        if not path.exists() or (archive / path).resolve() == path.resolve():
            return local, None
        return load_config(path), local
    split = {
        "seed": old["seed"],
        "data": {
            "csv_path": archive / old_data["csv_path"],
            "metadata_path": archive / old_data["metadata_path"],
            "test_fraction": old_data["test_fraction"],
            "reserve_fraction": old_data["validation_fraction"],
            "max_train_rows": old_data.get("max_train_rows"),
            "max_test_rows": old_data.get("max_test_rows"),
        },
        "raking": {},
    }
    if not path.exists():
        return split, None
    local = load_config(path)
    if not local["data"]["csv_path"].is_file():
        # A standalone study supplement can use an archive containing the source CSVs.
        return split, None
    return local, split


def score(sample, work, schema, test):
    evaluation = evaluate_data(test, sample, schema, max_detection_rows=4000)
    metric, value = utility(sample, test, schema)
    engine = ConstraintEngine(schema)
    masks = engine.violation_masks(sample)
    valid = ~engine.hard_violation_rows(masks, len(sample))
    results = {
        "retention": evaluation.associations["retention"],
        "pair_mae": evaluation.associations["structured_pair_mae"],
        "boosted_auc": evaluation.detection["roc_auc_boosted"],
        "linear_auc": evaluation.detection["roc_auc"],
        "hard_validity": valid.mean(),
        "utility_metric": metric, "utility": value,
        **work.measure(sample),
    }
    if schema.name == "creditcard_fraud":
        results["fraud_count"] = int(sample["Class"].astype(str).eq("1").sum())
    return results


def compare(dataset, archive, output, tree_dir=None):
    config, legacy_config = original_config(dataset, archive)
    schema, train, test, manifest = _load_split(config)
    if legacy_config is not None:
        legacy_schema, legacy_train, legacy_test, legacy_manifest = _load_split(legacy_config)
        assert legacy_manifest["source_sha256"] == manifest["source_sha256"]
        assert legacy_manifest["train_indices_sha256"] == manifest["train_indices_sha256"]
        assert legacy_manifest["test_indices_sha256"] == manifest["test_indices_sha256"]
        assert schema.column_names == legacy_schema.column_names
        pd.testing.assert_frame_equal(train, legacy_train, check_dtype=False)
        pd.testing.assert_frame_equal(test, legacy_test, check_dtype=False)
    work = Workload(train, test, schema)
    utility_kind, utility_ref = utility(train, test, schema)
    candidates = {}
    runs = {}
    for name, balanced in (("raking", False), ("balanced", True)):
        start = perf_counter()
        sample, generation = generate_raking(
            train, schema, 5000, seed=17, balanced=balanced, **config["raking"]
        )
        runs[name] = (perf_counter() - start, generation)
        candidates[name] = (sample, None, None)
    # This is a reference distribution for finite-row estimation error, not a generator.
    if len(train) >= 5000:
        candidates["fit_reference"] = (train.sample(5000, random_state=17), None, None)
    for method in METHODS:
        source = archived_sample(archive, method, dataset, schema, len(train), tree_dir)
        if source is None:
            continue
        archived, sha = source
        sample = archived.sample(5000, random_state=17) if len(archived) > 5000 else archived
        candidates[method] = (sample, len(archived), sha)
    results = []
    for method, (sample, original_count, sha) in candidates.items():
        metrics = score(sample, work, schema, test)
        result = dict(
            dataset=dataset, method=method, fit_rows=len(train), test_rows=len(test),
            sample_rows=len(sample), original_count=original_count, archive_sha256=sha,
            train_indices_sha256=manifest["train_indices_sha256"],
            test_indices_sha256=manifest["test_indices_sha256"],
            real_fit_utility=utility_ref, **metrics,
        )
        assert result["utility_metric"] == utility_kind
        if method in runs:
            time, generation = runs[method]
            result.update(wall_seconds=time, proposals=generation["drawn"],
                          hard_invalid_proposals=generation["drawn_hard_violations"],
                          exact_match_proposals=generation["drawn_exact_matches"],
                          singleton_profile_proposals=generation["drawn_singleton_profiles"])
        results.append(result)
        print(json.dumps(result), flush=True)
    pd.DataFrame(results).to_csv(output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tree-dir", type=Path, help="Additional original-runner tree exports")
    args = parser.parse_args()
    compare(args.dataset, args.archive.resolve(), args.output, args.tree_dir)
