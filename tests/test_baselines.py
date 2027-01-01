from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from baselines.common import datasets, evaluate
from baselines.conditional_trees.run_conditional_trees import finalize_output
from tabraking.schema import DatasetSchema, FeatureKind, FeatureSpec


def test_baseline_uses_recipe_holdout(tmp_path, monkeypatch):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    (config_dir / "adult.yaml").write_text(
        """seed: 42
data:
  csv_path: ../source.csv
  metadata_path: ../metadata.yaml
  test_fraction: 0.25
  reserve_fraction: 0.125
  max_train_rows: 24
""",
        encoding="utf-8",
    )
    (tmp_path / "metadata.yaml").write_text(
        """metadata_version: 1
dataset: {name: test}
columns:
  - {name: amount, type: continuous}
  - {name: group, type: categorical}
""",
        encoding="utf-8",
    )
    frame = pd.DataFrame({"amount": np.arange(64), "group": ["a", "b"] * 32})
    frame.to_csv(tmp_path / "source.csv", index=False)
    monkeypatch.setattr(datasets, "REPO_ROOT", tmp_path)

    dataset = datasets.load_dataset("adult")
    train, holdout = dataset.splits()
    permutation = np.random.default_rng(42).permutation(len(frame))
    assert train.amount.tolist() == permutation[24:48].tolist()
    assert holdout.amount.tolist() == permutation[:16].tolist()

    generated = tmp_path / "synthetic.csv"
    train.to_csv(generated, index=False)
    monkeypatch.setattr(sys, "argv", ["evaluate", "--dataset", "adult", "--generated", str(generated)])
    evaluate.main()
    report = json.loads(generated.with_suffix(".eval.json").read_text())
    assert report["overview"]["real_rows"] == 16
    assert report["reference"]["split_seed"] == 42


def test_tree_output_formats_date_samples_before_validation():
    schema = DatasetSchema("dates", (FeatureSpec("day", FeatureKind.DATE, nullable=True),))
    generated = pd.DataFrame({"day": [0.0, np.nan, 1.0]})
    reference = pd.DataFrame({"day": ["1970-01-01", None, "1970-01-02"]})
    output, report = finalize_output(generated, schema, reference)
    assert output.day.dropna().tolist() == ["1970-01-01", "1970-01-02"]
    assert output.day.isna().tolist() == [False, True, False]
    assert report["constraint_repair"]["is_valid"]
