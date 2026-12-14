"""Exercise the CLI contract and verify holdout provenance."""

import json

import numpy as np
import pytest
import yaml

from tabraking.cli import evaluate_main, generate_main
from tabraking.workflow import verified_evaluation_inputs


def test_verified_and_external_evaluation(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    config = tmp_path / "configs" / "stations.yaml"
    metadata = tmp_path / "stations.metadata.yaml"
    metadata.write_text(
        """metadata_version: 1
dataset: {name: stations}
csv: {delimiter: '|', header: false}
columns:
  - {name: id, role: identifier}
  - {name: city, type: categorical}
  - {name: flow, type: continuous}
"""
    )
    source = tmp_path / "stations.csv"
    source.write_text("".join(f"{i}|zone-{i % 4}|{i + 0.25}\n" for i in range(500)))
    settings = {
        "seed": 11,
        "data": {
            "csv_path": f"../{source.name}",
            "metadata_path": f"../{metadata.name}",
            "reserve_fraction": 0.2,
            "test_fraction": 0.1,
            "max_train_rows": 300,
            "max_test_rows": 40,
        },
        "raking": {"bins": 8},
    }
    config.write_text(yaml.safe_dump(settings))
    generated = tmp_path / "out" / "sample.csv"
    output = tmp_path / "report.json"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        [
            "tabraking-generate", "--config", str(config), "--output", str(generated),
            "--rows", "111", "--seed", "9",
        ],
    )
    generate_main()

    schema, real, synthetic, run = verified_evaluation_inputs(generated)
    assert list(synthetic) == schema.column_names == ["city", "flow"]
    assert (run["training_rows"], run["test_rows"], run["bins"]) == (300, 40, 8)
    assert (run["seed"], run["split_seed"]) == (9, 11)
    order = np.random.default_rng(11).permutation(500)
    np.testing.assert_array_equal(real.flow, order[:40] + 0.25)
    assert synthetic.flow.between(order[150:450].min() + 0.25, order[150:450].max() + 0.25).all()

    evaluate = [
        "tabraking-evaluate", "--generated", str(generated), "--output", str(output),
    ]
    monkeypatch.setattr("sys.argv", evaluate)
    evaluate_main()
    report = json.loads(output.read_text())
    assert report["generation"] == run
    assert report["overview"]["real_rows"] == 40
    assert report["overview"]["candidate_rows"] == 111
    assert report["aggregate"]["constraint_validity"] == 1.0

    reference = tmp_path / "holdout.csv"
    reference.write_text("".join(f"{i}|zone-{i % 4}|{i + 0.25}\n" for i in order[:40]))
    monkeypatch.setattr("sys.argv", evaluate + ["--real", str(reference), "--metadata", str(metadata)])
    evaluate_main()
    external = json.loads(output.read_text())
    assert "generation" not in external
    assert external["aggregate"] == report["aggregate"]

    moved = config.rename(config.with_name("moved.yaml"))
    with pytest.raises(ValueError, match="Supply --config"):
        verified_evaluation_inputs(generated)
    assert verified_evaluation_inputs(generated, moved)[-1] == run

    moved.write_text(yaml.safe_dump({**settings, "seed": 42}))
    with pytest.raises(ValueError, match="split_seed"):
        verified_evaluation_inputs(generated, moved)
    moved.write_text(yaml.safe_dump(settings))
    original = generated.read_bytes()
    generated.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="generated_sha256"):
        verified_evaluation_inputs(generated, moved)
    generated.write_bytes(original)
    source.write_text(source.read_text() + "\n")
    with pytest.raises(ValueError, match="source_sha256"):
        verified_evaluation_inputs(generated, moved)
