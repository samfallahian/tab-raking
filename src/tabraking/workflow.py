"""Generate CSVs and verify their held-out references before evaluation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from tabraking.config import load_config
from tabraking.data.csv_loader import load_csv_dataset
from tabraking.data.dates import date_csv_dtypes
from tabraking.data.metadata import load_metadata
from tabraking.data.splits import split_indices
from tabraking.raking import generate_raking
from tabraking.schema import DatasetSchema


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_split(config: dict) -> tuple[DatasetSchema, pd.DataFrame, pd.DataFrame, dict]:
    data = config["data"]
    metadata = load_metadata(data["metadata_path"])
    frame = load_csv_dataset(data["csv_path"], metadata)
    seed = config.get("seed", 17)
    if type(seed) is not int or seed < 0:
        raise ValueError("The split seed must be a nonnegative integer")
    train, test = split_indices(len(frame), data, seed)
    provenance = {
        "split_seed": seed,
        "source_sha256": _sha256(data["csv_path"]),
        "metadata_sha256": _sha256(metadata.source_path),
        "train_indices_sha256": hashlib.sha256(train.astype("<i8").tobytes()).hexdigest(),
        "test_indices_sha256": hashlib.sha256(test.astype("<i8").tobytes()).hexdigest(),
        "test_rows": len(test),
    }
    return metadata.schema, frame.iloc[train], frame.iloc[test].reset_index(drop=True), provenance


def _config_inputs(config: dict) -> tuple[Path, Path, Path]:
    data = config["data"]
    return config["_config_path"], data["csv_path"], data["metadata_path"]


def protect_inputs(output: Path, inputs: Iterable[Path]) -> None:
    if any(output.resolve() == path.resolve() for path in inputs):
        raise ValueError(f"Output would overwrite an input file: {output}")


def generate_csv(config_path: str | Path, output: Path, rows: int, seed: int) -> dict:
    config = load_config(config_path)
    output = output.expanduser().absolute()
    manifest = output.with_suffix(".run.json")
    protect_inputs(output, _config_inputs(config))
    protect_inputs(manifest, (*_config_inputs(config), output))

    schema, train, _, provenance = _load_split(config)
    frame, report = generate_raking(train, schema, rows, seed=seed, **config["raking"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged_csv = Path(directory) / output.name
        staged_manifest = Path(directory) / manifest.name
        frame.to_csv(staged_csv, index=False)
        report.update(
            provenance, config=str(config["_config_path"]), generated_sha256=_sha256(staged_csv)
        )
        staged_manifest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staged_csv.replace(output)
        staged_manifest.replace(manifest)
    return report


def read_candidate(path: Path, schema: DatasetSchema) -> pd.DataFrame:
    """Read headered, comma-delimited synthetic output with blank cells as nulls."""
    return pd.read_csv(
        path.expanduser(),
        dtype=date_csv_dtypes(schema),
        keep_default_na=False,
        na_values=[""],
        float_precision="round_trip",
    )


def verified_evaluation_inputs(
    generated: Path, config_path: str | Path | None = None, *, output: Path | None = None,
) -> tuple[DatasetSchema, pd.DataFrame, pd.DataFrame, dict]:
    """Verify sample and input fingerprints and reconstruct the original holdout."""
    path = generated.expanduser().absolute()
    manifest = path.with_suffix(".run.json")
    if not manifest.is_file():
        raise ValueError(f"Missing {manifest}. Generate with tabraking-generate or supply --real.")
    report = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.get("method") != "raking":
        raise ValueError(f"{manifest} is not a raking manifest. Use --real and --metadata.")
    if report.get("generated_sha256") != _sha256(path):
        raise ValueError(f"generated_sha256 differs from {manifest}. Check the CSV and manifest.")
    if config_path is None:
        recorded = report.get("config")
        if not isinstance(recorded, str) or not Path(recorded).is_file():
            raise ValueError(f"Cannot locate the config from {manifest}. Supply --config explicitly.")
        config_path = recorded
    config = load_config(config_path)
    if output is not None:
        protect_inputs(output, (path, manifest, *_config_inputs(config)))
    schema, _, real, provenance = _load_split(config)
    for key, value in provenance.items():
        if report.get(key) != value:
            raise ValueError(f"{key} differs from {manifest}. Regenerate with the same inputs.")
    return schema, real, read_candidate(path, schema), report
