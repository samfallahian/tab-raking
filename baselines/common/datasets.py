"""The dataset registry and the exact train/validation/test split TabJEPA-Flow uses.

Every baseline must see the same rows as TabJEPA-Flow did, or nothing downstream is
comparable. Two ways to achieve that were available: read the split back out of a
trained checkpoint, or recompute it. Recomputing wins -- it removes the ordering
dependency (you can prepare baseline inputs before TabJEPA has ever been run) and it
cannot go stale. It is safe because the split is a pure function of the row count,
the two fractions and the seed: ``np.random.default_rng(seed).permutation(rows)``.

``split_indices`` below is a line-for-line reimplementation of
``tabjepa.train._split_indices`` (src/tabjepa/train.py:38). ``verify_against_holdout``
proves the reimplementation is right by comparing the recomputed test split with the
``holdout.csv`` an actual training run wrote, and every runner calls it when that file
is present. If TabJEPA's splitting ever changes, that check fails loudly instead of
silently producing an unfair comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# The baselines import the project's own metadata loader so that the frame they train
# on is byte-for-byte the frame TabJEPA trains on -- same null tokens, same numeric
# coercion, same column set and order. Reimplementing that would be the single easiest
# way to make the comparison quietly unfair.
from ._paths import BASELINES_ROOT, REPO_ROOT, ensure_tabjepa_importable  # noqa: F401

ensure_tabjepa_importable()

from tabjepa.data.csv_loader import load_csv_dataset  # noqa: E402
from tabjepa.data.metadata import DatasetMetadata, load_metadata  # noqa: E402
from tabjepa.schema import DatasetSchema  # noqa: E402

# name -> the TabJEPA config it mirrors, and how many rows to generate.
#
# Row counts match scripts/run_benchmarks.sh exactly. 20,000 is the project's
# established figure (it puts association-retention sampling noise at 95% +/-1.1%);
# Credit Card Fraud gets 50,000 because at a 0.172% positive rate a 20,000-row sample
# holds only ~34 frauds. Changing these here without changing them there makes the
# baseline and TabJEPA numbers incomparable.
DATASETS: dict[str, dict[str, object]] = {
    "adult": {"config": "configs/adult.yaml", "rows": 20_000},
    "california_housing": {"config": "configs/california_housing.yaml", "rows": 20_000},
    "bank_marketing": {"config": "configs/bank_marketing.yaml", "rows": 20_000},
    "heart_disease": {"config": "configs/heart_disease.yaml", "rows": 20_000},
    "online_shoppers": {"config": "configs/online_shoppers.yaml", "rows": 20_000},
    "magic_gamma": {"config": "configs/magic_gamma.yaml", "rows": 20_000},
    "creditcard_fraud": {"config": "configs/creditcard_fraud.yaml", "rows": 50_000},
}


@dataclass(frozen=True)
class Dataset:
    """Everything a baseline needs about one dataset, resolved from its TabJEPA config."""

    name: str
    config_path: Path
    csv_path: Path
    metadata_path: Path
    artifact_dir: Path
    rows: int
    seed: int
    metadata: DatasetMetadata

    @property
    def schema(self) -> DatasetSchema:
        return self.metadata.schema

    @property
    def holdout_path(self) -> Path:
        """The test split TabJEPA wrote. The shared evaluation reference."""
        return self.artifact_dir / "holdout.csv"

    def frame(self) -> pd.DataFrame:
        """The full modeled table, loaded exactly as TabJEPA loads it."""
        return load_csv_dataset(self.csv_path, self.metadata)

    def splits(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """train, validation, test -- the same rows, in the same order, as training."""
        frame = self.frame()
        config = _load_yaml(self.config_path)
        data = config["data"]
        validation_fraction = float(data["validation_fraction"])
        test_fraction = float(data.get("test_fraction", validation_fraction))
        train_idx, validation_idx, test_idx = split_indices(
            len(frame), validation_fraction, test_fraction, self.seed
        )
        train_idx = _limit(train_idx, data.get("max_train_rows"))
        validation_idx = _limit(validation_idx, data.get("max_validation_rows"))
        test_idx = _limit(test_idx, data.get("max_test_rows"))
        return (
            frame.iloc[train_idx].reset_index(drop=True),
            frame.iloc[validation_idx].reset_index(drop=True),
            frame.iloc[test_idx].reset_index(drop=True),
        )

    def train_frame(self) -> pd.DataFrame:
        """The rows every baseline trains on.

        Note what this is *not*: it excludes the validation split. TabJEPA uses those
        rows only for early stopping and best-epoch restore, never for gradient steps,
        so a baseline that trained on them would have more data than TabJEPA had.
        Baselines needing their own validation data carve it out of this frame.
        """
        return self.splits()[0]


def split_indices(
    rows: int,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reimplementation of ``tabjepa.train._split_indices`` (src/tabjepa/train.py:38).

    Kept deliberately verbatim rather than tidied: the point is that a reader can diff
    it against the original. The test block comes from the *front* of the permutation.
    """

    generator = np.random.default_rng(seed)
    indices = generator.permutation(rows)
    test_rows = max(1, int(rows * test_fraction))
    validation_rows = max(1, int(rows * validation_fraction))
    if test_rows + validation_rows >= rows:
        raise ValueError(
            f"validation_fraction + test_fraction leave no training rows for {rows} rows"
        )
    return (
        indices[test_rows + validation_rows :],
        indices[test_rows : test_rows + validation_rows],
        indices[:test_rows],
    )


def _limit(indices: np.ndarray, maximum: object) -> np.ndarray:
    return indices if maximum is None else indices[: int(maximum)]


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_dataset(name: str) -> Dataset:
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset {name!r}. Known: {', '.join(sorted(DATASETS))}")
    entry = DATASETS[name]
    config_path = REPO_ROOT / str(entry["config"])
    if not config_path.is_file():
        raise FileNotFoundError(f"Config for {name!r} not found: {config_path}")
    config = _load_yaml(config_path)
    data = config["data"]
    output = config["output"]
    metadata_path = REPO_ROOT / str(data["metadata_path"])
    return Dataset(
        name=name,
        config_path=config_path,
        csv_path=REPO_ROOT / str(data["csv_path"]),
        metadata_path=metadata_path,
        artifact_dir=REPO_ROOT / str(output["directory"]),
        rows=int(entry["rows"]),
        seed=int(config.get("seed", 17)),
        metadata=load_metadata(metadata_path),
    )


def read_reference_csv(path: Path, dataset: Dataset) -> pd.DataFrame:
    """Parse a written CSV (holdout or generated) the way the evaluator parses it.

    Mirrors `tabjepa.evaluate._read_csv`: the metadata's physical CSV conventions, but
    no schema validation, so a file containing only the modeled columns is fine.
    """

    options = dataset.metadata.csv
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


def verify_against_holdout(dataset: Dataset, *, strict: bool = False) -> str:
    """Check the recomputed test split against the holdout an actual run wrote.

    Returns a human-readable status. Raises when ``strict`` and the two disagree --
    that disagreement means the baselines and TabJEPA are not being scored on the same
    rows, which invalidates every comparison, so it is worth failing over.
    """

    path = dataset.holdout_path
    if not path.is_file():
        return (
            f"holdout {path} not present yet -- split parity unverified "
            "(train TabJEPA on this dataset first to enable the check)"
        )
    recomputed = dataset.splits()[2].reset_index(drop=True)
    # Read holdout.csv with a plain parse, NOT load_csv_dataset. Training writes the
    # already-loaded frame, so the file holds only the *modeled* columns -- and
    # load_csv_dataset requires every declared input column, including ones with
    # `role: ignore`. On creditcard_fraud, whose `Time` column is ignored, the strict
    # loader rejects the very file training produced.
    written = read_reference_csv(path, dataset).reset_index(drop=True)
    schema_columns = list(dataset.schema.column_names)
    absent = [c for c in schema_columns if c not in written.columns]
    if absent:
        message = f"split parity FAILED for {dataset.name}: {path.name} lacks columns {absent}"
        if strict:
            raise RuntimeError(message)
        return message
    written = written.loc[:, schema_columns]
    recomputed = recomputed.loc[:, schema_columns]
    if len(recomputed) != len(written):
        message = (
            f"split parity FAILED for {dataset.name}: recomputed test split has "
            f"{len(recomputed)} rows, {path.name} has {len(written)}"
        )
        if strict:
            raise RuntimeError(message)
        return message
    # Compare null-ness separately from values. A freshly loaded frame carries `pd.NA`
    # in `string`-dtype columns while the same cell round-tripped through CSV comes
    # back as `np.nan` in an object column, and `astype(str)` renders those as "<NA>"
    # and "nan" -- which would flag every null-bearing row as a split mismatch. On
    # Adult that was 221 of 3,256 rows (exactly its null-row count) and on
    # bank_marketing 835 of 1,116 (exactly its 74.8% poutcome/pdays null rate).
    left, right = recomputed.reset_index(drop=True), written.reset_index(drop=True)
    left_na, right_na = left.isna(), right.isna()
    differs = left_na != right_na
    both_present = ~left_na & ~right_na
    value_differs = both_present & (left.astype(str) != right.astype(str))
    mismatches = int((differs | value_differs).any(axis=1).sum())
    if mismatches:
        message = (
            f"split parity FAILED for {dataset.name}: {mismatches} of {len(left)} "
            f"recomputed test rows differ from {path.name}"
        )
        if strict:
            raise RuntimeError(message)
        return message
    return f"split parity OK for {dataset.name} ({len(left):,} test rows match {path.name})"
