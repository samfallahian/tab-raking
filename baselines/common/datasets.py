"""Load each baseline's fitting and holdout rows from the Tab Raking recipes."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from baselines import REPO_ROOT
from tabraking.config import load_config
from tabraking.data.csv_loader import load_csv_dataset
from tabraking.data.metadata import DatasetMetadata, load_metadata
from tabraking.data.splits import split_indices
from tabraking.schema import DatasetSchema

# The archived comparison subsamples 5,000 rows from these larger exports.
DATASETS = {
    "adult": 20_000,
    "california_housing": 20_000,
    "bank_marketing": 20_000,
    "heart_disease": 20_000,
    "online_shoppers": 20_000,
    "magic_gamma": 20_000,
    "creditcard_fraud": 50_000,
}


@dataclass(frozen=True)
class Dataset:
    name: str
    config: dict
    rows: int
    seed: int
    metadata: DatasetMetadata

    @property
    def schema(self) -> DatasetSchema:
        return self.metadata.schema

    def splits(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        data = self.config["data"]
        frame = load_csv_dataset(data["csv_path"], self.metadata)
        train, holdout = split_indices(len(frame), data, self.seed)
        return frame.iloc[train].reset_index(drop=True), frame.iloc[holdout].reset_index(drop=True)

    def train_frame(self) -> pd.DataFrame:
        train, _ = self.splits()
        return train


def load_dataset(name: str) -> Dataset:
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset {name!r}. Known: {', '.join(sorted(DATASETS))}")
    config = load_config(REPO_ROOT / "configs" / f"{name}.yaml")
    seed = config.get("seed", 17)
    if type(seed) is not int or seed < 0:
        raise ValueError("The split seed must be a nonnegative integer")
    metadata = load_metadata(config["data"]["metadata_path"])
    return Dataset(name, config, DATASETS[name], seed, metadata)
