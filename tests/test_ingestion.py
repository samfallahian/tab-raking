from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from tabraking.data.csv_loader import load_csv_dataset
from tabraking.data.metadata import DatasetMetadata, MetadataError, load_metadata


def test_metadata_loads_complete_adult_contract(adult_metadata: DatasetMetadata) -> None:
    assert adult_metadata.schema.name == "adult"
    assert len(adult_metadata.input_columns) == 15
    assert len(adult_metadata.schema.features) == 15
    assert adult_metadata.column_roles["income"] == "target"
    assert adult_metadata.column_roles["education-num"] == "derived"
    assert adult_metadata.schema.feature("education").categories[0] == "Preschool"
    assert adult_metadata.schema.feature("fnlwgt").decimal_places == 0
    assert adult_metadata.schema.feature("capital-gain").decimal_places == 0
    assert adult_metadata.schema.feature("capital-loss").decimal_places == 0
    assert tuple(rule.name for rule in adult_metadata.schema.constraints) == (
        "education_matches_education_num",
        "never_worked_has_no_occupation",
    )


def test_generic_csv_loader_handles_whitespace_and_missing_tokens(
    tmp_path: Path, adult_metadata: DatasetMetadata
) -> None:
    row = (
        "39, State-gov,77516, Bachelors,13, Never-married, Adm-clerical, "
        "Not-in-family, White, Male,2174,0,40, ?, <=50K\n"
    )
    csv_path = tmp_path / "dataset.csv"
    csv_path.write_text(
        ",".join(adult_metadata.input_columns) + "\n" + row,
        encoding="utf-8",
    )
    frame = load_csv_dataset(csv_path, adult_metadata)
    assert frame.loc[0, "workclass"] == "State-gov"
    assert pd.isna(frame.loc[0, "native-country"])
    assert frame.loc[0, "age"] == 39
    assert frame.loc[0, "income"] == "<=50K"


def test_extra_csv_columns_fail_by_default(
    tmp_path: Path, adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    frame = adult_frame.iloc[[0]].copy()
    frame["unexpected"] = 1
    csv_path = tmp_path / "extra.csv"
    frame.to_csv(csv_path, index=False)
    with pytest.raises(MetadataError, match="absent from metadata"):
        load_csv_dataset(csv_path, adult_metadata)


def test_invalid_metadata_version_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "metadata.yaml"
    path.write_text("metadata_version: 99\ndataset:\n  name: bad\ncolumns: []\n")
    with pytest.raises(MetadataError, match="metadata_version"):
        load_metadata(path)


def test_conditional_missing_constraint_requires_nullable_target(tmp_path: Path) -> None:
    path = tmp_path / "metadata.yaml"
    path.write_text(
        """metadata_version: 1
dataset:
  name: invalid-constraint
columns:
  - name: status
    type: categorical
    categories: [active, inactive]
  - name: detail
    type: categorical
    nullable: false
constraints:
  - name: inactive_has_no_detail
    type: conditional_missing
    severity: hard
    if:
      column: status
      equals: inactive
    target: detail
""",
        encoding="utf-8",
    )

    with pytest.raises(MetadataError, match="must be nullable"):
        load_metadata(path)


def test_identifier_and_ignored_columns_are_excluded_and_column_missing_tokens_work(
    tmp_path: Path,
) -> None:
    metadata_path = tmp_path / "metadata.yaml"
    metadata_path.write_text(
        """metadata_version: 1
dataset:
  name: generic
csv:
  header: true
columns:
  - name: row_id
    role: identifier
  - name: measurement
    role: feature
    type: continuous
    nullable: true
    missing_values: [missing]
    decimal_places: 2
  - name: label
    role: target
    type: categorical
    categories: [a, b]
  - name: note
    role: ignore
""",
        encoding="utf-8",
    )
    csv_path = tmp_path / "generic.csv"
    csv_path.write_text(
        "row_id,measurement,label,note\nabc,missing,a,private text\ndef,1.5,b,other\n",
        encoding="utf-8",
    )
    metadata = load_metadata(metadata_path)
    frame = load_csv_dataset(csv_path, metadata)
    assert list(frame.columns) == ["measurement", "label"]
    assert pd.isna(frame.loc[0, "measurement"])
    assert frame.loc[1, "measurement"] == 1.5


def test_csv_loader_rejects_values_beyond_declared_precision(tmp_path: Path) -> None:
    metadata_path = tmp_path / "metadata.yaml"
    metadata_path.write_text(
        """metadata_version: 1
dataset:
  name: precision
columns:
  - name: amount
    type: continuous
    decimal_places: 2
""",
        encoding="utf-8",
    )
    csv_path = tmp_path / "precision.csv"
    csv_path.write_text("amount\n1.234\n", encoding="utf-8")
    with pytest.raises(MetadataError, match="more than 2 decimal places"):
        load_csv_dataset(csv_path, load_metadata(metadata_path))
