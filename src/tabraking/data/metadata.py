"""Validated metadata contract for generic CSV ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from tabraking.data.dates import date_bound, validate_date_format
from tabraking.schema import (
    ConstraintSpec,
    DatasetSchema,
    FeatureKind,
    FeatureRole,
    FeatureSpec,
)

SUPPORTED_METADATA_VERSION = 1
INPUT_ROLES = {"feature", "target", "derived", "identifier", "ignore"}
MODELED_ROLES = {"feature", "target", "derived"}
TYPE_ALIASES = {"discrete": "count", "integer": "count", "category": "categorical"}
SUPPORTED_TYPES = {
    FeatureKind.CONTINUOUS, FeatureKind.COUNT, FeatureKind.DATE,
    FeatureKind.ORDINAL, FeatureKind.CATEGORICAL, FeatureKind.BOOLEAN,
}
SUPPORTED_CONSTRAINTS = {"derived_mapping", "conditional_missing", "ordering"}


@dataclass(frozen=True)
class CsvOptions:
    delimiter: str = ","
    encoding: str = "utf-8"
    header: bool = True
    quotechar: str = '"'
    escapechar: str | None = None
    comment: str | None = None
    skiprows: int = 0
    skipinitialspace: bool = False
    strip_whitespace: bool = True
    null_values: tuple[str, ...] = ()
    keep_default_na: bool = True
    allow_extra_columns: bool = False
    decimal: str = "."
    thousands: str | None = None
    date_format: str = "%Y-%m-%d"


@dataclass(frozen=True)
class DatasetMetadata:
    schema: DatasetSchema
    csv: CsvOptions
    input_columns: tuple[str, ...]
    column_roles: dict[str, str]
    source_path: Path


class MetadataError(ValueError):
    """Raised when dataset metadata is incomplete or inconsistent."""


def load_metadata(path: str | Path) -> DatasetMetadata:
    metadata_path = Path(path).expanduser().resolve()
    with metadata_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise MetadataError("Metadata root must be a YAML mapping")
    version = payload.get("metadata_version")
    if version != SUPPORTED_METADATA_VERSION:
        raise MetadataError(
            f"metadata_version must be {SUPPORTED_METADATA_VERSION}; received {version!r}"
        )
    dataset_payload = _mapping(payload.get("dataset"), "dataset")
    dataset_name = _required_text(dataset_payload, "name", "dataset.name")
    csv_options = _parse_csv(_mapping(payload.get("csv", {}), "csv"))
    columns_payload = payload.get("columns")
    if not isinstance(columns_payload, list) or not columns_payload:
        raise MetadataError("columns must be a non-empty YAML list")

    input_columns: list[str] = []
    roles: dict[str, str] = {}
    modeled_features: list[FeatureSpec] = []
    for index, item in enumerate(columns_payload):
        column = _mapping(item, f"columns[{index}]")
        name = _required_text(column, "name", f"columns[{index}].name")
        if name in roles:
            raise MetadataError(f"Duplicate column metadata for {name!r}")
        role = str(column.get("role", "feature")).lower()
        if role not in INPUT_ROLES:
            raise MetadataError(
                f"Column {name!r} has invalid role {role!r}; expected one of {sorted(INPUT_ROLES)}"
            )
        input_columns.append(name)
        roles[name] = role
        if role in MODELED_ROLES:
            modeled_features.append(_parse_feature(column, role, csv_options.date_format))

    constraints = tuple(
        _parse_constraint(item, index)
        for index, item in enumerate(payload.get("constraints", ()) or ())
    )
    constraint_names = [constraint.name for constraint in constraints]
    if len(set(constraint_names)) != len(constraint_names):
        raise MetadataError("Constraint names must be unique")
    modeled_by_name = {feature.name: feature for feature in modeled_features}
    _validate_constraints(constraints, modeled_by_name)
    descriptive_metadata = {
        key: value for key, value in dataset_payload.items() if key not in {"name"}
    }
    descriptive_metadata.update(
        {
            "metadata_version": SUPPORTED_METADATA_VERSION,
            "metadata_path": str(metadata_path),
            "input_columns": input_columns,
            "column_roles": roles,
        }
    )
    schema = DatasetSchema(
        name=dataset_name,
        features=tuple(modeled_features),
        constraints=constraints,
        metadata=descriptive_metadata,
    )
    return DatasetMetadata(
        schema=schema,
        csv=csv_options,
        input_columns=tuple(input_columns),
        column_roles=roles,
        source_path=metadata_path,
    )


def _parse_csv(payload: dict[str, Any]) -> CsvOptions:
    delimiter = str(payload.get("delimiter", ","))
    quotechar = str(payload.get("quotechar", '"'))
    if len(delimiter) != 1:
        raise MetadataError("csv.delimiter must be one character")
    if len(quotechar) != 1:
        raise MetadataError("csv.quotechar must be one character")
    null_values = payload.get("null_values") or []
    if not isinstance(null_values, list):
        raise MetadataError("csv.null_values must be a YAML list")
    skiprows = int(payload.get("skiprows", 0))
    if skiprows < 0:
        raise MetadataError("csv.skiprows must be nonnegative")
    date_format = _parse_date_format(payload.get("date_format", "%Y-%m-%d"), "csv.date_format")
    return CsvOptions(
        delimiter=delimiter,
        encoding=str(payload.get("encoding", "utf-8")),
        header=bool(payload.get("header", True)),
        quotechar=quotechar,
        escapechar=_optional_text(payload.get("escapechar")),
        comment=_optional_text(payload.get("comment")),
        skiprows=skiprows,
        skipinitialspace=bool(payload.get("skipinitialspace", False)),
        strip_whitespace=bool(payload.get("strip_whitespace", True)),
        null_values=tuple(str(value) for value in null_values),
        keep_default_na=bool(payload.get("keep_default_na", True)),
        allow_extra_columns=bool(payload.get("allow_extra_columns", False)),
        decimal=str(payload.get("decimal", ".")),
        thousands=_optional_text(payload.get("thousands")),
        date_format=date_format,
    )


def _parse_feature(payload: dict[str, Any], role: str, csv_date_format: str) -> FeatureSpec:
    name = str(payload["name"])
    raw_type = _required_text(payload, "type", f"columns[{name}].type").lower()
    normalized_type = TYPE_ALIASES.get(raw_type, raw_type)
    try:
        kind = FeatureKind(normalized_type)
    except ValueError as error:
        supported = sorted(kind.value for kind in SUPPORTED_TYPES)
        raise MetadataError(
            f"Column {name!r} has unsupported modeled type {raw_type!r}; expected one of {supported}"
        ) from error
    categories_value = payload.get("categories") or []
    if not isinstance(categories_value, list):
        raise MetadataError(f"Column {name!r} categories must be a YAML list")
    categories = tuple(str(value) for value in categories_value)
    if kind is FeatureKind.ORDINAL and not categories:
        raise MetadataError(f"Ordinal column {name!r} must declare categories in order")
    if kind is FeatureKind.BOOLEAN and len(categories) != 2:
        raise MetadataError(f"Boolean column {name!r} must declare exactly two categories")
    if len(set(categories)) != len(categories):
        raise MetadataError(f"Column {name!r} declares duplicate categories")
    bounds = _mapping(payload.get("bounds", {}), f"columns[{name}].bounds")
    missing_values = payload.get("missing_values") or []
    if not isinstance(missing_values, list):
        raise MetadataError(
            f"Column {name!r} missing_values must be a YAML list"
        )
    date_format = csv_date_format
    if kind is FeatureKind.DATE:
        date_format = _parse_date_format(payload.get("format", csv_date_format), f"columns[{name}].format")
        if categories:
            raise MetadataError(f"Date column {name!r} cannot declare categories")
        try:
            lower = date_bound(bounds.get("lower"), date_format)
            upper = date_bound(bounds.get("upper"), date_format)
        except ValueError as error:
            raise MetadataError(f"Column {name!r} has invalid date bounds: {error}") from error
    else:
        lower = _optional_number(bounds.get("lower"), f"columns[{name}].bounds.lower")
        upper = _optional_number(bounds.get("upper"), f"columns[{name}].bounds.upper")
    if lower is not None and upper is not None and lower > upper:
        raise MetadataError(f"Column {name!r} lower bound exceeds upper bound")
    decimal_places_value = payload.get("decimal_places")
    if decimal_places_value is not None:
        if isinstance(decimal_places_value, bool) or not isinstance(decimal_places_value, int):
            raise MetadataError(f"Column {name!r} decimal_places must be an integer or null")
        if not 0 <= decimal_places_value <= 12:
            raise MetadataError(f"Column {name!r} decimal_places must be between 0 and 12")
        if not kind in {FeatureKind.CONTINUOUS, FeatureKind.COUNT}:
            raise MetadataError(
                f"Column {name!r} decimal_places is valid only for continuous or count types"
            )
        if kind is FeatureKind.COUNT and decimal_places_value != 0:
            raise MetadataError(f"Count column {name!r} can only use decimal_places: 0")
    return FeatureSpec(
        name=name,
        kind=kind,
        role=FeatureRole(role),
        nullable=bool(payload.get("nullable", False)),
        lower=lower,
        upper=upper,
        decimal_places=0 if kind is FeatureKind.COUNT else decimal_places_value,
        categories=categories,
        missing_values=tuple(str(value) for value in missing_values),
        date_format=date_format,
    )


def _parse_date_format(value: Any, path: str) -> str:
    if not isinstance(value, str):
        raise MetadataError(f"{path} must be a date format string")
    try:
        validate_date_format(value)
    except ValueError as error:
        raise MetadataError(f"{path}: {error}") from error
    return value


def _parse_constraint(payload: Any, index: int) -> ConstraintSpec:
    item = _mapping(payload, f"constraints[{index}]")
    name = _required_text(item, "name", f"constraints[{index}].name")
    kind = _required_text(item, "type", f"constraints[{index}].type")
    if kind not in SUPPORTED_CONSTRAINTS:
        raise MetadataError(
            f"Constraint {name!r} has unsupported type {kind!r}; "
            f"expected one of {sorted(SUPPORTED_CONSTRAINTS)}"
        )
    parameters = {
        key: value
        for key, value in item.items()
        if key not in {"name", "type", "severity"}
    }
    severity = str(item.get("severity", "hard"))
    if severity not in {"hard", "soft"}:
        raise MetadataError(f"Constraint {name!r} severity must be hard or soft")
    return ConstraintSpec(name, kind, parameters, severity)


def _validate_constraints(
    constraints: tuple[ConstraintSpec, ...], features: dict[str, FeatureSpec]
) -> None:
    columns = set(features)
    for constraint in constraints:
        parameters = constraint.parameters
        if constraint.kind == "derived_mapping":
            source = parameters.get("source")
            target = parameters.get("target")
            mapping = parameters.get("mapping")
            if source not in columns or target not in columns or not isinstance(mapping, dict):
                raise MetadataError(
                    f"Constraint {constraint.name!r} requires modeled source, target, and mapping"
                )
            # ``exclusive: true`` reserves the mapped target values for their source keys
            # (see ``constraints.derived_mapping_mismatch``). A quoted "false" would be
            # truthy, so only a real YAML boolean is accepted.
            if not isinstance(parameters.get("exclusive", False), bool):
                raise MetadataError(
                    f"Constraint {constraint.name!r} exclusive must be true or false"
                )
        elif constraint.kind == "conditional_missing":
            condition = parameters.get("if")
            target = parameters.get("target")
            if not isinstance(condition, dict) or condition.get("column") not in columns:
                raise MetadataError(
                    f"Constraint {constraint.name!r} requires if.column referencing a modeled column"
                )
            if "equals" not in condition or target not in columns:
                raise MetadataError(
                    f"Constraint {constraint.name!r} requires if.equals and a modeled target"
                )
            if not features[str(target)].nullable:
                raise MetadataError(
                    f"Constraint {constraint.name!r} target {target!r} must be nullable"
                )
            # ``exclusive: true`` makes the rule two-sided: the target is missing only
            # under the trigger (see ``constraints.conditional_missing_violation``). A
            # quoted "false" would be truthy, so only a real YAML boolean is accepted.
            if not isinstance(parameters.get("exclusive", False), bool):
                raise MetadataError(
                    f"Constraint {constraint.name!r} exclusive must be true or false"
                )
            source_feature = features[str(condition["column"])]
            if source_feature.categories and str(condition["equals"]) not in set(
                source_feature.categories
            ):
                raise MetadataError(
                    f"Constraint {constraint.name!r} if.equals is outside the source categories"
                )
        elif constraint.kind == "ordering":
            ordered = parameters.get("columns")
            if not isinstance(ordered, list) or len(ordered) < 2 or any(
                not isinstance(name, str) or name not in columns for name in ordered
            ) or len(set(ordered)) != len(ordered):
                raise MetadataError(
                    f"Constraint {constraint.name!r} ordering requires at least two distinct modeled columns"
                )
            if not all(features[name].is_numeric for name in ordered) or len(
                {features[name].is_date for name in ordered}
            ) != 1:
                raise MetadataError(
                    f"Constraint {constraint.name!r} ordering columns must all be dates or all numeric"
                )


def _mapping(value: Any, path: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise MetadataError(f"{path} must be a YAML mapping")
    return value


def _required_text(payload: dict[str, Any], key: str, path: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise MetadataError(f"{path} must be a non-empty string")
    return value.strip()


def _optional_text(value: Any) -> str | None:
    return None if value is None else str(value)


def _optional_number(value: Any, path: str) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as error:
        raise MetadataError(f"{path} must be numeric or null") from error
