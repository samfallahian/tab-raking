"""Column types and constraints for a tabular dataset."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class FeatureKind(str, Enum):
    CONTINUOUS = "continuous"
    COUNT = "count"
    ORDINAL = "ordinal"
    CATEGORICAL = "categorical"
    BOOLEAN = "boolean"
    DATE = "date"


class FeatureRole(str, Enum):
    FEATURE = "feature"
    TARGET = "target"
    DERIVED = "derived"


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    kind: FeatureKind
    role: FeatureRole = FeatureRole.FEATURE
    nullable: bool = False
    lower: float | None = None
    upper: float | None = None
    decimal_places: int | None = None
    categories: tuple[str, ...] = ()
    missing_values: tuple[str, ...] = ()
    date_format: str = "%Y-%m-%d"

    @property
    def is_date(self) -> bool:
        return self.kind is FeatureKind.DATE

    @property
    def is_numeric(self) -> bool:
        """Whether the feature is sampled on a numeric scale."""
        return self.kind in {FeatureKind.CONTINUOUS, FeatureKind.COUNT, FeatureKind.DATE}

    @property
    def is_discrete(self) -> bool:
        return self.kind in {
            FeatureKind.ORDINAL,
            FeatureKind.CATEGORICAL,
            FeatureKind.BOOLEAN,
        }

    @property
    def effective_decimal_places(self) -> int | None:
        """Return output precision, including whole-day resolution for dates."""

        return 0 if self.kind in {FeatureKind.COUNT, FeatureKind.DATE} else self.decimal_places

@dataclass(frozen=True)
class ConstraintSpec:
    name: str
    kind: str
    parameters: dict[str, Any]
    severity: str = "hard"

@dataclass(frozen=True)
class DatasetSchema:
    name: str
    features: tuple[FeatureSpec, ...]
    constraints: tuple[ConstraintSpec, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def column_names(self) -> list[str]:
        return [feature.name for feature in self.features]

    def feature(self, name: str) -> FeatureSpec:
        for feature in self.features:
            if feature.name == name:
                return feature
        raise KeyError(name)
