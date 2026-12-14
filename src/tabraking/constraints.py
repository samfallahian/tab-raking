"""Domain and logical constraints for generation and evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from tabraking.canonical import canonical_key, values_equal
from tabraking.data.dates import numeric_values
from tabraking.schema import DatasetSchema


def conditional_missing_violation(
    parameters: Mapping[str, object], source: pd.Series, target: pd.Series
) -> pd.Series:
    """Check the missingness trigger and its optional converse."""

    condition = parameters["if"]
    assert isinstance(condition, Mapping)
    triggered = source.eq(condition["equals"]).fillna(False).astype(bool)
    violation = triggered & target.notna()
    if bool(parameters.get("exclusive", False)):
        violation = violation | (source.notna() & ~triggered & target.isna())
    return violation


def derived_mapping_mismatch(
    parameters: Mapping[str, object], source: pd.Series, target: pd.Series
) -> pd.Series:
    """Check the mapping and optionally reserve its target values for mapped sources."""

    mapping = parameters["mapping"]
    assert isinstance(mapping, Mapping)
    expected = source.map(mapping)
    mismatch = expected.notna() & ~values_equal(expected, target)
    if not bool(parameters.get("exclusive", False)):
        return mismatch
    inverse: dict[str, set[str]] = {}
    for key, value in mapping.items():
        inverse.setdefault(canonical_key(value), set()).add(canonical_key(key))
    observed = source.notna() & target.notna()
    if not bool(observed.any()):
        return mismatch
    # ``canonical_key`` costs a one-element Series per call, so key the distinct values
    # only; this runs on every rejection attempt over the whole pending batch.
    target_keys = _canonical_keys(target)
    source_keys = _canonical_keys(source)
    reserved = observed & target_keys.isin(set(inverse))
    allowed = pd.Series(
        [
            bool(is_reserved) and source_key in inverse[target_key]
            for is_reserved, source_key, target_key in zip(reserved, source_keys, target_keys)
        ],
        index=target.index,
        dtype=bool,
    )
    return mismatch | (reserved & ~allowed)


def _canonical_keys(series: pd.Series) -> pd.Series:
    present = series.dropna()
    lookup = {value: canonical_key(value) for value in pd.unique(present)}
    return series.map(lambda value: lookup.get(value, "") if pd.notna(value) else "")


def ordering_violation(
    columns: Sequence[str], frame: pd.DataFrame, schema: DatasetSchema
) -> pd.Series:
    """Compare successive observed values, including across missing columns or cells."""
    previous = pd.Series(np.nan, index=frame.index)
    violation = pd.Series(False, index=frame.index)
    for name in columns:
        if name in frame:
            current = numeric_values(frame[name], schema.feature(name)).astype(float)
            violation |= current.lt(previous).fillna(False)
            previous = current.fillna(previous)
    return violation



class ConstraintEngine:
    """Check domain bounds, category support and row-level schema rules."""

    def __init__(self, schema: DatasetSchema):
        self.schema = schema

    def violation_masks(self, frame: pd.DataFrame) -> dict[str, pd.Series]:
        """Return a row mask for every declared domain or logical constraint."""

        masks: dict[str, pd.Series] = {}
        for feature in self.schema.features:
            values = frame[feature.name]
            if not feature.nullable:
                masks[f"{feature.name}_nonnullable"] = values.isna()
            if feature.is_numeric:
                numeric = numeric_values(values, feature)
                violation = values.notna() & numeric.isna()
                decimal_places = feature.effective_decimal_places
                if decimal_places is not None:
                    violation |= numeric.notna() & ~np.isclose(
                        numeric.astype(float),
                        numeric.astype(float).round(decimal_places),
                        rtol=0.0,
                        atol=1e-9,
                    )
                if feature.lower is not None:
                    violation |= numeric < feature.lower
                if feature.upper is not None:
                    violation |= numeric > feature.upper
                masks[f"{feature.name}_bounds"] = violation.fillna(False)
            else:
                vocabulary = feature.categories
                if vocabulary:
                    # Match the loader's exact spelling first. Native booleans have
                    # spellings True/False but their numeric keys are 1/0.
                    unknown = values.notna() & ~values.astype("string").isin(vocabulary)
                    if unknown.any():
                        allowed = {canonical_key(value) for value in vocabulary}
                        unknown.loc[unknown] = ~values[unknown].map(canonical_key).isin(allowed)
                    masks[f"{feature.name}_support"] = unknown

        for constraint in self.schema.constraints:
            if constraint.kind == "derived_mapping":
                source = str(constraint.parameters["source"])
                target = str(constraint.parameters["target"])
                masks[constraint.name] = derived_mapping_mismatch(
                    constraint.parameters, frame[source], frame[target]
                )
            elif constraint.kind == "conditional_missing":
                condition = constraint.parameters["if"]
                target = str(constraint.parameters["target"])
                masks[constraint.name] = conditional_missing_violation(
                    constraint.parameters, frame[str(condition["column"])], frame[target]
                )
            elif constraint.kind == "ordering":
                masks[constraint.name] = ordering_violation(
                    constraint.parameters["columns"], frame, self.schema
                )
        return masks

    def hard_violation_rows(self, masks: Mapping[str, pd.Series], rows: int) -> np.ndarray:
        """Identify rows to reject during generation."""

        failing = np.zeros(rows, dtype=np.bool_)
        for name in self.hard_constraint_names():
            mask = masks.get(name)
            if mask is not None:
                failing |= mask.to_numpy(dtype=np.bool_, na_value=False)
        return failing

    def hard_constraint_names(self) -> set[str]:
        names: set[str] = set()
        for feature in self.schema.features:
            if not feature.nullable:
                names.add(f"{feature.name}_nonnullable")
            if feature.is_numeric:
                names.add(f"{feature.name}_bounds")
            elif feature.categories:
                names.add(f"{feature.name}_support")
        names.update(
            constraint.name
            for constraint in self.schema.constraints
            if constraint.severity == "hard"
        )
        return names
