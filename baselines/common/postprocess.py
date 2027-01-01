"""Align baseline output to the schema and format it for evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tabraking.data.dates import date_strings, numeric_values
from tabraking.schema import DatasetSchema

from . import columns as columns_mod


def finalize(
    frame: pd.DataFrame,
    schema: DatasetSchema,
    *,
    reference: pd.DataFrame | None = None,
    clip_to_bounds: bool = False,
    drop_unknown_categories: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Align generated columns and optionally restore the training frame's dtypes."""

    report: dict = {"rows": int(len(frame))}
    out = frame.copy()

    expected = columns_mod.column_names(schema)
    missing = [name for name in expected if name not in out.columns]
    if missing:
        raise ValueError(
            f"Generated frame is missing schema columns: {missing}. "
            "The evaluator requires every modeled column to be present."
        )
    extra = [name for name in out.columns if name not in expected]
    if extra:
        report["dropped_extra_columns"] = extra
    out = out.loc[:, expected].copy()

    declared = columns_mod.declared_categories(schema)

    clipped: dict[str, int] = {}
    unknown: dict[str, int] = {}

    for feature in schema.features:
        name = feature.name
        series = out[name]

        if feature.is_numeric:
            if feature.is_date and not pd.api.types.is_numeric_dtype(series.dtype):
                series = numeric_values(series, feature)
            else:
                series = pd.to_numeric(series, errors="coerce")
            lower, upper = feature.lower, feature.upper
            if clip_to_bounds and (lower is not None or upper is not None):
                before = series.copy()
                if lower is not None:
                    series = series.clip(lower=lower)
                if upper is not None:
                    series = series.clip(upper=upper)
                changed = int((~np.isclose(
                    before.to_numpy(dtype=float, na_value=np.nan),
                    series.to_numpy(dtype=float, na_value=np.nan),
                    equal_nan=True,
                )).sum())
                if changed:
                    clipped[name] = changed
            digits = feature.effective_decimal_places
            if digits is not None:
                series = series.round(digits)
            if feature.is_date:
                series = date_strings(series, feature.date_format)
            elif digits == 0:
                # Nullable integer, so a legitimately missing cell survives rounding.
                series = series.astype("Float64").round(0).astype("Int64")
            out[name] = series
            continue

        # Discrete. Match the reference dtype so the evaluator's astype(str) agrees.
        if reference is not None and name in reference.columns:
            target_dtype = reference[name].dtype
            if pd.api.types.is_numeric_dtype(target_dtype):
                series = pd.to_numeric(series, errors="coerce").astype(target_dtype)
            else:
                series = series.astype(object)
                series = series.where(series.notna(), np.nan)
        if declared.get(name) and drop_unknown_categories:
            allowed = set(declared[name])
            as_text = series.astype("string")
            offending = as_text.notna() & ~as_text.isin(allowed)
            count = int(offending.sum())
            if count:
                unknown[name] = count
                series = series.where(~offending.to_numpy(), np.nan)
        out[name] = series

    if clipped:
        report["clipped_to_bounds"] = clipped
    if unknown:
        report["unknown_categories_nulled"] = unknown
    report["missing_rate"] = {
        name: round(float(out[name].isna().mean()), 6)
        for name in expected
        if bool(out[name].isna().any())
    }
    return out, report


def write_csv(frame: pd.DataFrame, path) -> None:
    """Write a headered CSV with missing values represented by blank cells."""

    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, na_rep="")
