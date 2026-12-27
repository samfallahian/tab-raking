"""Turn a baseline's raw output into a CSV the shared evaluator can read.

The line this module walks: it may fix things that are **artefacts of the harness**
(a column missing, an int column returned as float, a value written as ``1`` where the
reference file says ``1.0``) but it must not fix things that are **failures of the
model**. Clipping an out-of-range value or replacing an invented category would hide
exactly what `constraint_validity` in the evaluation report exists to measure, so both
are off by default and available only behind explicit flags for a separate ablation.

TabJEPA-Flow does enforce bounds and category support on its own output, so leaving
them unenforced here is not a like-for-like comparison of the *sampling pipelines* --
it is a like-for-like comparison of the *models*, with the difference reported rather
than repaired. `--clip-to-bounds` exists for anyone who wants the other framing; say
which one you used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._paths import ensure_tabjepa_importable

ensure_tabjepa_importable()

from tabjepa.schema import DatasetSchema  # noqa: E402

from . import columns as columns_mod  # noqa: E402


def finalize(
    frame: pd.DataFrame,
    schema: DatasetSchema,
    *,
    reference: pd.DataFrame | None = None,
    clip_to_bounds: bool = False,
    drop_unknown_categories: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Align a generated frame to the schema. Returns the frame and a report.

    ``reference`` is the training frame; when supplied, discrete columns are cast back
    to its dtypes. That matters more than it looks: `tabjepa.evaluation._normalize_frame`
    compares discrete columns via ``astype(str)``, so a float-coded categorical like
    heart_disease's ``thal`` must stringify to ``"1.0"`` on both sides. A generated
    column that came back as the integer ``1`` would mismatch every row of a reference
    that reads ``1.0`` -- a pure harness artefact that would look like total category
    collapse in the report.
    """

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

    numeric = set(columns_mod.numeric_columns(schema))
    integers = set(columns_mod.integer_columns(schema))
    places = columns_mod.decimal_places(schema)
    limits = columns_mod.bounds(schema)
    declared = columns_mod.declared_categories(schema)

    clipped: dict[str, int] = {}
    unknown: dict[str, int] = {}

    for feature in schema.features:
        name = feature.name
        series = out[name]

        if name in numeric:
            series = pd.to_numeric(series, errors="coerce")
            if clip_to_bounds and name in limits:
                lower, upper = limits[name]
                before = series.copy()
                if lower is not None:
                    series = series.clip(lower=lower)
                if upper is not None:
                    series = series.clip(upper=upper)
                changed = int((~np.isclose(before, series, equal_nan=True)).sum())
                if changed:
                    clipped[name] = changed
            digits = places.get(name)
            if digits is not None:
                series = series.round(digits)
            if name in integers:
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
    """Write nulls as empty fields, which is what the reference holdout.csv uses.

    `tabjepa.evaluate._read_csv` applies only `csv.null_values` from the metadata, not
    the per-column `missing_values` tokens, so writing e.g. ``unknown`` for a missing
    bank_marketing job would come back as a literal category and be scored against a
    reference that has an empty cell there.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, na_rep="")
