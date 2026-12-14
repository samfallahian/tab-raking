"""Generic single-CSV loading driven entirely by dataset metadata."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tabraking.canonical import canonical_key
from tabraking.data.dates import date_csv_dtypes, date_strings, numeric_values
from tabraking.data.metadata import DatasetMetadata, MetadataError


def load_csv_dataset(path: str | Path, metadata: DatasetMetadata) -> pd.DataFrame:
    csv_path = Path(path).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV dataset not found: {csv_path}")
    options = metadata.csv
    names = list(metadata.input_columns) if not options.header else None
    frame = pd.read_csv(
        csv_path,
        sep=options.delimiter,
        encoding=options.encoding,
        header=0 if options.header else None,
        names=names,
        dtype=date_csv_dtypes(metadata.schema),
        quotechar=options.quotechar,
        escapechar=options.escapechar,
        comment=options.comment,
        skiprows=options.skiprows,
        skipinitialspace=options.skipinitialspace,
        na_values=list(options.null_values),
        keep_default_na=options.keep_default_na,
        decimal=options.decimal,
        thousands=options.thousands,
        low_memory=False,
        on_bad_lines="error",
    )
    frame.columns = [str(column).strip() for column in frame.columns]
    expected = set(metadata.input_columns)
    actual = set(frame.columns)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        raise MetadataError(f"CSV is missing metadata columns: {missing}")
    if extra and not options.allow_extra_columns:
        raise MetadataError(
            f"CSV contains columns absent from metadata: {extra}; "
            "set csv.allow_extra_columns: true to ignore them"
        )
    if options.strip_whitespace:
        for column in frame.select_dtypes(include=["object", "string"]).columns:
            frame[column] = frame[column].astype("string").str.strip()

    for feature in metadata.schema.features:
        series = frame[feature.name]
        if feature.missing_values:
            normalized = {str(value).strip() for value in feature.missing_values}
            text = series.astype("string").str.strip()
            matches = text.isin(normalized)
            if feature.is_numeric and not feature.is_date:
                # A numeric column with nulls reads an integer sentinel as a float.
                sentinels = pd.to_numeric(pd.Series(list(normalized)), errors="coerce").dropna()
                matches |= pd.to_numeric(series, errors="coerce").isin(sentinels)
            frame.loc[matches, feature.name] = pd.NA
            series = frame[feature.name]
        if feature.is_numeric:
            converted = numeric_values(series, feature)
            invalid = series.notna() & converted.isna()
            if invalid.any():
                examples = series[invalid].astype(str).unique()[:5].tolist()
                domain = f"invalid dates (expected {feature.date_format})" if feature.is_date else "non-numeric values"
                raise MetadataError(f"Column {feature.name!r} contains {domain}: {examples}")
            observed = converted.dropna()
            decimal_places = feature.effective_decimal_places
            if decimal_places is not None:
                scale = 10**decimal_places
                scaled = observed.to_numpy(dtype=np.float64) * scale
                valid_precision = np.isclose(scaled, np.round(scaled), rtol=0.0, atol=1e-7)
                if not valid_precision.all():
                    example = float(observed.iloc[int(np.flatnonzero(~valid_precision)[0])])
                    raise MetadataError(
                        f"Column {feature.name!r} contains value {example} with more than "
                        f"{decimal_places} decimal places"
                    )
            for bound, extreme, out_of_bounds, direction in (
                (feature.lower, observed.min, observed.lt, "below lower"),
                (feature.upper, observed.max, observed.gt, "above upper"),
            ):
                if bound is not None:
                    violations = observed[out_of_bounds(bound)]
                    if not violations.empty:
                        label, sample = bound, float(extreme())
                        if feature.is_date:
                            label, sample = date_strings([label, sample], feature.date_format)
                        raise MetadataError(
                            f"Column {feature.name!r} contains value {sample} {direction} bound {label}"
                        )
            frame[feature.name] = (
                date_strings(converted, feature.date_format) if feature.is_date else converted
            )
        if not feature.nullable and frame[feature.name].isna().any():
            count = int(frame[feature.name].isna().sum())
            raise MetadataError(
                f"Non-nullable column {feature.name!r} contains {count} missing values"
            )
        if feature.categories:
            # A nullable integer code may have been parsed as a float.
            declared = {canonical_key(value) for value in feature.categories}
            observed = frame[feature.name].dropna().astype(str)
            unknown = sorted(
                {
                    spelling
                    for spelling in set(observed)
                    if spelling not in feature.categories
                    and canonical_key(spelling) not in declared
                }
            )
            if unknown:
                raise MetadataError(
                    f"Column {feature.name!r} contains values outside declared categories: "
                    f"{unknown[:10]}"
                )

    return frame.loc[:, metadata.schema.column_names].reset_index(drop=True)
