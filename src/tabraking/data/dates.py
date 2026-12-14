"""Calendar dates on a whole-day axis measured from 1970-01-01."""

from __future__ import annotations

import re
from datetime import date, datetime

import numpy as np
import pandas as pd

from tabraking.schema import DatasetSchema, FeatureSpec

MIN_DATE_YEAR = pd.Timestamp.min.year
MAX_DATE_YEAR = pd.Timestamp.max.year
_FIRST_DAY = np.datetime64(pd.Timestamp.min.ceil("D").date())
_LAST_DAY = np.datetime64(pd.Timestamp.max.floor("D").date())


def date_csv_dtypes(schema: DatasetSchema) -> dict[str, str]:
    return {feature.name: "string" for feature in schema.features if feature.is_date}


def validate_date_format(fmt: str) -> None:
    """Require a complete day and exclude clock and timezone directives."""
    examples = (date(2004, 2, 29), date(1998, 11, 17))
    try:
        directives = set(re.findall(r"%(.)", fmt))
        if "Y" not in directives or not directives <= set("%YmdbBjaA"):
            raise ValueError
        for example in examples:
            if datetime.strptime(example.strftime(fmt), fmt).date() != example:  # noqa: DTZ007
                raise ValueError
    except (ValueError, OverflowError) as error:
        raise ValueError(f"{fmt!r} must be a strftime format for a complete calendar date") from error


def _date_days(series: pd.Series, fmt: str) -> pd.Series:
    # Native date objects already carry their own spelling. Pandas' string conversion
    # of a datetime column depends on whether any row contains a clock time, so
    # handle native values separately and always check for midnight below.
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        parsed = series
        if isinstance(parsed.dtype, pd.DatetimeTZDtype):
            parsed = parsed.dt.tz_localize(None)
    else:
        text = series.astype("string")
        if series.dtype == object:
            native = series.notna() & series.map(lambda value: isinstance(value, date))
            if native.any():
                text = text.copy()
                text.loc[native] = series.loc[native].map(
                    lambda value: value.strftime(fmt)
                    if not isinstance(value, datetime) or (
                        value.time() == datetime.min.time() and not getattr(value, "nanosecond", 0)
                    )
                    else pd.NA
                )
        parsed = pd.to_datetime(text, format=fmt, errors="coerce")
    whole_days = parsed.where(parsed.eq(parsed.dt.normalize()))
    days = whole_days.to_numpy(dtype="datetime64[D]")
    valid = (days >= _FIRST_DAY) & (days <= _LAST_DAY)
    return pd.Series(np.where(valid, days.astype(np.int64), np.nan), index=series.index)


def numeric_values(series: pd.Series, feature: FeatureSpec) -> pd.Series:
    """Convert domain values to numbers, using epoch days for calendar dates."""
    if feature.is_date:
        return _date_days(series, feature.date_format)
    return pd.to_numeric(series, errors="coerce")


def date_strings(days: pd.Series | np.ndarray | list[float], fmt: str) -> pd.Series:
    return pd.to_datetime(pd.Series(days), unit="D", errors="coerce").dt.strftime(fmt).astype("string")


def date_bound(value: object, fmt: str) -> float | None:
    if value is None:
        return None
    day = _date_days(pd.Series([value if isinstance(value, (str, date)) else None]), fmt).iloc[0]
    if pd.isna(day):
        raise ValueError(f"expected a calendar date in {fmt!r}, received {value!r}")
    return float(day)
