"""A reversible way to give a baseline missing values it cannot otherwise represent.

Only two of the three baselines need this, and only for numeric columns:

* **CTGAN** raises ``ctgan.errors.InvalidDataError`` on any null in a column that is
  not declared discrete. Its own transformer could model continuous missingness --
  ``ClusterBasedNormalizer`` is constructed with ``missing_value_generation='from_column'``
  in ``ctgan/data_transformer.py`` -- but ``fit`` refuses to let one through.
* **TabSyn** silently mean-imputes numeric nulls in ``src/data.py::num_process_nans``
  (its ``num_nan_policy`` is hardcoded to ``'mean'`` in ``utils_train.py:31``), so the
  model never sees missingness and can never reproduce it. On bank_marketing, whose
  ``pdays`` is 75% null, that would replace three quarters of a column with its own
  mean and score it as if that were the data.

**MOSTLY AI / TabularARGN does not need this** and does not get it: its encoders track
``has_nan`` per column and add a dedicated null token, so nulls round-trip natively in
both numeric and categorical columns. Handicapping it to match the others would
measure the harness rather than the model.

Nulls in *discrete* columns are left alone for all three -- CTGAN's one-hot encoder
treats null as another category, and TabSyn maps the literal token ``?`` to its
``'nan'`` category (``process_dataset.py:216-223``, ``src/data.py:31``).

The encoding is a plain missingness indicator:

    price      ->  price          (nulls filled with the training median)
                   price__isnull  (categorical "0"/"1")

It is exactly invertible, adds no information the model could not have had, and lets
a baseline reproduce a per-column missingness *rate* and its correlations. What it
cannot do is let the model condition the fill value on missingness, which is fine --
the fill value is discarded on decode.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

INDICATOR_SUFFIX = "__isnull"
PRESENT = "0"
MISSING = "1"


@dataclass
class NullEncoding:
    """Fitted indicator encoding. Fit on train, apply to train, invert on generated."""

    columns: list[str]
    fill_values: dict[str, float] = field(default_factory=dict)

    @property
    def indicator_names(self) -> list[str]:
        return [indicator_name(column) for column in self.columns]

    def to_dict(self) -> dict:
        return {"columns": list(self.columns), "fill_values": dict(self.fill_values)}

    @classmethod
    def from_dict(cls, payload: dict) -> "NullEncoding":
        return cls(
            columns=list(payload.get("columns") or []),
            fill_values={str(k): float(v) for k, v in (payload.get("fill_values") or {}).items()},
        )


def indicator_name(column: str) -> str:
    return f"{column}{INDICATOR_SUFFIX}"


def fit(frame: pd.DataFrame, columns: list[str]) -> NullEncoding:
    """Choose a fill value per column: the training median.

    The median is a deliberate choice over 0 or the mean. It is inside the observed
    support (so it cannot violate a declared bound and cannot create an outlier the
    model then learns to reproduce), and it is robust on the heavy-tailed columns this
    is applied to. The value is thrown away on decode, so it only has to be harmless.
    """

    encoding = NullEncoding(columns=list(columns))
    for column in columns:
        observed = pd.to_numeric(frame[column], errors="coerce").dropna()
        encoding.fill_values[column] = float(observed.median()) if len(observed) else 0.0
    return encoding


def encode(frame: pd.DataFrame, encoding: NullEncoding) -> pd.DataFrame:
    """Add one indicator column per encoded column and fill that column's nulls.

    Indicator columns are appended at the end in a stable order, and are plain
    ``object`` strings so every baseline reads them as categorical.
    """

    out = frame.copy()
    for column in encoding.columns:
        if column not in out.columns:
            raise KeyError(f"Cannot encode nulls for absent column {column!r}")
        is_missing = out[column].isna()
        out[indicator_name(column)] = pd.Series(
            [MISSING if flag else PRESENT for flag in is_missing],
            index=out.index,
            dtype=object,
        )
        fill = encoding.fill_values.get(column, 0.0)
        out[column] = pd.to_numeric(out[column], errors="coerce").fillna(fill)
    return out


def decode(frame: pd.DataFrame, encoding: NullEncoding) -> pd.DataFrame:
    """Restore nulls from the indicator columns, then drop them.

    A generated indicator can hold anything the model emitted, so the rule is
    deliberately one-sided: exactly the token ``"1"`` means missing, everything else
    (including an unexpected value or a null indicator) means present. That way a
    malformed indicator degrades into "not missing" rather than silently deleting a
    generated value.
    """

    out = frame.copy()
    for column in encoding.columns:
        name = indicator_name(column)
        if name not in out.columns:
            # Nothing to invert. Leave the column as generated rather than guessing.
            continue
        flags = out[name].astype("string").str.strip()
        out.loc[flags == MISSING, column] = pd.NA
        out = out.drop(columns=[name])
    return out


def strip_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove any leftover indicator columns, for the paths that bypass ``decode``."""
    leftovers = [c for c in frame.columns if str(c).endswith(INDICATOR_SUFFIX)]
    return frame.drop(columns=leftovers) if leftovers else frame
