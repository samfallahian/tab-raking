"""Conditional synthesis from pairwise frequency tables for small mixed tables."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from tabraking.schema import DatasetSchema, FeatureKind, FeatureSpec

# A row-by-outcome mask, evaluated on the already generated prefix.
Support = Callable[[pd.DataFrame, pd.Index], np.ndarray]


@dataclass
class _Column:
    values: pd.Index
    marginal: np.ndarray
    groups: np.ndarray
    conditionals: dict[str, np.ndarray]
    knots: list[np.ndarray] | None

    def decode(
        self, codes: np.ndarray, rng: np.random.Generator, *, integer: bool
    ) -> pd.Series:
        if self.knots is None:
            return pd.Series(self.values.take(codes))
        result = np.empty(len(codes))
        for i, knots in enumerate(self.knots):
            selected = codes == i
            if integer:
                result[selected] = rng.choice(knots, selected.sum())
                continue
            result[selected] = np.interp(
                rng.random(selected.sum()), np.linspace(0, 1, len(knots)), knots
            )
        return pd.Series(result)


def _encode(
    series: pd.Series, feature: FeatureSpec, bins: int
) -> tuple[np.ndarray, pd.Index, np.ndarray, list[np.ndarray] | None]:
    """Pool wide counts to bound the batch-by-outcome matrix, retaining observed integers."""
    knots = None
    wide_count = feature.kind == FeatureKind.COUNT and series.nunique() > 512
    if feature.kind == FeatureKind.CONTINUOUS or wide_count:
        raw = series.to_numpy(dtype=float, na_value=np.nan)
        # Zero and missing are separate atoms. Never interpolate across zero.
        labels = np.sign(raw)
        for sign in (-1, 1):
            mask = labels == sign
            if mask.any():
                cuts = np.quantile(raw[mask], np.arange(1, bins) / bins)
                labels[mask] = sign * (1 + np.searchsorted(cuts, raw[mask]))
        codes, values = pd.factorize(labels, use_na_sentinel=False)
        knots = [np.sort(raw[codes == i]) for i in range(len(values))]
    else:
        codes, values = pd.factorize(series, use_na_sentinel=False)
    groups = np.arange(len(values))
    if feature.kind == FeatureKind.COUNT and knots is None and len(values) > 10:
        cuts = np.unique(series.quantile(np.arange(1, 10) / 10))
        numbers = values.to_numpy(dtype=float, na_value=np.nan)
        groups = np.searchsorted(cuts, numbers)
        groups[np.isnan(numbers)] = len(cuts) + 1
        groups = pd.factorize(groups)[0]
    return codes, pd.Index(values), groups, knots


def balanced_draw(probabilities: np.ndarray, rows: int, rng: np.random.Generator) -> np.ndarray:
    """Stratified inverse-CDF sampling keeps rare levels close to their fitted mass."""
    cdf = probabilities.cumsum()
    cdf[-1] = 1.0
    draws = np.searchsorted(cdf, (np.arange(rows) + rng.random(rows)) / rows, side="right")
    rng.shuffle(draws)
    return draws


def balanced_race(
    probabilities: np.ndarray, parents: list[np.ndarray], rng: np.random.Generator
) -> np.ndarray:
    """Draw categorical codes by stratifying exponential races across nearby contexts."""
    order = np.lexsort(parents[::-1])
    codes = np.empty(len(order), dtype=int)
    complete = len(order) // 32 * 32
    for indices in (order[:complete].reshape(-1, 32), order[complete:][None, :]):
        if not indices.size:
            continue
        q = probabilities[indices]
        width = indices.shape[1]
        # Each block and outcome needs its own permutation, not a shared row shuffle.
        strata = np.broadcast_to(np.arange(width)[None, :, None], q.shape)
        u = (rng.permuted(strata, axis=1) + rng.random(q.shape)) / width
        times = -np.log(np.clip(u, np.finfo(float).tiny, np.nextafter(1.0, 0.0)))
        times[q == 0] = np.inf
        np.divide(times, q, out=times, where=q > 0)
        codes[indices] = times.argmin(axis=2)
    return codes


class RakingGenerator:
    """Sample in dependency order, calibrating each new field to its pairwise margins.

    Single-parent tables preserve empirical support at the encoded resolution.
    For multiple parents, iteratively scale the batch probabilities to target each table
    in turn. Partial pooling stabilizes sparse levels. A designated stratum preserves
    observed support exactly, including structural missingness.
    """

    def __init__(
        self,
        schema: DatasetSchema,
        parents: Mapping[str, Sequence[str]],
        *,
        stratum: str | None = None,
        support: Mapping[str, Support] | None = None,
        smoothing: float = 3.0,
        iterations: int = 6,
        bins: int = 24,
        balanced: bool = False,
    ) -> None:
        if not isinstance(balanced, bool):
            raise TypeError("balanced must be a boolean")
        self.balanced = balanced
        if set(parents) != set(schema.column_names):
            raise ValueError("Provide parents for every schema column")
        if not np.isfinite(smoothing) or smoothing <= 0 or iterations < 1 or bins < 1:
            raise ValueError("smoothing, iterations and bins must be positive")
        self.parents = {name: tuple(keys) for name, keys in parents.items()}
        seen: set[str] = set()
        for name, keys in self.parents.items():
            if not seen.issuperset(keys) or len(keys) != len(set(keys)):
                raise ValueError(f"{name} requires distinct, earlier parents")
            seen.add(name)
        self.schema = schema
        if stratum is not None and stratum not in seen:
            raise ValueError(f"Unknown stratum {stratum!r}")
        self.stratum = stratum
        self.support = dict(support or {})
        for name in self.support:
            if len(self.parents[name]) < 2 or schema.feature(name).kind == FeatureKind.CONTINUOUS:
                raise ValueError("Support masks require multiple parents and exact outcomes")
        self.smoothing = smoothing
        self.iterations = iterations
        self.bins = bins
        self.columns: dict[str, _Column] = {}

    def fit(self, frame: pd.DataFrame) -> RakingGenerator:
        if missing := set(self.parents).difference(frame.columns):
            raise ValueError(f"Missing training columns: {sorted(missing)}")
        if frame.empty:
            raise ValueError("Training frame is empty")
        columns = {}
        groups = {}
        for name, parents in self.parents.items():
            codes, values, pooling, knots = _encode(
                frame[name], self.schema.feature(name), self.bins
            )
            if knots is not None and name in self.support:
                raise ValueError(f"{name} needs exact outcomes for a support mask")
            if len(values) > 4096 and len(parents) > 1:
                raise ValueError(f"{name} has too many levels for dense raking, use 0 or 1 parent")
            marginal = np.bincount(codes) / len(frame)
            tables = {}
            for key in parents:
                parent = groups[key]
                if (parent.max() + 1) * len(values) > 10_000_000:
                    raise ValueError(f"Conditional table for {name} given {key} is too large")
                counts = np.bincount(
                    parent * len(values) + codes, minlength=(parent.max() + 1) * len(values)
                )
                table = counts.reshape(-1, len(values)).astype(float)
                if len(parents) > 1 and key != self.stratum:
                    table += self.smoothing * marginal
                tables[key] = table / table.sum(axis=1, keepdims=True)
            columns[name] = _Column(values, marginal, pooling, tables, knots)
            groups[name] = pooling[codes]
        self.columns = columns
        return self

    def _rake(
        self,
        name: str,
        prefix: pd.DataFrame,
        groups: dict[str, np.ndarray],
        rng: np.random.Generator,
    ) -> np.ndarray:
        column = self.columns[name]
        n = len(prefix)
        probabilities = np.tile(column.marginal, (n, 1))
        if name in self.support:
            probabilities *= self.support[name](prefix, column.values)
        updates = []
        for key, table in column.conditionals.items():
            ids = groups[key]
            if key == self.stratum:
                probabilities *= table[ids] > 0
            # Sum outcome probabilities by generated parent level without a dense
            # rows-by-levels indicator matrix. Use actual batch sizes as margins.
            aggregate = csr_matrix((np.ones(n), (ids, np.arange(n))), shape=(len(table), n))
            target = table * np.bincount(ids, minlength=len(table))[:, None]
            updates.append((ids, aggregate, target))
        if (probabilities.sum(axis=1) == 0).any():
            raise ValueError(f"No feasible outcome for {name} in generated context")
        for _ in range(self.iterations):
            for ids, aggregate, target in updates:
                expected = aggregate @ probabilities
                # Conflicting margins can be infeasible on a finite generated prefix.
                # Bound each correction and keep explicit support zeros intact.
                ratio = np.clip(target / np.maximum(expected, 1e-12), 0.05, 20)
                probabilities *= ratio[ids]
                probabilities /= probabilities.sum(axis=1, keepdims=True)
        return self._draw(name, probabilities, groups, rng)

    def _draw(
        self,
        name: str,
        probabilities: np.ndarray,
        groups: dict[str, np.ndarray],
        rng: np.random.Generator,
    ) -> np.ndarray:
        if self.balanced:
            return balanced_race(probabilities, [groups[k] for k in self.parents[name]], rng)
        cdf = probabilities.cumsum(axis=1)
        cdf[:, -1] = 1.0
        return (cdf <= rng.random((len(probabilities), 1))).sum(axis=1)

    def sample(self, rows: int, *, seed: int = 17) -> pd.DataFrame:
        if not self.columns:
            raise RuntimeError("Fit the generator before sampling")
        if rows < 1:
            raise ValueError("rows must be positive")
        rng = np.random.default_rng(seed)
        # Raking is a batch estimator. A one-row margin cannot estimate a joint law.
        n = max(rows, 1024)
        output = pd.DataFrame(index=range(n))
        groups = {}
        for name, column in self.columns.items():
            if not column.conditionals:
                codes = balanced_draw(column.marginal, n, rng)
            elif len(column.conditionals) == 1:
                key, table = next(iter(column.conditionals.items()))
                codes = np.empty(n, dtype=int)
                for level in np.unique(groups[key]):
                    idx = np.flatnonzero(groups[key] == level)
                    codes[idx] = balanced_draw(table[level], len(idx), rng)
            else:
                codes = self._rake(name, output, groups, rng)
            groups[name] = column.groups[codes]
            feature = self.schema.feature(name)
            values = column.decode(codes, rng, integer=feature.kind == FeatureKind.COUNT)
            digits = feature.effective_decimal_places
            if column.knots is not None and digits is not None:
                values = values.round(digits)
            output[name] = values
        return output.loc[: rows - 1, self.schema.column_names].copy()
