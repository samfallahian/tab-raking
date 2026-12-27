"""Fit a schema-driven raking recipe and screen proposals against training only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tabraking.association import association_matrix
from tabraking.constraints import ConstraintEngine
from tabraking.generator import RakingGenerator, Support, balanced_draw
from tabraking.schema import DatasetSchema, FeatureKind, FeatureRole


def infer_parents(train: pd.DataFrame, schema: DatasetSchema, max_parents: int) -> dict:
    """Order by schema dependencies, ranking earlier predictors on training data only."""
    names = schema.column_names
    positions = {name: i for i, name in enumerate(names)}
    requires = {name: [] for name in names}
    mapped = set()
    for rule in schema.constraints:
        if rule.severity != "hard":
            continue
        params = rule.parameters
        if rule.kind == "derived_mapping":
            requires[params["target"]].append(params["source"])
            mapped.add(params["target"])
        elif rule.kind == "conditional_missing":
            requires[params["target"]].append(params["if"]["column"])
        elif rule.kind == "ordering":
            for left, right in zip(params["columns"], params["columns"][1:]):
                requires[right].append(left)

    # A discrete target drawn first retains even rare class frequencies. Numeric
    # targets come last so they can condition on the strongest available predictors.
    def priority(name: str) -> int:
        feature = schema.feature(name)
        if feature.role == FeatureRole.TARGET:
            return -1 if feature.is_discrete else 1
        return 0

    pending = sorted(names, key=priority)
    scores = association_matrix(train.iloc[:20_000], schema, bias_corrected=True)
    parents = {}
    while pending:
        name = next((k for k in pending if set(requires[k]) <= parents.keys()), None)
        if name is None:
            raise ValueError(f"Cyclic schema dependencies for {pending}, specify raking.parents")
        pending.remove(name)
        ranked = sorted(parents, key=lambda k: -scores[positions[name], positions[k]])
        # One-parent tables preserve deterministic mappings without smoothing.
        keys = list(dict.fromkeys(requires[name]))
        if name not in mapped:
            extra = [k for k in ranked if k not in keys]
            keys.extend(extra[: max(0, max_parents - len(keys))])
        parents[name] = keys
    return parents


def _upper_bound(schema: DatasetSchema, name: str, earlier: list[str], rule: dict) -> Support:
    if not isinstance(rule, dict) or set(rule) - {"year_of", "subtract"}:
        raise ValueError(f"Invalid upper bound for {name}")
    date = rule.get("year_of")
    offset = rule.get("subtract")
    if date not in earlier or not schema.feature(date).is_date:
        raise ValueError(f"{name} requires an earlier date column for year_of")
    if offset is not None and (
        offset not in earlier
        or not schema.feature(offset).is_numeric
        or schema.feature(offset).is_date
    ):
        raise ValueError(f"{name} requires an earlier numeric column for subtract")
    if schema.feature(name).kind != FeatureKind.COUNT:
        raise ValueError(f"{name} must be a count for a year-based upper bound")

    def mask(prefix: pd.DataFrame, values: pd.Index) -> np.ndarray:
        limit = pd.to_datetime(prefix[date], format=schema.feature(date).date_format).dt.year
        if offset is not None:
            limit = limit - prefix[offset]
        # Unknown operands impose no restriction.
        return ~(
            values.to_numpy(dtype=float, na_value=np.nan)[None, :]
            > limit.to_numpy(dtype=float, na_value=np.nan)[:, None]
        )

    return mask


def _balance_keys(frame: pd.DataFrame, rules: list) -> pd.MultiIndex:
    columns = []
    for rule in rules:
        if isinstance(rule, str) and rule in frame:
            columns.append(frame[rule])
        elif (
            isinstance(rule, dict) and set(rule) == {"column", "equals"} and rule["column"] in frame
        ):
            columns.append(frame[rule["column"]].eq(rule["equals"]))
        else:
            raise ValueError(f"Invalid raking.balance_by entry: {rule!r}")
    return pd.MultiIndex.from_arrays(columns)


def _matches(sample: pd.DataFrame, reference: pd.DataFrame) -> np.ndarray:
    """Compare typed values with missing cells equal, including nullable strings."""
    keys = list(reference.columns)
    joined = sample[keys].merge(reference, how="left", on=keys, indicator=True)
    return joined["_merge"].eq("both").to_numpy()


def generate_raking(
    train: pd.DataFrame,
    schema: DatasetSchema,
    rows: int,
    *,
    seed: int = 17,
    parents: dict | None = None,
    max_parents: int = 6,
    stratum: str | None = None,
    upper_bounds: dict | None = None,
    reject_exact: bool = True,
    profile_exclude: list[str] | None = None,
    balance_by: list | None = None,
    smoothing: float = 3.0,
    iterations: int = 6,
    bins: int = 24,
    balanced: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Generate unconditional rows. Novelty screening is not a privacy guarantee."""
    if rows < 1 or train.empty:
        raise ValueError("rows must be positive and training data must be nonempty")
    if any(type(n) is not int or n < 1 for n in (max_parents, iterations, bins)):
        raise ValueError("max_parents, iterations and bins must be positive integers")
    if not isinstance(reject_exact, bool):
        raise TypeError("reject_exact must be a boolean")
    train = train[schema.column_names].reset_index(drop=True)
    if parents is None:
        parents = infer_parents(train, schema, max_parents)
    if not isinstance(parents, dict) or not all(
        isinstance(v, (list, tuple)) for v in parents.values()
    ):
        raise ValueError("raking.parents must map column names to lists of earlier parents")
    order = list(parents)
    if upper_bounds is None:
        upper_bounds = {}
    if not isinstance(upper_bounds, dict) or not upper_bounds.keys() <= set(order):
        raise ValueError("raking.upper_bounds must map known column names to rules")
    support = {
        k: _upper_bound(schema, k, order[: order.index(k)], rule)
        for k, rule in upper_bounds.items()
    }
    model = RakingGenerator(
        schema,
        parents,
        stratum=stratum,
        support=support,
        smoothing=smoothing,
        iterations=iterations,
        bins=bins,
        balanced=balanced,
    ).fit(train)
    constraints = ConstraintEngine(schema)
    exact_rows = train.drop_duplicates() if reject_exact else None
    profiles = None
    if profile_exclude is not None:
        if not isinstance(profile_exclude, list) or not set(profile_exclude) < set(order):
            raise ValueError("profile_exclude must leave at least one known profile column")
        profiles = train.drop(columns=profile_exclude).drop_duplicates(keep=False)

    rng = np.random.default_rng(seed)
    accepted = []
    if balance_by is not None and not isinstance(balance_by, list):
        raise ValueError("raking.balance_by must be a list")
    if balance_by:
        # Sort for stable quotas and retain missing levels as their own groups.
        ids, levels = _balance_keys(train, balance_by).factorize(sort=True)
        allocation = balanced_draw(np.bincount(ids) / len(train), rows, rng)
        remaining = np.bincount(allocation, minlength=len(levels))
    else:
        remaining = np.array([rows])
    report = {
        "method": "raking",
        "dataset": schema.name,
        "training_rows": len(train),
        "rows": rows,
        "seed": seed,
        "generation_order": order,
        "parents": model.parents,
        "stratum": stratum,
        "smoothing": smoothing,
        "iterations": iterations,
        "bins": bins,
        "balanced": balanced,
        "upper_bounds": upper_bounds,
        "balance_by": balance_by,
        "reject_exact": reject_exact,
        "profile_exclude": profile_exclude,
        "drawn": 0,
        "drawn_exact_matches": 0 if reject_exact else None,
        "drawn_singleton_profiles": 0 if profiles is not None else None,
        "drawn_hard_violations": 0,
    }
    size = min(5000, max(1024, rows))
    for attempt in range(10 + rows // 2500):
        batch = model.sample(size, seed=seed if not attempt else int(rng.integers(2**32)))
        invalid = constraints.hard_violation_rows(constraints.violation_masks(batch), len(batch))
        report["drawn"] += len(batch)
        report["drawn_hard_violations"] += int(invalid.sum())
        for reference, counter in (
            (exact_rows, "drawn_exact_matches"),
            (profiles, "drawn_singleton_profiles"),
        ):
            if reference is not None:
                matches = _matches(batch, reference)
                report[counter] += int(matches.sum())
                invalid |= matches
        eligible = batch.loc[~invalid]
        groups = (
            levels.get_indexer(_balance_keys(eligible, balance_by))
            if balance_by
            else np.zeros(len(eligible), dtype=int)
        )
        for group_id, group in eligible.groupby(groups):
            if group_id < 0:  # Unobserved combination of balancing keys.
                continue
            take = min(len(group), remaining[group_id])
            if take:
                accepted.append(group.head(take))
                remaining[group_id] -= take
        if not remaining.any():
            output = pd.concat(accepted, ignore_index=True)
            return output.iloc[rng.permutation(rows)].reset_index(drop=True), report
    raise RuntimeError(
        f"Too few novel or valid rows after screening ({remaining.sum()} outstanding). "
        "Check hard constraints, reject_exact, profile_exclude and balance_by."
    )
