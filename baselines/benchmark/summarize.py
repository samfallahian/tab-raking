"""Validate aggregate benchmark records and export summary CSVs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import NAMES, RESULTS, ROOT, STUDY


METHODS = ["raking", "balanced", "copula", "ctgan", "tabsyn", "tabularargn", "conditional_trees"]
CELLS = [("fixed", False), ("fixed", True), ("batch", False), ("batch", True)]


def read_grid(frame, **axes):
    expected = pd.MultiIndex.from_product(axes.values(), names=list(axes))
    data = frame.set_index(list(axes), verify_integrity=True)
    unexpected = data.index.symmetric_difference(expected)
    if not unexpected.empty:
        raise ValueError(f"Unexpected or missing records: {unexpected}")
    return data.loc[expected].reset_index()


def read_runs(results, prefix, datasets):
    return pd.concat([pd.read_csv(results / f"{prefix}-{key}.csv") for key in datasets])


def mechanism(results, output):
    study = read_grid(read_runs(results, "factorial", STUDY), dataset=STUDY,
                      seed=[301, 302, 303], draw=[17, 42, 123],
                      method=["fixed", "batch"], balanced=[False, True])
    metrics = ["expected_margin_tv", "sampled_margin_tv", "count_mse", "iid_risk",
               "tv1", "tv2", "tv3", "hard_validity"]
    if not np.isfinite(study[metrics]).all().all() or not study.sample_rows.eq(5000).all():
        raise ValueError("Invalid mechanism metrics or batch size")
    means = study.groupby(["method", "balanced"])[metrics].mean().loc[CELLS]
    means.to_csv(output / "mechanism.csv")

    paired = study.pivot(index=["dataset", "seed", "draw"], columns=["method", "balanced"],
                         values="tv2")
    data = paired.groupby(level="dataset").mean().loc[STUDY, CELLS]
    data.columns = ["fixed_iid", "fixed_race", "batch_iid", "batch_race"]
    delta = paired["batch", False] - paired["batch", True]
    splits = delta.groupby(level=["dataset", "seed"])
    split_means = splits.mean().groupby(level="dataset")
    data["race_gain"] = split_means.mean()
    data["split_sd"] = split_means.std()
    data["mean_draw_sd"] = splits.std().groupby(level="dataset").mean()
    data["splits_with_gain"] = split_means.apply(lambda values: values.gt(0).sum())
    data.to_csv(output / "ablation.csv")

    older = read_grid(read_runs(results, "ablation", STUDY), dataset=STUDY,
                      seed=[201, 202, 203], method=["independent", "single", "fixed", "batch"])
    older.groupby(["dataset", "method"]).tv2.mean().unstack().to_csv(output / "controls.csv")

    parity = pd.read_csv(results / "parity.csv")
    parity.groupby(["strength", "method"])[["pair_tv", "joint_tv"]].mean().to_csv(
        output / "parity.csv"
    )
    return study


def alternatives(results, output, study):
    axes = dict(dataset=STUDY, seed=[301, 302, 303], draw=[17, 42, 123])
    data = read_runs(results, "controls", STUDY)
    if not data.rows.isin([1024, 5000, 20000]).all():
        raise ValueError("Unexpected proposal size")
    small_large = read_grid(data[data.rows != 5000], **axes, rows=[1024, 20000],
                            mode=["iid", "race32"])
    extra = read_grid(data[data.rows == 5000], **axes,
                      mode=["cdf", "random", "race8", "race128", "race32", "full"])
    comparators = read_grid(pd.read_csv(results / "comparators.csv"), **axes,
                            mode=["tree", "dirichlet"])
    if not comparators.rows.eq(5000).all():
        raise ValueError("Unmatched comparator sizes")
    batch = read_grid(study[study.method == "batch"], **axes, balanced=[False, True])
    batch = batch.rename(columns={"count_mse": "risk", "iid_risk": "iid",
                                  "sampled_margin_tv": "sampled", "sample_rows": "rows"})
    metrics = ["tv1", "tv2", "tv3", "risk", "iid", "sampled"]
    replay = extra[extra["mode"] == "race32"]
    np.testing.assert_allclose(replay[metrics], batch[batch.balanced][metrics], atol=1e-12, rtol=0)
    bounds = read_grid(pd.read_csv(results / "bounds.csv"), dataset=STUDY,
                       seed=[301, 302, 303], draw=[17])
    np.testing.assert_allclose(bounds[["observed", "iid"]],
                               replay[replay.draw == 17][["risk", "iid"]], rtol=0, atol=1e-12)
    if not bounds.lower.between(0, bounds.iid).all():
        raise ValueError("Invalid variance bound")
    if not (bounds.harm_1pct.between(0, bounds.cells).all() and
            bounds.harm_10pct.between(0, bounds.harm_1pct).all() and
            np.isfinite(bounds[["worst", "cdf_gain"]]).all().all()):
        raise ValueError("Invalid CDF variance diagnostics")

    bounds["upper"] = bounds.iid - bounds.lower
    bound_means = bounds.groupby("dataset")[["iid", "lower", "upper", "observed"]].mean()
    bound_means.loc["mean"] = bound_means.mean()
    bound_means.to_csv(output / "bounds.csv")

    panels = pd.concat([batch[~batch.balanced].assign(mode="iid"), extra, comparators, small_large])
    if not (np.isfinite(panels[metrics[:3]]).all().all() and
            np.isfinite(panels.loc[panels["mode"] != "tree", metrics]).all().all()):
        raise ValueError("Non-finite control metric")
    normal = panels[panels.rows == 5000]
    means = normal.groupby("mode")[metrics].mean()
    by_split = normal.groupby(["dataset", "seed", "mode"]).tv2.mean().unstack()
    means["splits_with_lower_tv2_than_race32"] = by_split.lt(by_split.race32, axis=0).sum()
    means.to_csv(output / "alternatives.csv")
    by_split.groupby(level="dataset").mean().to_csv(output / "bydataset.csv")

    sizes = panels[panels["mode"].isin(["iid", "race32"])]
    losses = sizes.groupby(["rows", "dataset", "mode"]).tv2.mean().unstack()
    gains = (losses.iid - losses.race32).unstack()
    gains["mean"] = gains.mean(axis=1)
    gains.to_csv(output / "sizes.csv")


def release(results, output):
    raw = read_runs(results, "matched", NAMES)
    tv = raw.pivot(index="dataset", columns="method", values="tv2").loc[STUDY]
    excess = tv[["balanced", "tabsyn", "tabularargn"]].sub(tv.fit_reference, axis=0)
    if not np.isfinite(excess).all().all():
        raise ValueError("Incomplete real-subsample comparison")
    excess.to_csv(output / "excess.csv")
    frame = pd.concat([raw[raw.method != "fit_reference"], pd.read_csv(results / "copula.csv")])
    data = read_grid(frame, dataset=NAMES, method=METHODS)
    metrics = ["tv1", "tv2", "tv3", "retention", "boosted_auc", "hard_validity", "utility"]
    if not np.isfinite(data[metrics]).all().all() or not data.sample_rows.eq(5000).all():
        raise ValueError("Missing benchmark score or unmatched release size")
    for key in ("test_indices_sha256", "train_indices_sha256", "fit_rows", "test_rows"):
        if data[key].isna().any() or not data.groupby("dataset")[key].nunique().eq(1).all():
            raise ValueError(f"Unmatched {key}")

    by_method = data.set_index(["dataset", "method"])
    balanced = by_method.xs("balanced", level="method")
    for metric in metrics:
        matrix = by_method[metric].unstack().loc[list(NAMES), METHODS]
        if metric == "utility":
            matrix.insert(0, "metric", balanced.utility_metric)
            matrix["real_fit_utility"] = balanced.real_fit_utility
        if metric in ("tv1", "tv2", "tv3"):
            matrix.loc["mean"] = matrix.mean()
        matrix.to_csv(output / f"{metric}.csv")
    costs = balanced[["fit_rows", "test_rows", "proposals", "hard_invalid_proposals",
                      "exact_match_proposals"]].copy()
    costs["raking_seconds"] = by_method.xs("raking", level="method").wall_seconds
    costs["balanced_seconds"] = balanced.wall_seconds
    costs.to_csv(output / "costs.csv")

    stable = read_grid(pd.read_csv(results / "stability.csv"), dataset=NAMES,
                       method=[m for m in METHODS if m != "copula"], seed=[17, 42, 123, 2026, 31415])
    seeded = stable[stable.seed == 17].set_index(["dataset", "method"])
    np.testing.assert_allclose(seeded[["tv1", "tv2", "tv3"]],
                               by_method.loc[seeded.index, ["tv1", "tv2", "tv3"]])
    stable.groupby(["dataset", "method"]).tv2.agg(["mean", "std"]).to_csv(output / "stability.csv")

    sensitivity = read_grid(pd.read_csv(results / "resolution.csv"), dataset=NAMES,
                            method=["balanced", "tabsyn", "tabularargn"], bins=[4, 8, 16, 32])
    primary = sensitivity[sensitivity.bins == 8].set_index(["dataset", "method"])
    np.testing.assert_allclose(primary.tv2, by_method.loc[primary.index, "tv2"])
    sensitivity.groupby(["bins", "method"])[["tv2", "nonedge_tv"]].mean().to_csv(
        output / "resolution.csv"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS, help="Directory of aggregate CSVs")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/benchmark-summary")
    parser.add_argument("--study", choices=("all", "mechanism", "release"), default="all")
    args = parser.parse_args()
    if args.output.resolve() in {args.results.resolve(), RESULTS.resolve()}:
        parser.error("--output must differ from the input and archived results directories")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.study in ("all", "mechanism"):
        study = mechanism(args.results, args.output)
        alternatives(args.results, args.output, study)
    if args.study in ("all", "release"):
        release(args.results, args.output)
    print(f"Wrote benchmark summaries to {args.output}")


if __name__ == "__main__":
    main()
