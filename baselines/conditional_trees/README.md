# Conditional-tree baseline

The generator orders columns using the fitting data, trains a decision-tree ensemble for each column, and samples observed target values from the selected leaves. Its output uses the schema's numeric bounds and repairs declared mappings and conditional missingness.

Run from the Tab Raking repository root with the [benchmark environment and source data](../README.md#set-up-tab-raking).

```sh
python -m baselines.conditional_trees.run_conditional_trees --dataset bank_marketing \
  --output outputs/release-rerun/trees/bank_marketing.csv
```

The defaults use seed 17, 12 trees, maximum depth 5, minimum leaf size 20, and bootstrap fraction 0.8. The runner writes the synthetic CSV and a neighboring `.run.json` with the split seed, tree settings, and repair counts. The [matched release workflow](../README.md#rerun-the-matched-release-study) reads these files and evaluates 5,000 rows per method.
