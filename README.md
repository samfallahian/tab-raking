# Tab Raking

Generate synthetic rows from a CSV and a dataset schema. Tab Raking fits empirical frequency tables on CPU without neural training, calibrates draws to selected pairwise relationships, and evaluates the output against a held-out split. It supports mixed numeric, categorical, and date columns, structural missingness, and row-level constraints.

Read the preprint on arXiv, [*Reducing Count Error in Synthetic Tables with Raking and Coupled Sampling*](https://arxiv.org/abs/2612.43994), or jump to the [citation](#citation).

## Quick start

With Python 3.10 or newer, run from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .

tabraking-generate --config examples/stations.yaml --rows 500 --output outputs/stations.csv
tabraking-evaluate --generated outputs/stations.csv --output outputs/stations.evaluation.json
```

The example uses fictional station measurements. Generation writes the synthetic CSV and a `stations.run.json` manifest that records the split, sampler settings, and fingerprints. Evaluation uses the manifest to verify the sample and reconstruct the holdout. Keep the source CSV, metadata, recipe, and manifest available if you want to reevaluate the sample. If you move the recipe, supply its new location with `--config`.

## Use your data

1. Define column types, missing-value rules, and constraints in a [metadata file](docs/configuration.md#metadata).
2. Create a [recipe](docs/configuration.md#recipe) with paths to the CSV and metadata. Relative paths resolve from the recipe's directory.
3. Run the commands above with your recipe and output paths. The default split holds out 20% of source rows. The recipe's `seed` controls that split. Each command's `--seed` controls its own randomness.

The [dataset recipes](configs/) and [schemas](metadata/) cover Adult, Bank Marketing, California Housing, Claims, Credit Card Fraud, Heart Disease, MAGIC Gamma, and Online Shoppers. For those recipes, supply the CSV variant described in its metadata at the path under `data/`, or edit `csv_path` to point to your copy. Dataset sources and attribution are recorded in the metadata.

### Evaluate an external synthetic CSV

A supplied synthetic CSV needs a header, comma-separated values, the modeled columns, and blank cells for missing values. Use your own disjoint reference if a verified generation manifest is unavailable.

```sh
tabraking-evaluate --generated other.csv --real holdout.csv --metadata schema.yaml \
  --output outputs/other.evaluation.json --detection-repeats 20
```

The explicit reference uses the metadata's source CSV settings. You are responsible for selecting held-out rows in this mode. See [evaluation metrics](docs/evaluation.md) for help interpreting the report.

## How generation works

The sampler takes columns in dependency order. For each column, it estimates its distribution and how it changes with selected earlier columns. Across a batch, it iteratively adjusts sampling probabilities to match those pairwise margins. Continuous values are sampled within empirical quantile bins with separate mass at zero and missing values. Counts and dates draw observed values. Proposals that violate a hard rule or match a fitting row under exact-match screening are redrawn.

For lower sampling noise in multi-parent columns, set `balanced: true` under `raking` in the recipe. This coordinates draws across rows with similar parent codes. Independent multi-parent draws remain the default. See the [study and reproduction guide](paper/experiments/README.md) for the comparison.

For direct use from Python, import `load_metadata`, `generate_raking`, and `evaluate_data` from `tabraking`. The [Python example](docs/evaluation.md#python) shows how to keep fitting and evaluation rows disjoint.

Run the test suite with `python -m pip install -e '.[dev]'` followed by `python -m pytest`.

## Citation

If you use Tab Raking or its code in your research, please cite the [arXiv preprint](https://arxiv.org/abs/2612.43994).

```bibtex
@misc{fallahian2026tabraking,
  author        = {Fallahian, Hesam},
  title         = {Reducing Count Error in Synthetic Tables with Raking and Coupled Sampling},
  year          = {2026},
  eprint        = {2612.43994},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2612.43994},
  url           = {https://arxiv.org/abs/2612.43994}
}
```
