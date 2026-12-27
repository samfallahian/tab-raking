# Neural baseline exports

The paper compares Tab Raking with saved CTGAN, TabSyn and TabularARGN releases. Run the commands below from the Tab Raking repository root. The standard project environment is sufficient. No neural framework, GPU or model checkpoint is needed to reproduce the reported tables.

```sh
python -m pip install -e .
python paper/experiments/make_tables.py
```

The table builder reads aggregate scores under [paper/experiments/results](../paper/experiments/results/). It works even if the full exports are unavailable. The [research protocol](../paper/experiments/README.md) explains each experiment and how to evaluate a new external release.

## Verify the saved releases

```sh
python paper/experiments/external.py verify
```

This reads the files under [output/](output/) and checks 21 exports against the sizes and SHA-256 hashes recorded in the matched results. It also checks the dataset name, seed and fitting row count in each manifest. Use `--archive /path/to/root` for a separate checkout containing `baselines/output/`. Verification does not require the real data.

| Model | Export and manifest relative to `output/` | Original training notes |
| --- | --- | --- |
| CTGAN | `ctgan/NAME.csv` and `NAME.run.json` | [Conditional GAN](ctgan/README.md) |
| TabSyn | `tabsyn/NAME.csv` and `NAME.prep.json` | [Latent diffusion](tabsyn/README.md) |
| TabularARGN | `tabularargn/NAME.csv` and `NAME.run.json` | [Autoregressive model](tabularargn/README.md) |

For Online Shoppers, TabularARGN kept its output in `tabularargn/mostlyai_home/synthetic-datasets/`. The verifier follows the generator ID to the completed seed-17 export and checks the original `ZIP/synthetic-csv-data.zip`. Retain the matching `synthetic-dataset.json` alongside that ZIP.

## Recompute query errors from saved rows

With the original CSV variant in `data/`, verify a single dataset first.

```sh
python paper/experiments/external.py verify --rescore --datasets adult
```

Use `--rescore` without a dataset list for all seven tables. Use `--data-dir PATH` for source CSVs stored elsewhere. The script verifies the input file and split fingerprints, samples 5,000 rows without replacement from each export with random state 17 and checks the one-, two- and three-way TV scores. It never writes over saved results.

- The original exports contain 20,000 rows each, or 50,000 for Credit Card Fraud. The adjacent `.eval.json` files describe earlier evaluations. The manuscript uses the matched 5,000-row scores instead.
- Each method has one saved fit per dataset. The five-subsample sensitivity analysis measures variation within the same export.
- CTGAN and TabSyn use numeric missingness indicators for `total_bedrooms`, `pdays` and `ca` on the relevant datasets. TabularARGN models missingness internally. TabSyn can reserve part of the supplied fitting set for validation.
- Heart Disease requires the 302-row Cleveland source variant. Its recipe and schema are included. Conditional-tree outputs are separate from these three neural archives.
- The research supplement contains code, schemas, file fingerprints and aggregate results. It excludes training records, generated records, model files and SDK state. Review permissions and contents before distributing any local output directory.

## Training provenance

The original preparation and training scripts in this folder import `tabjepa` and use its configuration layout. Installing Tab Raking alone does not provide that environment. The model-specific notes and [historical environment guide](TRAINING.md) describe how the exports were produced. Keep the saved outputs intact when experimenting with other fits.
