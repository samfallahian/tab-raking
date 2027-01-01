# TabularARGN baseline (MOSTLY AI Synthetic Data SDK)

Use the [benchmark guide](../README.md#verify-and-rescore-the-neural-baseline-exports) to reproduce the published comparison from saved exports. Run the training commands from the Tab Raking repository root.

Autoregressive network over encoded columns with native missing-value support.

- Upstream: <https://github.com/mostly-ai/mostlyai>
- Training versions: **mostlyai 6.1.4** and **mostlyai-engine 2.7.0**.
- Papers: TabularARGN, [arXiv:2501.12012](https://arxiv.org/abs/2501.12012); SDK,
  [arXiv:2508.00718](https://arxiv.org/abs/2508.00718).

## 1. Install and run

Follow the [TabularARGN environment and run commands](../README.md#train-fresh-neural-baselines).
The Python 3.12 environment uses the SDK's `local` extra. Training and
generation run locally with no account or API key.

Use compatible torch, torchvision, and torchaudio builds from the same index.
If local-mode imports fail, these checks show the underlying dependency error and
whether CUDA is available.

```sh
.venv-argn/bin/python -c 'import transformers.modeling_utils'
.venv-argn/bin/python -c 'import torch, torchvision, torchaudio; print(torch.__version__, torchvision.__version__, torchaudio.__version__, torch.cuda.is_available())'
```

For Linux CPU-only wheels, install the matching trio in the fresh ARGN environment
before installing the SDK from the benchmark guide.

```sh
uv pip install --python .venv-argn/bin/python --index-url https://download.pytorch.org/whl/cpu \
  'torch==2.13.0+cpu' 'torchvision==0.28.0+cpu' 'torchaudio==2.11.0+cpu'
```

Pass `--stage sample` to reuse a trained generator.

```sh
.venv-argn/bin/python -m baselines.tabularargn.run_tabularargn --dataset bank_marketing --stage sample \
  --output-dir outputs/training/tabularargn
```

Outputs are `<output-dir>/<dataset>.{csv,run.json,eval.json}`. The SDK
stores its local state under `mostlyai_home/` and exports each trained generator
to `generators/` within the same method directory.

## 2. What the configs contain

`configs/<dataset>.json` holds a `generator_config` — a real `GeneratorConfig` payload
minus the DataFrame, which the runner injects. Generated from `metadata/<dataset>.yaml`
by `python -m baselines.make_inputs`.

Every column is declared explicitly with a `model_encoding_type`:

| Schema kind | `model_encoding_type` |
|---|---|
| `continuous`, `count` | `TABULAR_NUMERIC_AUTO` |
| `categorical`, `boolean`, `ordinal` | `TABULAR_CATEGORICAL` |

Nothing is left as `AUTO` **on purpose**. `SourceTableConfig.add_model_configuration`
routes a column to the tabular model if it is `TABULAR_*` *or* `AUTO`, and to the
language model if it is `LANGUAGE_*` *or* `AUTO` — so a single `AUTO` column trains an
LSTM alongside TabularARGN and changes what is being benchmarked.

`ordinal` maps to `TABULAR_CATEGORICAL` because the SDK has no ordinal encoder;
`TABULAR_NUMERIC_*` on a label column would invent a metric that does not exist.

### Model configuration

| Setting | Value | Why |
|---|---|---|
| `model` | `MOSTLY_AI/Medium` | vendor default |
| `max_epochs` | `100` | vendor default |
| `max_training_time` | `180` min (480 creditcard, 30 heart) | The vendor default is **14400 minutes — ten days**, which is no bound at all for an unattended run. |
| `value_protection` | **`false`** | See below. The one setting that must not stay at its default. |
| `enable_flexible_generation` | `true` | Vendor default, kept. `false` is documented to raise accuracy (fixed rather than permuted column order) and disables only seeding/imputation/rebalancing, which this benchmark does not use — a reasonable ablation, but the default is the more defensible headline number. |
| `enable_model_report` | `false` | Pure overhead; we score with Tab Raking's evaluator. |
| `random_state` | `17` | Matches the benchmark split seed. |

### Why `value_protection: false` is not optional here

With it on (the default) the engine does two things that corrupt a fidelity
measurement:

1. **Clamps every numeric column** to its k-th smallest and k-th largest observed
   value, where k is a *random* integer in `[5, 8)` drawn per column
   (`analyze_reduce_numeric`, `get_stochastic_rare_threshold`). The tails are simply
   removed — and California Housing's censoring spike and MAGIC's heavy tails are
   exactly what we are trying to measure.
2. **Collapses rare categories** into the literal string `_RARE_`. With the default
   `rare_category_replacement_method: "CONSTANT"`, `fix_rare_token_probs` only zeroes
   that token's probability when there are no rare categories — so the string
   `_RARE_` is emitted into the generated data, where our evaluator correctly scores
   it as an invented category. California Housing's `ISLAND` (5 rows of 20,640) would
   vanish this way.

If you ever need protection on, set `rare_category_replacement_method: "SAMPLE"` so
rare values are replaced by draws from real categories rather than a sentinel string.
The runner checks the generated output for `_RARE_` and warns loudly if it appears.

## 3. Missing values — no deviation

This is the only baseline that needs no workaround. Every tabular encoder computes a
`has_nan` statistic during analysis and adds a dedicated null token when needed:

- `TABULAR_CATEGORICAL` prepends `<<NULL>>` to the vocabulary; `encode` maps NaN to it
  and `decode` maps it back to `pd.NA`.
- `TABULAR_NUMERIC_DISCRETE` / `_BINNED` use the same null token.
- `TABULAR_NUMERIC_DIGIT` carries a separate binary `nan` sub-column.

So `bank_marketing`'s 75%-null `pdays`, `california_housing`'s `total_bedrooms` and
`heart_disease`'s `ca`/`thal` are all modelled and reproduced as nulls, with no
indicator columns. CTGAN and TabSyn both need the encoding in
`baselines/common/nulls.py`; deliberately not applying it here would otherwise remove
a capability this model actually has.

## 4. SDK behavior

- **Unknown config keys are ignored, not rejected.** `CustomBaseModel.__warn_extra_fields__`
  emits a `logging.warning` and drops them, so `max_epoch` instead of `max_epochs`
  silently gives you the default. The runner installs a log handler that catches this
  and prints a loud warning after training.
- **`generate(seed=...)` is not a random seed.** It means *seed data* — conditioning
  rows. The random seed is `random_state`, and it lives at the top level of the
  config, a sibling of `tables`.
- **`size=` and a `config` containing `tables` conflict.** `harmonize_sd_config` skips
  the size injection when `config.tables` is present, so the runner sets
  `sample_size` inside the table configuration rather than passing `size=`.
- **`mostly.train(data=df)` silently names the table `"data"`.** The configs depend on
  that name; do not rename it.
- **Default `sample_size` is the source table's row count**, not 1 — but
  `mostly.probe()` defaults to 1. The runner always sets it explicitly.
- Decoders return nullable dtypes (`string`, `pd.NA`), so
  `baselines/common/postprocess.py` normalises them against the training frame before
  writing.

## 5. Evaluation

`--stage evaluate` runs the Tab Raking evaluator against the holdout from the dataset recipe. Use the [matched benchmark protocol](../README.md#verify-and-rescore-the-neural-baseline-exports)
for the published 5,000-row comparison.
