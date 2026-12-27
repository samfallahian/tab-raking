# TabularARGN baseline (MOSTLY AI Synthetic Data SDK)

> These are historical training notes for the original TabJEPA checkout. For this paper, follow the [saved-output instructions](../README.md). The commands below assume the [original environment](../TRAINING.md) and may overwrite archived files.

Autoregressive network over encoded columns with native missing-value support.

- Upstream: <https://github.com/mostly-ai/mostlyai>
- Verified against: **mostlyai 6.1.4** / **mostlyai-engine 2.7.0**. Every claim below
  was read from those tags' source.
- Papers: TabularARGN, [arXiv:2501.12012](https://arxiv.org/abs/2501.12012); SDK,
  [arXiv:2508.00718](https://arxiv.org/abs/2508.00718).

## 1. Install

Needs its own environment, and note the Python cap — **3.11, 3.12 or 3.13 only**
(`requires-python = ">=3.11,<3.14"`). This is the tightest constraint of the three
baselines and is why they cannot share a venv with TabSyn (which wants 3.10).

```bash
python3.12 -m venv .venv-argn
source .venv-argn/bin/activate

pip install -U 'mostlyai[local]==6.1.4'
pip install -e '.[dev]'          # from the repo root, for tabjepa
```

`local` is an **extra, not a package**: `mostlyai-sdk` and `mostlyai-local` do not
exist on PyPI. Without the extra you get
`APIError: LOCAL mode requires additional packages to be installed`.

**That error does not actually mean the packages are missing.**
`check_local_mode_available` wraps the local-mode import in a bare `except ImportError`,
and `ModuleNotFoundError` subclasses `ImportError` — so a dependency that is installed
but *broken* produces the identical message, and re-running the install fixes nothing.
The import chain is `mostlyai.sdk._local.server` -> `mostlyai/engine/_language/lstm.py`
-> `from transformers import PreTrainedModel`, and transformers itself re-raises
anything out of `transformers.modeling_utils` — including `RuntimeError` — as the
opaque `Could not import module 'PreTrainedModel'`. The real culprit is almost always
the torch stack. To see it:

```bash
.venv-argn/bin/python -c 'import transformers.modeling_utils'
```

The runner does this for you: `connect()` catches that `APIError` and prints which
module actually failed, with the full cause chain, the interpreter path and the
installed versions.

Never run `-U` **without the version pin**. `mostlyai-engine` pins `torch>=2.13,<2.14`
but `transformers>=5.5.3` with no upper bound, so `pip install -U 'mostlyai[local]'`
upgrades the whole tree and can leave `torchvision`/`torchaudio` built against a
different torch than the one it just resolved — exactly the `RuntimeError` case above.
`-U` with `==6.1.4` (as in the install block) is fine. To repair a tree already broken
this way, reinstall the torch trio as one resolution:

```bash
pip install --force-reinstall 'mostlyai[local]==6.1.4'
```

You do **not** need `mostlyai[local-gpu]`. The only difference between the two extras
is `mostlyai-engine[gpu]`, whose contents are `bitsandbytes` and `vllm` — both only
relevant to LLM fine-tuning, not to TabularARGN. Plain `mostlyai[local]` pulls
`torch>=2.13,<2.14` and will use CUDA if a CUDA wheel is installed.

**Install `torch`, `torchvision` and `torchaudio` in a single resolution, from a
single index.** All three ship a compiled extension linked against a specific libtorch
ABI, so a CPU torch next to a CUDA torchvision imports fine and then fails at first use
with `RuntimeError: operator torchvision::nms does not exist` — which surfaces here as
the bogus "additional packages" error, because `transformers.modeling_utils` imports
torchvision. Note the trio is needed even though TabularARGN uses none of it.

GPU (the default Linux wheels are CUDA-enabled):

```bash
pip uninstall -y torch torchvision torchaudio
pip install 'torch>=2.13,<2.14' 'torchvision>=0.28,<0.29' 'torchaudio>=2.11,<2.12'
```

CPU-only on Linux — pin **all three** to `+cpu`, and use `--index-url`, not
`--extra-index-url`. The latter is additive: it leaves default PyPI in play, so
torchvision silently resolves to a CUDA build and you get the mismatch above.

```bash
pip uninstall -y torch torchvision torchaudio
pip install torch==2.13.0+cpu torchvision==0.28.0+cpu torchaudio==2.11.0+cpu \
    --index-url https://download.pytorch.org/whl/cpu
pip install -U 'mostlyai[local]==6.1.4'
```

Verify the trio agrees before training:

```bash
.venv-argn/bin/python -c 'import torch, torchvision, torchaudio; \
    print(torch.__version__, torchvision.__version__, torch.cuda.is_available()); \
    import torchvision.ops; print(torchvision.ops.nms)'
```

Pin the version. 6.1.2, 6.1.3 and 6.1.4 all shipped within about ten hours of each
other, so an unpinned install can move the API under you.

## 2. Run

Everything is local and offline — no account, no API key. In v6 there is no `api_key`
parameter at all; a tutorial showing `MostlyAI(api_key=...)` is for v5 and raises
`TypeError`.

```bash
python -m baselines.tabularargn.run_tabularargn --dataset bank_marketing
python -m baselines.tabularargn.run_tabularargn --dataset bank_marketing --stage sample

for d in adult california_housing bank_marketing heart_disease \
         online_shoppers magic_gamma creditcard_fraud; do
  python -m baselines.tabularargn.run_tabularargn --dataset "$d" || echo "FAILED: $d"
done
```

Outputs: `baselines/output/tabularargn/<dataset>.{csv,run.json,eval.json}`. The SDK's
own state (generators, logs) lives under
`baselines/output/tabularargn/mostlyai_home/`, and each trained generator is also
exported as a zip to `.../generators/`.

## 3. What the configs contain

`configs/<dataset>.json` holds a `generator_config` — a real `GeneratorConfig` payload
minus the DataFrame, which the runner injects. Generated from `metadata/<dataset>.yaml`
by `python -m baselines.make_inputs`.

Every column is declared explicitly with a `model_encoding_type`:

| TabJEPA kind | `model_encoding_type` |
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
| `enable_model_report` | `false` | Pure overhead; we score with TabJEPA's evaluator. |
| `random_state` | `17` | Matches the TabJEPA seed. |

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

## 4. Missing values — no deviation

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

## 5. Things that will surprise you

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

## 6. Evaluation

`--stage evaluate` calls `baselines/common/evaluate.py`, which uses
`tabjepa.evaluation.evaluate_data` against `artifacts/<dataset>/holdout.csv` — the
same reference rows, metric code and seed as a TabJEPA run.
