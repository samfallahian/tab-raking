# TabSyn baseline

> These are historical training notes for the original TabJEPA checkout. For this paper, follow the [saved-output instructions](../README.md). The commands below assume the [original environment](../TRAINING.md) and may overwrite archived files.

TabSyn applies latent diffusion to a learned representation of mixed-type rows.

- Upstream: <https://github.com/amazon-science/tabsyn>
- Paper: Zhang, H. et al. (2024), *Mixed-Type Tabular Data Synthesis with Score-based
  Diffusion in Latent Space*, ICLR. [arXiv:2310.09656](https://arxiv.org/abs/2310.09656)

## 1. Install

TabSyn is a research repo, not a package: you clone it and run scripts from its root.
It wants **Python 3.10**, which is why it cannot share an environment with the
TabularARGN baseline (3.11–3.13).

```bash
git clone https://github.com/amazon-science/tabsyn.git ~/sources/tabsyn
cd ~/sources/tabsyn

conda create -n tabsyn python=3.10 -y && conda activate tabsyn
# or: python3.10 -m venv .venv && source .venv/bin/activate

pip install torch torchvision torchaudio     # match your CUDA target
pip install -r requirements.txt              # often fails; see pitfalls below
pip install 'scikit-learn<1.4'               # see pitfalls below

# and, so the wrapper can reach tabjepa for the schema/split/evaluator
pip install -e /path/to/tab-jepa
```

Known pitfalls, all read from the repo:

- **`sklearn<1.4`.** `src/data.py:315` uses `OneHotEncoder(..., sparse=False)`;
  `sparse` was renamed in 1.2 and removed in 1.4. Only the SMOTE path reaches it, but
  `OrdinalEncoder`'s NaN handling is version-sensitive too, so pin it.
- **`requirements.txt` pins `sdmetrics==0.11.1` and `peft==0.9.0`**, which commonly
  fail to co-resolve on a current pip — and when resolution fails, pip installs
  *nothing*, so you end up with an empty environment and no obvious error. Only these
  are needed for the training path; the rest (`kaggle`, `sdmetrics`, `prdc`, `rdt`,
  `xlrd`) serve upstream's `eval/` and `baselines/` scripts, which we do not use:

  ```bash
  pip install icecream tomli tomli-w category_encoders 'scikit-learn<1.4' scipy tqdm
  pip install libzero --no-deps 'pynvml<12'      # the `zero` module; read the next bullet
  ```

- **Do not `pip install zero`, and do not install `libzero` with its dependencies.**
  `requirements.txt` lists `zero`, but the package under that name on PyPI is a
  *linear circuit simulator* (0.9.2) — unrelated to the `zero.random` / `zero.iter_batches`
  API that `src/deep.py:135-146` calls. The package upstream actually means is
  **`libzero`** (0.0.8), which installs as the module `zero`. Its own metadata pins
  `torch>=1.7,<2` and `numpy>=1.18,<2`, so a plain `pip install libzero` silently
  *downgrades torch below 2.0* and breaks the environment — hence `--no-deps`. With
  `--no-deps` you must add `pynvml` yourself, because `zero/__init__.py` does
  `from . import hardware` and `zero/hardware.py:6` imports it at module level; pin
  `<12`, since 11.5.3 is the last self-contained release (12+ is a shim over
  `nvidia-ml-py`).

  Nothing on our path ever *calls* the `zero` API — it is only reached through
  `src/__init__.py`'s `from .deep import *`, and the three call sites live in a
  function the VAE and diffusion stages never invoke. The import just has to resolve.

- **`Module tabsyn.vae.main not found.` does not mean the module is missing.**
  `utils.py::execute_function` catches `ModuleNotFoundError` around the *whole
  transitive import* and prints only the top-level name, then `exit(1)`. Anything
  missing several levels down reports as this. The chain is `tabsyn/vae/main.py` ->
  `utils_train.py` -> `import src` -> `src/__init__.py`, which eagerly pulls
  `icecream` and then star-imports `src.data` (`category_encoders`), `src.deep`
  (`zero`) and `src.util` (`tomli`, `tomli_w`). To see the real error:

  ```bash
  cd ~/sources/tabsyn && python -c 'import tabsyn.vae.main'
  ```

  Note `process_dataset.py` succeeds regardless — it never imports `src` — so a broken
  environment first shows up at the VAE stage.
- **`src/__init__.py` calls `torch.set_num_threads(1)`** at import time, which
  materially slows CPU runs and is invisible unless you know to look. The same file
  calls `icecream.install()`, injecting `ic` into builtins.
- **The clone needs one two-character patch to train on modern torch.** Both training
  stages construct `ReduceLROnPlateau(..., verbose=True)` — `tabsyn/vae/main.py:115`
  and `tabsyn/main.py:54` — and `verbose` was deprecated and then removed from the LR
  schedulers, so a current torch raises
  `TypeError: ReduceLROnPlateau.__init__() got an unexpected keyword argument 'verbose'`.
  Patch both before starting, or the diffusion stage dies the same way *after* the
  VAE's 4000 epochs:

  ```bash
  cd ~/sources/tabsyn
  sed -i 's/, verbose=True)/)/' tabsyn/vae/main.py tabsyn/main.py
  grep -n 'ReduceLROnPlateau(' tabsyn/vae/main.py tabsyn/main.py
  ```

  This is the **only** upstream edit the pipeline requires, and it is safe to report as
  a faithful run: `verbose` merely printed a line whenever the LR was reduced, feeding
  no schedule, loss or gradient. (The no-modification guarantee in §3 is about
  *sampling*, which still touches nothing.) The other executed files — both trainers,
  their models, `diffusion_utils`, `latent_utils`, `utils_train`, `src/data.py`,
  `src/deep.py` — were scanned for numpy-2 removals and legacy `torch.cuda.amp` use
  and are clean; `verbose` is the only blocker.
- `eval/eval_quality.py` needs a *separate* `synthcity` environment. We do not use it
  — scoring goes through TabJEPA's evaluator.

## 2. Run

```bash
# 1. write our training split + Info JSON into the clone
python -m baselines.tabsyn.prepare_tabsyn --dataset bank_marketing --tabsyn-root ~/sources/tabsyn

# 2. from the clone root: preprocess, then the two training stages
cd ~/sources/tabsyn
python process_dataset.py --dataname bank_marketing
python main.py --dataname bank_marketing --method vae    --mode train
python main.py --dataname bank_marketing --method tabsyn --mode train

# 3. back in tab-jepa: sample at the shared row count, then evaluate
cd /path/to/tab-jepa
python -m baselines.tabsyn.sample_tabsyn --dataset bank_marketing --tabsyn-root ~/sources/tabsyn


for d in adult california_housing bank_marketing heart_disease \
         online_shoppers magic_gamma creditcard_fraud; do
  python -m baselines.tabsyn.prepare_tabsyn --dataset "$d" --tabsyn-root ~/sources/tabsyn || echo "FAILED: $d"
done

cd ~/sources/tabsyn

for d in adult california_housing bank_marketing heart_disease \
         online_shoppers magic_gamma creditcard_fraud; do
  python process_dataset.py --dataname "$d" || echo "FAILED: $d"
done

for d in adult california_housing bank_marketing heart_disease \
         online_shoppers magic_gamma creditcard_fraud; do
  python main.py --dataname "$d" --method vae    --mode train
done

for d in adult california_housing bank_marketing heart_disease \
         online_shoppers magic_gamma creditcard_fraud; do
  python main.py --dataname "$d" --method tabsyn    --mode train
done

cd /path/to/tab-jepa

for d in adult california_housing bank_marketing heart_disease \
         online_shoppers magic_gamma creditcard_fraud; do
  python -m baselines.tabsyn.sample_tabsyn --dataset "$d" --tabsyn-root ~/sources/tabsyn
done



for d in adult california_housing heart_disease \
         online_shoppers magic_gamma creditcard_fraud; do
  python main.py --dataname "$d" --method tabsyn    --mode train
done

```

Every command must run from the directory shown — TabSyn resolves `data/<name>` and
`synthetic/<name>` relative to the working directory. Stage 2 hard-depends on stage 1's
`tabsyn/vae/ckpt/<name>/train_z.npy`, so the order is mandatory.

**Budget the VAE stage.** `tabsyn/vae/main.py` hardcodes `num_epochs = 4000` with no
early stopping, so it always runs all 4000 epochs. The diffusion stage is
`num_epochs = 10001` but does early-stop with patience 500.

## 3. Why sampling goes through a wrapper

`python main.py --method tabsyn --mode sample` cannot produce what this comparison
needs:

| Upstream | Consequence |
|---|---|
| `tabsyn/sample.py:32`: `num_samples = train_z.shape[0]` | Always generates exactly the training-set row count. Its `--num-samples` flag is parsed in `utils.py:52` and never read. |
| `tabsyn/diffusion_utils.py:18`: `device='cuda:0'` default, never overridden | Sampling crashes on a CPU-only machine even with `--gpu -1`. |
| `sample.py:19` reads `--steps` into a local and never uses it | NFE is always 50. |

`sample_tabsyn.py` **modifies no upstream file**. It imports TabSyn's own
`get_input_generate`, `sample`, `split_num_cat_target` and `recover_data` and calls
them in the same order with the same arithmetic, passing `num_samples`, `num_steps`
and `device` — all three of which those functions already accept. The only line
reproduced verbatim is the latent de-normalisation `x_next * 2 + mean`, which inverts
the `(train_z - mean) / 2` in `tabsyn/main.py:35`; re-check it if you update the clone.

## 4. What `prepare_tabsyn.py` writes

`data/<dataset>/<dataset>.csv` is the TabJEPA **training split** — the same rows every
other baseline gets. `data/Info/<dataset>.json` is generated from the TabJEPA metadata
by `python -m baselines.make_inputs` and lives in `baselines/tabsyn/info/`.

```json
{
  "name": "bank_marketing",
  "task_type": "binclass",
  "header": "infer",
  "column_names": null,
  "num_col_idx": [0, 5, 9, 11, 12, 13, 14],
  "cat_col_idx": [1, 2, 3, 4, 6, 7, 8, 10, 15, 17],
  "target_col_idx": [16],
  "file_type": "csv",
  "data_path": "data/bank_marketing/bank_marketing.csv",
  "test_path": null
}
```

Points that are easy to get wrong:

- The three index lists are **positional into the CSV column order** and must
  **partition** it — the target must not also appear in `num_col_idx` or
  `cat_col_idx`. `get_column_name_mapping` assigns anything not listed to the target
  group. `make_inputs.py` asserts the partition is exact.
- `"header": "infer"` with `"column_names": null`. Do **not** copy
  `data/Info/magic.json`, which sets `"infer"` *and* supplies `column_names` for a
  headerless file — silently eating the first data row.
- `"test_path": null` on purpose. The `test_path` branch is adult-specific: it drops
  the first line of the file, strips trailing `.` from every line, and caches a side
  file it will not refresh. With null, TabSyn carves its own seeded 90/10 split.
- `data/Info/<name>.json` is the **input**; `data/<name>/info.json` is an enriched copy
  written by `process_dataset.py` and is what every trainer actually reads. Never
  hand-write the latter.
- The README's "Using your own dataset" section is truncated — its final code block is
  empty in the file. The command is `python process_dataset.py --dataname <name>`.

## 5. Missing values — two deviations

**Numeric nulls are re-expressed as indicator columns.** `utils_train.preprocess`
hardcodes `num_nan_policy='mean'`, so `src/data.py::num_process_nans` replaces every
numeric NaN with the column mean before the model sees it. Missingness could never be
reproduced — and on `bank_marketing`, whose `pdays` is 75% null, three quarters of a
column would become its own mean and then be scored as if that were the data. So
nullable numeric columns get the reversible encoding from `baselines/common/nulls.py`,
the same one CTGAN uses.

**Categorical nulls are written as the literal token `?`, never as a blank.**
`process_dataset.py:216-223` maps `?` to the string `'nan'` for categorical columns,
and `CAT_MISSING_VALUE = 'nan'` is then modelled as an ordinary category that can be
generated back. A blank cell instead becomes a real `np.nan`, which `cat_process_nans`
passes through untouched (its policy is `None`) into `OrdinalEncoder(dtype='int64')`,
which cannot encode missing values into an integer dtype. The wrapper maps `'nan'`
back to a real null after sampling.

## 6. Structural limits worth knowing before you run

- **At least one categorical column is required.** For classification this is
  automatic (the target is prepended into `X_cat`), so `magic_gamma` and
  `creditcard_fraud` are fine despite having no categorical features. For a
  **regression** dataset with none, the VAE's `Reconstructor` iterates an empty
  category list and the loss divides by a variable the loop never set.
  `make_inputs.py` raises on that combination. `california_housing` is our only
  regression dataset and has `ocean_proximity`, so it is safe.
- **High-cardinality categoricals can hang preprocessing.** `train_val_test_split`
  retries with an incremented seed until every category of every `cat_col_idx` column
  appears in the train side; with many singleton categories the success probability
  decays geometrically. Watch `online_shoppers` (`TrafficType`, 20 levels) and
  `california_housing` (`ISLAND`, 5 rows in 20,640).
- **TabSyn trains on ~90% of the shared training split**, holding 10% back as the
  VAE's validation set. It never sees TabJEPA's validation or test rows, so the
  comparison is sound, but it is the one baseline that does not see the full training
  split. Say so if you report it.
- `tabsyn/vae/main.py:165` selects the best VAE checkpoint on
  `val_mse_loss.item() * 0 + val_ce_loss.item()` — the numeric reconstruction term is
  multiplied by zero, so selection is driven purely by categorical cross-entropy. That
  is in the shipped code. It is a plausible contributor to weak numeric fidelity and is
  worth a sentence if TabSyn underperforms on the numeric-heavy datasets.

## 7. Evaluation

`sample_tabsyn.py` runs `baselines/common/evaluate.py` automatically (pass
`--no-evaluate` to skip), scoring against `artifacts/<dataset>/holdout.csv` with
`tabjepa.evaluation.evaluate_data` — same reference rows, metric code and seed as a
TabJEPA run. Do **not** use TabSyn's own `eval/` scripts for the headline comparison:
they use different metrics and a different reference file (`synthetic/<name>/real.csv`,
which is TabSyn's *train* split).
