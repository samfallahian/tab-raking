# TabSyn baseline

Use the [benchmark guide](../README.md#verify-and-rescore-the-neural-baseline-exports) to reproduce the published comparison from saved exports. Run the training commands from the Tab Raking repository root.

TabSyn applies latent diffusion to a learned representation of mixed-type rows.

- Upstream: <https://github.com/amazon-science/tabsyn>
- Paper: Zhang, H. et al. (2024), *Mixed-Type Tabular Data Synthesis with Score-based
  Diffusion in Latent Space*, ICLR. [arXiv:2310.09656](https://arxiv.org/abs/2310.09656)

## 1. Install and run

Follow the [TabSyn environment and run commands](../README.md#tabsyn). They use
the upstream clone for preprocessing and both training stages, and Tab Raking for input preparation and sampling. Both use the same Python 3.10
environment. The setup installs the training dependencies, including `libzero`
for the upstream import of `zero`, and removes the obsolete scheduler argument.

If the upstream dispatcher reports that a trainer module is missing, import it
directly from the clone to see the dependency traceback.

```sh
# Run from the TabSyn clone with tabsyn_python set as in the benchmark guide.
"$tabsyn_python" -c 'import tabsyn.vae.main; import tabsyn.main'
```

Run preprocessing before training the VAE, then train the diffusion model.
TabSyn resolves data and checkpoint paths relative to the clone root. Diffusion
training reads `tabsyn/vae/ckpt/<dataset>/train_z.npy` from the completed VAE run.
The VAE runs all 4,000 epochs. The diffusion trainer uses early stopping.

## 2. Why sampling goes through a wrapper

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

## 3. What `prepare_tabsyn.py` writes

`data/<dataset>/<dataset>.csv` is the **training split** — the same rows every
other baseline gets. `data/Info/<dataset>.json` is generated from the Tab Raking metadata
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

## 4. Missing values — two deviations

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

## 5. Structural limits worth knowing before you run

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
  VAE's validation set. Both subsets come from the recipe's fitting rows.
- `tabsyn/vae/main.py:165` selects the best VAE checkpoint on
  `val_mse_loss.item() * 0 + val_ce_loss.item()` — the numeric reconstruction term is
  multiplied by zero, so selection is driven purely by categorical cross-entropy. That
  is in the shipped code. It is a plausible contributor to weak numeric fidelity and is
  worth a sentence if TabSyn underperforms on the numeric-heavy datasets.

## 6. Evaluation

The sampling wrapper writes the synthetic CSV and prep manifest under
the same `--output-dir` used during preparation. It scores the synthetic CSV
against the recipe's holdout unless you pass `--no-evaluate`. Use the [matched benchmark protocol](../README.md#verify-and-rescore-the-neural-baseline-exports)
for the published 5,000-row comparison.
