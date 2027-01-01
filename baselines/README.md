# Reproduce the Tab Raking benchmarks

Run the benchmark commands from the Tab Raking repository root. The checked-in aggregate scores reproduce the published summaries. The archived synthetic exports let you verify and rescore the neural comparisons without retraining. Each neural baseline has its own training environment.

## Set up Tab Raking

Use Python 3.10 or newer. The reference runs used Python 3.13.12, NumPy 2.5.5, pandas 2.3.3, SciPy 1.18.1, and scikit-learn 1.10.0 on Apple Silicon.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
```

## Rebuild the published summaries

```sh
python -m baselines.benchmark.summarize
python -m pytest -q baselines/benchmark/test_bounds.py
```

The summary command reads [aggregate scores](benchmark/results/) and writes CSVs to `outputs/benchmark-summary/`. It checks that the factorial grid is complete, that methods used matching splits and sample sizes, and that the sensitivity scores agree with the main comparison at the reference settings. See `mechanism.csv` for the calibration and sampling experiment and `tv2.csv` for the seven-dataset comparison of two-column distributions. Lower total variation (TV) means closer agreement with the held-out distribution. `raking` uses independent draws for multi-parent columns, and `balanced` uses the coupled race sampler. The archived timings describe the reference hardware.

## Verify and rescore the neural baseline exports

```sh
python -m baselines.benchmark.external verify
python -m baselines.benchmark.external verify --rescore --datasets adult
```

The first command checks file hashes and manifest fields for CTGAN, TabSyn, and TabularARGN. The second also reconstructs split 17 and checks one-, two-, and three-column TV on the same 5,000 rows per method. Drop `--datasets adult` to rescore all seven datasets after obtaining the exact source CSVs. Supply `--data-dir PATH` for sources outside `data/` or `--archive PATH` for an archive root containing `baselines/output/`.

See [dataset metadata](../metadata/) for source variants and [recipes](../configs/) for filenames. Row order matters. Heart Disease uses the 302 distinct Cleveland records. With all seven files in `data/`, check them from the repository root with the published fingerprints.

```sh
shasum -a 256 -c baselines/benchmark/sources.sha256
```

The exports are under `baselines/output/<method>/`, with `.run.json` manifests for CTGAN and TabularARGN and `.prep.json` for TabSyn. Online Shoppers uses the completed seed-17 TabularARGN SDK ZIP identified by its manifest. The archived `.eval.json` files record the original general-purpose evaluation. The commands above reproduce the published TV workload.

## Rerun the Tab Raking mechanism study

Use the six source CSVs in the loop below and the filenames in the repository recipes. The parity example runs on generated toy data. The full fixed-calibration control on Credit Card Fraud can use substantially more memory than the 5,000-row control.

```sh
(
  set -eu
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
  out=outputs/mechanism-rerun
  mkdir -p "$out"
  python -m baselines.benchmark.parity "$out/parity.csv"
  for d in adult bank_marketing california_housing creditcard_fraud magic_gamma online_shoppers; do
    python -m baselines.benchmark.ablation "configs/$d.yaml" "$out/factorial-$d.csv" --seeds 301 302 303
    python -m baselines.benchmark.ablation "configs/$d.yaml" "$out/ablation-$d.csv" --retrospective --seeds 201 202 203
    python -m baselines.benchmark.controls "$d" "$out/controls-$d.csv"
  done
  python -m baselines.benchmark.comparators "$out/comparators.csv"
  python -m baselines.benchmark.bounds "$out/bounds.csv"
  python -m baselines.benchmark.summarize --study mechanism --results "$out" --output "$out/summary"
)
```

The factorial study uses 5,000 proposals before screening and pairs the four calibration and sampling combinations on `(dataset, seed, draw)`. Each dataset has three overlapping splits and three draws per split. Average draws within a split, then splits within a dataset, then datasets. The `ablation-*.csv` reruns use earlier controls and are summarized separately.

## Rerun the matched release study

Use the seven source CSVs and the saved neural exports. The command below generates any missing conditional-tree exports from the same fitting split. To reuse original tree exports, point `trees` at the directory containing their CSVs and run manifests. Set `archive` to another root containing `configs/` and `baselines/output/` if you keep the saved neural files elsewhere.

```sh
(
  set -eu
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
  archive="$PWD"
  out=outputs/release-rerun
  trees="$out/trees"
  mkdir -p "$out"
  set -- adult bank_marketing california_housing creditcard_fraud heart_disease magic_gamma online_shoppers
  for d in "$@"; do
    if [ ! -f "$trees/$d.csv" ] || [ ! -f "$trees/$d.run.json" ]; then
      python -m baselines.conditional_trees.run_conditional_trees --dataset "$d" --output "$trees/$d.csv"
    fi
    python -m baselines.benchmark.matched "$d" "$archive" "$out/matched-$d.csv" --tree-dir "$trees"
  done
  python -m baselines.benchmark.copula "$archive" "$out/copula.csv" "$@"
  python -m baselines.benchmark.stability "$archive" "$out/stability.csv" "$@" --tree-dir "$trees"
  python -m baselines.benchmark.resolution "$archive" "$out/resolution.csv" "$@"
  python -m baselines.benchmark.summarize --study release --results "$out" --output "$out/summary"
)
```

This experiment evaluates 5,000 released rows per method on split 17. The stability run varies the generation seed for Tab Raking and the subsample seed for each retained neural or tree export. It holds the saved fits fixed. The resolution check varies evaluation bin counts on the same releases.

The [conditional-tree runner](conditional_trees/README.md) defaults to the published model settings. The study used 20,000 exported rows per dataset and 50,000 for Credit Card Fraud.

To add a new synthesizer, export only the fitting rows, generate 5,000 unconditional rows in the original units with the modeled headers, and save them as `synthetic.csv` in the export directory. Use seed 17 where supported and treat blank cells as missing. The score command uses the same training-derived bins and holdout as the archived comparisons.

```sh
python -m baselines.benchmark.external prepare --dataset adult outputs/comparison/adult
# Fit and sample using outputs/comparison/adult/fit.csv and protocol.json.
python -m baselines.benchmark.external score --dataset adult outputs/comparison/adult/synthetic.csv \
  > outputs/comparison/adult/scores.json
```

## Train fresh neural baselines

Run from the Tab Raking repository root after supplying the source CSVs named in the recipes. The runners read the local metadata, fit on the recipe's training split, and reconstruct the holdout for evaluation. Use a dedicated `--output-dir` for each fresh run and pass the same directory when resuming a stage. The default paths under `baselines/output/` contain the archived exports.

Create one environment per model. Use [uv](https://docs.astral.sh/uv/) to install the interpreters and dependencies.

```sh
uv python install 3.10 3.11 3.12

uv venv --python 3.11 .venv-ctgan
uv pip install --python .venv-ctgan/bin/python torch 'ctgan==0.12.1' -e .

uv venv --python 3.12 .venv-argn
uv pip install --python .venv-argn/bin/python 'mostlyai[local]==6.1.4' -e .

uv venv --python 3.10 .venv-tabsyn
uv pip install --python .venv-tabsyn/bin/python \
  'torch==2.14.0' 'numpy==1.26.4' 'scikit-learn==1.7.2' 'category-encoders==2.8.1' \
  icecream tomli tomli-w scipy tqdm 'pynvml==11.5.3' -e .
uv pip install --python .venv-tabsyn/bin/python --no-deps 'libzero==0.0.8'
```

Use standard PyPI wheels on Apple Silicon. For a CUDA or CPU-only Linux build, select the appropriate [PyTorch wheel index](https://pytorch.org/get-started/locally/) for the installed torch stack. TabularARGN needs compatible torch, torchvision, and torchaudio builds from the same index. TabSyn uses the same interpreter for preprocessing, training, and the sampling wrapper. Its benchmark path bypasses the legacy SMOTE branch that requires an older scikit-learn. The `libzero` package supplies an import for the upstream trainers. Its dependency metadata targets older Torch, so the installation skips its dependency resolver.

### CTGAN and TabularARGN

```sh
.venv-ctgan/bin/python -m baselines.ctgan.run_ctgan --dataset bank_marketing --device cpu \
  --output-dir outputs/training/ctgan
.venv-argn/bin/python -m baselines.tabularargn.run_tabularargn --dataset bank_marketing \
  --output-dir outputs/training/tabularargn
```

The default runs training, sampling, and Tab Raking evaluation. Pass `--stage train`, `--stage sample`, or `--stage evaluate` to run one step, for example to retry evaluation using an existing CSV. Use `--device cpu` for CTGAN on Apple Silicon. See [CTGAN](ctgan/README.md) and [TabularARGN](tabularargn/README.md) for model settings and output formats.

### TabSyn

Create a fresh upstream clone for training. The reference checkout removes the obsolete `verbose=True` scheduler argument in both trainers.

```sh
tabsyn_root="$PWD/outputs/tabsyn-upstream"
mkdir -p "$(dirname "$tabsyn_root")"
git clone https://github.com/amazon-science/tabsyn.git "$tabsyn_root"
git -C "$tabsyn_root" checkout cb5ac0f74ec36ee88e7a974a393dfbef50d42da7
tabsyn_python="$PWD/.venv-tabsyn/bin/python"
tabsyn_output="$PWD/outputs/training/tabsyn"
(
  cd "$tabsyn_root" || exit 1
  "$tabsyn_python" - <<'PYTHON'
from pathlib import Path

for name in ("tabsyn/vae/main.py", "tabsyn/main.py"):
    path = Path(name)
    path.write_text(path.read_text().replace(", verbose=True)", ")"))
PYTHON
)
"$tabsyn_python" -m baselines.tabsyn.prepare_tabsyn --dataset bank_marketing \
  --tabsyn-root "$tabsyn_root" --output-dir "$tabsyn_output"
(
  set -eu
  cd "$tabsyn_root"
  "$tabsyn_python" process_dataset.py --dataname bank_marketing
  "$tabsyn_python" main.py --dataname bank_marketing --method vae --mode train
  "$tabsyn_python" main.py --dataname bank_marketing --method tabsyn --mode train
)
"$tabsyn_python" -m baselines.tabsyn.sample_tabsyn --dataset bank_marketing \
  --tabsyn-root "$tabsyn_root" --output-dir "$tabsyn_output"
```

The VAE runs 4,000 epochs and must finish before diffusion training. Use `--no-evaluate` on the sampling wrapper to skip evaluation. See [TabSyn](tabsyn/README.md) for preparation, sampling, and troubleshooting details.
