# Historical neural training setup

These notes document the original TabJEPA environment. They apply only in a compatible checkout with its own training recipes, source data, and TabJEPA package. The editable install commands below refer to that checkout. Running those scripts can overwrite saved outputs. Keep any fresh training runs separate from the archived study files.

The [saved-output workflow](README.md) is the supported way to reproduce this paper in Tab Raking.

## Environments

The three baselines **cannot share a virtualenv** — TabularARGN requires Python
3.11–3.13, TabSyn wants 3.10, and CTGAN pins `rdt`/`scikit-learn` in ways you do not
want resolving against the pipeline under test. Use three, each with an editable
install of this repo so `tabjepa` is importable for the schema, the split and the
evaluator.

`uv` fetches the interpreters too, so none of the three has to be on `PATH` first:

```bash
cd /path/to/tab-jepa
uv python install 3.10 3.11 3.12

# 1. TabularARGN — py3.12
uv venv --python 3.12 .venv-argn
uv pip install --python .venv-argn/bin/python -U 'mostlyai[local]==6.1.4' -e '.[dev]'

# 2. CTGAN — py3.11, torch first so the resolver cannot pick a stale wheel
uv venv --python 3.11 .venv-ctgan
uv pip install --python .venv-ctgan/bin/python torch
uv pip install --python .venv-ctgan/bin/python 'ctgan==0.12.1' -e '.[dev]'

# 3. TabSyn — py3.10 plus the upstream clone, which is a research repo, not a package
git clone https://github.com/amazon-science/tabsyn.git ~/src/tabsyn
uv venv --python 3.10 .venv-tabsyn
uv pip install --python .venv-tabsyn/bin/python torch torchvision torchaudio
uv pip install --python .venv-tabsyn/bin/python -r ~/src/tabsyn/requirements.txt -e '.[dev]'
```

If you already have the three interpreters, `python3.N -m venv .venv-x` plus
`.venv-x/bin/pip install ...` is equivalent — the pins are what matter, not the tool.

**Torch wheels.** The per-baseline READMEs install torch from a CUDA index. On Apple
Silicon there is no CUDA build, so plain PyPI torch (CPU + MPS) is the only option, and
the `torch==2.13.0+cpu` in `tabularargn/README.md` has no macOS wheel at all — use
`torch==2.13.0`. Without a CUDA device everything runs on CPU; budget accordingly,
especially TabSyn's fixed 4000-epoch VAE stage, which has no early stopping.

**`scikit-learn` is the one genuine conflict.** `tabsyn/README.md` asks for
`scikit-learn<1.4` because TabSyn's `src/data.py:308` calls
`OneHotEncoder(..., sparse=False)`, and `sparse` was removed in 1.4. This repo's
`pyproject.toml` pins `scikit-learn>=1.4,<2`, so the two cannot resolve together in one
environment. Either side of the pin is functionally fine here — only TabSyn's SMOTE path
reaches that call and this harness never takes it, and `tabjepa.evaluation` passes
`OneHotEncoder(handle_unknown="ignore")` only. Two ways to settle it:

- **Two environments (preferred).** Leave `.venv-tabsyn` on modern scikit-learn for the
  two wrapper scripts, and give the clone its own 3.10 environment with
  `scikit-learn<1.4` for `process_dataset.py` and `main.py`. The `cd ~/src/tabsyn` in
  *Typical run* is already an interpreter boundary, so this costs nothing.
- **One environment.** Follow the install above with
  `uv pip install --python .venv-tabsyn/bin/python --no-deps 'scikit-learn==1.3.2'`.
  It runs, but leaves `uv pip check` reporting an inconsistent environment.

## Typical run

```bash
# CTGAN and TabularARGN are self-contained
python -m baselines.ctgan.run_ctgan               --dataset bank_marketing
python -m baselines.tabularargn.run_tabularargn   --dataset bank_marketing

# TabSyn needs its clone driven in between
python -m baselines.tabsyn.prepare_tabsyn --dataset bank_marketing --tabsyn-root ~/src/tabsyn
( cd ~/src/tabsyn \
  && python process_dataset.py --dataname bank_marketing \
  && python main.py --dataname bank_marketing --method vae    --mode train \
  && python main.py --dataname bank_marketing --method tabsyn --mode train )
python -m baselines.tabsyn.sample_tabsyn --dataset bank_marketing --tabsyn-root ~/src/tabsyn
```

The CTGAN and TabularARGN runners take `--stage {all,train,sample,evaluate}`, so a failed evaluation can be
retried without retraining.

