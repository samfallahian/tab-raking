"""Generate every per-model, per-dataset input file under `baselines/`.

Run this after changing anything in `metadata/` or `configs/`:

    python -m baselines.make_inputs                 # all models, all datasets
    python -m baselines.make_inputs --check         # fail if anything is stale

Everything it writes is derived from the TabJEPA metadata, so the column types,
nullability, bounds and target of a baseline config can never disagree with what
TabJEPA-Flow was trained on. Hand-editing the generated files is possible but will be
silently overwritten -- change `metadata/*.yaml` or the override table below instead.

Outputs:

    baselines/ctgan/configs/<dataset>.json         discrete columns + CTGAN kwargs
    baselines/tabularargn/configs/<dataset>.json   a MOSTLY AI GeneratorConfig
    baselines/tabsyn/configs/<dataset>.json        our prep settings for TabSyn
    baselines/tabsyn/info/<dataset>.json           TabSyn's own `data/Info/<name>.json`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from baselines.common import columns as cols
from baselines.common.datasets import BASELINES_ROOT, DATASETS, load_dataset
from baselines.common.nulls import indicator_name

# --- per-dataset hyperparameter overrides -------------------------------------------
#
# Only where a default is wrong for the dataset's size. Everything absent uses the
# library default, which keeps the comparison close to "what you get out of the box".

CTGAN_OVERRIDES: dict[str, dict] = {
    # 212 training rows at the default batch of 500 is 1 optimizer step per epoch, so
    # 300 epochs is 300 steps. Smaller batches and far more epochs bring the step count
    # into the same range as the other datasets.
    "heart_disease": {"batch_size": 100, "epochs": 2000},
    # 227,845 training rows is 455 steps/epoch at batch 500; 300 epochs would be 136k
    # steps and days of wall clock. 1000/100 gives ~22.7k steps, comparable to Adult's
    # ~15.6k at the defaults.
    "creditcard_fraud": {"batch_size": 1000, "epochs": 100},
}

# `max_training_time` is in MINUTES and the vendor default is 14400 (ten days), which
# is not a bound at all for an unattended run. Everything else stays at the library
# default so this reads as an out-of-the-box comparison.
TABULARARGN_OVERRIDES: dict[str, dict] = {
    "creditcard_fraud": {"max_training_time": 480},
    "heart_disease": {"max_training_time": 30},
}
TABULARARGN_DEFAULT_TRAINING_MINUTES = 180


def ctgan_config(name: str) -> dict:
    dataset = load_dataset(name)
    schema = dataset.schema
    encoded = cols.nullable_numeric_columns(schema)
    # Indicator columns are appended by the null encoding and are always discrete.
    discrete = cols.discrete_columns(schema) + [indicator_name(c) for c in encoded]

    kwargs = {
        "embedding_dim": 128,
        "generator_dim": [256, 256],
        "discriminator_dim": [256, 256],
        "generator_lr": 2e-4,
        "generator_decay": 1e-6,
        "discriminator_lr": 2e-4,
        "discriminator_decay": 1e-6,
        "batch_size": 500,
        "discriminator_steps": 1,
        "log_frequency": True,
        "verbose": True,
        "epochs": 300,
        "pac": 10,
        "enable_gpu": True,
    }
    kwargs.update(CTGAN_OVERRIDES.get(name, {}))

    # CTGAN asserts `batch_size % 2 == 0` in the constructor and, much later and with a
    # bare message-less AssertionError inside Discriminator.forward, `batch_size % pac
    # == 0`. Catching both here turns a mid-training crash into a config error.
    if kwargs["batch_size"] % 2 != 0:
        raise ValueError(f"{name}: CTGAN requires an even batch_size")
    if kwargs["batch_size"] % kwargs["pac"] != 0:
        raise ValueError(
            f"{name}: CTGAN batch_size {kwargs['batch_size']} is not divisible by "
            f"pac {kwargs['pac']}; training would fail inside Discriminator.forward"
        )

    return {
        "dataset": name,
        "rows_to_generate": dataset.rows,
        "seed": dataset.seed,
        "discrete_columns": discrete,
        "numeric_columns": [c for c in cols.numeric_columns(schema)],
        "null_encoded_columns": encoded,
        "null_encoding_reason": (
            "CTGAN raises InvalidDataError on any null in a non-discrete column; these "
            "are re-expressed as <column> + <column>__isnull and inverted after sampling"
        )
        if encoded
        else "no nullable numeric columns; nulls in discrete columns are native to CTGAN",
        "ctgan": kwargs,
    }


def tabularargn_config(name: str) -> dict:
    dataset = load_dataset(name)
    schema = dataset.schema
    model_config = {
        "model": "MOSTLY_AI/Medium",
        "max_epochs": 100,
        "max_training_time": TABULARARGN_DEFAULT_TRAINING_MINUTES,
        # OFF, and this is the one setting that must not stay at its default for a
        # fidelity benchmark. With value_protection on, MOSTLY AI (a) clamps every
        # numeric column to its k-th smallest/largest observed value for a random
        # k in [5, 8), and (b) collapses rare categories into the literal string
        # "_RARE_", which the default CONSTANT replacement method will then emit into
        # the generated data -- where our evaluator scores it as an invented category.
        # It is a privacy feature actively corrupting the measurement.
        "value_protection": False,
        # Kept at the vendor default. Setting it False is documented to raise accuracy
        # (fixed column order rather than a permuted one) at the cost of disabling
        # seeding/imputation/rebalancing, none of which this benchmark uses -- so it is
        # a reasonable ablation, but the default is the more defensible headline.
        "enable_flexible_generation": True,
        # Report generation is pure overhead here; we score with TabJEPA's evaluator.
        "enable_model_report": False,
    }
    model_config.update(TABULARARGN_OVERRIDES.get(name, {}))

    return {
        "dataset": name,
        "rows_to_generate": dataset.rows,
        "seed": dataset.seed,
        # No null encoding: every MOSTLY AI tabular encoder tracks `has_nan` and adds a
        # dedicated null token, so missingness round-trips natively in numeric and
        # categorical columns alike.
        "null_encoded_columns": [],
        "generator_config": {
            "name": f"tabjepa-baseline-{name}",
            "random_state": dataset.seed,
            "tables": [
                {
                    "name": "data",
                    # `data` is injected by the runner; the table name must stay "data"
                    # because that is what the SDK assigns when a DataFrame is passed.
                    "columns": cols.mostlyai_columns(schema),
                    "tabular_model_configuration": model_config,
                }
            ],
        },
    }


def tabsyn_info(name: str) -> tuple[dict, dict]:
    """Return (our prep config, TabSyn's data/Info/<name>.json).

    The index lists are positional into the CSV column order that `prepare_tabsyn.py`
    writes, which is: schema order, then any appended `__isnull` indicator columns.
    They must stay in lockstep, which is why both are produced here together.
    """

    dataset = load_dataset(name)
    schema = dataset.schema
    target = cols.target_column(schema)
    if target is None:
        raise ValueError(f"{name}: TabSyn needs a `role: target` column")

    encoded = cols.nullable_numeric_columns(schema)
    indicators = [indicator_name(c) for c in encoded]
    ordered = cols.column_names(schema) + indicators

    numeric = set(cols.numeric_columns(schema))
    discrete = set(cols.discrete_columns(schema)) | set(indicators)

    task_type = cols.tabsyn_task_type(schema)
    # TabSyn partitions columns into three DISJOINT groups: the target must not appear
    # in num_col_idx or cat_col_idx. get_column_name_mapping treats anything not listed
    # in either as the target (process_dataset.py:64-98), and the target is re-injected
    # as column 0 of X_cat (classification) or X_num (regression) at load time.
    num_col_idx = [i for i, c in enumerate(ordered) if c in numeric and c != target]
    cat_col_idx = [i for i, c in enumerate(ordered) if c in discrete and c != target]
    target_col_idx = [ordered.index(target)]

    # TabSyn's VAE decoder iterates over the categorical cardinalities and its loss
    # divides by the categorical count, so an empty categorical set breaks the run.
    # For classification the target is prepended into X_cat, which satisfies this even
    # when cat_col_idx is empty; regression has no such rescue.
    if task_type == "regression" and not cat_col_idx:
        raise ValueError(
            f"{name}: TabSyn cannot train a regression dataset with no categorical "
            "column (tabsyn/vae/model.py iterates the category list, and the VAE loss "
            "divides by the categorical count). Declare or bin one."
        )

    info = {
        "name": name,
        "task_type": task_type,
        # Our prepared CSV always has a real header row, so let pandas read it and
        # leave column_names null. Do NOT copy data/Info/magic.json, which sets
        # "header": "infer" AND supplies column_names for a headerless file, silently
        # eating the first record.
        "header": "infer",
        "column_names": None,
        "num_col_idx": num_col_idx,
        "cat_col_idx": cat_col_idx,
        "target_col_idx": target_col_idx,
        "file_type": "csv",
        "data_path": f"data/{name}/{name}.csv",
        # null, not a path. The `test_path` branch of process_dataset.py is
        # adult-specific: it drops the first line of the file, strips trailing '.'
        # from every line, and caches a side file it will not refresh. With null,
        # TabSyn carves its own seeded 90/10 split out of the CSV we give it.
        "test_path": None,
    }

    prep = {
        "dataset": name,
        "rows_to_generate": dataset.rows,
        "seed": dataset.seed,
        "target": target,
        "task_type": task_type,
        "csv_columns": ordered,
        "null_encoded_columns": encoded,
        "null_encoding_reason": (
            "TabSyn mean-imputes numeric nulls in src/data.py::num_process_nans before "
            "the model sees them, so missingness could never be reproduced; these are "
            "re-expressed as <column> + <column>__isnull and inverted after sampling"
        )
        if encoded
        else "no nullable numeric columns",
        "categorical_missing_token": "?",
        "categorical_missing_note": (
            "process_dataset.py maps the literal token '?' to the string 'nan' for "
            "categorical columns, which TabSyn then models as an ordinary category and "
            "can generate back. A blank cell becomes a real np.nan and reaches "
            "OrdinalEncoder(dtype='int64'), which fails -- so never write blanks."
        ),
        "info_json": info,
    }
    return prep, info


def write_json(path: Path, payload: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    previous = path.read_text(encoding="utf-8") if path.is_file() else None
    path.write_text(text, encoding="utf-8")
    if previous is None:
        return "created"
    return "unchanged" if previous == text else "updated"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", help="Comma-separated subset; default all")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if any generated file would change (for CI)",
    )
    arguments = parser.parse_args()

    names = (
        [n.strip() for n in arguments.datasets.split(",") if n.strip()]
        if arguments.datasets
        else list(DATASETS)
    )

    stale: list[str] = []
    for name in names:
        ctgan = BASELINES_ROOT / "ctgan" / "configs" / f"{name}.json"
        argn = BASELINES_ROOT / "tabularargn" / "configs" / f"{name}.json"
        prep_path = BASELINES_ROOT / "tabsyn" / "configs" / f"{name}.json"
        info_path = BASELINES_ROOT / "tabsyn" / "info" / f"{name}.json"

        prep, info = tabsyn_info(name)
        results = {
            ctgan: write_json(ctgan, ctgan_config(name)),
            argn: write_json(argn, tabularargn_config(name)),
            prep_path: write_json(prep_path, prep),
            info_path: write_json(info_path, info),
        }
        for path, status in results.items():
            if status != "unchanged":
                stale.append(f"{status}: {path.relative_to(BASELINES_ROOT.parent)}")
        print(
            f"{name:20s} ctgan={results[ctgan]:9s} tabularargn={results[argn]:9s} "
            f"tabsyn={results[prep_path]:9s} info={results[info_path]}"
        )

    if arguments.check and stale:
        print("\nGenerated inputs are stale:")
        for line in stale:
            print(f"  {line}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
