"""Write a Tab Raking benchmark dataset into a TabSyn clone in the layout it expects.

    python -m baselines.tabsyn.prepare_tabsyn --dataset bank_marketing --tabsyn-root ~/src/tabsyn

Creates, inside the clone:

    data/<dataset>/<dataset>.csv     the Tab Raking training split, TabSyn-encoded
    data/Info/<dataset>.json         the metadata TabSyn's process_dataset.py reads

Then run, from the clone root:

    python process_dataset.py --dataname <dataset>

which produces the .npy files, `data/<dataset>/info.json`, `train.csv`/`test.csv` and
`synthetic/<dataset>/`.

Three encoding decisions, all forced by how TabSyn preprocesses:

1. **Numeric nulls become indicator columns.** `utils_train.preprocess` hardcodes
   `num_nan_policy='mean'`, so `src/data.py::num_process_nans` replaces every numeric
   NaN with the column mean before the model sees it. Missingness could never be
   reproduced, and on bank_marketing -- 75% null `pdays` -- three quarters of a column
   would be replaced by its own mean and then scored as if that were the data. So
   nullable numeric columns get the reversible encoding from `baselines/common/nulls.py`.

2. **Categorical nulls are written as the literal token `?`, never as a blank.**
   `process_dataset.py:216-223` maps `?` to the string `'nan'` for categorical
   columns, and `CAT_MISSING_VALUE = 'nan'` is then treated as an ordinary category
   that the model can generate back. A blank cell instead becomes a real `np.nan`,
   which `cat_process_nans` passes through untouched (its policy is `None`) straight
   into `OrdinalEncoder(dtype='int64')` -- which cannot encode missing values into an
   integer dtype. Blanks break the run; `?` works.

3. **`test_path` is null.** TabSyn's `test_path` branch is adult-specific: it drops the
   first line of the file, strips trailing `.` from every line (mangling real values),
   and caches a side file it will not refresh. With null it carves its own seeded
   90/10 split from the CSV we hand it.

Consequence of (3), and the one place TabSyn is not exactly on par with the others:
it trains on ~90% of the shared training split, holding the other 10% back as the
VAE's validation set. The reserved rows and benchmark holdout are excluded from this split.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from shlex import join

import pandas as pd

from baselines import BASELINES_ROOT
from baselines.common import columns as cols
from baselines.common import nulls
from baselines.common.datasets import load_dataset

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
INFO_DIR = Path(__file__).resolve().parent / "info"

CATEGORICAL_MISSING_TOKEN = "?"
OUTPUT_DIR = BASELINES_ROOT / "output" / "tabsyn"


def load_config(name: str) -> dict:
    path = CONFIG_DIR / f"{name}.json"
    if not path.is_file():
        raise SystemExit(
            f"No config at {path}. Generate it with: python -m baselines.make_inputs"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def build_frame(dataset_name: str) -> tuple[pd.DataFrame, nulls.NullEncoding, dict]:
    """The exact CSV body TabSyn will read, plus the null encoding used to build it."""

    dataset = load_dataset(dataset_name)
    config = load_config(dataset_name)
    schema = dataset.schema

    frame = dataset.train_frame()
    encoding = nulls.fit(frame, config["null_encoded_columns"])
    prepared = nulls.encode(frame, encoding)

    # Column order must match the index lists in the Info JSON exactly.
    ordered = list(config["csv_columns"])
    missing = [c for c in ordered if c not in prepared.columns]
    if missing:
        raise SystemExit(
            f"Prepared frame is missing columns the config expects: {missing}. "
            "Re-run `python -m baselines.make_inputs`."
        )
    prepared = prepared.loc[:, ordered]

    # Categorical nulls -> '?'. Indicator columns are already "0"/"1" strings.
    discrete = set(cols.discrete_columns(schema))
    for column in ordered:
        if column in discrete:
            series = prepared[column]
            prepared[column] = (
                series.astype(object)
                .where(series.notna(), CATEGORICAL_MISSING_TOKEN)
                .astype(str)
            )

    residual = {
        column: int(prepared[column].isna().sum())
        for column in ordered
        if bool(prepared[column].isna().any())
    }
    if residual:
        raise SystemExit(
            f"Columns still contain nulls after encoding: {residual}. Numeric nulls "
            "must be listed in `null_encoded_columns`; categorical nulls should have "
            f"become '{CATEGORICAL_MISSING_TOKEN}'."
        )
    return prepared, encoding, config


def prepare(
    dataset_name: str, tabsyn_root: Path, force: bool, output_dir: Path = OUTPUT_DIR
) -> None:
    dataset = load_dataset(dataset_name)

    if not (tabsyn_root / "process_dataset.py").is_file():
        raise SystemExit(
            f"{tabsyn_root} does not look like a TabSyn clone "
            "(no process_dataset.py). Pass --tabsyn-root."
        )

    prepared, encoding, config = build_frame(dataset_name)

    data_dir = tabsyn_root / "data" / dataset_name
    info_dir = tabsyn_root / "data" / "Info"
    data_dir.mkdir(parents=True, exist_ok=True)
    info_dir.mkdir(parents=True, exist_ok=True)

    csv_path = data_dir / f"{dataset_name}.csv"
    if csv_path.exists() and not force:
        raise SystemExit(f"{csv_path} already exists. Pass --force to overwrite.")
    prepared.to_csv(csv_path, index=False)

    info_source = INFO_DIR / f"{dataset_name}.json"
    if not info_source.is_file():
        raise SystemExit(
            f"No Info JSON at {info_source}. Run `python -m baselines.make_inputs`."
        )
    shutil.copyfile(info_source, info_dir / f"{dataset_name}.json")

    # Record the encoding next to our outputs so sampling can invert it later.
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{dataset_name}.prep.json").write_text(
        json.dumps(
            {
                "dataset": dataset_name,
                "tabsyn_root": str(tabsyn_root),
                "csv": str(csv_path),
                "rows": int(len(prepared)),
                "columns": list(prepared.columns),
                "null_encoding": encoding.to_dict(),
                "categorical_missing_token": CATEGORICAL_MISSING_TOKEN,
                "rows_to_generate": config["rows_to_generate"],
                "seed": dataset.seed,
                "task_type": config["task_type"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    info = json.loads(info_source.read_text(encoding="utf-8"))
    n_cat = len(info["cat_col_idx"])
    print(
        f"[tabsyn] {dataset_name}: wrote {len(prepared):,} rows x "
        f"{len(prepared.columns)} columns -> {csv_path}"
    )
    print(f"[tabsyn] {dataset_name}: task_type={info['task_type']} "
          f"num={len(info['num_col_idx'])} cat={n_cat} target={info['target_col_idx']}")
    if encoding.columns:
        print(f"[tabsyn] {dataset_name}: null-encoded numeric columns {encoding.columns}")
    if n_cat == 0:
        print(
            "[tabsyn] note: no categorical feature columns. That is fine for a "
            "classification task (the target is prepended into X_cat at load time) "
            "but would break a regression run."
        )
    print()
    print("Next, from the TabSyn clone root:")
    print(f"  cd {tabsyn_root}")
    print(f"  python process_dataset.py --dataname {dataset_name}")
    print(f"  python main.py --dataname {dataset_name} --method vae    --mode train")
    print(f"  python main.py --dataname {dataset_name} --method tabsyn --mode train")
    print("Then, back here:")
    print(
        "  " + join([
            "python", "-m", "baselines.tabsyn.sample_tabsyn", "--dataset", dataset_name,
            "--tabsyn-root", str(tabsyn_root), "--output-dir", str(output_dir),
        ])
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--tabsyn-root", required=True, help="Path to your clone of amazon-science/tabsyn"
    )
    parser.add_argument("--force", action="store_true", help="Overwrite an existing CSV")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Directory for the preparation manifest")
    arguments = parser.parse_args()
    prepare(
        arguments.dataset,
        Path(arguments.tabsyn_root).expanduser().resolve(),
        arguments.force,
        arguments.output_dir.expanduser().resolve(),
    )


if __name__ == "__main__":
    main()
