"""Train CTGAN on a Tab Raking benchmark dataset and generate synthetic rows.

    python -m baselines.ctgan.run_ctgan --dataset bank_marketing
    python -m baselines.ctgan.run_ctgan --dataset bank_marketing --stage evaluate

Reads `baselines/ctgan/configs/<dataset>.json`, which is generated from the Tab Raking
metadata by `python -m baselines.make_inputs`. Writes:

    baselines/output/ctgan/<dataset>.csv        synthetic rows
    baselines/output/ctgan/<dataset>.model.pkl  fitted synthesizer
    baselines/output/ctgan/<dataset>.run.json   what was actually run
    baselines/output/ctgan/<dataset>.eval.json  scores (with --stage all/evaluate)

Verified against CTGAN v0.12.1 (sdv-dev/CTGAN). Behaviours this file works around,
each read from that tag's source:

* `fit` raises `InvalidDataError` on any null in a non-discrete column
  (`_validate_null_data`), so nullable numeric columns get the reversible indicator
  encoding in `baselines/common/nulls.py`. Nulls in *discrete* columns need nothing:
  rdt's OneHotEncoder gives null its own category and reproduces it.
* There is no `seed`/`random_state` constructor argument. Seeding is
  `set_random_state()`, and the context manager writes the advanced RNG state back
  after every call -- so consecutive `sample()` calls differ and the seed must be set
  again before each one.
* `batch_size` must be even *and* divisible by `pac`. The second constraint is not
  checked in the constructor; it surfaces as a bare, message-less `AssertionError`
  inside `Discriminator.forward` on the first training step. `make_inputs` validates
  it up front so a 6-hour run cannot die on it.
* `save()` restores the device on `load()` via `_set_device(enable_gpu=True)`,
  ignoring what was saved, so a CPU-trained model comes back on GPU/MPS.
* Generated values are NOT clipped to the observed range: `ClusterBasedNormalizer` is
  built without `enforce_min_max_values`, so output is bounded only by
  mean +/- 4*std of the selected mixture component. We leave that unrepaired by
  default -- it is a real property of the model and `constraint_validity` in the
  evaluation report is where it should show up.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from baselines import BASELINES_ROOT
from baselines.common import nulls, postprocess
from baselines.common.datasets import load_dataset

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
OUTPUT_DIR = BASELINES_ROOT / "output" / "ctgan"


def load_config(name: str) -> dict:
    path = CONFIG_DIR / f"{name}.json"
    if not path.is_file():
        raise SystemExit(
            f"No config at {path}. Generate it with: python -m baselines.make_inputs"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def build_synthesizer(config: dict, seed: int, device_override: str | None):
    from ctgan import CTGAN

    kwargs = dict(config["ctgan"])
    kwargs["generator_dim"] = tuple(kwargs["generator_dim"])
    kwargs["discriminator_dim"] = tuple(kwargs["discriminator_dim"])
    if device_override == "cpu":
        kwargs["enable_gpu"] = False
    elif device_override == "gpu":
        kwargs["enable_gpu"] = True
    # `cuda` is deprecated in 0.12.1 and passing it alongside enable_gpu raises;
    # never forward it.
    kwargs.pop("cuda", None)
    model = CTGAN(**kwargs)
    model.set_random_state(seed)
    return model


def train(dataset_name: str, device: str | None, output_dir: Path = OUTPUT_DIR) -> None:
    dataset = load_dataset(dataset_name)
    config = load_config(dataset_name)

    frame = dataset.train_frame()
    encoding = nulls.fit(frame, config["null_encoded_columns"])
    prepared = nulls.encode(frame, encoding)

    discrete = list(config["discrete_columns"])
    unknown = [c for c in discrete if c not in prepared.columns]
    if unknown:
        raise SystemExit(f"Config lists discrete columns not in the frame: {unknown}")

    # Belt and braces. CTGAN's `@random_state` wrapper covers the RNGs it knows about,
    # but rdt's ClusterBasedNormalizer calls bare `np.random.choice` during transform.
    np.random.seed(dataset.seed)
    try:
        import torch

        torch.manual_seed(dataset.seed)
    except ImportError:  # pragma: no cover - torch is a hard CTGAN dependency
        pass

    residual_nulls = {
        column: int(prepared[column].isna().sum())
        for column in prepared.columns
        if column not in discrete and bool(prepared[column].isna().any())
    }
    if residual_nulls:
        raise SystemExit(
            "CTGAN rejects nulls in continuous columns and these still have some after "
            f"encoding: {residual_nulls}. Re-run `python -m baselines.make_inputs`; if "
            "the column is genuinely numeric and nullable it must appear in "
            "`null_encoded_columns`."
        )

    model = build_synthesizer(config, dataset.seed, device)
    print(
        f"[ctgan] {dataset_name}: fitting on {len(prepared):,} rows x "
        f"{len(prepared.columns)} columns ({len(discrete)} discrete), "
        f"epochs={config['ctgan']['epochs']} batch_size={config['ctgan']['batch_size']}"
    )
    started = time.time()
    # Pass the DataFrame, never `.to_numpy()`: CTGAN records per-column dtypes at fit
    # time and a homogeneous float array would make every integer column come back
    # as a float.
    model.fit(prepared, discrete)
    elapsed = time.time() - started

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / f"{dataset_name}.model.pkl"
    model.save(str(model_path))

    losses = getattr(model, "loss_values", None)
    run = {
        "dataset": dataset_name,
        "stage": "train",
        "train_rows": int(len(prepared)),
        "columns": list(prepared.columns),
        "discrete_columns": discrete,
        "null_encoding": encoding.to_dict(),
        "ctgan": config["ctgan"],
        "seed": dataset.seed,
        "train_seconds": round(elapsed, 1),
        "model_path": str(model_path),
        "final_losses": (
            losses.tail(1).to_dict(orient="records")[0]
            if isinstance(losses, pd.DataFrame) and len(losses)
            else None
        ),
    }
    (output_dir / f"{dataset_name}.run.json").write_text(
        json.dumps(run, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[ctgan] {dataset_name}: trained in {elapsed / 60:.1f} min -> {model_path}")


def sample(
    dataset_name: str, rows: int | None, device: str | None, output_dir: Path = OUTPUT_DIR
) -> Path:
    from ctgan import CTGAN

    dataset = load_dataset(dataset_name)
    config = load_config(dataset_name)
    model_path = output_dir / f"{dataset_name}.model.pkl"
    if not model_path.is_file():
        raise SystemExit(f"No fitted model at {model_path}. Run --stage train first.")

    run_path = output_dir / f"{dataset_name}.run.json"
    run = json.loads(run_path.read_text(encoding="utf-8")) if run_path.is_file() else {}
    encoding = nulls.NullEncoding.from_dict(
        run.get("null_encoding") or {"columns": config["null_encoded_columns"]}
    )

    model = CTGAN.load(str(model_path))
    if device == "cpu":
        # `load` ignores the saved device and re-resolves with enable_gpu=True.
        model.set_device("cpu")
    # Must be re-set: the seeding context manager persists the advanced RNG state, so
    # without this a second sample() call returns different rows.
    model.set_random_state(dataset.seed)

    count = rows or config["rows_to_generate"]
    print(f"[ctgan] {dataset_name}: sampling {count:,} rows")
    started = time.time()
    raw = model.sample(count)
    elapsed = time.time() - started

    decoded = nulls.decode(raw, encoding)
    decoded = nulls.strip_indicators(decoded)
    final, report = postprocess.finalize(
        decoded, dataset.schema, reference=dataset.train_frame()
    )
    output = output_dir / f"{dataset_name}.csv"
    postprocess.write_csv(final, output)

    run.update(
        {
            "stage": "sample",
            "generated_rows": int(len(final)),
            "sample_seconds": round(elapsed, 1),
            "postprocess": report,
            "output_csv": str(output),
        }
    )
    run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    print(f"[ctgan] {dataset_name}: wrote {len(final):,} rows -> {output}")
    return output


def evaluate(dataset_name: str, output_dir: Path = OUTPUT_DIR) -> None:
    import subprocess
    import sys

    generated = output_dir / f"{dataset_name}.csv"
    if not generated.is_file():
        raise SystemExit(f"No generated CSV at {generated}. Run --stage sample first.")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "baselines.common.evaluate",
            "--dataset",
            dataset_name,
            "--generated",
            str(generated),
            "--output",
            str(output_dir / f"{dataset_name}.eval.json"),
        ],
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--stage", default="all", choices=("all", "train", "sample", "evaluate")
    )
    parser.add_argument("--rows", type=int, help="Override rows_to_generate")
    parser.add_argument(
        "--device",
        choices=("cpu", "gpu"),
        help="Force CPU or GPU. CTGAN's enable_gpu=True picks MPS on Apple silicon, "
        "where the WGAN-GP double backward is untested; use cpu for a safe baseline.",
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Directory for models, samples, and reports")
    arguments = parser.parse_args()
    output_dir = arguments.output_dir.expanduser().resolve()

    if arguments.stage in ("all", "train"):
        train(arguments.dataset, arguments.device, output_dir)
    if arguments.stage in ("all", "sample"):
        sample(arguments.dataset, arguments.rows, arguments.device, output_dir)
    if arguments.stage in ("all", "evaluate"):
        evaluate(arguments.dataset, output_dir)


if __name__ == "__main__":
    main()
