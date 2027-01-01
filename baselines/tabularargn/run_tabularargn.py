"""Train TabularARGN (MOSTLY AI Synthetic Data SDK, local mode) and generate rows.

    python -m baselines.tabularargn.run_tabularargn --dataset bank_marketing
    python -m baselines.tabularargn.run_tabularargn --dataset bank_marketing --stage sample

Reads `baselines/tabularargn/configs/<dataset>.json`, generated from the Tab Raking
metadata by `python -m baselines.make_inputs`. Writes:

    baselines/output/tabularargn/<dataset>.csv        synthetic rows
    baselines/output/tabularargn/<dataset>.run.json   what was actually run
    baselines/output/tabularargn/<dataset>.eval.json  scores
    baselines/output/tabularargn/generators/          exported generator zips

Verified against mostlyai 6.1.4 / mostlyai-engine 2.7.0. Notes that drove this code:

* Runs fully offline. `MostlyAI(local=True)` starts an in-process server under
  `local_dir`; there is no API key and, in v6, no `api_key` parameter at all. Any
  tutorial showing `MostlyAI(api_key=...)` is v5 and raises `TypeError` here.
* **This is the only baseline that needs no missing-value workaround.** Every tabular
  encoder computes `has_nan` and adds a dedicated null token, so nulls round-trip
  natively in numeric and categorical columns alike. Encoding them the way CTGAN and
  TabSyn require would remove a capability the model genuinely has.
* `value_protection` is turned **off** in the generated configs. Left on (the default)
  it clamps every numeric column to its k-th smallest/largest observed value for a
  random k in [5, 8), and collapses rare categories into the literal string `_RARE_`
  which the default `CONSTANT` replacement method then emits into the data -- where our
  evaluator scores it as an invented category. It is a privacy feature that corrupts a
  fidelity measurement.
* Unknown config keys are **ignored with a logging warning, not an error**
  (`CustomBaseModel.__warn_extra_fields__`), so a typo silently yields defaults. The
  runner turns warnings on and greps for that message.
* Seeding is `random_state` inside the config objects -- there is no `seed=` kwarg on
  `train()`. Note `generate(seed=...)` exists but means *seed data* (conditioning
  rows), not a random seed; do not confuse them.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from baselines import BASELINES_ROOT
from baselines.common import postprocess
from baselines.common.datasets import load_dataset

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
OUTPUT_DIR = BASELINES_ROOT / "output" / "tabularargn"


class _ExtraFieldWatcher(logging.Handler):
    """Catch the SDK's silent 'ignoring unrecognized fields' warning.

    Without this a mistyped key in a generated config produces library defaults and no
    error, which for a benchmark means quietly reporting the wrong configuration.
    """

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.hits: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if "unrecognized field" in message.lower() or "ignoring" in message.lower():
            self.hits.append(message)


def load_config(name: str) -> dict:
    path = CONFIG_DIR / f"{name}.json"
    if not path.is_file():
        raise SystemExit(
            f"No config at {path}. Generate it with: python -m baselines.make_inputs"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _diagnose_local_mode() -> str:
    """Reproduce the import the SDK swallowed, and report what actually broke.

    `check_local_mode_available` wraps the local-mode import in a bare
    `except ImportError` and always reports "additional packages need to be installed"
    -- but ModuleNotFoundError subclasses ImportError, so a *broken* dependency looks
    identical to a *missing* one. The usual real cause is the torch stack: the chain
    runs mostlyai.sdk._local.server -> mostlyai/engine/_language/lstm.py ->
    `from transformers import PreTrainedModel`, and transformers re-raises anything
    out of `transformers.modeling_utils` (including RuntimeError) as the opaque
    "Could not import module 'PreTrainedModel'".
    """
    lines: list[str] = []

    for label, module in (
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("transformers.modeling_utils", "transformers.modeling_utils"),
        ("mostlyai.qa", "mostlyai.qa"),
        ("mostlyai.sdk._local.server", "mostlyai.sdk._local.server"),
    ):
        try:
            importlib.import_module(module)
        except BaseException as error:  # noqa: BLE001 - reporting, not handling
            lines.append(f"  {label}: {type(error).__name__}: {error}")
            cause = error.__cause__ or error.__context__
            while cause is not None:
                lines.append(f"      caused by {type(cause).__name__}: {cause}")
                cause = cause.__cause__ or cause.__context__
        else:
            version = getattr(sys.modules[module], "__version__", None)
            lines.append(f"  {label}: ok" + (f" ({version})" if version else ""))

    installed = []
    for name in ("mostlyai", "mostlyai-engine", "mostlyai-qa", "transformers", "torch"):
        try:
            installed.append(f"{name}=={importlib.metadata.version(name)}")
        except importlib.metadata.PackageNotFoundError:
            installed.append(f"{name}=<not installed>")

    return (
        "\n[tabularargn] The SDK reported 'LOCAL mode requires additional packages', "
        "but that message is emitted for ANY ImportError, including a dependency that\n"
        "is installed but broken. Actual import results:\n"
        + "\n".join(lines)
        + f"\n\n  interpreter: {sys.executable}\n"
        + "  installed:   "
        + ", ".join(installed)
        + "\n"
    )


def connect(local_dir: Path):
    from mostlyai.sdk import MostlyAI
    from mostlyai.sdk.client.exceptions import APIError

    local_dir.mkdir(parents=True, exist_ok=True)
    # local=True is explicit even though v6 defaults to LOCAL, so the intent survives
    # a future default change.
    try:
        return MostlyAI(local=True, local_dir=str(local_dir))
    except APIError as error:
        if "LOCAL mode requires additional packages" not in str(error):
            raise
        raise SystemExit(str(error) + _diagnose_local_mode()) from error


def train(dataset_name: str, output_dir: Path = OUTPUT_DIR) -> str:
    dataset = load_dataset(dataset_name)
    config = load_config(dataset_name)

    frame = dataset.train_frame()
    generator_config = json.loads(json.dumps(config["generator_config"]))
    table = generator_config["tables"][0]

    declared = {column["name"] for column in table["columns"]}
    actual = set(frame.columns)
    if declared != actual:
        raise SystemExit(
            "Config columns do not match the training frame.\n"
            f"  only in config: {sorted(declared - actual)}\n"
            f"  only in frame:  {sorted(actual - declared)}\n"
            "Re-run `python -m baselines.make_inputs`."
        )
    # The DataFrame goes in here rather than in the JSON, obviously; the table name
    # must stay "data" because that is what the SDK assigns to a passed DataFrame.
    table["data"] = frame

    watcher = _ExtraFieldWatcher()
    logging.getLogger().addHandler(watcher)
    logging.getLogger().setLevel(logging.WARNING)

    local_dir = output_dir / "mostlyai_home"
    mostly = connect(local_dir)
    print(
        f"[tabularargn] {dataset_name}: training on {len(frame):,} rows x "
        f"{len(frame.columns)} columns, "
        f"max_epochs={table['tabular_model_configuration'].get('max_epochs')}"
    )
    started = time.time()
    generator = mostly.train(config=generator_config, start=True, wait=True)
    elapsed = time.time() - started
    logging.getLogger().removeHandler(watcher)

    if watcher.hits:
        print("\n[tabularargn] WARNING: the SDK ignored config keys it did not recognise:")
        for hit in watcher.hits:
            print(f"  {hit}")
        print("  Those settings did NOT take effect. Fix the names and retrain.\n")

    output_dir.mkdir(parents=True, exist_ok=True)
    export_dir = output_dir / "generators"
    export_dir.mkdir(parents=True, exist_ok=True)
    try:
        exported = generator.export_to_file(str(export_dir))
    except Exception as error:  # pragma: no cover - export is a convenience
        exported = None
        print(f"[tabularargn] generator export skipped: {error}")

    run = {
        "dataset": dataset_name,
        "stage": "train",
        "generator_id": str(generator.id),
        "train_rows": int(len(frame)),
        "columns": list(frame.columns),
        "generator_config": config["generator_config"],
        "seed": dataset.seed,
        "train_seconds": round(elapsed, 1),
        "local_dir": str(local_dir),
        "exported_generator": str(exported) if exported else None,
        "ignored_config_keys": watcher.hits,
        # No null encoding: TabularARGN models nulls natively in every column type.
        "null_encoded_columns": [],
    }
    (output_dir / f"{dataset_name}.run.json").write_text(
        json.dumps(run, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[tabularargn] {dataset_name}: trained in {elapsed / 60:.1f} min, "
        f"generator={generator.id}"
    )
    return str(generator.id)


def sample(dataset_name: str, rows: int | None, output_dir: Path = OUTPUT_DIR) -> Path:
    dataset = load_dataset(dataset_name)
    config = load_config(dataset_name)
    run_path = output_dir / f"{dataset_name}.run.json"
    if not run_path.is_file():
        raise SystemExit(f"No run record at {run_path}. Run --stage train first.")
    run = json.loads(run_path.read_text(encoding="utf-8"))
    generator_id = run.get("generator_id")
    if not generator_id:
        raise SystemExit(f"{run_path} has no generator_id; retrain.")

    count = rows or config["rows_to_generate"]
    local_dir = output_dir / "mostlyai_home"
    mostly = connect(local_dir)
    generator = mostly.generators.get(generator_id)

    print(f"[tabularargn] {dataset_name}: generating {count:,} rows")
    started = time.time()
    synthetic_dataset = mostly.generate(
        generator,
        config={
            # random_state is a sibling of `tables`, not a member of a table config.
            "random_state": dataset.seed,
            "tables": [
                {
                    "name": "data",
                    "configuration": {
                        "sample_size": int(count),
                        # Pure overhead: we score with Tab Raking's evaluator.
                        "enable_data_report": False,
                    },
                }
            ],
        },
        start=True,
        wait=True,
    )
    elapsed = time.time() - started

    # return_type="dict" rather than "auto": "auto" returns a bare DataFrame only when
    # there is exactly one table, and being explicit means a future multi-table change
    # fails loudly instead of returning a dict where a frame is expected.
    raw = synthetic_dataset.data(return_type="dict")["data"]
    if not isinstance(raw, pd.DataFrame):  # pragma: no cover - defensive
        raise SystemExit(f"Expected a DataFrame from the SDK, got {type(raw)!r}")

    final, report = postprocess.finalize(
        raw, dataset.schema, reference=dataset.train_frame()
    )
    output = output_dir / f"{dataset_name}.csv"
    postprocess.write_csv(final, output)

    rare = _count_rare_tokens(final)
    if rare:
        print(
            "[tabularargn] WARNING: the literal '_RARE_' token appears in the output "
            f"{rare}. That means value_protection was ON during training; the "
            "evaluator will score those cells as invented categories. Set "
            "value_protection: false and retrain."
        )

    run.update(
        {
            "stage": "sample",
            "generated_rows": int(len(final)),
            "sample_seconds": round(elapsed, 1),
            "postprocess": report,
            "rare_token_counts": rare,
            "output_csv": str(output),
        }
    )
    run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    print(f"[tabularargn] {dataset_name}: wrote {len(final):,} rows -> {output}")
    return output


def _count_rare_tokens(frame: pd.DataFrame) -> dict[str, int]:
    counts: dict[str, int] = {}
    for column in frame.columns:
        series = frame[column]
        if series.dtype == object or str(series.dtype) in {"string", "category"}:
            hits = int((series.astype("string") == "_RARE_").sum())
            if hits:
                counts[str(column)] = hits
    return counts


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
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Directory for models, samples, and reports")
    arguments = parser.parse_args()
    output_dir = arguments.output_dir.expanduser().resolve()

    if arguments.stage in ("all", "train"):
        train(arguments.dataset, output_dir)
    if arguments.stage in ("all", "sample"):
        sample(arguments.dataset, arguments.rows, output_dir)
    if arguments.stage in ("all", "evaluate"):
        evaluate(arguments.dataset, output_dir)


if __name__ == "__main__":
    main()
