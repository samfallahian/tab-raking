"""Sample from a trained TabSyn checkpoint at an arbitrary row count, on any device.

    python -m baselines.tabsyn.sample_tabsyn --dataset bank_marketing \
        --tabsyn-root ~/src/tabsyn --rows 20000

Why this exists rather than `python main.py --method tabsyn --mode sample`:

* `tabsyn/sample.py:32` hardcodes `num_samples = train_z.shape[0]`, so upstream always
  generates exactly the training-set row count. Its `--num-samples` flag is parsed
  (`utils.py:52`) but never read. We need 20,000 (50,000 for creditcard) to match
  every other model in the comparison.
* `tabsyn/diffusion_utils.py:18` defaults `device='cuda:0'` and `sample.py` never
  overrides it, so sampling crashes on a CPU-only machine even with `--gpu -1`.
* Upstream also ignores `--steps`: `sample.py:19` reads it into a local and never uses
  it, so NFE is always 50.

**No upstream files are modified.** This calls TabSyn's own `get_input_generate`,
`sample`, `split_num_cat_target` and `recover_data`, in the same order and with the
same arithmetic as `tabsyn/sample.py`, and only passes `num_samples`, `num_steps` and
`device` as the arguments those functions already accept. The one line reproduced
verbatim is the latent de-normalisation `x_next * 2 + mean`, which inverts the
`(train_z - mean) / 2` applied in `tabsyn/main.py:35`. Keep that in sync if you ever
update the clone.

After sampling it inverts the `__isnull` encoding applied by `prepare_tabsyn.py`,
maps TabSyn's `'nan'` category back to a real null, and writes a CSV the shared
evaluator can read.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from baselines import BASELINES_ROOT
from baselines.common import nulls, postprocess
from baselines.common.datasets import load_dataset

OUTPUT_DIR = BASELINES_ROOT / "output" / "tabsyn"

# TabSyn's own placeholder for a missing categorical value (src/data.py:31).
TABSYN_CAT_MISSING = "nan"


@contextmanager
def tabsyn_context(root: Path):
    """Run inside the clone with it importable.

    Both are required: `get_input_generate` builds the *relative* path
    `data/<dataname>/info.json`, and `utils_train`/`tabsyn.*` are only importable from
    the repo root. Restored afterwards so this stays usable as a library call.
    """

    root = root.resolve()
    previous_cwd = Path.cwd()
    inserted = str(root) not in sys.path
    if inserted:
        sys.path.insert(0, str(root))
    os.chdir(root)
    try:
        yield
    finally:
        os.chdir(previous_cwd)
        if inserted:
            try:
                sys.path.remove(str(root))
            except ValueError:  # pragma: no cover
                pass


def sample(
    dataset_name: str, tabsyn_root: Path, rows: int | None, device: str | None,
    steps: int, output_dir: Path = OUTPUT_DIR,
) -> Path:
    dataset = load_dataset(dataset_name)

    prep_path = output_dir / f"{dataset_name}.prep.json"
    if not prep_path.is_file():
        raise SystemExit(
            f"No prep record at {prep_path}. Run baselines.tabsyn.prepare_tabsyn first."
        )
    prep = json.loads(prep_path.read_text(encoding="utf-8"))
    encoding = nulls.NullEncoding.from_dict(prep.get("null_encoding") or {})
    count = rows or int(prep["rows_to_generate"])

    with tabsyn_context(tabsyn_root):
        import torch

        from tabsyn.diffusion_utils import sample as edm_sample
        from tabsyn.latent_utils import get_input_generate, recover_data, split_num_cat_target
        from tabsyn.model import MLPDiffusion, Model

        if device:
            resolved = device
        else:
            resolved = "cuda:0" if torch.cuda.is_available() else "cpu"
        if resolved.startswith("cuda") and not torch.cuda.is_available():
            raise SystemExit(f"--device {resolved} requested but CUDA is unavailable")

        checkpoint = tabsyn_root / "tabsyn" / "ckpt" / dataset_name / "model.pt"
        if not checkpoint.is_file():
            raise SystemExit(
                f"No diffusion checkpoint at {checkpoint}.\n"
                f"Train it first, from {tabsyn_root}:\n"
                f"  python main.py --dataname {dataset_name} --method vae    --mode train\n"
                f"  python main.py --dataname {dataset_name} --method tabsyn --mode train"
            )

        args = SimpleNamespace(dataname=dataset_name, device=resolved)
        train_z, _curr_dir, _dataset_dir, ckpt_path, info, num_inverse, cat_inverse = (
            get_input_generate(args)
        )
        in_dim = train_z.shape[1]
        mean = train_z.mean(0)

        denoise_fn = MLPDiffusion(in_dim, 1024).to(resolved)
        model = Model(denoise_fn=denoise_fn, hid_dim=train_z.shape[1]).to(resolved)
        model.load_state_dict(
            torch.load(f"{ckpt_path}/model.pt", map_location=resolved)
        )
        model.eval()

        torch.manual_seed(dataset.seed)
        print(
            f"[tabsyn] {dataset_name}: sampling {count:,} rows "
            f"(latent dim {in_dim}, {steps} steps, device {resolved}); "
            f"upstream would have produced {train_z.shape[0]:,}"
        )
        started = time.time()
        # The three arguments upstream never passes through.
        x_next = edm_sample(
            model.denoise_fn_D, count, in_dim, num_steps=steps, device=resolved
        )
        # Inverts `(train_z - mean) / 2` from tabsyn/main.py:35. Verbatim from
        # tabsyn/sample.py:39.
        x_next = x_next * 2 + mean.to(resolved)
        elapsed = time.time() - started

        syn_data = x_next.float().cpu().numpy()
        syn_num, syn_cat, syn_target = split_num_cat_target(
            syn_data, info, num_inverse, cat_inverse, resolved
        )
        syn_df = recover_data(syn_num, syn_cat, syn_target, info)
        idx_name_mapping = {int(k): v for k, v in info["idx_name_mapping"].items()}
        syn_df.rename(columns=idx_name_mapping, inplace=True)

    raw = pd.DataFrame(syn_df)

    # TabSyn's categorical missing placeholder back to a real null.
    for column in raw.columns:
        if raw[column].dtype == object or str(raw[column].dtype) in {"string", "category"}:
            as_text = raw[column].astype("string").str.strip()
            raw.loc[as_text == TABSYN_CAT_MISSING, column] = pd.NA
            raw.loc[as_text == "?", column] = pd.NA

    decoded = nulls.decode(raw, encoding)
    decoded = nulls.strip_indicators(decoded)
    final, report = postprocess.finalize(
        decoded, dataset.schema, reference=dataset.train_frame()
    )
    output = output_dir / f"{dataset_name}.csv"
    postprocess.write_csv(final, output)

    prep.update(
        {
            "stage": "sample",
            "generated_rows": int(len(final)),
            "sample_seconds": round(elapsed, 1),
            "num_steps": steps,
            "device": resolved,
            "postprocess": report,
            "output_csv": str(output),
        }
    )
    prep_path.write_text(json.dumps(prep, indent=2) + "\n", encoding="utf-8")
    print(f"[tabsyn] {dataset_name}: wrote {len(final):,} rows -> {output}")
    return output


def evaluate(dataset_name: str, output_dir: Path = OUTPUT_DIR) -> None:
    import subprocess

    generated = output_dir / f"{dataset_name}.csv"
    if not generated.is_file():
        raise SystemExit(f"No generated CSV at {generated}.")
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
    parser.add_argument("--tabsyn-root", required=True)
    parser.add_argument("--rows", type=int, help="Override rows_to_generate")
    parser.add_argument(
        "--device", help="cpu | cuda:0 | ... Defaults to cuda:0 when available, else cpu"
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=50,
        help="Diffusion steps (NFE). 50 is TabSyn's effective default; upstream "
        "ignores its own --steps flag.",
    )
    parser.add_argument("--no-evaluate", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Directory used during preparation and sampling")
    arguments = parser.parse_args()
    output_dir = arguments.output_dir.expanduser().resolve()

    sample(
        arguments.dataset,
        Path(arguments.tabsyn_root).expanduser().resolve(),
        arguments.rows,
        arguments.device,
        arguments.steps,
        output_dir,
    )
    if not arguments.no_evaluate:
        evaluate(arguments.dataset, output_dir)


if __name__ == "__main__":
    main()
