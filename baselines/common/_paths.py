"""Locate the repository and make `tabjepa` importable, before anything imports it.

This lives in its own module, and every module that touches `tabjepa` imports it
first, so the bootstrap cannot depend on package import order. Putting it in
`datasets.py` was not enough: `common/__init__.py` imports `columns` first, and
`columns` imports `tabjepa.schema`.

If the project is pip-installed (`pip install -e '.[dev]'`, as the README says) this
is a no-op. It exists so the baselines also work from a bare checkout, which is the
common case on a fresh server where you want to prepare inputs before installing
anything.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINES_ROOT = REPO_ROOT / "baselines"
SRC_ROOT = REPO_ROOT / "src"


def ensure_tabjepa_importable() -> None:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))


ensure_tabjepa_importable()
