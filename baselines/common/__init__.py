"""Shared plumbing for the baseline comparisons.

Nothing here is imported by `src/tabjepa`; the dependency runs one way only, so the
main pipeline is unaffected by anything in `baselines/`.

The four pieces of the comparison protocol live here so that all three baselines
provably share them:

* `datasets`    -- the registry and the exact TabJEPA train/validation/test split
* `columns`     -- schema -> per-baseline column vocabulary, derived from metadata/
* `nulls`       -- reversible missingness encoding, used only where a model needs it
* `postprocess` -- schema alignment of generated output, without repairing model errors
* `evaluate`    -- scoring via `tabjepa.evaluation.evaluate_data`, same reference rows
"""

from . import columns, datasets, nulls, postprocess  # noqa: F401

__all__ = ["columns", "datasets", "nulls", "postprocess"]
