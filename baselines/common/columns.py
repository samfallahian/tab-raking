"""Translate a TabJEPA schema into the column vocabulary each baseline expects.

The TabJEPA metadata files are the single source of truth for column semantics, so
every baseline config is derived from them rather than hand-written. That means a
change to `metadata/*.yaml` propagates to all three baselines by regenerating, and
there is no second copy of the schema to drift out of sync.
"""

from __future__ import annotations

from ._paths import ensure_tabjepa_importable

ensure_tabjepa_importable()

from tabjepa.schema import DatasetSchema, FeatureKind, FeatureRole, FeatureSpec  # noqa: E402

# TabJEPA models these as softmax heads over a vocabulary; every baseline should treat
# them as unordered discrete columns. `ordinal` is included deliberately: none of the
# three baselines has an ordinal-aware encoder, so declaring an ordinal column as
# numeric would invent a metric on labels that have none.
DISCRETE_KINDS = {FeatureKind.CATEGORICAL, FeatureKind.BOOLEAN, FeatureKind.ORDINAL}
NUMERIC_KINDS = {FeatureKind.CONTINUOUS, FeatureKind.COUNT}


def modeled_features(schema: DatasetSchema) -> list[FeatureSpec]:
    """Columns the model sees, in schema order (identifier/ignore are already absent)."""
    return list(schema.features)


def column_names(schema: DatasetSchema) -> list[str]:
    return [feature.name for feature in schema.features]


def discrete_columns(schema: DatasetSchema) -> list[str]:
    return [f.name for f in schema.features if f.kind in DISCRETE_KINDS]


def numeric_columns(schema: DatasetSchema) -> list[str]:
    return [f.name for f in schema.features if f.kind in NUMERIC_KINDS]


def nullable_columns(schema: DatasetSchema) -> list[str]:
    return [f.name for f in schema.features if f.nullable]


def nullable_numeric_columns(schema: DatasetSchema) -> list[str]:
    """The columns that force a deviation.

    CTGAN raises `InvalidDataError` on any null in a continuous column, and TabSyn's
    preprocessing mean-imputes numeric nulls before the model ever sees them. Both
    therefore need these columns re-expressed; see `baselines/common/nulls.py`.
    """
    return [f.name for f in schema.features if f.nullable and f.kind in NUMERIC_KINDS]


def nullable_discrete_columns(schema: DatasetSchema) -> list[str]:
    """Nulls here are handled natively by all three baselines, so no deviation."""
    return [f.name for f in schema.features if f.nullable and f.kind in DISCRETE_KINDS]


def target_column(schema: DatasetSchema) -> str | None:
    for feature in schema.features:
        if feature.role is FeatureRole.TARGET:
            return feature.name
    return None


def integer_columns(schema: DatasetSchema) -> list[str]:
    """Columns whose generated values must land on whole numbers.

    `effective_decimal_places == 0` covers every `count` column plus any `continuous`
    column that declared `decimal_places: 0`.
    """
    return [
        f.name
        for f in schema.features
        if f.kind in NUMERIC_KINDS and f.effective_decimal_places == 0
    ]


def decimal_places(schema: DatasetSchema) -> dict[str, int]:
    return {
        f.name: f.effective_decimal_places
        for f in schema.features
        if f.kind in NUMERIC_KINDS and f.effective_decimal_places is not None
    }


def bounds(schema: DatasetSchema) -> dict[str, tuple[float | None, float | None]]:
    return {
        f.name: (f.lower, f.upper)
        for f in schema.features
        if f.kind in NUMERIC_KINDS and (f.lower is not None or f.upper is not None)
    }


def declared_categories(schema: DatasetSchema) -> dict[str, list[str]]:
    """Only columns whose vocabulary the metadata pins down."""
    return {f.name: list(f.categories) for f in schema.features if f.categories}


# --- MOSTLY AI / TabularARGN --------------------------------------------------------
#
# Values are the wire strings of `mostlyai.sdk.domain.ModelEncodingType`
# (mostlyai 6.1.4, domain.py:509). Every column is declared explicitly rather than
# left as AUTO on purpose: AUTO routes a column to BOTH the tabular and the language
# model, which would train an unwanted LSTM alongside TabularARGN and change what is
# being benchmarked.
MOSTLYAI_ENCODING = {
    FeatureKind.CONTINUOUS: "TABULAR_NUMERIC_AUTO",
    FeatureKind.COUNT: "TABULAR_NUMERIC_AUTO",
    FeatureKind.CATEGORICAL: "TABULAR_CATEGORICAL",
    FeatureKind.BOOLEAN: "TABULAR_CATEGORICAL",
    FeatureKind.ORDINAL: "TABULAR_CATEGORICAL",
}


def mostlyai_columns(schema: DatasetSchema) -> list[dict[str, str]]:
    return [
        {"name": f.name, "model_encoding_type": MOSTLYAI_ENCODING[f.kind]}
        for f in schema.features
    ]


# --- TabSyn -------------------------------------------------------------------------


def tabsyn_task_type(schema: DatasetSchema) -> str:
    """`binclass` | `multiclass` | `regression`, from the declared target column.

    TabSyn's `src/util.py:41` TaskType enum. The choice drives where the target is
    re-injected at load time: into X_cat for classification, X_num for regression
    (utils_train.py:127/139).
    """

    name = target_column(schema)
    if name is None:
        raise ValueError(
            f"Dataset {schema.name!r} declares no `role: target` column. TabSyn requires "
            "`target_col_idx` to be non-empty; pick a column and mark it as the target."
        )
    feature = schema.feature(name)
    if feature.kind in NUMERIC_KINDS:
        return "regression"
    # Boolean is two states by construction; a declared categorical vocabulary of two
    # is equally binary. Anything wider is multiclass.
    declared = len(feature.categories)
    if feature.kind is FeatureKind.BOOLEAN or declared == 2:
        return "binclass"
    return "multiclass"
