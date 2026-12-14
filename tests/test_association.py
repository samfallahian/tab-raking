"""The association measures and the two summaries built on them.

These used to be private to ``evaluation.py``. They are now shared by the report, the
retention script, and the per-epoch training diagnostic, which makes them worth testing
directly: three consumers now depend on their exact behaviour.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tabraking.association import (
    absolute_pearson,
    association_matrix,
    compress_categories,
    correlation_ratio,
    cramers_v,
    mean_absolute_error,
    retention,
    structured_pairs,
)
from tabraking.data.metadata import DatasetMetadata
from tabraking.evaluation import evaluate_data
from tabraking.schema import DatasetSchema, FeatureKind, FeatureSpec


def test_each_measure_separates_dependence_from_independence() -> None:
    generator = np.random.default_rng(4)
    rows = 4_000
    category = pd.Series(generator.choice(["a", "b", "c"], size=rows))
    # A numeric column whose mean depends on the category, and one that does not.
    dependent = pd.Series(category.map({"a": 0.0, "b": 5.0, "c": 10.0}) + generator.normal(0, 1, rows))
    independent = pd.Series(generator.normal(0, 1, rows))

    assert correlation_ratio(category, dependent) > 0.9
    assert correlation_ratio(category, independent) < 0.1

    # Cramér's V between a column and a relabelling of itself is one.
    assert cramers_v(category, category.map({"a": "x", "b": "y", "c": "z"})) == pytest.approx(1.0)
    assert cramers_v(category, pd.Series(generator.choice(["p", "q"], size=rows))) < 0.1

    assert absolute_pearson(dependent, dependent * -2.0) == pytest.approx(1.0)
    assert absolute_pearson(dependent, independent) < 0.1


def test_degenerate_inputs_score_zero_rather_than_raising() -> None:
    constant = pd.Series([1.0] * 10)
    varying = pd.Series(range(10), dtype=float)
    single_category = pd.Series(["only"] * 10)

    assert absolute_pearson(constant, varying) == 0.0
    assert correlation_ratio(single_category, varying) == 0.0
    assert cramers_v(single_category, single_category) == 0.0
    assert correlation_ratio(pd.Series([pd.NA] * 10), varying) == 0.0


def test_high_cardinality_columns_are_compressed() -> None:
    values = pd.Series([f"value-{index}" for index in range(250)])

    compressed = compress_categories(values, max_categories=10)

    assert compressed.nunique() == 10
    assert "<OTHER>" in set(compressed)
    assert compress_categories(pd.Series(["a", None, "b"])).tolist() == ["a", "<MISSING>", "b"]


def test_matrix_is_symmetric_with_a_unit_diagonal() -> None:
    schema = DatasetSchema(
        name="toy",
        features=(
            FeatureSpec(name="amount", kind=FeatureKind.CONTINUOUS),
            FeatureSpec(name="group", kind=FeatureKind.CATEGORICAL),
            FeatureSpec(name="count", kind=FeatureKind.COUNT),
        ),
        constraints=(),
    )
    generator = np.random.default_rng(1)
    frame = pd.DataFrame(
        {
            "amount": generator.normal(size=500),
            "group": generator.choice(["a", "b"], size=500),
            "count": generator.integers(0, 5, size=500),
        }
    )

    matrix = association_matrix(frame, schema)

    assert matrix.shape == (3, 3)
    np.testing.assert_allclose(matrix, matrix.T)
    np.testing.assert_allclose(np.diag(matrix), np.ones(3))


def test_structured_pairs_retention_and_error_agree_with_their_definitions() -> None:
    real = np.array([[1.0, 0.4, 0.1], [0.4, 1.0, 0.6], [0.1, 0.6, 1.0]])
    candidate = np.array([[1.0, 0.2, 0.9], [0.2, 1.0, 0.9], [0.9, 0.9, 1.0]])

    pairs = structured_pairs(real, threshold=0.2)

    # (0, 2) is excluded: its real association is 0.1, below the threshold.
    assert pairs == ((0, 1), (1, 2))
    # 0.2/0.4 = 0.5, and 0.9 capped at 0.6/0.6 = 1.0 -> overshoot is not rewarded.
    assert retention(real, candidate, pairs) == pytest.approx(0.75)
    assert mean_absolute_error(real, candidate, pairs) == pytest.approx((0.2 + 0.3) / 2)
    assert mean_absolute_error(real, candidate, ()) == 0.0
    assert np.isnan(retention(real, candidate, ()))


def test_the_shared_matrix_is_what_the_report_publishes(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    """The report, the script and the training diagnostic must agree by construction."""

    candidate = adult_frame.sample(frac=1.0, random_state=3).reset_index(drop=True)
    report = evaluate_data(adult_frame, candidate, adult_metadata.schema, seed=17)

    published = np.array(report.associations["real_matrix"])
    directly = association_matrix(
        adult_frame.sample(min(len(adult_frame), 20_000), random_state=17),
        adult_metadata.schema,
    )

    np.testing.assert_allclose(published, directly, atol=1e-12)


def test_bias_correction_removes_the_chance_association_of_many_groups() -> None:
    """co_loss_data's failure mode: ~90 ZIP codes in a 267-row validation split.

    Under independence the uncorrected correlation ratio is ~sqrt((k-1)/(n-1)), so it
    reads ~0.58 here for a column that carries no information at all; the corrected
    measure reads ~0 at every sample size.
    """

    generator = np.random.default_rng(11)
    rows = 267
    groups = pd.Series(generator.choice([f"z{i}" for i in range(90)], size=rows))
    noise = pd.Series(generator.normal(0, 1, rows))

    assert correlation_ratio(groups, noise) > 0.45
    assert correlation_ratio(groups, noise, bias_corrected=True) < 0.2
    # |Pearson| has the same floor, E[r^2] = 1/(n-1), which matters at small n: the
    # adjusted r^2 is unbiased, so its mean is ~0 where the raw mean is ~1/11.
    raw, adjusted = [], []
    for _ in range(400):
        left = pd.Series(generator.normal(0, 1, 12))
        right = pd.Series(generator.normal(0, 1, 12))
        raw.append(absolute_pearson(left, right) ** 2)
        corrected = absolute_pearson(left, right, bias_corrected=True)
        # Undo the clip at zero to check unbiasedness of the signed estimate.
        adjusted.append(1.0 - (1.0 - raw[-1]) * 11 / 10 if corrected == 0.0 else corrected**2)
    assert np.mean(raw) == pytest.approx(1 / 11, abs=0.02)
    assert abs(np.mean(adjusted)) < 0.02


def test_bias_corrected_estimate_does_not_depend_on_sample_size() -> None:
    generator = np.random.default_rng(12)

    def frame(rows: int) -> tuple[pd.Series, pd.Series]:
        groups = pd.Series(generator.choice([f"g{i}" for i in range(60)], size=rows))
        effect = groups.map({f"g{i}": float(i % 5) for i in range(60)})
        return groups, effect + pd.Series(generator.normal(0, 3.0, rows))

    small = np.mean([correlation_ratio(*frame(300), bias_corrected=True) for _ in range(20)])
    large = correlation_ratio(*frame(20_000), bias_corrected=True)
    raw_small = np.mean([correlation_ratio(*frame(300)) for _ in range(20)])
    raw_large = correlation_ratio(*frame(20_000))
    assert abs(small - large) < 0.05
    assert raw_small - raw_large > 0.1


def test_bias_correction_is_off_by_default() -> None:
    schema = DatasetSchema(
        name="toy",
        features=(
            FeatureSpec(name="amount", kind=FeatureKind.CONTINUOUS),
            FeatureSpec(name="group", kind=FeatureKind.CATEGORICAL),
            FeatureSpec(name="count", kind=FeatureKind.COUNT),
        ),
        constraints=(),
    )
    generator = np.random.default_rng(13)
    frame = pd.DataFrame(
        {
            "amount": generator.normal(0, 1, 50),
            "group": generator.choice(list("abcdefgh"), size=50),
            "count": generator.integers(0, 9, 50).astype(float),
        }
    )
    default = association_matrix(frame, schema)
    # Frozen from the implementation before the flag existed (git HEAD b1566f9), so the
    # default path -- the one every report and baseline used -- is pinned, not just
    # self-consistent.
    np.testing.assert_allclose(
        default[np.triu_indices(3, 1)], [0.29196589, 0.23539135, 0.39590992], atol=1e-8
    )
    np.testing.assert_array_equal(default, association_matrix(frame, schema, False))
    corrected = association_matrix(frame, schema, bias_corrected=True)
    np.testing.assert_allclose(
        corrected[np.triu_indices(3, 1)], [0.0, 0.1890241, 0.12728751], atol=1e-7
    )
    np.testing.assert_allclose(np.diag(corrected), 1.0)
