from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tabraking.generator import RakingGenerator
from tabraking.raking import generate_raking
from tabraking.schema import DatasetSchema, FeatureKind, FeatureSpec


def test_balanced_race_reduces_group_count_variance_and_preserves_support():
    from tabraking.generator import balanced_race

    ids = np.tile(np.arange(200), 32)
    q = np.tile([[0.5, 0.5, 0.0]], (len(ids), 1))
    codes = balanced_race(q, [ids], np.random.default_rng(17))
    assert (codes < 2).all()
    counts = np.bincount(ids, weights=codes)
    assert np.var(counts) < 8  # Independent Binomial(32, 0.5) variance.


def test_balanced_race_restores_row_order_with_partial_block():
    from tabraking.generator import balanced_race

    probabilities = np.array([[0, 1, 0], [0.1, 0.2, 0.7], [0.7, 0.3, 0]])
    ids = np.arange(9003) % 3
    codes = balanced_race(probabilities[ids], [ids], np.random.default_rng(42))
    for group, expected in enumerate(probabilities):
        actual = np.bincount(codes[ids == group], minlength=3) / (ids == group).sum()
        np.testing.assert_allclose(actual, expected, atol=0.025)
    assert np.all(probabilities[ids, codes] > 0)


@pytest.mark.parametrize("balanced", [False, True])
def test_raking_preserves_two_independent_parent_effects(balanced):
    rng = np.random.default_rng(6)
    a, b = rng.integers(2, size=(2, 6000))
    y = (rng.random(len(a)) < 0.1 + 0.4 * a + 0.4 * b).astype(int)
    frame = pd.DataFrame({"a": a, "b": b, "y": y})
    schema = DatasetSchema("binary", tuple(FeatureSpec(k, FeatureKind.BOOLEAN) for k in frame))
    parents = {"a": (), "b": (), "y": ("a", "b")}
    model = RakingGenerator(schema, parents, balanced=balanced).fit(frame)
    sample = model.sample(5000)
    pd.testing.assert_frame_equal(sample, model.sample(5000))
    if not balanced:
        pd.testing.assert_frame_equal(sample, RakingGenerator(schema, parents).fit(frame).sample(5000))
    with pytest.raises(TypeError, match="balanced"):
        generate_raking(frame, schema, 10, parents=parents, balanced="false")
    for key in ("a", "b"):
        np.testing.assert_allclose(
            sample.groupby(key).y.mean(), frame.groupby(key).y.mean(), atol=0.04
        )
    assert model.sample(1).shape == (1, 3)
    with pytest.raises(ValueError, match="earlier"):
        RakingGenerator(schema, {"a": ("b",), "b": (), "y": ("a",)})
    with pytest.raises(ValueError, match="No feasible outcome"):
        RakingGenerator(
            schema, model.parents, support={"y": lambda x, v: np.zeros((len(x), len(v)))}
        ).fit(frame).sample(10)


def test_continuous_knots_preserve_atoms_missing_and_sign_gaps():
    values = [-10, -8, 0, np.nan, 5, 7, 7, 0]
    frame = pd.DataFrame({"amount": values})
    feature = FeatureSpec("amount", FeatureKind.CONTINUOUS, nullable=True, decimal_places=2)
    model = RakingGenerator(DatasetSchema("mixed", (feature,)), {"amount": ()}, bins=1)
    with pytest.raises(RuntimeError, match="Fit"):
        model.sample(8)
    sample = model.fit(frame).sample(1024).amount
    assert sample.isna().sum() == 128
    assert sample.eq(0).sum() == 256
    assert not sample.abs().between(0.001, 4.99).any()
    assert sample.nunique() > 100
    pd.testing.assert_series_equal(sample, sample.round(2))


def test_inferred_parents_follow_mapping_and_preserve_boolean_support():
    from tabraking.schema import ConstraintSpec, FeatureRole

    schema = DatasetSchema(
        "inventory",
        (
            FeatureSpec("label", FeatureKind.CATEGORICAL),
            FeatureSpec("price", FeatureKind.CONTINUOUS),
            FeatureSpec("code", FeatureKind.CATEGORICAL),
            FeatureSpec(
                "active", FeatureKind.BOOLEAN, role=FeatureRole.TARGET, categories=("True", "False")
            ),
        ),
        (
            ConstraintSpec(
                "labels",
                "derived_mapping",
                {"source": "code", "target": "label", "mapping": {"A": "red", "B": "green"}},
            ),
        ),
    )
    train = pd.DataFrame(
        {
            "label": ["red", "green"] * 150,
            "price": np.arange(300) + 0.5,
            "code": ["A", "B"] * 150,
            "active": [False, True, False] * 100,
        }
    )
    sample, report = generate_raking(train, schema, 1200, max_parents=2, balance_by=["active"])
    assert list(sample) == schema.column_names
    assert sample.active.sum() == 400
    assert sample.code.eq("A").equals(sample.label.eq("red"))
    assert report["parents"]["label"] == ("code",)
    assert report["parents"]["active"] == ()
    assert max(map(len, report["parents"].values())) == 2
    assert sample.merge(train).empty


def test_wide_counts_draw_only_observed_integers():
    schema = DatasetSchema("units", (FeatureSpec("units", FeatureKind.COUNT),))
    train = pd.DataFrame({"units": 7 * np.arange(2000)})
    model = RakingGenerator(schema, {"units": []}, bins=12).fit(train)
    assert len(model.columns["units"].values) <= 13
    assert model.sample(1100).units.isin(train.units).all()
