from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tabraking.config import load_config
from tabraking.data.metadata import load_metadata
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


def _claims_sample(train, schema, rows):
    options = load_config("configs/claims.yaml")["raking"]
    return generate_raking(train, schema, rows, **options)


def _claims_fixture():
    rng = np.random.default_rng(14)
    n = 800
    tx = np.arange(n) % 4 == 0
    frame = pd.DataFrame(
        {
            "state": np.where(tx, "TX", "CO"),
            "zipcode": np.where(tx, 79407, 80015),
            "catastrophe_event": pd.Series(np.where(tx, "X", None), dtype="string"),
            "catastrophe_date": np.where(tx, "6/5/25", None),
            "loss_date": np.where(tx, "2025-06-05", "2023-05-10"),
            "roof_damage_actions": np.where(tx, None, "Roof Repair"),
            "roof_type": rng.choice(["Metal", "Other"], n),
            "year_built": np.where(tx, np.nan, rng.integers(1940, 2024, n)),
            "roof_age": rng.integers(0, 15, n),
            "loss_amount": np.round(rng.uniform(10, 1000, n), 2),
        }
    )
    co = frame.state.eq("CO")
    frame.loc[co, "roof_age"] = (2023 - frame.loc[co, "year_built"]).clip(upper=30)
    return frame


def test_claims_support_and_novelty_after_sampling():
    schema = load_metadata("metadata/claims.yaml").schema
    train = _claims_fixture()
    train.loc[train.index % 9 == 0, "loss_amount"] = 0
    sample, report = _claims_sample(train, schema, 1200)
    pd.testing.assert_frame_equal(sample, _claims_sample(train, schema, 1200)[0])
    assert len(sample) == 1200
    assert report["drawn_singleton_profiles"] > 0
    assert list(sample) == schema.column_names
    assert sample.merge(train).empty
    unique_profiles = train.drop(columns="loss_amount").drop_duplicates(keep=False)
    assert sample.merge(unique_profiles).empty
    tx = sample.state.eq("TX")
    assert tx.sum() == pytest.approx(300, abs=1)
    assert sample.loss_amount.eq(0).mean() == pytest.approx(
        train.loss_amount.eq(0).mean(), abs=0.002
    )
    assert tx.equals(sample.year_built.isna())
    assert tx.equals(sample.roof_damage_actions.isna())
    assert sample.loc[tx, "zipcode"].eq(79407).all()
    assert sample.loc[~tx, "catastrophe_date"].isna().all()
    assert (sample.loc[~tx, "year_built"] + sample.loc[~tx, "roof_age"] <= 2023).all()


def test_claims_cannot_emit_a_degenerate_training_record():
    schema = load_metadata("metadata/claims.yaml").schema
    with pytest.raises(RuntimeError, match="Too few novel"):
        _claims_sample(_claims_fixture().iloc[:1], schema, 1)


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


def test_recipe_rejects_invalid_references():
    schema = load_metadata("metadata/claims.yaml").schema
    options = load_config("configs/claims.yaml")["raking"]
    train = _claims_fixture()
    with pytest.raises(ValueError, match="earlier date"):
        generate_raking(
            train,
            schema,
            30,
            **{**options, "upper_bounds": {"year_built": {"year_of": "roof_type"}}},
        )
    with pytest.raises(ValueError, match="balance_by"):
        generate_raking(train, schema, 30, **{**options, "balance_by": ["unknown"]})
    with pytest.raises(ValueError, match="profile_exclude"):
        generate_raking(train, schema, 30, **{**options, "profile_exclude": schema.column_names})
