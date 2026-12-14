from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tabraking.evaluation import evaluate_data
from tabraking.schema import DatasetSchema, FeatureKind, FeatureRole, FeatureSpec


def test_numeric_report_exposes_exact_zeros_and_tails_without_counting_missing():
    from tabraking.evaluation import _evaluate_column

    feature = FeatureSpec("n", FeatureKind.CONTINUOUS, nullable=True)
    result = _evaluate_column(pd.Series([0., 0., 1., np.nan]),
                              pd.Series([0., 1e-10, 3., np.nan]), feature)
    assert result['real_zero_rate'] == .5
    assert result['candidate_zero_rate'] == .25
    assert result['real_missing_rate'] == result['candidate_missing_rate'] == .25
    assert result['real_p99'] == pytest.approx(.98)
    assert result['candidate_p99'] == pytest.approx(2.94)
    missing = _evaluate_column(pd.Series([np.nan]), pd.Series([np.nan]), feature)
    assert missing['real_zero_rate'] == missing['candidate_zero_rate'] == 0
    assert missing['real_p99'] is missing['candidate_p99'] is None


@pytest.fixture
def evaluation_schema() -> DatasetSchema:
    return DatasetSchema(
        name="evaluation_fixture",
        features=(
            FeatureSpec("value", FeatureKind.CONTINUOUS, nullable=True),
            FeatureSpec(
                "group",
                FeatureKind.CATEGORICAL,
                categories=("a", "b"),
            ),
            FeatureSpec(
                "outcome",
                FeatureKind.BOOLEAN,
                role=FeatureRole.TARGET,
                categories=("no", "yes"),
            ),
        ),
    )


@pytest.fixture
def evaluation_frame() -> pd.DataFrame:
    rng = np.random.default_rng(12)
    values = rng.normal(size=160)
    groups = np.where(values > 0, "a", "b")
    outcomes = np.where(values + rng.normal(scale=0.4, size=len(values)) > 0, "yes", "no")
    frame = pd.DataFrame({"value": values, "group": groups, "outcome": outcomes})
    frame.loc[[3, 19, 77], "value"] = np.nan
    return frame


def test_identical_data_has_perfect_fidelity_and_associations(
    evaluation_frame: pd.DataFrame,
    evaluation_schema: DatasetSchema,
) -> None:
    report = evaluate_data(evaluation_frame, evaluation_frame.copy(), evaluation_schema)

    assert report.aggregate["univariate_fidelity"] == pytest.approx(1.0)
    assert report.aggregate["association_fidelity"] == pytest.approx(1.0)
    assert report.associations["structured_pair_count"] > 0
    assert report.associations["retention"] == pytest.approx(1.0)
    assert report.associations["structured_pair_mae"] == pytest.approx(0.0)
    assert report.aggregate["constraint_validity"] == pytest.approx(1.0)
    assert all(column["quality_score"] == pytest.approx(1.0) for column in report.columns)
    assert report.utility is not None
    assert report.utility["status"] == "ok"
    assert report.privacy["exact_match_rate"] == pytest.approx(1.0)


def test_shifted_data_reduces_column_and_association_fidelity(
    evaluation_frame: pd.DataFrame,
    evaluation_schema: DatasetSchema,
) -> None:
    shifted = evaluation_frame.copy()
    shifted["value"] = shifted["value"] + 8
    shifted["group"] = "a"

    report = evaluate_data(evaluation_frame, shifted, evaluation_schema)
    by_column = {item["column"]: item for item in report.columns}

    assert by_column["value"]["quality_score"] < 0.5
    assert by_column["group"]["quality_score"] < 0.8
    assert report.aggregate["association_fidelity"] < 1.0
    assert report.detection["status"] == "ok"
    assert report.detection["roc_auc"] > 0.8


def test_tail_diagnostics_see_what_the_ks_statistic_cannot(
    evaluation_frame: pd.DataFrame,
    evaluation_schema: DatasetSchema,
) -> None:
    """A synthetic column that reproduces the real quantiles everywhere except that
    it stretches its top 1% tenfold scores nearly perfect KS -- and a std ratio and
    outer-bin mass ratio far from one."""

    rng = np.random.default_rng(5)
    real = evaluation_frame.copy()
    real["value"] = np.exp(rng.normal(size=len(real)))
    candidate = real.copy()
    top = candidate["value"] > candidate["value"].quantile(0.99)
    candidate.loc[top, "value"] = candidate.loc[top, "value"] * 10.0

    report = evaluate_data(real, candidate, evaluation_schema)
    value = {item["column"]: item for item in report.columns}["value"]

    assert value["statistic"] < 0.05  # KS barely moves
    assert value["std_ratio"] > 2.0
    assert value["candidate_p99"] > 3.0 * value["real_p99"]
    assert value["outer_bin_mass_ratio"] >= 1.0
    assert report.detection["status"] == "ok"
    assert "roc_auc_boosted" in report.detection
    assert 0.0 <= report.detection["roc_auc_boosted"] <= 1.0
    # The boosted detector is a report field only; aggregates are unchanged in form.
    assert set(report.aggregate) == {
        "univariate_fidelity", "association_fidelity", "detection_quality",
        "constraint_validity", "overall_quality",
    }

    identical = evaluate_data(real, real.copy(), evaluation_schema)
    same = {item["column"]: item for item in identical.columns}["value"]
    assert same["std_ratio"] == pytest.approx(1.0)
    assert same["outer_bin_mass_ratio"] == pytest.approx(1.0)


def test_evaluation_rejects_missing_schema_columns(
    evaluation_frame: pd.DataFrame,
    evaluation_schema: DatasetSchema,
) -> None:
    with pytest.raises(ValueError, match="missing schema columns"):
        evaluate_data(evaluation_frame, evaluation_frame.drop(columns="group"), evaluation_schema)


def test_invalid_candidate_numeric_is_reported_as_a_schema_violation(
    evaluation_frame: pd.DataFrame,
    evaluation_schema: DatasetSchema,
) -> None:
    candidate = evaluation_frame.copy()
    candidate["value"] = candidate["value"].astype(object)
    candidate.loc[0, "value"] = "not-a-number"

    report = evaluate_data(evaluation_frame, candidate, evaluation_schema)

    assert report.constraints["violation_counts"]["value_numeric_parse"] == 1
    assert report.constraints["rows_with_any_violation"] == 1


def test_regression_target_runs_train_on_candidate_utility() -> None:
    schema = DatasetSchema(
        name="regression_fixture",
        features=(
            FeatureSpec("value", FeatureKind.CONTINUOUS),
            FeatureSpec("group", FeatureKind.CATEGORICAL, categories=("a", "b")),
            FeatureSpec(
                "target",
                FeatureKind.CONTINUOUS,
                role=FeatureRole.TARGET,
            ),
        ),
    )
    values = np.linspace(-2, 2, 120)
    frame = pd.DataFrame(
        {
            "value": values,
            "group": np.where(values > 0, "a", "b"),
            "target": 3 * values + 1,
        }
    )

    report = evaluate_data(frame, frame.copy(), schema)

    assert report.utility is not None
    assert report.utility["status"] == "ok"
    assert report.utility["task"] == "regression"
    assert report.utility["candidate_train_r2"] > 0.99


def test_classification_report_exposes_minority_counts_and_recall(evaluation_frame, evaluation_schema):
    candidate = pd.concat([evaluation_frame[evaluation_frame.outcome == 'no'],
                           evaluation_frame[evaluation_frame.outcome == 'yes'].head(1)])
    utility = evaluate_data(evaluation_frame, candidate, evaluation_schema).utility
    assert utility['candidate_target_counts']['yes'] == 1
    assert utility['real_target_counts']['yes'] > 1
    assert sum(x['test_support'] for x in utility['per_class'].values()) == utility['test_rows']
    assert 0 <= utility['per_class']['yes']['candidate_recall'] <= 1
    prevalence = utility['target_prevalence']['yes']
    assert prevalence['candidate_rate'] == pytest.approx(1 / len(candidate))
    assert prevalence['candidate_to_real_ratio'] == pytest.approx(
        (1 / len(candidate)) / (utility['real_target_counts']['yes'] / len(evaluation_frame))
    )


def test_prevalence_survives_class_collapse_and_handles_absent_reference_class(
    evaluation_frame, evaluation_schema,
):
    only_no = evaluation_frame[evaluation_frame.outcome == 'no']
    collapsed = evaluate_data(evaluation_frame, only_no, evaluation_schema).utility
    assert collapsed['status'] == 'skipped'
    assert collapsed['target_prevalence']['yes']['candidate_to_real_ratio'] == 0
    introduced = evaluate_data(only_no, evaluation_frame, evaluation_schema).utility
    assert introduced['status'] == 'skipped'
    assert introduced['target_prevalence']['yes']['real_rate'] == 0
    assert introduced['target_prevalence']['yes']['candidate_to_real_ratio'] is None


def test_detection_repeats_add_a_mean_and_spread_without_moving_the_headline(
    evaluation_frame: pd.DataFrame,
    evaluation_schema: DatasetSchema,
) -> None:
    """The headline AUC is one draw of candidate rows. Repeats report how much that
    draw moves and build a second overall score from the mean; every number the report
    carried before is the same with and without them."""

    rng = np.random.default_rng(11)
    real = evaluation_frame.copy()
    # Four times as many candidate rows as real ones, so each draw uses a quarter.
    candidate = pd.concat([evaluation_frame] * 4, ignore_index=True)
    candidate["value"] = candidate["value"] + rng.normal(scale=0.5, size=len(candidate))

    single = evaluate_data(real, candidate, evaluation_schema)
    repeated = evaluate_data(real, candidate, evaluation_schema, detection_repeats=6)

    assert "resampled" not in single.detection
    assert "overall_quality_resampled" not in single.aggregate
    for key, value in single.aggregate.items():
        assert repeated.aggregate[key] == pytest.approx(value, abs=0)
    assert repeated.detection["roc_auc"] == single.detection["roc_auc"]

    resampled = repeated.detection["resampled"]
    assert resampled["repeats"] == 6
    assert resampled["roc_auc_min"] <= resampled["roc_auc_mean"] <= resampled["roc_auc_max"]
    assert resampled["roc_auc_min"] <= single.detection["roc_auc"] <= resampled["roc_auc_max"]
    assert resampled["roc_auc_sd"] > 0.0  # the draws differ
    assert resampled["quality_score"] == pytest.approx(
        1.0 - abs(2.0 * resampled["roc_auc_mean"] - 1.0)
    )
    terms = [repeated.aggregate[key] for key in
             ("univariate_fidelity", "association_fidelity", "constraint_validity")]
    assert repeated.aggregate["overall_quality_resampled"] == pytest.approx(
        np.mean([*terms, resampled["quality_score"]])
    )

    with pytest.raises(ValueError, match="detection_repeats"):
        evaluate_data(real, candidate, evaluation_schema, detection_repeats=0)
