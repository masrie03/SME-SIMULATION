"""Deterministic tests for the Phase 3A.1 temporal-split adequacy audit."""

from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest

from sme_sim.data.temporal_split_adequacy import (
    HOLDOUT_FRACTIONS,
    analyze_temporal_split_adequacy,
    audit_candidate_split,
    calculate_standardized_mean_difference,
    calculate_temporal_shift,
    planned_model_event_support,
    render_temporal_split_adequacy_report,
    run_temporal_split_adequacy,
    summarize_feature,
    summarize_split,
)


@pytest.fixture
def calibration_frame() -> pd.DataFrame:
    timestamps = pd.Series(
        [pd.Timestamp("2017-01-01") + pd.Timedelta(days=60 * index) for index in range(20)]
    )
    return pd.DataFrame(
        {
            "customer_unique_id": [f"u{index % 10}" for index in range(20)],
            "episode_index": [1] * 10 + [2] * 10,
            "index_timestamp": timestamps,
            "history_state": [
                "first_purchase" if index % 2 == 0 else "returning"
                for index in range(20)
            ],
            "history_state_returning": [index % 2 for index in range(20)],
            "category_log_relative_price": [float(index) for index in range(20)],
            "signed_delivery_difference_days": [float(index * 2) for index in range(20)],
            "repeat_within_180d": [1 if index % 3 == 1 else 0 for index in range(20)],
            "temporal_split": ["train"] * 14 + ["purged"] * 2 + ["holdout"] * 4,
        }
    )


@pytest.fixture
def valid_config_text() -> str:
    return """primary_outcome: repeat_within_180d
primary_features:
  - category_log_relative_price
  - signed_delivery_difference_days
  - history_state_returning
category_reference:
  statistic: median
  minimum_prior_observations: 5
  episode_aggregation: median
  temporal_rule: strictly_prior_episode_start
temporal_validation:
  holdout_fraction: 0.20
  outcome_horizon_days: 180
  require_training_label_observable_before_holdout: true
sensitivity_features:
  price:
    - log_index_episode_item_price_total
    - log_index_episode_total_paid_proxy
  delivery:
    - delivery_late_only_days
    - delivery_binary_late
sensitivity_outcomes:
  - repeat_within_90d
  - repeat_within_270d
"""


def test_train_history_state_summary(calibration_frame) -> None:
    train = calibration_frame.loc[calibration_frame["temporal_split"].eq("train")]
    summary = summarize_split(train)
    assert summary["observation_count"] == 14
    assert summary["positive_count"] == 5
    assert summary["negative_count"] == 9
    assert summary["first_purchase"]["observation_count"] == 7
    assert summary["first_purchase"]["positive_count"] == 2
    assert summary["returning"]["observation_count"] == 7
    assert summary["returning"]["positive_count"] == 3


def test_holdout_history_state_summary(calibration_frame) -> None:
    holdout = calibration_frame.loc[calibration_frame["temporal_split"].eq("holdout")]
    summary = summarize_split(holdout)
    assert summary["observation_count"] == 4
    assert summary["positive_count"] == 2
    assert summary["first_purchase"]["positive_count"] == 1
    assert summary["returning"]["observation_count"] == 2
    assert summary["returning"]["positive_count"] == 1
    assert summary["returning"]["positive_rate"] == pytest.approx(0.5)


def test_purged_summary_includes_history_state_distribution(calibration_frame) -> None:
    purged = calibration_frame.loc[calibration_frame["temporal_split"].eq("purged")]
    summary = summarize_split(purged)
    assert summary["observation_count"] == 2
    assert summary["negative_count"] == 2
    assert summary["first_purchase"]["observation_count"] == 1
    assert summary["returning"]["observation_count"] == 1


def test_feature_distribution_summary(calibration_frame) -> None:
    train = calibration_frame.loc[calibration_frame["temporal_split"].eq("train")]
    summary = summarize_feature(train["category_log_relative_price"])
    assert summary["mean"] == pytest.approx(6.5)
    assert summary["standard_deviation"] == pytest.approx(4.1833001327)
    assert summary["minimum"] == 0.0
    assert summary["percentile_25"] == pytest.approx(3.25)
    assert summary["median"] == pytest.approx(6.5)
    assert summary["percentile_75"] == pytest.approx(9.75)
    assert summary["percentile_90"] == pytest.approx(11.7)
    assert summary["percentile_95"] == pytest.approx(12.35)
    assert summary["maximum"] == 13.0


def test_zero_pooled_variance_makes_smd_undefined() -> None:
    train = pd.Series([5.0, 5.0, 5.0])
    holdout = pd.Series([5.0, 5.0])
    assert calculate_standardized_mean_difference(train, holdout) is None


def test_nonzero_standardized_mean_difference_has_expected_sign_and_value() -> None:
    train = pd.Series([0.0, 2.0])
    holdout = pd.Series([2.0, 4.0])
    assert calculate_standardized_mean_difference(train, holdout) == pytest.approx(
        2 / (2**0.5)
    )


def test_temporal_shift_calculations(calibration_frame) -> None:
    train = calibration_frame.loc[calibration_frame["temporal_split"].eq("train")]
    holdout = calibration_frame.loc[calibration_frame["temporal_split"].eq("holdout")]
    shift = calculate_temporal_shift(train, holdout)
    assert shift["outcome_positive_rate"]["train"] == pytest.approx(5 / 14)
    assert shift["outcome_positive_rate"]["holdout"] == pytest.approx(0.5)
    assert shift["outcome_positive_rate"]["absolute_difference"] == pytest.approx(1 / 7)
    assert shift["outcome_positive_rate"]["relative_difference"] == pytest.approx(0.4)
    assert shift["returning_proportion"]["absolute_difference"] == 0.0
    assert shift["category_log_relative_price"]["mean_difference"] == 11.0
    assert shift["signed_delivery_difference_days"]["mean_difference"] == 22.0


def test_planned_model_event_support(calibration_frame) -> None:
    train = calibration_frame.loc[calibration_frame["temporal_split"].eq("train")]
    support = planned_model_event_support(train, slope_predictors=3)
    assert support["total_positive_events"] == 5
    assert support["positive_events_per_slope_predictor"] == pytest.approx(5 / 3)
    assert support["positive_events_per_parameter_with_intercept"] == pytest.approx(5 / 4)
    assert support["returning_positive_events"] == 3
    assert support["first_purchase_positive_events"] == 2
    assert support["flags"] == {
        "returning_positives_below_20": True,
        "returning_positives_below_50": True,
        "total_positives_below_100": True,
        "total_positives_below_500": True,
    }


@pytest.mark.parametrize(
    ("fraction", "cutoff_index", "train_rows", "train_positive", "purged_positive", "holdout_rows", "holdout_positive"),
    [
        (0.10, 18, 16, 5, 1, 2, 1),
        (0.15, 17, 15, 5, 1, 3, 1),
        (0.20, 16, 14, 5, 0, 4, 2),
        (0.25, 15, 13, 4, 1, 5, 2),
    ],
)
def test_candidate_split_fractions(
    calibration_frame,
    fraction,
    cutoff_index,
    train_rows,
    train_positive,
    purged_positive,
    holdout_rows,
    holdout_positive,
) -> None:
    result = audit_candidate_split(calibration_frame, fraction)
    assert result["holdout_start_timestamp"] == calibration_frame.loc[
        cutoff_index, "index_timestamp"
    ]
    assert result["train"]["observation_count"] == train_rows
    assert result["train"]["positive_count"] == train_positive
    assert result["purged"]["positive_count"] == purged_positive
    assert result["holdout"]["observation_count"] == holdout_rows
    assert result["holdout"]["positive_count"] == holdout_positive
    assert result["safeguards"]["assignments_exhaustive"] is True


def test_candidate_splits_prominently_retain_returning_support(calibration_frame) -> None:
    expected = {
        0.10: (8, 3, 1, 1),
        0.15: (7, 3, 2, 1),
        0.20: (7, 3, 2, 1),
        0.25: (6, 2, 3, 1),
    }
    for fraction, counts in expected.items():
        result = audit_candidate_split(calibration_frame, fraction)
        assert (
            result["train_returning_rows"],
            result["train_returning_positives"],
            result["holdout_returning_rows"],
            result["holdout_returning_positives"],
        ) == counts


def test_timestamp_consistent_cutoff_keeps_all_ties_in_holdout(calibration_frame) -> None:
    tied = calibration_frame.copy()
    tied.loc[15:17, "index_timestamp"] = tied.loc[16, "index_timestamp"]
    result = audit_candidate_split(tied, 0.20)
    cutoff = result["holdout_start_timestamp"]
    assert result["assigned"].loc[
        result["assigned"]["index_timestamp"].eq(cutoff), "temporal_split"
    ].eq("holdout").all()


def test_candidate_split_enforces_180_day_purge(calibration_frame) -> None:
    result = audit_candidate_split(calibration_frame, 0.20)
    assigned = result["assigned"]
    cutoff = result["holdout_start_timestamp"]
    train = assigned.loc[assigned["temporal_split"].eq("train")]
    purged = assigned.loc[assigned["temporal_split"].eq("purged")]
    assert (train["index_timestamp"] + pd.Timedelta(days=180)).le(cutoff).all()
    assert (purged["index_timestamp"] + pd.Timedelta(days=180)).gt(cutoff).all()


def test_cutoff_is_outcome_independent(calibration_frame) -> None:
    baseline = audit_candidate_split(calibration_frame, 0.20)["holdout_start_timestamp"]
    altered = calibration_frame.copy()
    altered["repeat_within_180d"] = 1 - altered["repeat_within_180d"]
    assert audit_candidate_split(altered, 0.20)["holdout_start_timestamp"] == baseline


def test_customer_overlap_by_fraction(calibration_frame) -> None:
    expected_overlap = {0.10: 2, 0.15: 3, 0.20: 4, 0.25: 5}
    for fraction, expected in expected_overlap.items():
        overlap = audit_candidate_split(calibration_frame, fraction)["customer_overlap"]
        assert overlap["customers_in_both"] == expected


def test_primary_20_percent_split_must_match_persisted_assignment(
    calibration_frame,
) -> None:
    result = analyze_temporal_split_adequacy(calibration_frame)
    assert result.primary_split_matches_recomputed_20_percent is True
    changed = calibration_frame.copy()
    changed.loc[0, "temporal_split"] = "purged"
    with pytest.raises(ValueError, match="does not match recomputed 20%"):
        analyze_temporal_split_adequacy(changed)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("repeat_within_180d", 2, "binary"),
        ("history_state", "unknown", "history_state"),
        ("history_state_returning", 2, "binary"),
        ("category_log_relative_price", "not-numeric", "numeric"),
    ],
)
def test_semantically_invalid_calibration_values_are_rejected(
    calibration_frame, column, value, message
) -> None:
    invalid = calibration_frame.copy()
    if isinstance(value, str) and column in {
        "category_log_relative_price",
        "signed_delivery_difference_days",
    }:
        invalid[column] = invalid[column].astype("object")
    invalid.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        analyze_temporal_split_adequacy(invalid)


def test_history_state_indicator_mismatch_is_rejected(calibration_frame) -> None:
    invalid = calibration_frame.copy()
    invalid.loc[0, "history_state_returning"] = 1
    with pytest.raises(ValueError, match="consistent"):
        analyze_temporal_split_adequacy(invalid)


def test_only_frozen_candidate_fractions_are_evaluated(calibration_frame) -> None:
    result = analyze_temporal_split_adequacy(calibration_frame)
    assert tuple(result.split_sensitivity) == HOLDOUT_FRACTIONS


def test_run_is_read_only_for_calibration_artifact_and_config(
    tmp_path: Path, calibration_frame, valid_config_text
) -> None:
    input_path = tmp_path / "calibration.csv"
    config_path = tmp_path / "calibration_design.yaml"
    report_path = tmp_path / "adequacy.md"
    calibration_frame.to_csv(input_path, index=False)
    config_path.write_text(valid_config_text, encoding="utf-8")
    input_before = sha256(input_path.read_bytes()).hexdigest()
    config_before = sha256(config_path.read_bytes()).hexdigest()
    result = run_temporal_split_adequacy(input_path, report_path, config_path)
    assert result.input_integrity == {
        "calibration_artifact_unchanged": True,
        "calibration_design_unchanged": True,
    }
    assert sha256(input_path.read_bytes()).hexdigest() == input_before
    assert sha256(config_path.read_bytes()).hexdigest() == config_before


@pytest.mark.parametrize("protected_name", ["calibration.csv", "calibration_design.yaml"])
def test_report_path_cannot_alias_protected_inputs(
    tmp_path: Path, calibration_frame, valid_config_text, protected_name
) -> None:
    input_path = tmp_path / "calibration.csv"
    config_path = tmp_path / "calibration_design.yaml"
    calibration_frame.to_csv(input_path, index=False)
    config_path.write_text(valid_config_text, encoding="utf-8")
    protected = tmp_path / protected_name
    before = sha256(protected.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="must differ from protected"):
        run_temporal_split_adequacy(input_path, protected, config_path)
    assert sha256(protected.read_bytes()).hexdigest() == before


def test_run_rejects_invalid_calibration_design(
    tmp_path: Path, calibration_frame
) -> None:
    input_path = tmp_path / "calibration.csv"
    config_path = tmp_path / "calibration_design.yaml"
    calibration_frame.to_csv(input_path, index=False)
    config_path.write_text("primary_outcome: wrong\n", encoding="utf-8")
    with pytest.raises(ValueError, match="calibration design"):
        run_temporal_split_adequacy(input_path, tmp_path / "report.md", config_path)


def test_direct_analysis_does_not_claim_file_integrity(calibration_frame) -> None:
    result = analyze_temporal_split_adequacy(calibration_frame)
    assert result.input_integrity == {
        "calibration_artifact_unchanged": None,
        "calibration_design_unchanged": None,
    }


def test_markdown_report_generation(calibration_frame) -> None:
    report = render_temporal_split_adequacy_report(
        analyze_temporal_split_adequacy(calibration_frame)
    )
    assert "The 20% chronological holdout remains the frozen primary Phase 3A design." in report
    assert "Alternative holdout fractions are evaluated only as sensitivity diagnostics." in report
    assert "No regression or coefficient estimation is performed in Phase 3A.1." in report
    assert "Train returning rows" in report
    assert "Holdout returning positives" in report
    for fraction in ("0.1", "0.15", "0.2", "0.25"):
        assert f"| {fraction} |" in report


def test_markdown_renders_undefined_smd_as_na(calibration_frame) -> None:
    constant = calibration_frame.copy()
    constant["category_log_relative_price"] = 5.0
    constant["signed_delivery_difference_days"] = -2.0
    report = render_temporal_split_adequacy_report(
        analyze_temporal_split_adequacy(constant)
    )
    assert report.count("| standardized_mean_difference | NA |") >= 2
