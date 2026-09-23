"""Deterministic tests for Phase 3A calibration-data construction."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sme_sim.data.calibration_dataset import (
    CALIBRATION_COLUMNS,
    CalibrationDesign,
    PopulationExpectations,
    analyze_calibration_dataset,
    assign_temporal_split,
    build_calibration_candidates,
    build_production_category_features,
    derive_holdout_start,
    render_calibration_dataset_report,
    select_complete_cases,
    validate_temporal_split,
    write_calibration_dataset,
    write_calibration_dataset_report,
)


@pytest.fixture
def expectations() -> PopulationExpectations:
    return PopulationExpectations(observable=8, positive=3, negative=5)


@pytest.fixture
def design() -> CalibrationDesign:
    return CalibrationDesign.from_mapping(
        {
            "primary_outcome": "repeat_within_180d",
            "primary_features": [
                "category_log_relative_price",
                "signed_delivery_difference_days",
                "history_state_returning",
            ],
            "category_reference": {
                "statistic": "median",
                "minimum_prior_observations": 5,
                "episode_aggregation": "median",
                "temporal_rule": "strictly_prior_episode_start",
            },
            "temporal_validation": {
                "holdout_fraction": 0.20,
                "outcome_horizon_days": 180,
                "require_training_label_observable_before_holdout": True,
            },
            "sensitivity_features": {
                "price": [
                    "log_index_episode_item_price_total",
                    "log_index_episode_total_paid_proxy",
                ],
                "delivery": ["delivery_late_only_days", "delivery_binary_late"],
            },
            "sensitivity_outcomes": ["repeat_within_90d", "repeat_within_270d"],
        }
    )


@pytest.fixture
def foundation() -> pd.DataFrame:
    timestamps = pd.to_datetime(
        [
            "2019-01-01",
            "2019-02-01",
            "2019-03-01",
            "2019-04-01",
            "2019-05-01",
            "2019-06-01",
            "2019-12-01",
            "2020-01-01",
        ]
    )
    return pd.DataFrame(
        {
            "customer_unique_id": [f"u{value}" for value in range(8)],
            "episode_index": [1, 1, 1, 1, 1, 1, 2, 2],
            "index_timestamp": timestamps,
            "index_episode_start_timestamp": timestamps - pd.Timedelta(days=10),
            "primary_outcome_observable": True,
            "full_followup_90d": True,
            "full_followup_180d": True,
            "full_followup_270d": [True, True, True, True, True, True, False, False],
            "repeat_within_90d": pd.array([0, 1, 0, 0, 1, 0, 0, 0], dtype="Int64"),
            "repeat_within_180d": pd.array([0, 1, 0, 0, 1, 0, 1, 0], dtype="Int64"),
            "repeat_within_270d": pd.array([0, 1, 0, 1, 1, 0, pd.NA, pd.NA], dtype="Int64"),
            "prior_episode_count": [0, 0, 0, 0, 0, 1, 1, 1],
            "cumulative_episode_count": [1, 1, 1, 1, 1, 2, 2, 2],
            "index_episode_item_price_total": [10, 20, 30, 40, 50, 60, 70, 80],
            "index_episode_freight_total": [1, 2, 3, 4, 5, 6, 7, 8],
            "previous_episode_item_price_total": [pd.NA] * 5 + [30, 40, 50],
            "prior_cumulative_item_price_total": [0, 0, 0, 0, 0, 30, 40, 50],
            "index_episode_actual_delivery_days": [10] * 8,
            "index_episode_max_delivery_difference_days": [-2, -1, 0, 1, 2, 3, -3, 4],
        }
    )


@pytest.fixture
def category_items(foundation: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_unique_id": foundation["customer_unique_id"],
            "episode_index": foundation["episode_index"],
            "episode_start_timestamp": foundation["index_episode_start_timestamp"],
            "product_category_name": "category_a",
            "item_price": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
        }
    )


def test_source_population_invariants_are_enforced(
    foundation, category_items, design
) -> None:
    with pytest.raises(ValueError, match="expected observable=99, actual observable=8"):
        analyze_calibration_dataset(
            foundation,
            category_items,
            design,
            PopulationExpectations(observable=99, positive=3, negative=96),
        )


def test_production_category_reference_requires_five_prior_observations(
    category_items,
) -> None:
    _, episodes = build_production_category_features(category_items, minimum_prior=5)
    values = episodes.set_index("customer_unique_id")["category_log_relative_price"]
    assert values.loc["u4"] is np.nan or pd.isna(values.loc["u4"])
    assert values.loc["u5"] == pytest.approx(np.log(60.0 / 30.0))


def test_current_simultaneous_and_future_items_are_excluded_from_reference() -> None:
    items = pd.DataFrame(
        [
            ("a", 1, "2020-01-01", "cat", 10.0),
            ("b", 1, "2020-01-02", "cat", 20.0),
            ("c", 1, "2020-01-03", "cat", 30.0),
            ("d", 1, "2020-01-04", "cat", 40.0),
            ("e", 1, "2020-01-05", "cat", 50.0),
            ("current", 1, "2020-01-06", "cat", 60.0),
            ("current", 1, "2020-01-06", "cat", 600.0),
            ("future", 1, "2020-01-07", "cat", 1000.0),
        ],
        columns=[
            "customer_unique_id",
            "episode_index",
            "episode_start_timestamp",
            "product_category_name",
            "item_price",
        ],
    )
    enriched, _ = build_production_category_features(items, minimum_prior=5)
    simultaneous = enriched.loc[enriched["customer_unique_id"].eq("current")]
    assert simultaneous["prior_category_observation_count"].tolist() == [5, 5]
    assert simultaneous["prior_category_median_price"].tolist() == [30.0, 30.0]
    future = enriched.loc[enriched["customer_unique_id"].eq("future")].iloc[0]
    assert future["prior_category_median_price"] == 40.0


def test_production_category_builder_rejects_non_frozen_threshold(category_items) -> None:
    with pytest.raises(ValueError, match="must remain 5"):
        build_production_category_features(category_items, minimum_prior=4)


def test_production_episode_uses_median_of_only_eligible_item_values() -> None:
    history = [
        (f"h{i}", 1, f"2020-01-0{i + 1}", "cat", float(value))
        for i, value in enumerate([10, 20, 30, 40, 50])
    ]
    current = [
        ("current", 1, "2020-01-10", "cat", 30.0),
        ("current", 1, "2020-01-10", "cat", 60.0),
    ]
    items = pd.DataFrame(
        history + current,
        columns=[
            "customer_unique_id",
            "episode_index",
            "episode_start_timestamp",
            "product_category_name",
            "item_price",
        ],
    )
    _, episodes = build_production_category_features(items, minimum_prior=5)
    value = episodes.loc[
        episodes["customer_unique_id"].eq("current"), "category_log_relative_price"
    ].iloc[0]
    assert value == pytest.approx(np.median([0.0, np.log(2.0)]))


def test_missing_category_reference_remains_missing_without_fallback(
    foundation, category_items
) -> None:
    _, episodes = build_production_category_features(category_items, minimum_prior=5)
    candidates = build_calibration_candidates(foundation, episodes, minimum_prior=5)
    assert pd.isna(candidates.loc[0, "category_log_relative_price"])
    assert candidates.loc[0, "log_index_episode_item_price_total"] == pytest.approx(
        np.log(10.0)
    )


def test_history_state_encoding_matches_prior_episode_count(
    foundation, category_items
) -> None:
    _, episodes = build_production_category_features(category_items, minimum_prior=5)
    candidates = build_calibration_candidates(foundation, episodes, minimum_prior=5)
    assert candidates["history_state"].tolist() == ["first_purchase"] * 5 + ["returning"] * 3
    assert candidates["history_state_returning"].tolist() == [0, 0, 0, 0, 0, 1, 1, 1]


def test_delivery_primary_and_sensitivity_fields_are_derived_from_foundation(
    foundation, category_items
) -> None:
    _, episodes = build_production_category_features(category_items, minimum_prior=5)
    candidates = build_calibration_candidates(foundation, episodes, minimum_prior=5)
    assert candidates["signed_delivery_difference_days"].tolist() == [-2, -1, 0, 1, 2, 3, -3, 4]
    assert candidates["delivery_late_only_days"].tolist() == [0, 0, 0, 1, 2, 3, 0, 4]
    assert candidates["delivery_binary_late"].tolist() == [0, 0, 0, 1, 1, 1, 0, 1]


def test_complete_case_filter_requires_only_primary_fields() -> None:
    frame = pd.DataFrame(
        {
            "repeat_within_180d": pd.array([1, 0, 1, 0], dtype="Int64"),
            "category_log_relative_price": [0.1, np.nan, 0.3, 0.4],
            "signed_delivery_difference_days": [1.0, 2.0, np.nan, 4.0],
            "history_state_returning": pd.array([1, 0, 1, 0], dtype="Int64"),
            "repeat_within_90d": [pd.NA, 0, 1, pd.NA],
        }
    )
    complete = select_complete_cases(frame)
    assert complete.index.tolist() == [0, 3]
    assert complete["repeat_within_180d"].tolist() == [1, 0]


def test_holdout_cutoff_is_derived_after_complete_case_filtering() -> None:
    candidates = pd.DataFrame(
        {
            "index_timestamp": pd.to_datetime(
                ["2020-01-01", "2020-02-01", "2020-03-01", "2099-01-01"]
            ),
            "repeat_within_180d": [0, 0, 1, 1],
            "category_log_relative_price": [0.1, 0.2, 0.3, np.nan],
            "signed_delivery_difference_days": [0.0, 0.0, 0.0, 0.0],
            "history_state_returning": [0, 0, 1, 1],
        }
    )
    complete = select_complete_cases(candidates)
    assert derive_holdout_start(complete["index_timestamp"], 0.20) == pd.Timestamp("2020-03-01")


def test_holdout_cutoff_does_not_read_outcomes() -> None:
    timestamps = pd.Series(pd.date_range("2020-01-01", periods=10, freq="D"))
    first = derive_holdout_start(timestamps, 0.20)
    mutated_outcomes = pd.Series([1, 0] * 5)
    assert mutated_outcomes.sum() == 5
    assert derive_holdout_start(timestamps, 0.20) == first


def test_identical_cutoff_timestamps_all_enter_holdout() -> None:
    frame = pd.DataFrame(
        {
            "index_timestamp": pd.to_datetime(
                ["2019-01-01", "2019-02-01", "2020-01-01", "2020-01-01", "2020-02-01"]
            )
        }
    )
    cutoff = derive_holdout_start(frame["index_timestamp"], 0.40)
    assigned = assign_temporal_split(frame, cutoff, outcome_horizon_days=180)
    assert cutoff == pd.Timestamp("2020-01-01")
    assert assigned.loc[assigned["index_timestamp"].eq(cutoff), "temporal_split"].eq("holdout").all()


def test_train_purged_holdout_assignment_obeys_label_availability() -> None:
    frame = pd.DataFrame(
        {"index_timestamp": pd.to_datetime(["2019-01-01", "2019-09-01", "2020-01-01"])}
    )
    assigned = assign_temporal_split(frame, pd.Timestamp("2020-01-01"), 180)
    assert assigned["temporal_split"].tolist() == ["train", "purged", "holdout"]


def test_temporal_assignments_are_mutually_exclusive_and_exhaustive() -> None:
    frame = pd.DataFrame(
        {"index_timestamp": pd.to_datetime(["2019-01-01", "2019-09-01", "2020-01-01"])}
    )
    assigned = assign_temporal_split(frame, pd.Timestamp("2020-01-01"), 180)
    checks = validate_temporal_split(assigned, pd.Timestamp("2020-01-01"), 180)
    assert checks == {
        "train_labels_observable_by_holdout": True,
        "holdout_at_or_after_boundary": True,
        "purged_excluded_from_train_and_holdout": True,
        "assignments_mutually_exclusive": True,
        "assignments_exhaustive": True,
        "no_random_split": True,
    }


def test_invalid_training_assignment_is_rejected() -> None:
    frame = pd.DataFrame(
        {
            "index_timestamp": pd.to_datetime(["2019-12-01"]),
            "temporal_split": ["train"],
        }
    )
    with pytest.raises(AssertionError, match="training row"):
        validate_temporal_split(frame, pd.Timestamp("2020-01-01"), 180)


def test_temporal_validator_rejects_eligible_train_row_labelled_purged() -> None:
    frame = pd.DataFrame(
        {
            "index_timestamp": pd.to_datetime(["2019-01-01", "2020-01-01"]),
            "temporal_split": ["purged", "holdout"],
        }
    )
    with pytest.raises(AssertionError, match="exact chronological rule"):
        validate_temporal_split(frame, pd.Timestamp("2020-01-01"), 180)


def test_future_category_data_cannot_change_earlier_production_feature(
    category_items,
) -> None:
    _, baseline = build_production_category_features(category_items, minimum_prior=5)
    future = pd.DataFrame(
        [("future", 1, "2099-01-01", "category_a", 1_000_000.0)],
        columns=category_items.columns,
    )
    _, altered = build_production_category_features(
        pd.concat([category_items, future], ignore_index=True), minimum_prior=5
    )
    baseline_value = baseline.loc[baseline["customer_unique_id"].eq("u5"), "category_log_relative_price"].iloc[0]
    altered_value = altered.loc[altered["customer_unique_id"].eq("u5"), "category_log_relative_price"].iloc[0]
    assert altered_value == baseline_value


def test_class_labels_are_preserved(foundation, category_items) -> None:
    _, episodes = build_production_category_features(category_items, minimum_prior=5)
    candidates = build_calibration_candidates(foundation, episodes, minimum_prior=5)
    assert candidates["repeat_within_180d"].equals(foundation["repeat_within_180d"])


def test_calibration_output_schema_is_exact(foundation, category_items) -> None:
    _, episodes = build_production_category_features(category_items, minimum_prior=5)
    candidates = build_calibration_candidates(foundation, episodes, minimum_prior=5)
    complete = select_complete_cases(candidates)
    cutoff = derive_holdout_start(complete["index_timestamp"], 0.20)
    output = assign_temporal_split(complete, cutoff, 180)
    assert output.loc[:, CALIBRATION_COLUMNS].columns.tolist() == CALIBRATION_COLUMNS


def test_calibration_design_validates_frozen_choices(design) -> None:
    assert design.category_reference.minimum_prior_observations == 5
    assert design.temporal_validation.holdout_fraction == 0.20
    with pytest.raises(ValueError, match="minimum_prior_observations"):
        CalibrationDesign.from_mapping(
            {
                "primary_outcome": "repeat_within_180d",
                "primary_features": [
                    "category_log_relative_price",
                    "signed_delivery_difference_days",
                    "history_state_returning",
                ],
                "category_reference": {
                    "statistic": "median",
                    "minimum_prior_observations": 4,
                    "episode_aggregation": "median",
                    "temporal_rule": "strictly_prior_episode_start",
                },
                "temporal_validation": {
                    "holdout_fraction": 0.20,
                    "outcome_horizon_days": 180,
                    "require_training_label_observable_before_holdout": True,
                },
                "sensitivity_features": {"price": [], "delivery": []},
                "sensitivity_outcomes": [],
            }
        )


def test_calibration_design_rejects_string_boolean(design) -> None:
    values = {
        "primary_outcome": design.primary_outcome,
        "primary_features": list(design.primary_features),
        "category_reference": {
            "statistic": "median",
            "minimum_prior_observations": 5,
            "episode_aggregation": "median",
            "temporal_rule": "strictly_prior_episode_start",
        },
        "temporal_validation": {
            "holdout_fraction": 0.20,
            "outcome_horizon_days": 180,
            "require_training_label_observable_before_holdout": "false",
        },
        "sensitivity_features": {
            "price": list(design.sensitivity_features["price"]),
            "delivery": list(design.sensitivity_features["delivery"]),
        },
        "sensitivity_outcomes": list(design.sensitivity_outcomes),
    }
    with pytest.raises(ValueError, match="must be boolean"):
        CalibrationDesign.from_mapping(values)


def test_calibration_design_rejects_changed_sensitivity_fields(design) -> None:
    values = {
        "primary_outcome": design.primary_outcome,
        "primary_features": list(design.primary_features),
        "category_reference": {
            "statistic": "median",
            "minimum_prior_observations": 5,
            "episode_aggregation": "median",
            "temporal_rule": "strictly_prior_episode_start",
        },
        "temporal_validation": {
            "holdout_fraction": 0.20,
            "outcome_horizon_days": 180,
            "require_training_label_observable_before_holdout": True,
        },
        "sensitivity_features": {
            "price": ["freight_share"],
            "delivery": list(design.sensitivity_features["delivery"]),
        },
        "sensitivity_outcomes": list(design.sensitivity_outcomes),
    }
    with pytest.raises(ValueError, match="sensitivity_features.price"):
        CalibrationDesign.from_mapping(values)


def test_calibration_design_rejects_unknown_keys(design) -> None:
    values = {
        "primary_outcome": design.primary_outcome,
        "primary_features": list(design.primary_features),
        "category_reference": {
            "statistic": "median",
            "minimum_prior_observations": 5,
            "episode_aggregation": "median",
            "temporal_rule": "strictly_prior_episode_start",
        },
        "temporal_validation": {
            "holdout_fraction": 0.20,
            "outcome_horizon_days": 180,
            "require_training_label_observable_before_holdout": True,
        },
        "sensitivity_features": {
            "price": list(design.sensitivity_features["price"]),
            "delivery": list(design.sensitivity_features["delivery"]),
        },
        "sensitivity_outcomes": list(design.sensitivity_outcomes),
        "unexpected": "value",
    }
    with pytest.raises(ValueError, match="unknown keys"):
        CalibrationDesign.from_mapping(values)


def test_analysis_reports_class_count_flags_without_changing_cutoff(
    foundation, category_items, design, expectations
) -> None:
    result = analyze_calibration_dataset(foundation, category_items, design, expectations)
    returning_coverage = result.category_reference["by_history_state"]["returning"]
    assert returning_coverage["coverage_percentage"] == pytest.approx(100.0)
    assert result.temporal_validation["train_fewer_than_500_positives"] is True
    assert result.temporal_validation["holdout_fewer_than_100_positives"] is True
    assert result.holdout_start_timestamp == pd.Timestamp("2020-01-01")


def test_report_contains_required_methodological_safeguards(
    foundation, category_items, design, expectations
) -> None:
    result = analyze_calibration_dataset(foundation, category_items, design, expectations)
    report = render_calibration_dataset_report(result)
    assert "The primary calibration model has not yet been fitted." in report
    assert "no random split is used" in report
    assert "complete 180-day outcome observable" in report
    assert "excluded from both primary training and holdout" in report
    assert "does not establish Malaysian behavioural coefficients" in report


def test_writers_create_csv_and_markdown(
    tmp_path: Path, foundation, category_items, design, expectations
) -> None:
    result = analyze_calibration_dataset(foundation, category_items, design, expectations)
    csv_path = write_calibration_dataset(result.dataset, tmp_path / "calibration.csv")
    report_path = write_calibration_dataset_report(result, tmp_path / "audit.md")
    assert pd.read_csv(csv_path).columns.tolist() == CALIBRATION_COLUMNS
    assert report_path.read_text(encoding="utf-8").startswith("# Olist Calibration Dataset Audit")


def test_primary_predictors_are_not_standardized(
    foundation, category_items, design, expectations
) -> None:
    result = analyze_calibration_dataset(foundation, category_items, design, expectations)
    assert result.dataset.columns.tolist() == CALIBRATION_COLUMNS
    assert not any("standard" in column for column in result.dataset.columns)
    assert not any("prediction" in column for column in result.dataset.columns)
    assert not any("coefficient" in column for column in result.dataset.columns)
