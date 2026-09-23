"""Deterministic synthetic tests for Phase 2C behavioural feature design."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sme_sim.data.behavioural_feature_design import (
    PopulationExpectations,
    aggregate_episode_relative_prices,
    analyze_behavioural_feature_design,
    assign_history_state,
    build_category_relative_item_features,
    build_delivery_candidates,
    build_simple_price_candidates,
    render_behavioural_feature_report,
    write_behavioural_feature_report,
)


@pytest.fixture
def expectations() -> PopulationExpectations:
    return PopulationExpectations(observable=8, positive=3, negative=5)


@pytest.fixture
def foundation() -> pd.DataFrame:
    prior = [0, 1, 0, 1, 0, 1, 0, 1]
    frame = pd.DataFrame(
        {
            "customer_unique_id": [f"u{i}" for i in range(1, 9)],
            "episode_index": [1, 2, 1, 2, 1, 2, 1, 2],
            "index_episode_start_timestamp": pd.date_range("2020-01-01", periods=8, freq="D"),
            "primary_outcome_observable": True,
            "repeat_within_180d": pd.array([0, 1, 1, 0, 0, 1, 0, 0], dtype="Int64"),
            "prior_episode_count": prior,
            "cumulative_episode_count": [value + 1 for value in prior],
            "index_episode_item_price_total": [100.0, 200.0, 50.0, 80.0, 120.0, 60.0, 40.0, 300.0],
            "index_episode_freight_total": [10.0, 20.0, 5.0, 20.0, 30.0, 6.0, 8.0, 60.0],
            "index_episode_total_paid_proxy": [110.0, 220.0, 55.0, 100.0, 150.0, 66.0, 48.0, 360.0],
            "previous_episode_item_price_total": [pd.NA, 100.0, pd.NA, 40.0, pd.NA, 120.0, pd.NA, 150.0],
            "prior_cumulative_item_price_total": [0.0, 100.0, 0.0, 40.0, 0.0, 120.0, 0.0, 150.0],
            "index_episode_actual_delivery_days": [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
            "index_episode_max_delivery_difference_days": [-5.0, -1.0, 0.0, 1.0, 3.0, 8.0, -10.0, 2.0],
            "index_episode_any_late_order": [False, False, False, True, True, True, False, True],
        }
    )
    excluded = frame.iloc[[0]].copy()
    excluded["customer_unique_id"] = "censored"
    excluded["primary_outcome_observable"] = False
    excluded["repeat_within_180d"] = pd.NA
    return pd.concat([frame, excluded], ignore_index=True)


@pytest.fixture
def category_items() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ("u1", 1, "2020-01-01", "cat_a", 10.0),
            ("u2", 2, "2020-01-02", "cat_a", 20.0),
            ("u2", 2, "2020-01-02", "cat_a", 30.0),
            ("u3", 1, "2020-01-02", "cat_a", 40.0),
            ("u4", 2, "2020-01-03", "cat_a", 20.0),
            ("u5", 1, "2020-01-04", "cat_b", 50.0),
            ("u6", 2, "2020-01-05", "cat_b", 100.0),
            ("u7", 1, "2020-01-06", "cat_a", 25.0),
            ("u8", 2, "2020-01-07", "cat_a", 35.0),
        ],
        columns=[
            "customer_unique_id",
            "episode_index",
            "episode_start_timestamp",
            "product_category_name",
            "item_price",
        ],
    )


@pytest.fixture
def result(foundation, category_items, expectations):
    return analyze_behavioural_feature_design(foundation, category_items, expectations)


def test_primary_population_invariants_are_enforced(foundation) -> None:
    with pytest.raises(ValueError, match="expected observable=99, actual observable=8"):
        analyze_behavioural_feature_design(
            foundation,
            pd.DataFrame(),
            PopulationExpectations(observable=99, positive=1, negative=98),
        )


def test_first_purchase_history_state_assignment() -> None:
    states = assign_history_state(pd.Series([0, 1, 2]))
    assert states.tolist() == ["first_purchase", "returning", "returning"]


def test_returning_history_state_assignment() -> None:
    assert assign_history_state(pd.Series([4])).iloc[0] == "returning"


def test_raw_total_paid_calculation(foundation) -> None:
    candidates = build_simple_price_candidates(foundation.iloc[:8])
    assert candidates.loc[0, "total_paid_proxy"] == 110.0


def test_log_item_price_calculation(foundation) -> None:
    candidates = build_simple_price_candidates(foundation.iloc[:8])
    assert candidates.loc[0, "log_index_episode_item_price_total"] == pytest.approx(np.log(100.0))


def test_log_paid_proxy_calculation(foundation) -> None:
    candidates = build_simple_price_candidates(foundation.iloc[:8])
    assert candidates.loc[0, "log_index_episode_total_paid_proxy"] == pytest.approx(np.log(110.0))


def test_freight_share_calculation(foundation) -> None:
    candidates = build_simple_price_candidates(foundation.iloc[:8])
    assert candidates.loc[0, "freight_share"] == pytest.approx(10 / 110)


def test_returning_current_previous_price_ratio(foundation) -> None:
    candidates = build_simple_price_candidates(foundation.iloc[:8])
    assert candidates.loc[1, "current_vs_previous_price_ratio"] == 2.0


def test_returning_log_price_ratio(foundation) -> None:
    candidates = build_simple_price_candidates(foundation.iloc[:8])
    assert candidates.loc[1, "current_vs_previous_log_price_ratio"] == pytest.approx(np.log(2.0))


def test_returning_only_fields_missing_for_first_purchase(foundation) -> None:
    candidates = build_simple_price_candidates(foundation.iloc[:8])
    assert pd.isna(candidates.loc[0, "current_vs_previous_price_ratio"])
    assert pd.isna(candidates.loc[0, "current_vs_prior_mean_price_ratio"])


def test_returning_ratio_instability_uses_its_own_denominator(
    foundation, category_items, expectations
) -> None:
    altered = foundation.copy(deep=True)
    altered.loc[1, "prior_episode_count"] = 2
    altered.loc[1, "cumulative_episode_count"] = 3
    altered.loc[1, "previous_episode_item_price_total"] = 100.0
    altered.loc[1, "prior_cumulative_item_price_total"] = 1.0
    result = analyze_behavioural_feature_design(altered, category_items, expectations)
    previous = result.returning_price_candidates["current_vs_previous_price_ratio"]
    prior_mean = result.returning_price_candidates["current_vs_prior_mean_price_ratio"]
    assert previous["small_denominator_count_below_1"] == 0
    assert prior_mean["small_denominator_count_below_1"] == 1
    assert prior_mean["returning_missing_count"] == 0


def test_historical_category_reference_excludes_current_observation(category_items) -> None:
    enriched = build_category_relative_item_features(category_items)
    first = enriched.iloc[0]
    assert first["prior_category_observation_count"] == 0
    assert pd.isna(first["prior_category_median_price"])


def test_historical_category_reference_excludes_same_timestamp(category_items) -> None:
    enriched = build_category_relative_item_features(category_items)
    simultaneous = enriched.loc[enriched["episode_start_timestamp"].eq(pd.Timestamp("2020-01-02"))]
    assert simultaneous["prior_category_observation_count"].tolist() == [1, 1, 1]
    assert simultaneous["prior_category_median_price"].tolist() == [10.0, 10.0, 10.0]


def test_historical_category_reference_excludes_future_observations(category_items) -> None:
    enriched = build_category_relative_item_features(category_items)
    jan3 = enriched.loc[enriched["episode_start_timestamp"].eq(pd.Timestamp("2020-01-03"))].iloc[0]
    assert jan3["prior_category_median_price"] == 25.0


def test_category_prior_count_calculation(category_items) -> None:
    enriched = build_category_relative_item_features(category_items)
    jan3 = enriched.loc[enriched["episode_start_timestamp"].eq(pd.Timestamp("2020-01-03"))].iloc[0]
    assert jan3["prior_category_observation_count"] == 4


def test_category_reference_coverage_thresholds(result) -> None:
    coverage = result.category_reference_coverage["thresholds"]
    assert coverage["1"]["item_count"] == 7
    assert coverage["5"]["item_count"] == 2
    assert coverage["10"]["item_count"] == 0


def test_item_log_relative_price_calculation(category_items) -> None:
    enriched = build_category_relative_item_features(category_items)
    row = enriched.loc[enriched["item_price"].eq(20.0)].iloc[0]
    assert row["item_log_relative_price"] == pytest.approx(np.log(2.0))


def test_episode_median_relative_price_aggregation(category_items) -> None:
    enriched = build_category_relative_item_features(category_items)
    episode = aggregate_episode_relative_prices(enriched)
    row = episode.loc[(episode["customer_unique_id"] == "u2") & (episode["episode_index"] == 2)].iloc[0]
    assert row["episode_median_log_relative_price"] == pytest.approx(np.median([np.log(2), np.log(3)]))


def test_episode_weighted_relative_price_aggregation(category_items) -> None:
    enriched = build_category_relative_item_features(category_items)
    episode = aggregate_episode_relative_prices(enriched)
    row = episode.loc[(episode["customer_unique_id"] == "u2") & (episode["episode_index"] == 2)].iloc[0]
    expected = (20 * np.log(2) + 30 * np.log(3)) / 50
    assert row["episode_value_weighted_log_relative_price"] == pytest.approx(expected)


def test_actual_delivery_duration_is_preserved(foundation) -> None:
    delivery = build_delivery_candidates(foundation.iloc[:8])
    assert delivery.loc[0, "actual_delivery_duration_days"] == 5.0


def test_signed_delivery_difference(foundation) -> None:
    delivery = build_delivery_candidates(foundation.iloc[:8])
    assert delivery.loc[0, "signed_delivery_difference_days"] == -5.0


def test_late_only_penalty(foundation) -> None:
    delivery = build_delivery_candidates(foundation.iloc[:8])
    assert delivery["late_only_penalty_days"].tolist() == [0, 0, 0, 1, 3, 8, 0, 2]


def test_binary_late(foundation) -> None:
    delivery = build_delivery_candidates(foundation.iloc[:8])
    assert delivery["binary_late"].tolist() == [0, 0, 0, 1, 1, 1, 0, 1]


def test_price_diagnostic_bins_include_outcomes(result) -> None:
    bins = result.price_outcome_diagnostics["log_index_episode_item_price_total"]["overall"]
    assert sum(group["observation_count"] for group in bins.values()) == 8
    assert sum(group["positive_count"] for group in bins.values()) == 3


def test_delivery_diagnostic_bins_include_outcomes(result) -> None:
    groups = result.delivery_outcome_diagnostics["signed_delivery_groups"]["overall"]
    assert sum(group["observation_count"] for group in groups.values()) == 8
    assert sum(group["positive_count"] for group in groups.values()) == 3


def test_history_state_subgroup_summaries(result) -> None:
    states = result.history_state
    assert states["first_purchase"]["observation_count"] == 4
    assert states["returning"]["observation_count"] == 4
    assert states["returning"]["positive_count"] == 2


def test_delivery_comparison_reports_history_state_coverage(result) -> None:
    for candidate in result.delivery_comparison:
        assert candidate["first_purchase_coverage_percentage"] == 100.0
        assert candidate["returning_coverage_percentage"] == 100.0


def test_future_price_mutation_does_not_change_earlier_relative_price(category_items) -> None:
    before = build_category_relative_item_features(category_items)
    altered = category_items.copy(deep=True)
    altered.loc[altered["customer_unique_id"].eq("u8"), "item_price"] = 9999.0
    after = build_category_relative_item_features(altered)
    assert before.loc[1, "item_log_relative_price"] == after.loc[1, "item_log_relative_price"]


def test_future_category_addition_does_not_change_earlier_reference(category_items) -> None:
    before = build_category_relative_item_features(category_items)
    future = pd.DataFrame([("future", 1, "2021-01-01", "cat_a", 9999.0)], columns=category_items.columns)
    after = build_category_relative_item_features(pd.concat([category_items, future], ignore_index=True))
    assert before.loc[4, "prior_category_median_price"] == after.loc[4, "prior_category_median_price"]


def test_future_delivery_mutation_does_not_change_earlier_feature(foundation) -> None:
    before = build_delivery_candidates(foundation.iloc[:8])
    altered = foundation.iloc[:8].copy(deep=True)
    altered.loc[7, "index_episode_max_delivery_difference_days"] = 999.0
    after = build_delivery_candidates(altered)
    pd.testing.assert_series_equal(before.iloc[0], after.iloc[0])


def test_outcomes_are_excluded_from_predictor_construction(foundation) -> None:
    before = build_simple_price_candidates(foundation.iloc[:8])
    altered = foundation.iloc[:8].copy(deep=True)
    altered["repeat_within_180d"] = 1 - altered["repeat_within_180d"]
    after = build_simple_price_candidates(altered)
    pd.testing.assert_frame_equal(before, after)


def test_no_final_feature_winner_is_created(result) -> None:
    assert not hasattr(result, "selected_price_feature")
    assert not hasattr(result, "selected_delivery_feature")


def test_markdown_report_generation(tmp_path: Path, result) -> None:
    path = write_behavioural_feature_report(result, tmp_path / "report.md")
    text = path.read_text(encoding="utf-8")
    assert "# Olist Behavioural Feature-Design Audit" in text
    assert "No final price representation is selected in Phase 2C." in text
    assert "No final delivery representation is selected in Phase 2C." in text
    assert "Category-relative price is evaluated alongside simpler log absolute price" in text
    assert "associative diagnostics and are not causal effects" in text
    assert "do not establish Malaysian price or delivery sensitivity" in text
    assert text == render_behavioural_feature_report(result)
