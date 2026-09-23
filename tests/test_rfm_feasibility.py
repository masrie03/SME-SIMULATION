"""Deterministic synthetic tests for the Phase 2B feasibility diagnostic."""

from pathlib import Path

import pandas as pd
import pytest

from sme_sim.data.rfm_feasibility import (
    PopulationExpectations,
    analyze_rfm_feasibility,
    diagnostic_quantiles,
    render_rfm_feasibility_report,
    run_rfm_feasibility,
    select_primary_population,
    validate_population,
    write_rfm_feasibility_report,
)


@pytest.fixture
def foundation() -> pd.DataFrame:
    prior = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2]
    outcomes = [1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0]
    index_price = [10, 10, 20, 20, 30, 30, 40, 50, 60, 70, 80, 90]
    rows = len(prior)
    frame = pd.DataFrame(
        {
            "customer_unique_id": [f"u{i}" for i in range(rows)],
            "episode_index": [value + 1 for value in prior],
            "primary_outcome_observable": True,
            "repeat_within_180d": pd.array(outcomes, dtype="Int64"),
            "prior_episode_count": prior,
            "cumulative_episode_count": [value + 1 for value in prior],
            "days_since_latest_episode_start": [5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10],
            "days_since_previous_episode_start": [pd.NA] * 6 + [20, 30, 40, 50, 60, 70],
            "gap_from_previous_episode_to_index_episode_days": [pd.NA] * 6 + [12, 22, 32, 42, 52, 62],
            "index_episode_item_price_total": index_price,
            "cumulative_item_price_total": [10, 10, 20, 20, 30, 30, 140, 150, 160, 170, 280, 290],
            "historical_mean_episode_price_total": [10, 10, 20, 20, 30, 30, 70, 75, 80, 85, 93.333333, 96.666667],
            "prior_cumulative_item_price_total": [0, 0, 0, 0, 0, 0, 100, 100, 100, 100, 200, 200],
            "index_episode_total_paid_proxy": [value + 5 for value in index_price],
            "previous_episode_start_timestamp": [pd.NA] * 6 + ["2020-01-01"] * 6,
            "previous_episode_item_price_total": [pd.NA] * 6 + [100.0] * 6,
            "index_episode_delivery_difference_complete": True,
            "index_episode_actual_delivery_days": [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        }
    )
    excluded = frame.iloc[[0]].copy()
    excluded["customer_unique_id"] = "censored"
    excluded["primary_outcome_observable"] = False
    excluded["repeat_within_180d"] = pd.NA
    missing_label = frame.iloc[[1]].copy()
    missing_label["customer_unique_id"] = "missing-label"
    missing_label["repeat_within_180d"] = pd.NA
    return pd.concat([frame, excluded, missing_label], ignore_index=True)


@pytest.fixture
def expectations() -> PopulationExpectations:
    return PopulationExpectations(observable=12, positive=5, negative=7)


@pytest.fixture
def result(foundation, expectations):
    return analyze_rfm_feasibility(foundation, expectations)


def test_primary_population_filtering_is_correct(foundation) -> None:
    population = select_primary_population(foundation)
    assert len(population) == 12
    assert population["primary_outcome_observable"].all()
    assert population["repeat_within_180d"].notna().all()


def test_hard_expected_count_validation_passes_when_counts_match(foundation, expectations) -> None:
    assert validate_population(select_primary_population(foundation), expectations) == {
        "observable_rows": 12,
        "positive_count": 5,
        "negative_count": 7,
    }


def test_hard_expected_count_validation_fails_on_mismatch(foundation) -> None:
    with pytest.raises(ValueError, match="population invariant mismatch"):
        validate_population(
            select_primary_population(foundation),
            PopulationExpectations(observable=13, positive=6, negative=7),
        )


def test_mismatch_error_reports_expected_and_actual_counts(foundation) -> None:
    with pytest.raises(ValueError) as error:
        validate_population(
            select_primary_population(foundation),
            PopulationExpectations(observable=99, positive=88, negative=77),
        )
    message = str(error.value)
    assert "expected observable=99, actual observable=12" in message
    assert "expected positive=88, actual positive=5" in message
    assert "expected negative=77, actual negative=7" in message


def test_outcome_by_history_depth_counts_are_correct(result) -> None:
    groups = result.history_depth_outcomes["coarse"]
    assert groups["no_prior"]["observation_count"] == 6
    assert groups["exactly_one_prior"]["observation_count"] == 4
    assert groups["two_or_more_prior"]["observation_count"] == 2


def test_history_depth_positive_rates_are_correct(result) -> None:
    groups = result.history_depth_outcomes["coarse"]
    assert groups["no_prior"]["positive_rate"] == pytest.approx(2 / 6)
    assert groups["exactly_one_prior"]["positive_rate"] == pytest.approx(2 / 4)
    assert groups["two_or_more_prior"]["positive_rate"] == pytest.approx(1 / 2)


def test_frequency_distribution_is_correct(result) -> None:
    grouped = result.frequency_feasibility["cumulative_episode_groups"]
    assert grouped["1"]["observation_count"] == 6
    assert grouped["2"]["observation_count"] == 4
    assert grouped["3"]["observation_count"] == 2
    assert grouped["4+"]["observation_count"] == 0


def test_first_purchase_rows_are_identified_correctly(result) -> None:
    assert result.first_purchase_audit["observation_count"] == 6
    assert result.first_purchase_audit["positive_count"] == 2


def test_returning_customer_rows_are_identified_correctly(result) -> None:
    assert result.returning_customer_audit["observation_count"] == 6
    assert result.returning_customer_audit["positive_count"] == 3


def test_candidate_recency_missingness_is_correct(result) -> None:
    summary = result.recency_feasibility["days_since_previous_episode_start"]
    assert summary["valid_count"] == 6
    assert summary["missing_count"] == 6


def test_monetary_summaries_are_correct(result) -> None:
    summary = result.monetary_feasibility["index_episode_item_price_total"]
    assert summary["valid_count"] == 12
    assert summary["mean"] == pytest.approx(42.5)
    assert summary["median"] == pytest.approx(35.0)


def test_qcut_duplicate_edge_failure_is_captured_explicitly() -> None:
    diagnostic = diagnostic_quantiles(pd.Series([1] * 9 + [2]), (5,))["5"]
    assert not diagnostic["strict_success"]
    assert diagnostic["duplicate_edge_condition"]
    assert "Bin edges must be unique" in diagnostic["strict_error"]


def test_requested_and_actual_bin_counts_are_preserved() -> None:
    diagnostic = diagnostic_quantiles(pd.Series([1] * 9 + [2]), (5,))["5"]
    assert diagnostic["requested_bins"] == 5
    assert diagnostic["drop_diagnostic"]["actual_bins"] < 5


def test_duplicates_drop_diagnostic_is_clearly_labelled() -> None:
    diagnostic = diagnostic_quantiles(pd.Series([1] * 9 + [2]), (5,))["5"]
    assert diagnostic["drop_diagnostic"]["method"] == "qcut_duplicates_drop_secondary"
    assert diagnostic["drop_diagnostic"]["requested_bins"] == 5


def test_temporary_candidate_segmentation_sizes_are_correct(result) -> None:
    segments = result.candidate_segmentations["structure_b_history_depth_first"]["segments"]
    assert segments["first_purchase"]["observation_count"] == 6
    assert segments["exactly_one_prior"]["observation_count"] == 4
    assert segments["two_or_more_prior"]["observation_count"] == 2


def test_positive_counts_per_temporary_segment_are_correct(result) -> None:
    segments = result.candidate_segmentations["structure_c_binary_history"]["segments"]
    assert segments["no_prior"]["positive_count"] == 2
    assert segments["any_prior"]["positive_count"] == 3


def test_sparse_segment_flags_are_correct(result) -> None:
    segment = result.candidate_segmentations["structure_b_history_depth_first"]["segments"]["two_or_more_prior"]
    assert segment["flags"] == {
        "fewer_than_500_observations": True,
        "fewer_than_100_positives": True,
        "fewer_than_50_positives": True,
        "fewer_than_20_positives": True,
    }


def test_first_purchase_state_does_not_require_prior_fields(result) -> None:
    audit = result.first_purchase_audit
    assert audit["previous_purchase_recency_structurally_unavailable"]
    assert audit["missing_previous_episode_fields_expected"]


def test_returning_state_prior_fields_are_audited(result) -> None:
    completeness = result.returning_customer_audit["previous_episode_field_completeness"]
    assert completeness["previous_episode_start_timestamp"]["valid_count"] == 6
    assert completeness["previous_episode_item_price_total"]["missing_count"] == 0


def test_returning_delivery_completeness_counts_boolean_states(
    foundation, expectations
) -> None:
    altered = foundation.copy(deep=True)
    returning_index = altered.index[altered["prior_episode_count"].ge(1)][0]
    altered.loc[returning_index, "index_episode_delivery_difference_complete"] = False
    audit = analyze_rfm_feasibility(altered, expectations).returning_customer_audit
    completeness = audit["delivery_experience_completeness"][
        "index_episode_delivery_difference_complete"
    ]
    assert completeness["true_count"] == 5
    assert completeness["false_count"] == 1


def test_correlation_output_is_deterministic(foundation, expectations) -> None:
    first = analyze_rfm_feasibility(foundation, expectations).correlation_diagnostics
    second = analyze_rfm_feasibility(foundation, expectations).correlation_diagnostics
    assert first == second
    assert first["pearson"]["prior_episode_count"]["cumulative_episode_count"] == pytest.approx(1.0)


def test_no_production_rfm_segment_column_is_created(foundation, result) -> None:
    prohibited = {"rfm_segment", "rfm_score", "recency_score", "frequency_score", "monetary_score"}
    assert prohibited.isdisjoint(foundation.columns)
    assert not hasattr(result, "production_segments")


def test_phase2a_outcome_labels_remain_unchanged(foundation, expectations) -> None:
    before = foundation["repeat_within_180d"].copy(deep=True)
    analyze_rfm_feasibility(foundation, expectations)
    pd.testing.assert_series_equal(foundation["repeat_within_180d"], before)


def test_report_generation_is_blocked_when_invariants_fail(tmp_path: Path, foundation) -> None:
    report = tmp_path / "invalid.md"
    with pytest.raises(ValueError):
        run_rfm_feasibility(
            foundation,
            report,
            PopulationExpectations(observable=999, positive=1, negative=998),
        )
    assert not report.exists()


def test_markdown_report_generation_succeeds_when_invariants_pass(
    tmp_path: Path, result
) -> None:
    report = write_rfm_feasibility_report(result, tmp_path / "audit.md")
    text = report.read_text(encoding="utf-8")
    assert report.is_file()
    assert "# Olist RFM Feasibility and Segmentation-Design Audit" in text
    assert "No final RFM definition or segmentation is selected in Phase 2B." in text


def test_report_contains_required_methodological_safeguards(result) -> None:
    text = render_rfm_feasibility_report(result)
    assert "Diagnostic quantile bins are exploratory only" in text
    assert "dominant first-purchase population" in text
    assert "do not establish Malaysian customer segments" in text
    assert "delivery-completion index rather than conventional customer recency" in text


def test_positive_event_distribution_includes_direct_monetary_tertiles(result) -> None:
    tertiles = result.positive_event_distribution["candidate_monetary_tertiles"]
    assert set(tertiles) == {"q1", "q2", "q3"}
    assert sum(group["positive_count"] for group in tertiles.values()) == 5


def test_subpopulation_detail_summaries_are_rendered(result) -> None:
    text = render_rfm_feasibility_report(result)
    assert "### Returning recency candidates" in text
    assert "### Returning monetary candidates" in text
    assert "### First-purchase index monetary distribution" in text
    assert "### First-purchase delivery-experience distribution" in text
