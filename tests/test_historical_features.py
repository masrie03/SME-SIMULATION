"""Deterministic synthetic tests for Phase 2A historical features."""

from pathlib import Path

import pandas as pd
import pytest

from sme_sim.data.historical_features import (
    build_historical_feature_foundation,
    render_historical_feature_report,
    write_historical_feature_report,
    write_historical_features,
)


@pytest.fixture
def phase2a_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    episodes = [
        ("u1", 1, "o1", "2020-01-01", "2020-01-05", 100.0, 10.0, 1, 1),
        ("u1", 2, "o2|o3", "2020-02-01", "2020-02-07", 200.0, 20.0, 2, 2),
        ("u1", 3, "o4", "2020-03-01", "2020-03-05", 300.0, 30.0, 1, 1),
        ("u2", 1, "o5", "2020-01-10", "2020-01-14", 50.0, 5.0, 1, 1),
    ]
    temporal = pd.DataFrame(
        episodes,
        columns=[
            "customer_unique_id", "episode_index", "order_ids",
            "episode_start_timestamp", "episode_completion_timestamp",
            "item_price_total", "freight_total", "episode_order_count", "item_count",
        ],
    )
    temporal["episode_end_timestamp"] = temporal["episode_start_timestamp"]
    temporal["index_timestamp"] = temporal["episode_completion_timestamp"]
    temporal["distinct_product_count"] = temporal["item_count"]
    temporal["distinct_seller_count"] = temporal["item_count"]
    temporal["episode_actual_delivery_days"] = [4.0, 6.0, 4.0, 4.0]
    temporal["episode_estimated_delivery_days"] = [5.0, 5.0, 5.0, 5.0]
    temporal["episode_delivery_difference_days"] = [-1.0, 1.0, -1.0, -1.0]
    temporal["primary_index_eligible"] = True
    temporal["primary_outcome_observable"] = [True, True, False, True]
    temporal["full_followup_90d"] = [True, True, True, True]
    temporal["full_followup_180d"] = temporal["primary_outcome_observable"]
    temporal["full_followup_270d"] = [True, False, False, True]
    temporal["repeat_within_90d"] = pd.array([1, 1, pd.NA, 0], dtype="Int64")
    temporal["repeat_within_180d"] = pd.array([1, 1, pd.NA, 0], dtype="Int64")
    temporal["repeat_within_270d"] = pd.array([1, pd.NA, pd.NA, 0], dtype="Int64")

    orders = pd.DataFrame(
        [
            ("o1", "delivered", "2020-01-05", "2020-01-06"),
            ("o2", "delivered", "2020-02-05", "2020-02-04"),
            ("o3", "delivered", "2020-02-07", "2020-02-08"),
            ("o4", "delivered", "2020-03-05", "2020-03-06"),
            ("o5", "delivered", "2020-01-14", "2020-01-15"),
            ("ignored", "shipped", None, "2020-01-20"),
        ],
        columns=[
            "order_id", "order_status", "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    )
    return temporal, orders


@pytest.fixture
def feature_result(phase2a_frames):
    return build_historical_feature_foundation(*phase2a_frames)


def _row(result, customer: str, episode: int) -> pd.Series:
    return result.features.loc[
        result.features["customer_unique_id"].eq(customer)
        & result.features["episode_index"].eq(episode)
    ].iloc[0]


def test_current_index_episode_is_included(feature_result) -> None:
    row = _row(feature_result, "u1", 1)
    assert row["history_episode_count_including_index"] == 1
    assert row["cumulative_item_price_total"] == 100.0


def test_future_episode_is_excluded(feature_result) -> None:
    row = _row(feature_result, "u1", 1)
    assert row["cumulative_item_price_total"] == 100.0
    assert row["cumulative_order_count"] == 1


def test_prior_episode_count_is_correct(feature_result) -> None:
    assert _row(feature_result, "u1", 3)["prior_episode_count"] == 2


def test_cumulative_episode_count_is_correct(feature_result) -> None:
    assert _row(feature_result, "u1", 3)["cumulative_episode_count"] == 3


def test_cumulative_price_history_is_correct(feature_result) -> None:
    assert _row(feature_result, "u1", 2)["cumulative_item_price_total"] == 300.0


def test_prior_episode_price_is_correct(feature_result) -> None:
    assert _row(feature_result, "u1", 2)["previous_episode_item_price_total"] == 100.0


def test_no_prior_episode_has_missing_previous_characteristics(feature_result) -> None:
    row = _row(feature_result, "u1", 1)
    assert pd.isna(row["previous_episode_item_price_total"])
    assert pd.isna(row["previous_episode_start_timestamp"])
    assert row["prior_cumulative_item_price_total"] == 0.0


def test_first_purchase_customer_state_is_retained(feature_result) -> None:
    assert ((feature_result.features["customer_unique_id"] == "u2") &
            (feature_result.features["episode_index"] == 1)).any()


def test_multiple_indices_receive_different_as_of_history(feature_result) -> None:
    rows = feature_result.features.loc[feature_result.features["customer_unique_id"].eq("u1")]
    assert rows["cumulative_episode_count"].tolist() == [1, 2, 3]
    assert rows["cumulative_item_price_total"].tolist() == [100.0, 300.0, 600.0]


def test_future_episode_modification_does_not_change_earlier_features(phase2a_frames) -> None:
    temporal, orders = phase2a_frames
    before = build_historical_feature_foundation(temporal, orders)
    altered = temporal.copy(deep=True)
    altered.loc[altered["episode_index"].eq(3) & altered["customer_unique_id"].eq("u1"), "episode_order_count"] = 9
    after = build_historical_feature_foundation(altered, orders)
    pd.testing.assert_series_equal(_row(before, "u1", 1), _row(after, "u1", 1))


def test_future_price_modification_does_not_change_earlier_features(phase2a_frames) -> None:
    temporal, orders = phase2a_frames
    before = build_historical_feature_foundation(temporal, orders)
    altered = temporal.copy(deep=True)
    altered.loc[altered["episode_index"].eq(3) & altered["customer_unique_id"].eq("u1"), "item_price_total"] = 9999.0
    after = build_historical_feature_foundation(altered, orders)
    assert _row(before, "u1", 1)["cumulative_item_price_total"] == _row(after, "u1", 1)["cumulative_item_price_total"]


def test_future_delivery_modification_does_not_change_earlier_features(phase2a_frames) -> None:
    temporal, orders = phase2a_frames
    before = build_historical_feature_foundation(temporal, orders)
    altered = orders.copy(deep=True)
    altered.loc[altered["order_id"].eq("o4"), "order_delivered_customer_date"] = "2021-01-01"
    after = build_historical_feature_foundation(temporal, altered)
    assert _row(before, "u1", 1)["index_episode_max_delivery_difference_days"] == _row(after, "u1", 1)["index_episode_max_delivery_difference_days"]


def test_future_prior_episode_completion_is_masked(phase2a_frames) -> None:
    temporal, orders = phase2a_frames
    altered = temporal.copy(deep=True)
    first = altered["customer_unique_id"].eq("u1") & altered["episode_index"].eq(1)
    altered.loc[first, "episode_completion_timestamp"] = "2020-03-10"
    altered.loc[first, "index_timestamp"] = "2020-03-10"
    altered.loc[first, "primary_index_eligible"] = False
    row = _row(build_historical_feature_foundation(altered, orders), "u1", 2)
    assert pd.isna(row["previous_episode_completion_timestamp"])
    assert not bool(row["previous_episode_completion_observable"])


def test_delivery_difference_is_calculated_correctly(feature_result) -> None:
    row = _row(feature_result, "u1", 1)
    assert row["index_episode_max_delivery_difference_days"] == -1.0
    assert not bool(row["index_episode_any_late_order"])


def test_multi_order_delivery_aggregation_is_correct(feature_result) -> None:
    row = _row(feature_result, "u1", 2)
    assert row["index_episode_max_delivery_difference_days"] == 1.0
    assert row["index_episode_mean_delivery_difference_days"] == 0.0
    assert bool(row["index_episode_any_late_order"])


def test_customer_unique_id_remains_persistent_identity(feature_result) -> None:
    assert feature_result.features.loc[
        feature_result.features["customer_unique_id"].eq("u1"), "episode_index"
    ].tolist() == [1, 2, 3]


def test_non_delivered_order_does_not_enter_history(feature_result) -> None:
    assert feature_result.features["cumulative_order_count"].max() == 4
    assert feature_result.features["index_episode_order_count"].sum() == 5


def test_phase1b_outcome_labels_are_preserved(phase2a_frames, feature_result) -> None:
    temporal, _ = phase2a_frames
    expected = temporal[["customer_unique_id", "episode_index", "repeat_within_180d"]]
    actual = feature_result.features[["customer_unique_id", "episode_index", "repeat_within_180d"]]
    pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected.reset_index(drop=True))


def test_generated_output_schema_is_correct(feature_result) -> None:
    required = {
        "customer_unique_id", "episode_index", "index_timestamp",
        "primary_index_eligible", "primary_outcome_observable",
        "index_episode_item_price_total", "index_episode_total_paid_proxy",
        "history_episode_count_including_index", "prior_episode_count",
        "previous_episode_item_price_total", "cumulative_item_price_total",
        "index_episode_max_delivery_difference_days", "repeat_within_180d",
    }
    assert required.issubset(feature_result.features.columns)


def test_csv_generation_succeeds(tmp_path: Path, feature_result) -> None:
    output = write_historical_features(feature_result, tmp_path / "features.csv")
    assert output.is_file()
    assert len(pd.read_csv(output)) == len(feature_result.features)


def test_markdown_audit_report_generation_succeeds(tmp_path: Path, feature_result) -> None:
    output = write_historical_feature_report(feature_result, tmp_path / "audit.md")
    text = output.read_text(encoding="utf-8")
    assert text.startswith("# Olist Historical Feature Foundation Audit")
    assert "## 14. Leakage verification" in text
    assert "Final RFM" in render_historical_feature_report(feature_result)


def test_missing_delivery_component_does_not_get_silently_averaged(phase2a_frames) -> None:
    temporal, orders = phase2a_frames
    altered = orders.copy(deep=True)
    altered.loc[altered["order_id"].eq("o3"), "order_estimated_delivery_date"] = None
    row = _row(build_historical_feature_foundation(temporal, altered), "u1", 2)
    assert not bool(row["index_episode_delivery_difference_complete"])
    assert pd.isna(row["index_episode_mean_delivery_difference_days"])
    assert pd.isna(row["index_episode_any_late_order"])
