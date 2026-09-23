"""Deterministic synthetic tests for Phase 1B temporal design."""

from pathlib import Path

import pandas as pd
import pytest

from sme_sim.data.temporal_design import (
    TemporalDesignConfig,
    build_temporal_index,
    render_temporal_design_report,
    validate_temporal_index,
    write_temporal_design_report,
    write_temporal_index,
)


@pytest.fixture
def config() -> TemporalDesignConfig:
    return TemporalDesignConfig(5, 180, (90, 270))


@pytest.fixture
def source_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    customers = pd.DataFrame(
        {
            "customer_id": ["c1", "c2", "c3", "c4", "c5"],
            "customer_unique_id": ["u1", "u1", "u2", "u3", "u4"],
        }
    )
    jan2 = pd.Timestamp("2020-01-02 00:00:00")
    exact_180 = jan2 + pd.Timedelta(days=180)
    rows = [
        ("o1", "c1", "delivered", "2020-01-01 10:00", "2020-01-05 10:00", "2020-01-06"),
        ("o2", "c2", "delivered", "2020-01-01 10:04", "2020-01-06 10:00", "2020-01-07"),
        ("o3", "c1", "delivered", "2020-01-04 10:00", "2020-01-10 10:00", "2020-01-11"),
        ("o4", "c1", "delivered", "2020-01-20 10:00", "2020-01-25 10:00", "2020-01-26"),
        ("a1", "c3", "delivered", "2020-01-01 00:00", jan2, "2020-01-05"),
        ("a2", "c3", "delivered", exact_180, exact_180 + pd.Timedelta(days=1), exact_180 + pd.Timedelta(days=2)),
        ("b1", "c4", "delivered", "2020-01-01 00:00", jan2, "2020-01-05"),
        ("z1", "c5", "delivered", "2020-12-31 00:00", "2021-01-01", "2021-01-05"),
        ("x1", "c4", "shipped", "2020-01-03", None, "2020-01-05"),
    ]
    orders = pd.DataFrame(
        rows,
        columns=[
            "order_id",
            "customer_id",
            "order_status",
            "order_purchase_timestamp",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    )
    orders["order_approved_at"] = orders["order_purchase_timestamp"]
    orders["order_delivered_carrier_date"] = orders["order_purchase_timestamp"]
    order_ids = orders.loc[orders["order_status"].eq("delivered"), "order_id"].tolist()
    items = pd.DataFrame(
        {
            "order_id": order_ids,
            "order_item_id": 1,
            "product_id": [f"p{i}" for i in range(len(order_ids))],
            "seller_id": [f"s{i}" for i in range(len(order_ids))],
            "shipping_limit_date": "2020-01-02",
            "price": [10.0 + i for i in range(len(order_ids))],
            "freight_value": 2.0,
        }
    )
    return customers, orders, items


def _result(source_frames, config):
    return build_temporal_index(*source_frames, config)


def test_five_minute_chain_grouping_remains_correct(source_frames, config) -> None:
    frame = _result(source_frames, config).temporal_index
    first = frame.loc[(frame["customer_unique_id"] == "u1") & (frame["episode_index"] == 1)].iloc[0]
    assert first["episode_order_count"] == 2


def test_episode_completion_uses_maximum_delivery_timestamp(source_frames, config) -> None:
    frame = _result(source_frames, config).temporal_index
    first = frame.loc[(frame["customer_unique_id"] == "u1") & (frame["episode_index"] == 1)].iloc[0]
    assert first["episode_completion_timestamp"] == pd.Timestamp("2020-01-06 10:00")
    assert bool(first["episode_delivery_complete"])


def test_missing_delivery_prevents_primary_eligibility(source_frames, config) -> None:
    customers, orders, items = source_frames
    altered = orders.copy()
    altered.loc[altered["order_id"].eq("o3"), "order_delivered_customer_date"] = None
    frame = build_temporal_index(customers, altered, items, config).temporal_index
    episode = frame.loc[frame["order_ids"].map(lambda values: "o3" in values)].iloc[0]
    assert not bool(episode["episode_delivery_complete"])
    assert not bool(episode["primary_index_eligible"])


def test_next_purchase_before_completion_is_detected(source_frames, config) -> None:
    frame = _result(source_frames, config).temporal_index
    first = frame.loc[(frame["customer_unique_id"] == "u1") & (frame["episode_index"] == 1)].iloc[0]
    assert bool(first["has_purchase_before_episode_completion"])


def test_in_transit_episode_is_primary_index_ineligible(source_frames, config) -> None:
    frame = _result(source_frames, config).temporal_index
    first = frame.loc[(frame["customer_unique_id"] == "u1") & (frame["episode_index"] == 1)].iloc[0]
    assert not bool(first["primary_index_eligible"])
    assert pd.isna(first["repeat_within_180d"])


def test_purchase_after_completion_is_future_outcome(source_frames, config) -> None:
    frame = _result(source_frames, config).temporal_index
    second = frame.loc[(frame["customer_unique_id"] == "u1") & (frame["episode_index"] == 2)].iloc[0]
    assert bool(second["primary_index_eligible"])
    assert second["next_future_episode_start_timestamp"] > second["index_timestamp"]


def test_repeat_within_180_days_is_positive(source_frames, config) -> None:
    frame = _result(source_frames, config).temporal_index
    second = frame.loc[(frame["customer_unique_id"] == "u1") & (frame["episode_index"] == 2)].iloc[0]
    assert second["repeat_within_180d"] == 1


def test_no_repeat_with_full_followup_is_negative(source_frames, config) -> None:
    frame = _result(source_frames, config).temporal_index
    episode = frame.loc[frame["customer_unique_id"].eq("u3")].iloc[0]
    assert bool(episode["full_followup_180d"])
    assert episode["repeat_within_180d"] == 0


def test_no_repeat_without_full_followup_is_censored(source_frames, config) -> None:
    frame = _result(source_frames, config).temporal_index
    episode = frame.loc[frame["customer_unique_id"].eq("u4")].iloc[0]
    assert not bool(episode["full_followup_180d"])
    assert pd.isna(episode["repeat_within_180d"])


def test_exact_horizon_boundary_is_inclusive(source_frames, config) -> None:
    frame = _result(source_frames, config).temporal_index
    first = frame.loc[(frame["customer_unique_id"] == "u2") & (frame["episode_index"] == 1)].iloc[0]
    assert first["next_future_episode_start_timestamp"] == first["index_timestamp"] + pd.Timedelta(days=180)
    assert first["repeat_within_180d"] == 1


def test_90_day_sensitivity_observability(source_frames, config) -> None:
    frame = _result(source_frames, config).temporal_index
    assert "full_followup_90d" in frame
    assert frame.loc[frame["customer_unique_id"].eq("u3"), "repeat_within_90d"].iloc[0] == 0


def test_270_day_sensitivity_observability(source_frames, config) -> None:
    frame = _result(source_frames, config).temporal_index
    assert "full_followup_270d" in frame
    assert frame.loc[frame["customer_unique_id"].eq("u3"), "repeat_within_270d"].iloc[0] == 0


def test_positive_outcomes_never_use_pre_index_purchase(source_frames, config) -> None:
    frame = _result(source_frames, config).temporal_index
    positives = frame.loc[frame["repeat_within_180d"].eq(1).fillna(False)]
    assert (positives["next_future_episode_start_timestamp"] > positives["index_timestamp"]).all()


def test_customer_can_contribute_multiple_eligible_observations(source_frames, config) -> None:
    frame = _result(source_frames, config).temporal_index
    counts = frame.loc[frame["primary_index_eligible"]].groupby("customer_unique_id").size()
    assert counts.loc["u1"] >= 2


def test_multiple_customer_ids_map_to_customer_unique_id(source_frames, config) -> None:
    frame = _result(source_frames, config).temporal_index
    first = frame.loc[(frame["customer_unique_id"] == "u1") & (frame["episode_index"] == 1)].iloc[0]
    assert first["episode_order_count"] == 2


def test_non_delivered_order_does_not_form_episode(source_frames, config) -> None:
    result = _result(source_frames, config)
    assert result.summary["total_delivered_orders"] == 8
    assert not result.temporal_index["order_ids"].map(lambda values: "x1" in values).any()


def test_temporal_output_has_expected_schema(source_frames, config) -> None:
    frame = _result(source_frames, config).temporal_index
    required = {
        "customer_unique_id", "episode_index", "episode_start_timestamp",
        "episode_end_timestamp", "episode_completion_timestamp", "index_timestamp",
        "episode_order_count", "item_count", "distinct_product_count",
        "distinct_seller_count", "item_price_total", "freight_total",
        "episode_delivery_complete", "has_purchase_before_episode_completion",
        "full_followup_90d", "full_followup_180d", "full_followup_270d",
        "primary_index_eligible", "primary_outcome_observable",
        "repeat_within_90d", "repeat_within_180d", "repeat_within_270d",
    }
    assert required.issubset(frame.columns)


def test_raw_order_timestamps_are_not_mutated(source_frames, config) -> None:
    customers, orders, items = source_frames
    before = orders.copy(deep=True)
    build_temporal_index(customers, orders, items, config)
    pd.testing.assert_frame_equal(orders, before)


def test_output_is_deterministic(source_frames, config) -> None:
    first = _result(source_frames, config).temporal_index
    second = _result(source_frames, config).temporal_index
    pd.testing.assert_frame_equal(first, second)


def test_consistency_validator_accepts_valid_artifact(source_frames, config) -> None:
    frame = _result(source_frames, config).temporal_index
    validate_temporal_index(frame, config.all_horizons_days)


def test_csv_and_markdown_generation(tmp_path: Path, source_frames, config) -> None:
    result = _result(source_frames, config)
    csv_path = write_temporal_index(result, tmp_path / "temporal.csv")
    report_path = write_temporal_design_report(result, tmp_path / "report.md")
    assert csv_path.is_file()
    report = report_path.read_text(encoding="utf-8")
    assert report == render_temporal_design_report(result)
    assert "Right-censored observations are not labelled as non-repeaters" in report

