"""Synthetic tests for the Phase 1A.2 near-zero interval audit."""

from pathlib import Path

import pandas as pd
import pytest

from sme_sim.data.purchase_episode_audit import (
    build_order_level_summary,
    calculate_purchase_episode_audit,
    classify_short_intervals,
    render_purchase_episode_report,
    write_purchase_episode_report,
)


@pytest.mark.parametrize(
    ("seconds", "expected_bucket"),
    [
        (0, "exactly_zero_seconds"),
        (3 * 60, "over_0_to_5_minutes"),
        (20 * 60, "over_5_to_30_minutes"),
        (45 * 60, "over_30_minutes_to_1_hour"),
        (3 * 3_600, "over_1_to_6_hours"),
        (12 * 3_600, "over_6_to_24_hours"),
        (3 * 86_400, "over_24_hours_to_7_days"),
        (20 * 86_400, "over_7_to_30_days"),
        (31 * 86_400, "over_30_days"),
    ],
)
def test_precise_short_interval_classification(
    seconds: int, expected_bucket: str
) -> None:
    result = classify_short_intervals(
        pd.DataFrame({"interpurchase_seconds": [seconds]})
    )
    counts = {row["bucket"]: row["interval_count"] for row in result["buckets"]}
    assert counts[expected_bucket] == 1
    assert sum(counts.values()) == 1


def test_bucket_boundaries_are_mutually_exclusive() -> None:
    seconds = [0, 300, 1_800, 3_600, 21_600, 86_400, 604_800, 2_592_000, 2_592_001]
    result = classify_short_intervals(pd.DataFrame({"interpurchase_seconds": seconds}))
    assert [row["interval_count"] for row in result["buckets"]] == [1] * 9
    assert sum(row["percentage"] for row in result["buckets"]) == pytest.approx(100.0)


def test_cumulative_threshold_counts_are_correct() -> None:
    result = classify_short_intervals(
        pd.DataFrame({"interpurchase_seconds": [0, 300, 301, 1_800, 3_600, 86_400]})
    )["cumulative_coverage"]
    assert result["within_5_minutes"]["interval_count"] == 2
    assert result["within_30_minutes"]["interval_count"] == 4
    assert result["within_1_hour"]["interval_count"] == 5
    assert result["within_24_hours"]["interval_count"] == 6


@pytest.fixture
def customers() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": ["c1", "c2", "c3"],
            "customer_unique_id": ["u1", "u1", "u2"],
        }
    )


@pytest.fixture
def orders() -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3", "o4", "o5"],
            "customer_id": ["c1", "c2", "c1", "c3", "c3"],
            "order_status": ["delivered", "delivered", "delivered", "delivered", "shipped"],
            "order_purchase_timestamp": [
                "2020-01-01 10:00:00",
                "2020-01-01 10:00:00",
                "2020-01-01 10:03:00",
                "2020-02-01 12:00:00",
                "2020-02-01 12:01:00",
            ],
        }
    )
    for column in (
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ):
        frame[column] = frame["order_purchase_timestamp"]
    return frame


@pytest.fixture
def order_items() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["o1", "o1", "o2", "o3", "o4"],
            "order_item_id": [1, 2, 1, 1, 1],
            "product_id": ["p1", "p2", "p1", "p3", "p4"],
            "seller_id": ["s1", "s2", "s1", "s3", "s4"],
            "shipping_limit_date": ["2020-01-02"] * 5,
            "price": [10.0, 20.0, 15.0, 30.0, 40.0],
            "freight_value": [1.0, 2.0, 1.5, 3.0, 4.0],
        }
    )


def test_identical_customer_timestamp_groups_are_counted(
    customers: pd.DataFrame, orders: pd.DataFrame, order_items: pd.DataFrame
) -> None:
    groups = calculate_purchase_episode_audit(
        customers, orders, order_items
    ).identical_timestamp_groups
    assert groups["affected_customer_count"] == 1
    assert groups["affected_timestamp_group_count"] == 1
    assert groups["orders_in_affected_groups"] == 2
    assert groups["group_size_distribution"]["2_orders"] == 1
    assert groups["maximum_orders_sharing_customer_timestamp"] == 2


def test_order_level_item_aggregation_is_correct(order_items: pd.DataFrame) -> None:
    summary = build_order_level_summary(order_items).set_index("order_id")
    assert summary.loc["o1", "item_count"] == 2
    assert summary.loc["o1", "distinct_product_count"] == 2
    assert summary.loc["o1", "distinct_seller_count"] == 2
    assert summary.loc["o1", "item_price_total"] == 30.0
    assert summary.loc["o1", "freight_total"] == 3.0


def test_multiple_customer_ids_map_through_unique_identity(
    customers: pd.DataFrame, orders: pd.DataFrame, order_items: pd.DataFrame
) -> None:
    result = calculate_purchase_episode_audit(customers, orders, order_items)
    assert result.analysis_population["repeat_customer_count"] == 1
    assert result.analysis_population["first_to_second_interval_count"] == 1


def test_non_delivered_orders_remain_excluded(
    customers: pd.DataFrame, orders: pd.DataFrame, order_items: pd.DataFrame
) -> None:
    result = calculate_purchase_episode_audit(customers, orders, order_items)
    assert result.analysis_population["delivered_order_count"] == 4
    assert result.analysis_population["all_consecutive_interval_count"] == 2


def test_markdown_report_generation(
    tmp_path: Path,
    customers: pd.DataFrame,
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
) -> None:
    result = calculate_purchase_episode_audit(customers, orders, order_items)
    rendered = render_purchase_episode_report(result)
    path = write_purchase_episode_report(result, tmp_path / "near-zero.md")
    assert path.read_text(encoding="utf-8") == rendered
    assert "not automatically classified as duplicate transactions" in rendered
    assert "does not select a purchase-episode threshold" in rendered

