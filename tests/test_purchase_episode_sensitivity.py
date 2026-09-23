"""Synthetic tests for Phase 1A.3 purchase-episode sensitivity."""

from pathlib import Path

import pandas as pd
import pytest

from sme_sim.data.interpurchase import prepare_delivered_purchase_events
from sme_sim.data.purchase_episode_sensitivity import (
    build_purchase_episodes,
    calculate_purchase_episode_sensitivity,
    render_purchase_episode_sensitivity_report,
    write_purchase_episode_sensitivity_report,
)


@pytest.fixture
def customers() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": ["c1", "c2", "c3", "c4"],
            "customer_unique_id": ["u1", "u1", "u2", "u3"],
        }
    )


@pytest.fixture
def orders() -> pd.DataFrame:
    rows = [
        ("o1", "c1", "delivered", "2020-01-01 10:00:00"),
        ("o2", "c2", "delivered", "2020-01-01 10:04:00"),
        ("o3", "c1", "delivered", "2020-01-01 10:08:00"),
        ("o4", "c1", "delivered", "2020-01-01 10:53:00"),
        ("o5", "c1", "delivered", "2020-01-02 10:54:00"),
        ("o6", "c3", "delivered", "2020-02-01 09:00:00"),
        ("o7", "c4", "delivered", "2020-03-01 08:00:00"),
        ("o8", "c4", "delivered", "2020-03-01 20:00:00"),
        ("o9", "c3", "shipped", "2020-02-01 09:01:00"),
    ]
    frame = pd.DataFrame(
        rows,
        columns=["order_id", "customer_id", "order_status", "order_purchase_timestamp"],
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
    order_ids = ["o1", "o1", "o2", "o3", "o4", "o5", "o6", "o7", "o8"]
    return pd.DataFrame(
        {
            "order_id": order_ids,
            "order_item_id": [1, 2, 1, 1, 1, 1, 1, 1, 1],
            "product_id": ["p1", "p2", "p1", "p3", "p4", "p5", "p6", "p7", "p8"],
            "seller_id": ["s1", "s2", "s1", "s3", "s4", "s5", "s6", "s7", "s8"],
            "shipping_limit_date": ["2020-01-03"] * len(order_ids),
            "price": [10, 20, 15, 30, 40, 50, 60, 70, 80],
            "freight_value": [1, 2, 1.5, 3, 4, 5, 6, 7, 8],
        }
    )


def _valid_events(customers: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    joined = prepare_delivered_purchase_events(customers, orders)
    return joined.loc[
        joined["purchase_timestamp"].notna(),
        ["order_id", "customer_id", "customer_unique_id", "purchase_timestamp"],
    ]


def test_no_grouping_keeps_every_order_separate(
    customers: pd.DataFrame, orders: pd.DataFrame, order_items: pd.DataFrame
) -> None:
    episodes, _ = build_purchase_episodes(_valid_events(customers, orders), order_items, None)
    assert len(episodes) == 8
    assert episodes["episode_order_count"].eq(1).all()


def test_five_minute_grouping(
    customers: pd.DataFrame, orders: pd.DataFrame, order_items: pd.DataFrame
) -> None:
    episodes, _ = build_purchase_episodes(_valid_events(customers, orders), order_items, 300)
    assert len(episodes.loc[episodes["customer_unique_id"].eq("u1")]) == 3


def test_one_hour_grouping(
    customers: pd.DataFrame, orders: pd.DataFrame, order_items: pd.DataFrame
) -> None:
    episodes, _ = build_purchase_episodes(_valid_events(customers, orders), order_items, 3_600)
    assert len(episodes.loc[episodes["customer_unique_id"].eq("u1")]) == 2


def test_twenty_four_hour_grouping(
    customers: pd.DataFrame, orders: pd.DataFrame, order_items: pd.DataFrame
) -> None:
    episodes, _ = build_purchase_episodes(_valid_events(customers, orders), order_items, 86_400)
    assert len(episodes.loc[episodes["customer_unique_id"].eq("u3")]) == 1


def test_chain_grouping_uses_previous_event(
    customers: pd.DataFrame, orders: pd.DataFrame, order_items: pd.DataFrame
) -> None:
    episodes, _ = build_purchase_episodes(_valid_events(customers, orders), order_items, 300)
    first = episodes.loc[
        episodes["customer_unique_id"].eq("u1")
        & episodes["episode_index"].eq(1)
    ].iloc[0]
    assert first["episode_order_count"] == 3
    assert first["episode_end_timestamp"] == pd.Timestamp("2020-01-01 10:08:00")


def test_event_just_outside_threshold_starts_new_episode(order_items: pd.DataFrame) -> None:
    events = pd.DataFrame(
        {
            "order_id": ["o1", "o2"],
            "customer_unique_id": ["u1", "u1"],
            "purchase_timestamp": pd.to_datetime(
                ["2020-01-01", "2020-01-01 00:05:01"], format="mixed"
            ),
        }
    )
    episodes, _ = build_purchase_episodes(events, order_items.iloc[:2], 300)
    assert len(episodes) == 2


def test_first_to_second_episode_interval_is_correct(
    customers: pd.DataFrame, orders: pd.DataFrame, order_items: pd.DataFrame
) -> None:
    result = calculate_purchase_episode_sensitivity(customers, orders, order_items)
    first = result.specifications["5_minutes"]["first_to_second"]
    assert first["valid_interval_count"] == 2
    assert first["minimum_days"] == pytest.approx(53 / 1_440)


def test_all_consecutive_episode_intervals_are_correct(
    customers: pd.DataFrame, orders: pd.DataFrame, order_items: pd.DataFrame
) -> None:
    result = calculate_purchase_episode_sensitivity(customers, orders, order_items)
    assert result.specifications["5_minutes"]["all_consecutive"]["valid_interval_count"] == 3


def test_repeat_customer_can_become_single_episode(
    customers: pd.DataFrame, orders: pd.DataFrame, order_items: pd.DataFrame
) -> None:
    result = calculate_purchase_episode_sensitivity(customers, orders, order_items)
    effect = result.specifications["24_hours"]["grouping_effects"]
    assert effect["customers_changing_from_2plus_orders_to_1_episode"] == 1


def test_episode_level_item_aggregation(
    customers: pd.DataFrame, orders: pd.DataFrame, order_items: pd.DataFrame
) -> None:
    episodes, _ = build_purchase_episodes(_valid_events(customers, orders), order_items, 300)
    first = episodes.loc[
        episodes["customer_unique_id"].eq("u1")
        & episodes["episode_index"].eq(1)
    ].iloc[0]
    assert first["item_count"] == 4
    assert first["distinct_product_count"] == 3
    assert first["distinct_seller_count"] == 3
    assert first["item_price_total"] == 75
    assert first["freight_total"] == 7.5


def test_episode_order_count_distribution(
    customers: pd.DataFrame, orders: pd.DataFrame, order_items: pd.DataFrame
) -> None:
    sizes = calculate_purchase_episode_sensitivity(
        customers, orders, order_items
    ).specifications["5_minutes"]["episode_sizes"]
    assert sizes["distribution"]["3_orders"] == 1
    assert sizes["maximum_orders_in_one_episode"] == 3


def test_candidate_horizon_percentage() -> None:
    customers = pd.DataFrame(
        {"customer_id": ["a", "b"], "customer_unique_id": ["ua", "ub"]}
    )
    rows = []
    for customer, days in (("a", 10), ("b", 40)):
        for sequence, timestamp in enumerate(
            (pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-01") + pd.Timedelta(days=days))
        ):
            rows.append((f"{customer}{sequence}", customer, "delivered", timestamp))
    orders = pd.DataFrame(rows, columns=["order_id", "customer_id", "order_status", "order_purchase_timestamp"])
    for column in ("order_approved_at", "order_delivered_carrier_date", "order_delivered_customer_date", "order_estimated_delivery_date"):
        orders[column] = orders["order_purchase_timestamp"]
    items = pd.DataFrame(
        {
            "order_id": orders["order_id"], "order_item_id": 1, "product_id": "p",
            "seller_id": "s", "shipping_limit_date": "2020-01-02", "price": 1.0, "freight_value": 0.0,
        }
    )
    coverage = calculate_purchase_episode_sensitivity(customers, orders, items).specifications["no_grouping"]["horizon_coverage"]
    assert coverage["within_30_days"]["percentage"] == 50.0
    assert coverage["within_60_days"]["percentage"] == 100.0


def test_comparison_table_values(
    customers: pd.DataFrame, orders: pd.DataFrame, order_items: pd.DataFrame
) -> None:
    result = calculate_purchase_episode_sensitivity(customers, orders, order_items)
    rows = {row["specification"]: row for row in result.comparison}
    assert rows["No grouping"]["total_episodes"] == 8
    assert rows["24-hour episode"]["customers_with_2_or_more_episodes"] == 1


def test_multiple_customer_ids_map_to_persistent_identity(
    customers: pd.DataFrame, orders: pd.DataFrame, order_items: pd.DataFrame
) -> None:
    result = calculate_purchase_episode_sensitivity(customers, orders, order_items)
    assert result.specifications["no_grouping"]["repeat_population"]["customers_with_2_or_more_episodes"] == 2


def test_non_delivered_orders_are_excluded(
    customers: pd.DataFrame, orders: pd.DataFrame, order_items: pd.DataFrame
) -> None:
    result = calculate_purchase_episode_sensitivity(customers, orders, order_items)
    assert result.specifications["no_grouping"]["episode_population"]["total_delivered_orders"] == 8


def test_zero_and_negative_conditions_are_reported(order_items: pd.DataFrame) -> None:
    customers = pd.DataFrame({"customer_id": ["c"], "customer_unique_id": ["u"]})
    orders = pd.DataFrame(
        {
            "order_id": ["o1", "o2"], "customer_id": ["c", "c"], "order_status": ["delivered", "delivered"],
            "order_purchase_timestamp": ["2020-01-01", "2020-01-01"],
        }
    )
    for column in ("order_approved_at", "order_delivered_carrier_date", "order_delivered_customer_date", "order_estimated_delivery_date"):
        orders[column] = orders["order_purchase_timestamp"]
    result = calculate_purchase_episode_sensitivity(customers, orders, order_items.iloc[:2])
    quality = result.specifications["no_grouping"]["data_quality"]
    assert quality["zero_episode_interval_count"] == 1
    assert quality["negative_episode_interval_count"] == 0


def test_episode_representation_contains_required_fields(
    customers: pd.DataFrame, orders: pd.DataFrame, order_items: pd.DataFrame
) -> None:
    episodes, _ = build_purchase_episodes(_valid_events(customers, orders), order_items, 300)
    assert {
        "customer_unique_id", "episode_index", "episode_start_timestamp",
        "episode_end_timestamp", "episode_order_count", "order_ids", "item_count",
        "distinct_product_count", "distinct_seller_count", "item_price_total", "freight_total",
    }.issubset(episodes.columns)


def test_markdown_report_generation(
    tmp_path: Path, customers: pd.DataFrame, orders: pd.DataFrame, order_items: pd.DataFrame
) -> None:
    result = calculate_purchase_episode_sensitivity(customers, orders, order_items)
    rendered = render_purchase_episode_sensitivity_report(result)
    path = write_purchase_episode_sensitivity_report(result, tmp_path / "sensitivity.md")
    assert path.read_text(encoding="utf-8") == rendered
    assert "No purchase-episode threshold is selected" in rendered
    assert "right censoring" in rendered
