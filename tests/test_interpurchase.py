"""Synthetic tests for the Phase 1A.1 interpurchase diagnostic."""

from pathlib import Path

import pandas as pd
import pytest

from sme_sim.data.interpurchase import (
    calculate_interpurchase_diagnostic,
    render_interpurchase_report,
    summarize_interval_distribution,
    write_interpurchase_report,
)


@pytest.fixture
def customers() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": ["c1", "c2", "c3", "c4", "c5"],
            "customer_unique_id": ["u1", "u1", "u2", "u3", "u4"],
        }
    )


@pytest.fixture
def orders() -> pd.DataFrame:
    rows = [
        ("o1", "c1", "delivered", "2020-01-01"),
        ("o2", "c2", "delivered", "2020-01-31"),
        ("o3", "c1", "delivered", "2020-04-30"),
        ("o4", "c3", "delivered", "2020-01-01"),
        ("o5", "c3", "delivered", "2020-03-01"),
        ("o6", "c4", "delivered", "2020-01-01"),
        ("o7", "c4", "shipped", "2020-01-11"),
        ("o8", "c4", "delivered", "2020-04-01"),
        ("o9", "c5", "delivered", None),
    ]
    frame = pd.DataFrame(
        rows,
        columns=["order_id", "customer_id", "order_status", "order_purchase_timestamp"],
    )
    frame["order_approved_at"] = frame["order_purchase_timestamp"]
    frame["order_delivered_carrier_date"] = frame["order_purchase_timestamp"]
    frame["order_delivered_customer_date"] = frame["order_purchase_timestamp"]
    frame["order_estimated_delivery_date"] = frame["order_purchase_timestamp"]
    return frame


def test_first_to_second_intervals_are_correct(
    customers: pd.DataFrame, orders: pd.DataFrame
) -> None:
    result = calculate_interpurchase_diagnostic(customers, orders)
    summary = result.first_to_second_intervals
    assert summary["valid_interval_count"] == 3
    assert summary["customers_represented"] == 3
    assert summary["minimum_days"] == 30.0
    assert summary["median_days"] == 60.0
    assert summary["maximum_days"] == 91.0


def test_all_consecutive_intervals_include_each_adjacent_pair(
    customers: pd.DataFrame, orders: pd.DataFrame
) -> None:
    result = calculate_interpurchase_diagnostic(customers, orders)
    summary = result.all_consecutive_intervals
    assert summary["valid_interval_count"] == 4
    assert summary["customers_represented"] == 3
    assert summary["minimum_days"] == 30.0
    assert summary["maximum_days"] == 91.0


def test_customer_unique_id_connects_multiple_customer_ids(
    customers: pd.DataFrame, orders: pd.DataFrame
) -> None:
    result = calculate_interpurchase_diagnostic(customers, orders)
    assert result.analysis_population[
        "customers_with_at_least_two_valid_delivered_purchases"
    ] == 3
    assert result.first_to_second_intervals["valid_interval_count"] == 3


def test_non_delivered_orders_are_excluded(
    customers: pd.DataFrame, orders: pd.DataFrame
) -> None:
    result = calculate_interpurchase_diagnostic(customers, orders)
    assert result.analysis_population["delivered_order_count"] == 8
    assert result.first_to_second_intervals["maximum_days"] == 91.0


def test_candidate_horizon_cumulative_counts_are_correct(
    customers: pd.DataFrame, orders: pd.DataFrame
) -> None:
    coverage = calculate_interpurchase_diagnostic(
        customers, orders
    ).candidate_horizon_coverage
    assert coverage["within_30_days"]["customer_count"] == 1
    assert coverage["within_60_days"]["customer_count"] == 2
    assert coverage["within_90_days"]["customer_count"] == 2
    assert coverage["within_120_days"]["customer_count"] == 3
    assert coverage["within_365_days"]["customer_count"] == 3


def test_interval_buckets_are_exclusive_and_correctly_bounded() -> None:
    base = pd.Timestamp("2020-01-01")
    boundaries = [30, 60, 90, 120, 180, 270, 365, 366]
    customer_rows: list[dict[str, str]] = []
    order_rows: list[dict[str, object]] = []
    for index, days in enumerate(boundaries):
        customer_id = f"c{index}"
        unique_id = f"u{index}"
        customer_rows.append(
            {"customer_id": customer_id, "customer_unique_id": unique_id}
        )
        for sequence, timestamp in enumerate((base, base + pd.Timedelta(days=days))):
            order_rows.append(
                {
                    "order_id": f"o{index}-{sequence}",
                    "customer_id": customer_id,
                    "order_status": "delivered",
                    "order_purchase_timestamp": timestamp,
                    "order_approved_at": timestamp,
                    "order_delivered_carrier_date": timestamp,
                    "order_delivered_customer_date": timestamp,
                    "order_estimated_delivery_date": timestamp,
                }
            )
    result = calculate_interpurchase_diagnostic(
        pd.DataFrame(customer_rows), pd.DataFrame(order_rows)
    )
    assert [row["customer_count"] for row in result.interval_buckets] == [1] * 8
    assert sum(row["customer_count"] for row in result.interval_buckets) == 8
    assert sum(
        row["percentage_of_valid_repeat_customers"] for row in result.interval_buckets
    ) == pytest.approx(100.0)


def test_zero_day_intervals_are_reported(
    customers: pd.DataFrame, orders: pd.DataFrame
) -> None:
    extra_customer = pd.DataFrame(
        {"customer_id": ["c6"], "customer_unique_id": ["u6"]}
    )
    same_time = orders.iloc[[0, 0]].copy()
    same_time["order_id"] = ["same-1", "same-2"]
    same_time["customer_id"] = "c6"
    result = calculate_interpurchase_diagnostic(
        pd.concat([customers, extra_customer], ignore_index=True),
        pd.concat([orders, same_time], ignore_index=True),
    )
    assert result.data_quality["zero_day_consecutive_interval_count"] == 1
    assert result.data_quality["duplicate_customer_timestamp_combination_count"] == 1


def test_negative_intervals_are_detected_and_not_silently_repaired() -> None:
    malformed = pd.DataFrame(
        {
            "customer_unique_id": ["u1", "u2"],
            "interpurchase_days": [-2.0, 10.0],
        }
    )
    summary = summarize_interval_distribution(malformed)
    assert summary["negative_interval_count"] == 1
    assert summary["valid_interval_count"] == 1
    assert summary["minimum_days"] == 10.0


def test_missing_purchase_timestamps_are_reported(
    customers: pd.DataFrame, orders: pd.DataFrame
) -> None:
    result = calculate_interpurchase_diagnostic(customers, orders)
    assert result.data_quality[
        "missing_purchase_timestamp_count_among_delivered_orders"
    ] == 1
    assert result.data_quality[
        "customers_excluded_no_valid_purchase_timestamp"
    ] == 1


def test_markdown_report_is_generated(
    tmp_path: Path, customers: pd.DataFrame, orders: pd.DataFrame
) -> None:
    result = calculate_interpurchase_diagnostic(customers, orders)
    rendered = render_interpurchase_report(result)
    path = write_interpurchase_report(result, tmp_path / "interpurchase.md")
    assert path.read_text(encoding="utf-8") == rendered
    assert "No final repeat-purchase horizon is selected" in rendered
    assert "Right-censoring and observation-window warning" in rendered

