"""Synthetic-data tests for Phase 1A Olist ingestion and auditing."""

from pathlib import Path

import pandas as pd
import pytest

from sme_sim.data.audit import (
    audit_delivery,
    audit_identifiers,
    audit_price_freight,
    audit_repeat_orders,
    audit_timestamps,
    run_data_audit,
    write_audit_report,
)
from sme_sim.data.loader import MissingRequiredTablesError
from sme_sim.data.schema import validate_schema


@pytest.fixture
def customers() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": ["c1", "c2", "c3", "c4"],
            "customer_unique_id": ["u1", "u1", "u2", None],
        }
    )


@pytest.fixture
def orders() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3", "o4"],
            "customer_id": ["c1", "c2", "c3", "c4"],
            "order_status": ["delivered", "delivered", "delivered", "canceled"],
            "order_purchase_timestamp": [
                "2020-01-01 10:00:00",
                "2020-02-01 10:00:00",
                "2020-03-01 10:00:00",
                "2020-04-01 10:00:00",
            ],
            "order_approved_at": [
                "2020-01-01 11:00:00",
                "2020-02-01 11:00:00",
                "2020-03-01 11:00:00",
                None,
            ],
            "order_delivered_carrier_date": [
                "2020-01-02 10:00:00",
                "2020-02-02 10:00:00",
                "2020-03-02 10:00:00",
                None,
            ],
            "order_delivered_customer_date": [
                "2020-01-04 10:00:00",
                "2020-02-10 10:00:00",
                "2020-03-05 10:00:00",
                None,
            ],
            "order_estimated_delivery_date": [
                "2020-01-05 10:00:00",
                "2020-02-08 10:00:00",
                "2020-03-06 10:00:00",
                "2020-04-10 10:00:00",
            ],
        }
    )


@pytest.fixture
def order_items() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3", "o3"],
            "order_item_id": [1, 1, 1, 2],
            "product_id": ["p1", "p2", "p3", "p4"],
            "seller_id": ["s1", "s1", "s2", "s2"],
            "shipping_limit_date": ["2020-01-02"] * 4,
            "price": [10.0, 20.0, 30.0, 40.0],
            "freight_value": [1.0, 2.0, 3.0, 4.0],
        }
    )


def test_valid_expected_schema_passes(orders: pd.DataFrame) -> None:
    result = validate_schema("orders", orders)
    assert result.is_valid
    assert result.row_count == 4
    assert result.column_count == 8


def test_missing_required_column_is_detected(orders: pd.DataFrame) -> None:
    result = validate_schema("orders", orders.drop(columns="order_status"))
    assert not result.is_valid
    assert result.missing_required_columns == ("order_status",)


def test_duplicate_order_id_is_detected(
    customers: pd.DataFrame, orders: pd.DataFrame, order_items: pd.DataFrame
) -> None:
    duplicate_orders = pd.concat([orders, orders.iloc[[0]]], ignore_index=True)
    result = audit_identifiers(customers, duplicate_orders, order_items)
    assert result["orders"]["duplicate_order_id_count"] == 1


def test_missing_customer_unique_id_is_reported(
    customers: pd.DataFrame, orders: pd.DataFrame, order_items: pd.DataFrame
) -> None:
    result = audit_identifiers(customers, orders, order_items)
    assert result["customers"]["missing_customer_unique_id_count"] == 1


def test_repeated_unique_customer_identity_is_a_reported_relationship(
    customers: pd.DataFrame, orders: pd.DataFrame, order_items: pd.DataFrame
) -> None:
    result = audit_identifiers(customers, orders, order_items)
    assert result["customers"]["customer_unique_ids_with_multiple_customer_ids"] == 1
    assert result["customers"]["duplicate_customer_id_count"] == 0


def test_impossible_timestamp_ordering_is_detected(orders: pd.DataFrame) -> None:
    altered = orders.copy()
    altered.loc[0, "order_delivered_customer_date"] = "2019-12-31 10:00:00"
    result = audit_timestamps(altered)
    assert result["chronology"]["impossible_delivered_customer_before_purchase_count"] == 1


def test_late_delivery_is_not_impossible_chronology(orders: pd.DataFrame) -> None:
    result = audit_timestamps(orders)
    assert result["chronology"]["late_delivery_count"] == 1
    assert result["chronology"]["impossible_delivered_customer_before_purchase_count"] == 0


def test_repeat_order_statistics_are_correct(
    customers: pd.DataFrame, orders: pd.DataFrame
) -> None:
    result = audit_repeat_orders(customers, orders)
    assert result["total_delivered_orders"] == 3
    assert result["unique_customer_unique_id_count"] == 2
    assert result["customers_with_exactly_1_delivered_order"] == 1
    assert result["customers_with_2_or_more_delivered_orders"] == 1
    assert result["customers_with_3_or_more_delivered_orders"] == 0
    assert result["maximum_delivered_orders_per_customer"] == 2
    assert result["mean_delivered_orders_per_customer"] == 1.5
    assert result["median_delivered_orders_per_customer"] == 1.5
    assert result["percentage_customers_with_2_or_more_delivered_orders"] == 50.0
    assert result["frequency_table"] == [
        {"delivered_order_count": 1, "customer_count": 1},
        {"delivered_order_count": 2, "customer_count": 1},
    ]


def test_price_freight_descriptive_audit_works(order_items: pd.DataFrame) -> None:
    altered = order_items.copy()
    altered.loc[0, "price"] = 0.0
    altered.loc[1, "freight_value"] = -1.0
    result = audit_price_freight(altered)
    assert result["price"]["valid_count"] == 4
    assert result["price"]["median"] == 25.0
    assert result["price"]["less_than_or_equal_to_zero_count"] == 1
    assert result["freight_value"]["less_than_zero_count"] == 1


def _write_required_csvs(
    directory: Path,
    customers: pd.DataFrame,
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
) -> None:
    directory.mkdir()
    customers.to_csv(directory / "olist_customers_dataset.csv", index=False)
    orders.to_csv(directory / "olist_orders_dataset.csv", index=False)
    order_items.to_csv(directory / "olist_order_items_dataset.csv", index=False)


def test_report_generation_from_temporary_csv_fixtures(
    tmp_path: Path,
    customers: pd.DataFrame,
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
) -> None:
    raw = tmp_path / "raw"
    _write_required_csvs(raw, customers, orders, order_items)
    result = run_data_audit(raw)
    report_path = write_audit_report(result, tmp_path / "reports" / "audit.md")
    report = report_path.read_text(encoding="utf-8")
    assert "Brazilian Olist proxy dataset" in report
    assert "## 6. Repeat-order diagnostic" in report
    assert "Late delivery" in report


def test_missing_required_raw_files_produce_clear_error(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    with pytest.raises(MissingRequiredTablesError) as error:
        run_data_audit(raw)
    message = str(error.value)
    assert "olist_customers_dataset.csv" in message
    assert "olist_orders_dataset.csv" in message
    assert "olist_order_items_dataset.csv" in message


def test_delivery_audit_uses_delivered_subset(orders: pd.DataFrame) -> None:
    result = audit_delivery(orders)
    assert result["delivered_order_subset_count"] == 3
    assert result["metrics"]["actual_delivery_days"]["valid_count"] == 3
    assert result["metrics"]["delivery_difference_days"]["late_count"] == 1

