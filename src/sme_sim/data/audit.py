"""Phase 1A descriptive audit of raw Brazilian Olist proxy data."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from sme_sim.data.loader import (
    OLIST_FILES,
    REQUIRED_TABLES,
    inspect_olist_availability,
    load_available_olist_tables,
    require_essential_tables,
)
from sme_sim.data.schema import EXPECTED_COLUMNS, validate_schema

ORDER_TIMESTAMPS: tuple[str, ...] = (
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
)


class DataAuditError(ValueError):
    """Raised when loaded data cannot support the requested source audit."""


@dataclass(frozen=True)
class DataAuditResult:
    """Logically separated, reusable output from the Phase 1A audit."""

    source_table_availability: dict[str, dict[str, object]]
    schema_validation: dict[str, dict[str, object]]
    identifier_audit: dict[str, dict[str, int]]
    timestamp_audit: dict[str, Any]
    order_status_audit: list[dict[str, object]]
    repeat_order_diagnostic: dict[str, Any]
    delivery_audit: dict[str, Any]
    price_freight_audit: dict[str, Any]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a dictionary suitable for downstream serialization."""
        result = asdict(self)
        result["warnings"] = list(self.warnings)
        return result


def _native(value: Any) -> int | float | str | None:
    """Convert pandas/NumPy scalars to portable Python values."""
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _numeric_summary(series: pd.Series, percentiles: tuple[float, ...]) -> dict[str, Any]:
    """Describe numeric values after non-mutating coercion."""
    numeric = pd.to_numeric(series.copy(), errors="coerce")
    valid = numeric.dropna()
    result: dict[str, Any] = {
        "valid_count": int(valid.size),
        "missing_count": int(numeric.isna().sum()),
        "unparsable_non_missing_count": int((series.notna() & numeric.isna()).sum()),
        "mean": _native(valid.mean()),
        "median": _native(valid.median()),
        "standard_deviation": _native(valid.std()),
        "minimum": _native(valid.min()),
        "maximum": _native(valid.max()),
    }
    for percentile in percentiles:
        result[f"percentile_{int(percentile * 100)}"] = _native(valid.quantile(percentile))
    return result


def audit_identifiers(
    customers: pd.DataFrame, orders: pd.DataFrame, order_items: pd.DataFrame
) -> dict[str, dict[str, int]]:
    """Audit identifier uniqueness and the two-level Olist customer identity."""
    customer_relationship = (
        customers.dropna(subset=["customer_unique_id", "customer_id"])
        .groupby("customer_unique_id")["customer_id"]
        .nunique()
    )
    return {
        "orders": {
            "duplicate_order_id_count": int(orders["order_id"].duplicated().sum()),
            "unique_order_id_count": int(orders["order_id"].nunique(dropna=True)),
            "unique_customer_id_count": int(orders["customer_id"].nunique(dropna=True)),
        },
        "customers": {
            "duplicate_customer_id_count": int(customers["customer_id"].duplicated().sum()),
            "missing_customer_unique_id_count": int(customers["customer_unique_id"].isna().sum()),
            "unique_customer_id_count": int(customers["customer_id"].nunique(dropna=True)),
            "unique_customer_unique_id_count": int(
                customers["customer_unique_id"].nunique(dropna=True)
            ),
            "customer_unique_ids_with_multiple_customer_ids": int(
                (customer_relationship > 1).sum()
            ),
        },
        "order_items": {
            "duplicate_order_id_order_item_id_count": int(
                order_items.duplicated(subset=["order_id", "order_item_id"]).sum()
            ),
            "unique_order_id_count": int(order_items["order_id"].nunique(dropna=True)),
            "unique_product_id_count": int(order_items["product_id"].nunique(dropna=True)),
        },
    }


def audit_timestamps(orders: pd.DataFrame) -> dict[str, Any]:
    """Audit parse coverage and order chronology using a copy of ``orders``."""
    working = orders.copy()
    columns: dict[str, dict[str, Any]] = {}
    parsed: dict[str, pd.Series] = {}
    for column in ORDER_TIMESTAMPS:
        source = working[column]
        values = pd.to_datetime(source, errors="coerce", format="mixed")
        parsed[column] = values
        valid = values.dropna()
        missing = int(source.isna().sum())
        columns[column] = {
            "total_observations": len(source),
            "missing_count": missing,
            "parseable_count": int(valid.size),
            "unparsable_count": int(len(source) - missing - valid.size),
            "minimum_valid_timestamp": _native(valid.min()),
            "maximum_valid_timestamp": _native(valid.max()),
        }

    purchase = parsed["order_purchase_timestamp"]
    comparison_columns = {
        "approved": parsed["order_approved_at"],
        "delivered_carrier": parsed["order_delivered_carrier_date"],
        "delivered_customer": parsed["order_delivered_customer_date"],
    }
    chronology: dict[str, int] = {}
    for label, later in comparison_columns.items():
        comparable = purchase.notna() & later.notna()
        chronology[f"purchase_to_{label}_comparable_count"] = int(comparable.sum())
        chronology[f"purchase_after_{label}_count"] = int(
            (comparable & (purchase > later)).sum()
        )
    chronology["impossible_delivered_customer_before_purchase_count"] = chronology[
        "purchase_after_delivered_customer_count"
    ]

    delivered = parsed["order_delivered_customer_date"]
    estimated = parsed["order_estimated_delivery_date"]
    delivery_comparable = delivered.notna() & estimated.notna()
    chronology["delivery_vs_estimate_comparable_count"] = int(delivery_comparable.sum())
    chronology["late_delivery_count"] = int(
        (delivery_comparable & (delivered > estimated)).sum()
    )
    chronology["on_time_or_early_delivery_count"] = int(
        (delivery_comparable & (delivered <= estimated)).sum()
    )
    return {"columns": columns, "chronology": chronology}


def audit_order_statuses(orders: pd.DataFrame) -> list[dict[str, object]]:
    """Return all observed order statuses, counts, and proportions."""
    counts = orders["order_status"].value_counts(dropna=False)
    total = len(orders)
    rows: list[dict[str, object]] = []
    for status, count in counts.items():
        label = "<missing>" if pd.isna(status) else str(status)
        rows.append(
            {
                "order_status": label,
                "count": int(count),
                "proportion": float(count / total) if total else 0.0,
            }
        )
    return rows


def audit_repeat_orders(customers: pd.DataFrame, orders: pd.DataFrame) -> dict[str, Any]:
    """Describe delivered-order frequency by cross-order customer identity."""
    delivered = orders.loc[
        orders["order_status"].eq("delivered"), ["order_id", "customer_id"]
    ].copy()
    mapping = customers[["customer_id", "customer_unique_id"]].copy()
    joined = delivered.merge(mapping, on="customer_id", how="left")
    counts = joined["customer_unique_id"].dropna().value_counts()
    frequency = counts.value_counts().sort_index()
    unique_customers = int(counts.size)
    multiple = int((counts >= 2).sum())
    return {
        "subset": "orders with order_status == 'delivered'",
        "total_delivered_orders": len(delivered),
        "delivered_orders_without_customer_unique_id": int(
            joined["customer_unique_id"].isna().sum()
        ),
        "unique_customer_unique_id_count": unique_customers,
        "customers_with_exactly_1_delivered_order": int((counts == 1).sum()),
        "customers_with_2_or_more_delivered_orders": multiple,
        "customers_with_3_or_more_delivered_orders": int((counts >= 3).sum()),
        "maximum_delivered_orders_per_customer": int(counts.max()) if unique_customers else 0,
        "mean_delivered_orders_per_customer": float(counts.mean()) if unique_customers else None,
        "median_delivered_orders_per_customer": float(counts.median()) if unique_customers else None,
        "percentage_customers_with_2_or_more_delivered_orders": (
            float(multiple / unique_customers * 100) if unique_customers else None
        ),
        "frequency_table": [
            {"delivered_order_count": int(order_count), "customer_count": int(customer_count)}
            for order_count, customer_count in frequency.items()
        ],
    }


def audit_delivery(orders: pd.DataFrame) -> dict[str, Any]:
    """Describe audit-only delivery durations for delivered orders on a copy."""
    working = orders.loc[orders["order_status"].eq("delivered")].copy()
    for column in (
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ):
        working[column] = pd.to_datetime(working[column], errors="coerce", format="mixed")
    working["actual_delivery_days"] = (
        working["order_delivered_customer_date"] - working["order_purchase_timestamp"]
    ).dt.total_seconds() / 86_400
    working["estimated_delivery_days"] = (
        working["order_estimated_delivery_date"] - working["order_purchase_timestamp"]
    ).dt.total_seconds() / 86_400
    working["delivery_difference_days"] = (
        working["order_delivered_customer_date"] - working["order_estimated_delivery_date"]
    ).dt.total_seconds() / 86_400

    metrics = {
        column: _numeric_summary(working[column], (0.25, 0.75, 0.90, 0.95))
        for column in (
            "actual_delivery_days",
            "estimated_delivery_days",
            "delivery_difference_days",
        )
    }
    difference = working["delivery_difference_days"].dropna()
    metrics["delivery_difference_days"]["late_count"] = int((difference > 0).sum())
    metrics["delivery_difference_days"]["on_time_or_early_count"] = int(
        (difference <= 0).sum()
    )
    return {"delivered_order_subset_count": len(working), "metrics": metrics}


def audit_price_freight(order_items: pd.DataFrame) -> dict[str, Any]:
    """Describe untransformed order-item price and freight fields."""
    result: dict[str, Any] = {}
    for column in ("price", "freight_value"):
        source = order_items[column]
        numeric = pd.to_numeric(source.copy(), errors="coerce")
        result[column] = _numeric_summary(source, (0.25, 0.75, 0.90, 0.95, 0.99))
        if column == "price":
            result[column]["less_than_or_equal_to_zero_count"] = int((numeric <= 0).sum())
        else:
            result[column]["less_than_zero_count"] = int((numeric < 0).sum())
    return result


def _collect_warnings(result: Mapping[str, Any]) -> list[str]:
    warnings: list[str] = []
    for table, schema in result["schema_validation"].items():
        if schema["missing_required_columns"]:
            warnings.append(
                f"{table}: missing required columns: "
                + ", ".join(schema["missing_required_columns"])
            )
        if schema["duplicated_column_names"]:
            warnings.append(
                f"{table}: duplicated column names: "
                + ", ".join(schema["duplicated_column_names"])
            )
    identifiers = result["identifier_audit"]
    for table, key in (
        ("orders", "duplicate_order_id_count"),
        ("customers", "duplicate_customer_id_count"),
        ("order_items", "duplicate_order_id_order_item_id_count"),
    ):
        if identifiers[table][key]:
            warnings.append(f"{table}: {key} = {identifiers[table][key]}")
    if identifiers["customers"]["missing_customer_unique_id_count"]:
        warnings.append(
            "customers: missing_customer_unique_id_count = "
            f"{identifiers['customers']['missing_customer_unique_id_count']}"
        )
    chronology = result["timestamp_audit"]["chronology"]
    for key, value in chronology.items():
        if key.startswith("purchase_after_") and key.endswith("_count") and value:
            warnings.append(f"orders chronology: {key} = {value}")
    for column, details in result["timestamp_audit"]["columns"].items():
        if details["unparsable_count"]:
            warnings.append(f"orders: {column} unparsable_count = {details['unparsable_count']}")
    if result["repeat_order_diagnostic"]["delivered_orders_without_customer_unique_id"]:
        warnings.append(
            "repeat-order diagnostic: delivered orders without customer_unique_id = "
            f"{result['repeat_order_diagnostic']['delivered_orders_without_customer_unique_id']}"
        )
    for column, details in result["price_freight_audit"].items():
        if details["unparsable_non_missing_count"]:
            warnings.append(
                f"order_items: {column} unparsable_non_missing_count = "
                f"{details['unparsable_non_missing_count']}"
            )
    actual_delivery_missing = result["delivery_audit"]["metrics"][
        "actual_delivery_days"
    ]["missing_count"]
    if actual_delivery_missing:
        warnings.append(
            "delivered-order subset: actual_delivery_days missing_count = "
            f"{actual_delivery_missing}"
        )
    return warnings


def run_data_audit(data_dir: str | Path) -> DataAuditResult:
    """Load raw tables and run all Phase 1A descriptive audit sections."""
    require_essential_tables(data_dir)
    availability = inspect_olist_availability(data_dir)
    tables = load_available_olist_tables(data_dir)
    schemas = {
        table: validate_schema(table, frame).to_dict()
        for table, frame in tables.items()
    }
    invalid_essential = {
        table: report
        for table, report in schemas.items()
        if table in REQUIRED_TABLES and not report["is_valid"]
    }
    if invalid_essential:
        details = "; ".join(
            f"{table} missing={report['missing_required_columns']} "
            f"duplicates={report['duplicated_column_names']}"
            for table, report in invalid_essential.items()
        )
        raise DataAuditError(f"Essential Olist table schema validation failed: {details}")

    customers = tables["customers"]
    orders = tables["orders"]
    order_items = tables["order_items"]
    partial: dict[str, Any] = {
        "source_table_availability": availability,
        "schema_validation": schemas,
        "identifier_audit": audit_identifiers(customers, orders, order_items),
        "timestamp_audit": audit_timestamps(orders),
        "order_status_audit": audit_order_statuses(orders),
        "repeat_order_diagnostic": audit_repeat_orders(customers, orders),
        "delivery_audit": audit_delivery(orders),
        "price_freight_audit": audit_price_freight(order_items),
    }
    return DataAuditResult(**partial, warnings=tuple(_collect_warnings(partial)))


def _format(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        return f"{value:,.6f}".rstrip("0").rstrip(".")
    return f"{value:,}" if isinstance(value, int) else str(value)


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(_format(cell) for cell in row) + " |" for row in rows)
    return lines


def render_audit_report(result: DataAuditResult) -> str:
    """Render a researcher-readable Markdown report without conclusions."""
    lines = [
        "# Olist Source-Data Audit",
        "",
        "This audit describes the Brazilian Olist proxy dataset used for methodological demonstration. It does not establish Malaysian consumer behaviour or Malaysian predictive validity.",
        "",
        "## 1. Dataset availability",
        "",
    ]
    lines += _table(
        ["Table", "Filename", "Required", "Available"],
        [
            [table, info["filename"], info["required"], info["available"]]
            for table, info in result.source_table_availability.items()
        ],
    )
    lines += ["", "## 2. Schema validation", ""]
    lines += _table(
        ["Table", "Rows", "Columns", "Missing required columns", "Duplicated columns", "Valid"],
        [
            [
                table,
                info["row_count"],
                info["column_count"],
                ", ".join(info["missing_required_columns"]) or "None",
                ", ".join(info["duplicated_column_names"]) or "None",
                info["is_valid"],
            ]
            for table, info in result.schema_validation.items()
        ],
    )
    lines += ["", "## 3. Identifier integrity", ""]
    for table, metrics in result.identifier_audit.items():
        lines += [f"### {table}", ""]
        lines += _table(["Metric", "Value"], [[key, value] for key, value in metrics.items()])
        lines.append("")
    lines += [
        "Repeated `customer_unique_id` values can legitimately link multiple `customer_id` values and are reported as a relationship, not automatically classified as an error.",
        "",
        "## 4. Timestamp coverage and chronology",
        "",
    ]
    lines += _table(
        ["Timestamp", "Total", "Missing", "Parseable", "Unparsable", "Minimum", "Maximum"],
        [
            [
                column,
                info["total_observations"],
                info["missing_count"],
                info["parseable_count"],
                info["unparsable_count"],
                info["minimum_valid_timestamp"],
                info["maximum_valid_timestamp"],
            ]
            for column, info in result.timestamp_audit["columns"].items()
        ],
    )
    lines += ["", "### Chronology checks", ""]
    lines += _table(
        ["Metric", "Count"],
        [[key, value] for key, value in result.timestamp_audit["chronology"].items()],
    )
    lines += [
        "",
        "Late delivery means actual delivery occurred after the estimated date; it is not classified as impossible chronology.",
        "",
        "## 5. Order statuses",
        "",
    ]
    lines += _table(
        ["Order status", "Count", "Proportion"],
        [[row["order_status"], row["count"], row["proportion"]] for row in result.order_status_audit],
    )
    repeat = result.repeat_order_diagnostic
    lines += ["", "## 6. Repeat-order diagnostic", "", f"Diagnostic subset: `{repeat['subset']}`.", ""]
    lines += _table(
        ["Metric", "Value"],
        [[key, value] for key, value in repeat.items() if key not in {"frequency_table", "subset"}],
    )
    lines += ["", "### Delivered-order frequency", ""]
    lines += _table(
        ["Delivered order count", "Customer count"],
        [[row["delivered_order_count"], row["customer_count"]] for row in repeat["frequency_table"]],
    )
    lines += [
        "",
        "These figures are descriptive only and do not define a final repeat-purchase outcome, history window, outcome window, eligibility window, or horizon.",
        "",
        "## 7. Delivery characteristics",
        "",
        f"Delivered-order subset count: {_format(result.delivery_audit['delivered_order_subset_count'])}.",
        "",
    ]
    for metric, details in result.delivery_audit["metrics"].items():
        lines += [f"### {metric}", ""]
        lines += _table(["Statistic", "Value"], [[key, value] for key, value in details.items()])
        lines.append("")
    lines += ["## 8. Price and freight characteristics", ""]
    for metric, details in result.price_freight_audit.items():
        lines += [f"### {metric}", ""]
        lines += _table(["Statistic", "Value"], [[key, value] for key, value in details.items()])
        lines.append("")
    lines += ["## 9. Data-quality warnings", ""]
    if result.warnings:
        lines.extend(f"- {warning}" for warning in result.warnings)
    else:
        lines.append("No anomalies were flagged by the implemented Phase 1A checks.")
    lines += ["", "No automatic repairs, row deletions, outlier treatment, or methodological conclusions were applied.", ""]
    return "\n".join(lines)


def write_audit_report(result: DataAuditResult, output_path: str | Path) -> Path:
    """Write a rendered audit report, creating only its output directory."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_audit_report(result), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    """Run the audit CLI with project-relative defaults."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--report", type=Path, default=Path("outputs/reports/olist_data_audit.md")
    )
    args = parser.parse_args(argv)
    try:
        result = run_data_audit(args.data_dir)
        report_path = write_audit_report(result, args.report)
    except (FileNotFoundError, DataAuditError, ValueError) as exc:
        parser.exit(2, f"Data audit failed: {exc}\n")
    print(f"Olist data audit report written to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
