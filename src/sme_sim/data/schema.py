"""Minimum Olist schemas used by the Phase 1A source-data audit."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

EXPECTED_COLUMNS: dict[str, tuple[str, ...]] = {
    "customers": ("customer_id", "customer_unique_id"),
    "orders": (
        "order_id",
        "customer_id",
        "order_status",
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ),
    "order_items": (
        "order_id",
        "order_item_id",
        "product_id",
        "seller_id",
        "shipping_limit_date",
        "price",
        "freight_value",
    ),
    "products": ("product_id", "product_category_name"),
    "payments": (
        "order_id",
        "payment_sequential",
        "payment_type",
        "payment_installments",
        "payment_value",
    ),
    "reviews": ("review_id", "order_id", "review_score"),
}


@dataclass(frozen=True)
class SchemaValidation:
    """Inspectable schema check for one loaded table."""

    table_name: str
    row_count: int
    column_count: int
    missing_required_columns: tuple[str, ...]
    duplicated_column_names: tuple[str, ...]

    @property
    def is_valid(self) -> bool:
        """Return whether the minimum schema is present and unambiguous."""
        return not self.missing_required_columns and not self.duplicated_column_names

    def to_dict(self) -> dict[str, object]:
        """Convert the validation result to a serializable dictionary."""
        result = asdict(self)
        result["missing_required_columns"] = list(self.missing_required_columns)
        result["duplicated_column_names"] = list(self.duplicated_column_names)
        result["is_valid"] = self.is_valid
        return result


def validate_schema(table_name: str, frame: pd.DataFrame) -> SchemaValidation:
    """Check minimum columns without repairing or modifying ``frame``."""
    expected = EXPECTED_COLUMNS.get(table_name, ())
    columns = frame.columns.tolist()
    duplicates = tuple(dict.fromkeys(frame.columns[frame.columns.duplicated()].tolist()))
    return SchemaValidation(
        table_name=table_name,
        row_count=len(frame),
        column_count=len(columns),
        missing_required_columns=tuple(column for column in expected if column not in columns),
        duplicated_column_names=duplicates,
    )

