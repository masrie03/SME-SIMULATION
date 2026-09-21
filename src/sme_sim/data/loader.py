"""Raw Olist CSV discovery and loading without cleaning or mutation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

OLIST_FILES: dict[str, str] = {
    "customers": "olist_customers_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "products": "olist_products_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

REQUIRED_TABLES: tuple[str, ...] = ("customers", "orders", "order_items")
OPTIONAL_TABLES: tuple[str, ...] = tuple(
    table for table in OLIST_FILES if table not in REQUIRED_TABLES
)


class MissingRequiredTablesError(FileNotFoundError):
    """Raised when one or more essential Olist source files are unavailable."""


def load_olist_table(data_dir: str | Path, filename: str) -> pd.DataFrame:
    """Load one raw CSV as-is using pandas' UTF-8/comma-separated defaults.

    No types are coerced, rows removed, values cleaned, or source files changed.
    Timestamp and numeric parsing belong to audit functions operating on copies.
    """
    directory = Path(data_dir)
    path = directory / filename
    if not path.is_file():
        raise FileNotFoundError(f"Olist source file not found: {path}")
    try:
        return pd.read_csv(path, encoding="utf-8", low_memory=False)
    except (OSError, UnicodeError, pd.errors.ParserError) as exc:
        raise ValueError(f"Could not read Olist CSV file {path}: {exc}") from exc


def inspect_olist_availability(data_dir: str | Path) -> dict[str, dict[str, object]]:
    """Return required/optional availability without opening any CSV."""
    directory = Path(data_dir)
    return {
        table: {
            "filename": filename,
            "required": table in REQUIRED_TABLES,
            "available": (directory / filename).is_file(),
        }
        for table, filename in OLIST_FILES.items()
    }


def missing_required_filenames(data_dir: str | Path) -> list[str]:
    """List required source filenames that are not present."""
    availability = inspect_olist_availability(data_dir)
    return [
        str(details["filename"])
        for details in availability.values()
        if details["required"] and not details["available"]
    ]


def load_available_olist_tables(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load every recognized Olist table currently present in ``data_dir``."""
    directory = Path(data_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Olist raw data directory not found: {directory}")
    return {
        table: load_olist_table(directory, filename)
        for table, filename in OLIST_FILES.items()
        if (directory / filename).is_file()
    }


def require_essential_tables(data_dir: str | Path) -> None:
    """Raise one clear error listing every missing essential filename."""
    missing = missing_required_filenames(data_dir)
    if missing:
        raise MissingRequiredTablesError(
            "Missing required Olist source files: " + ", ".join(missing)
        )

