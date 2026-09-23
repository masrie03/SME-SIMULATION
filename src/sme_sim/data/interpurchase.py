"""Phase 1A.1 descriptive interpurchase-interval diagnostic for Olist data."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sme_sim.data.loader import OLIST_FILES, load_olist_table
from sme_sim.data.schema import validate_schema

CANDIDATE_HORIZONS: tuple[int, ...] = (30, 60, 90, 120, 180, 270, 365)


class InterpurchaseDiagnosticError(ValueError):
    """Raised when source data cannot support the interval diagnostic."""


@dataclass(frozen=True)
class InterpurchaseDiagnosticResult:
    """Machine-readable result for the Phase 1A.1 diagnostic."""

    analysis_population: dict[str, Any]
    temporal_coverage: dict[str, Any]
    first_to_second_intervals: dict[str, Any]
    all_consecutive_intervals: dict[str, Any]
    candidate_horizon_coverage: dict[str, dict[str, Any]]
    interval_buckets: list[dict[str, Any]]
    data_quality: dict[str, Any]
    methodological_notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a serialization-friendly dictionary."""
        result = asdict(self)
        result["methodological_notes"] = list(self.methodological_notes)
        return result


def _native_number(value: Any) -> int | float | None:
    if pd.isna(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def summarize_interval_distribution(intervals: pd.DataFrame) -> dict[str, Any]:
    """Summarize non-negative interval rows and explicitly count negatives.

    ``intervals`` must contain ``customer_unique_id`` and ``interpurchase_days``.
    Negative values are reported and excluded from descriptive distributions;
    zero-day intervals remain valid and are retained.
    """
    required = {"customer_unique_id", "interpurchase_days"}
    missing = required.difference(intervals.columns)
    if missing:
        raise InterpurchaseDiagnosticError(
            "Interval data missing required columns: " + ", ".join(sorted(missing))
        )
    numeric = pd.to_numeric(intervals["interpurchase_days"].copy(), errors="coerce")
    negative = numeric < 0
    valid_mask = numeric.notna() & ~negative
    valid = numeric.loc[valid_mask]
    return {
        "valid_interval_count": int(valid.size),
        "customers_represented": int(
            intervals.loc[valid_mask, "customer_unique_id"].nunique(dropna=True)
        ),
        "negative_interval_count": int(negative.sum()),
        "unparsable_or_missing_interval_count": int(numeric.isna().sum()),
        "mean_days": _native_number(valid.mean()),
        "median_days": _native_number(valid.median()),
        "standard_deviation_days": _native_number(valid.std()),
        "minimum_days": _native_number(valid.min()),
        "maximum_days": _native_number(valid.max()),
        "percentile_25_days": _native_number(valid.quantile(0.25)),
        "percentile_50_days": _native_number(valid.quantile(0.50)),
        "percentile_75_days": _native_number(valid.quantile(0.75)),
        "percentile_90_days": _native_number(valid.quantile(0.90)),
        "percentile_95_days": _native_number(valid.quantile(0.95)),
    }


def prepare_delivered_purchase_events(
    customers: pd.DataFrame, orders: pd.DataFrame
) -> pd.DataFrame:
    """Join delivered orders to persistent identity and parse timestamps on a copy."""
    customer_schema = validate_schema("customers", customers)
    order_schema = validate_schema("orders", orders)
    if not customer_schema.is_valid or not order_schema.is_valid:
        raise InterpurchaseDiagnosticError(
            "Customers and orders must pass their Phase 1A minimum schemas before "
            "interpurchase analysis."
        )
    delivered = orders.loc[
        orders["order_status"].eq("delivered"),
        ["order_id", "customer_id", "order_purchase_timestamp"],
    ].copy()
    mapping = customers[["customer_id", "customer_unique_id"]].copy()
    joined = delivered.merge(mapping, on="customer_id", how="left")
    joined["purchase_timestamp"] = pd.to_datetime(
        joined["order_purchase_timestamp"], errors="coerce", format="mixed"
    )
    return joined


def build_consecutive_intervals(valid_events: pd.DataFrame) -> pd.DataFrame:
    """Create consecutive intervals after chronological per-customer sorting."""
    ordered = valid_events.sort_values(
        ["customer_unique_id", "purchase_timestamp", "order_id"],
        kind="mergesort",
    ).copy()
    grouped = ordered.groupby("customer_unique_id", sort=False)
    ordered["purchase_sequence"] = grouped.cumcount() + 1
    ordered["previous_order_id"] = grouped["order_id"].shift(1)
    ordered["previous_purchase_timestamp"] = grouped["purchase_timestamp"].shift(1)
    ordered["interpurchase_days"] = (
        ordered["purchase_timestamp"] - ordered["previous_purchase_timestamp"]
    ).dt.total_seconds() / 86_400
    return ordered.loc[ordered["previous_purchase_timestamp"].notna()].copy()


def _horizon_coverage(first_intervals: pd.DataFrame) -> dict[str, dict[str, Any]]:
    days = pd.to_numeric(first_intervals["interpurchase_days"], errors="coerce")
    valid = days.loc[days.notna() & (days >= 0)]
    denominator = int(valid.size)
    return {
        f"within_{horizon}_days": {
            "customer_count": int((valid <= horizon).sum()),
            "percentage_of_valid_repeat_customers": (
                float((valid <= horizon).sum() / denominator * 100) if denominator else None
            ),
            "denominator": denominator,
        }
        for horizon in CANDIDATE_HORIZONS
    }


def _interval_buckets(first_intervals: pd.DataFrame) -> list[dict[str, Any]]:
    days = pd.to_numeric(first_intervals["interpurchase_days"], errors="coerce")
    valid = days.loc[days.notna() & (days >= 0)]
    denominator = int(valid.size)
    definitions = (
        ("0_to_30_days", "0 <= days <= 30", valid <= 30),
        ("over_30_to_60_days", "30 < days <= 60", (valid > 30) & (valid <= 60)),
        ("over_60_to_90_days", "60 < days <= 90", (valid > 60) & (valid <= 90)),
        ("over_90_to_120_days", "90 < days <= 120", (valid > 90) & (valid <= 120)),
        ("over_120_to_180_days", "120 < days <= 180", (valid > 120) & (valid <= 180)),
        ("over_180_to_270_days", "180 < days <= 270", (valid > 180) & (valid <= 270)),
        ("over_270_to_365_days", "270 < days <= 365", (valid > 270) & (valid <= 365)),
        ("over_365_days", "days > 365", valid > 365),
    )
    return [
        {
            "bucket": name,
            "boundary": boundary,
            "customer_count": int(mask.sum()),
            "percentage_of_valid_repeat_customers": (
                float(mask.sum() / denominator * 100) if denominator else None
            ),
        }
        for name, boundary, mask in definitions
    ]


def calculate_interpurchase_diagnostic(
    customers: pd.DataFrame, orders: pd.DataFrame
) -> InterpurchaseDiagnosticResult:
    """Calculate Phase 1A.1 diagnostics without mutating either source frame."""
    joined = prepare_delivered_purchase_events(customers, orders)

    source_timestamp = joined["order_purchase_timestamp"]
    missing_timestamp = source_timestamp.isna()
    unparsable_timestamp = source_timestamp.notna() & joined["purchase_timestamp"].isna()

    valid_events = joined.loc[
        joined["customer_unique_id"].notna() & joined["purchase_timestamp"].notna(),
        ["order_id", "customer_id", "customer_unique_id", "purchase_timestamp"],
    ].copy()
    intervals = build_consecutive_intervals(valid_events)
    first_intervals = intervals.loc[intervals["purchase_sequence"].eq(2)].copy()

    delivered_identity_counts = joined.dropna(subset=["customer_unique_id"]).groupby(
        "customer_unique_id"
    ).size()
    valid_event_counts = valid_events.groupby("customer_unique_id").size()
    delivered_identities = int(delivered_identity_counts.size)
    interval_customers = int((valid_event_counts >= 2).sum())
    identities_with_no_valid_timestamp = int(
        (~delivered_identity_counts.index.isin(valid_event_counts.index)).sum()
    )
    exactly_one_valid = int((valid_event_counts == 1).sum())
    repeat_rows_lost_to_timestamp = int(
        ((delivered_identity_counts >= 2) & (valid_event_counts.reindex(delivered_identity_counts.index, fill_value=0) < 2)).sum()
    )

    valid_purchase_timestamps = valid_events["purchase_timestamp"]
    earliest = valid_purchase_timestamps.min()
    latest = valid_purchase_timestamps.max()
    monthly = (
        valid_events.assign(
            calendar_month=valid_events["purchase_timestamp"].dt.to_period("M").astype(str)
        )["calendar_month"]
        .value_counts()
        .sort_index()
    )

    duplicate_mask = valid_events.duplicated(
        subset=["customer_unique_id", "purchase_timestamp"], keep=False
    )
    duplicate_rows = valid_events.loc[
        duplicate_mask, ["customer_unique_id", "purchase_timestamp"]
    ]
    duplicate_combinations = duplicate_rows.drop_duplicates()
    negative_count = int((intervals["interpurchase_days"] < 0).sum())
    zero_count = int((intervals["interpurchase_days"] == 0).sum())

    first_summary = summarize_interval_distribution(first_intervals)
    consecutive_summary = summarize_interval_distribution(intervals)
    return InterpurchaseDiagnosticResult(
        analysis_population={
            "delivered_order_count": len(joined),
            "delivered_rows_after_customer_join": len(joined),
            "delivered_orders_with_mapped_customer_unique_id": int(
                joined["customer_unique_id"].notna().sum()
            ),
            "unique_customer_unique_ids_among_delivered_orders": delivered_identities,
            "valid_delivered_purchase_event_count": len(valid_events),
            "customers_with_at_least_two_valid_delivered_purchases": interval_customers,
        },
        temporal_coverage={
            "earliest_delivered_purchase_timestamp": (
                earliest.isoformat() if pd.notna(earliest) else None
            ),
            "latest_delivered_purchase_timestamp": latest.isoformat() if pd.notna(latest) else None,
            "observation_span_days": (
                float((latest - earliest).total_seconds() / 86_400)
                if pd.notna(earliest) and pd.notna(latest)
                else None
            ),
            "delivered_purchases_by_calendar_month": [
                {"calendar_month": month, "delivered_purchase_count": int(count)}
                for month, count in monthly.items()
            ],
        },
        first_to_second_intervals=first_summary,
        all_consecutive_intervals=consecutive_summary,
        candidate_horizon_coverage=_horizon_coverage(first_intervals),
        interval_buckets=_interval_buckets(first_intervals),
        data_quality={
            "missing_purchase_timestamp_count_among_delivered_orders": int(
                missing_timestamp.sum()
            ),
            "unparsable_purchase_timestamp_count_among_delivered_orders": int(
                unparsable_timestamp.sum()
            ),
            "delivered_orders_without_mapped_customer_unique_id": int(
                joined["customer_unique_id"].isna().sum()
            ),
            "zero_day_consecutive_interval_count": zero_count,
            "negative_consecutive_interval_count": negative_count,
            "duplicate_customer_timestamp_combination_count": len(duplicate_combinations),
            "orders_in_duplicate_customer_timestamp_combinations": len(duplicate_rows),
            "customers_with_duplicate_purchase_timestamps": int(
                duplicate_rows["customer_unique_id"].nunique()
            ),
            "customers_excluded_from_interval_analysis_total": (
                delivered_identities - interval_customers
            ),
            "customers_excluded_no_valid_purchase_timestamp": identities_with_no_valid_timestamp,
            "customers_excluded_exactly_one_valid_purchase": exactly_one_valid,
            "customers_with_multiple_delivered_rows_but_fewer_than_two_valid_timestamps": repeat_rows_lost_to_timestamp,
        },
        methodological_notes=(
            "Intervals use order_purchase_timestamp and persistent customer_unique_id.",
            "Only consecutive delivered purchases are compared; all-pairs combinations are not used.",
            "No long intervals are removed or classified as outliers.",
            "Candidate thresholds are descriptive and do not select a final horizon.",
            "A future outcome horizon requires observation-window eligibility to address right censoring.",
        ),
    )


def run_interpurchase_diagnostic(data_dir: str | Path) -> InterpurchaseDiagnosticResult:
    """Load required raw tables and calculate the interpurchase diagnostic."""
    directory = Path(data_dir)
    customers = load_olist_table(directory, OLIST_FILES["customers"])
    orders = load_olist_table(directory, OLIST_FILES["orders"])
    return calculate_interpurchase_diagnostic(customers, orders)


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


def render_interpurchase_report(result: InterpurchaseDiagnosticResult) -> str:
    """Render the structured diagnostic as researcher-readable Markdown."""
    lines = [
        "# Olist Interpurchase-Interval Diagnostic",
        "",
        "This diagnostic describes repeat-purchase timing observed in the Brazilian Olist proxy dataset. It is used to inform methodological design choices and does not establish Malaysian repeat-purchase timing or behavioural parameters.",
        "",
        "**No final repeat-purchase horizon is selected in Phase 1A.1.**",
        "",
        "## 1. Purpose and evidence boundary",
        "",
        "The diagnostic describes elapsed time between delivered purchase events for repeat customers. Olist is used only for proxy methodological demonstration, not Malaysian prediction, validation, causal inference, or coefficient estimation.",
        "",
        "## 2. Analysis population",
        "",
    ]
    lines += _table(
        ["Metric", "Value"],
        [[key, value] for key, value in result.analysis_population.items()],
    )
    lines += [
        "",
        "Persistent identity is `customer_unique_id`, joined from orders through `customer_id`. Purchase events are ordered by `order_purchase_timestamp`; delivery dates are not used as purchase-event timestamps.",
        "",
        "## 3. Temporal coverage",
        "",
    ]
    lines += _table(
        ["Metric", "Value"],
        [
            [key, value]
            for key, value in result.temporal_coverage.items()
            if key != "delivered_purchases_by_calendar_month"
        ],
    )
    lines += ["", "### Delivered purchases by calendar month", ""]
    lines += _table(
        ["Calendar month", "Delivered purchases"],
        [
            [row["calendar_month"], row["delivered_purchase_count"]]
            for row in result.temporal_coverage["delivered_purchases_by_calendar_month"]
        ],
    )
    lines += ["", "## 4. First-to-second interval statistics", ""]
    lines += _table(
        ["Statistic", "Value"],
        [[key, value] for key, value in result.first_to_second_intervals.items()],
    )
    lines += ["", "## 5. All consecutive interval statistics", ""]
    lines += _table(
        ["Statistic", "Value"],
        [[key, value] for key, value in result.all_consecutive_intervals.items()],
    )
    lines += [
        "",
        "For customers with three or more delivered purchases, every chronologically consecutive interval is included. Non-consecutive all-pairs intervals are not calculated.",
        "",
        "## 6. Candidate horizon cumulative coverage",
        "",
    ]
    lines += _table(
        ["Candidate threshold", "Customer count", "Percentage", "Denominator"],
        [
            [name, values["customer_count"], values["percentage_of_valid_repeat_customers"], values["denominator"]]
            for name, values in result.candidate_horizon_coverage.items()
        ],
    )
    lines += [
        "",
        "Coverage is cumulative and descriptive. It does not identify a correct outcome horizon.",
        "",
        "## 7. Mutually exclusive interval buckets",
        "",
    ]
    lines += _table(
        ["Bucket", "Exact boundary", "Customer count", "Percentage"],
        [
            [row["bucket"], row["boundary"], row["customer_count"], row["percentage_of_valid_repeat_customers"]]
            for row in result.interval_buckets
        ],
    )
    lines += ["", "## 8. Data-quality diagnostics", ""]
    lines += _table(
        ["Metric", "Value"],
        [[key, value] for key, value in result.data_quality.items()],
    )
    lines += [
        "",
        "Identical timestamps are retained without adjustment and produce zero-day intervals. Negative intervals, if present in malformed interval input, are reported rather than repaired and are excluded from descriptive coverage distributions.",
        "",
        "## 9. Right-censoring and observation-window warning",
        "",
        "The dataset has a finite observation end. Customers whose index purchase occurs near that end have less opportunity for a subsequent purchase to be observed. A future candidate horizon—for example, 180 days—must require sufficient observable follow-up after the relevant index date. This phase does not calculate a naive non-repeat outcome, apply a censoring correction, define eligibility, or choose a horizon.",
        "",
        "## 10. Methodological notes",
        "",
    ]
    lines.extend(f"- {note}" for note in result.methodological_notes)
    lines += [
        "",
        "No final history window, outcome window, customer eligibility rule, repeat-purchase outcome, RFM design, calibration feature, or simulation behavior is implemented here.",
        "",
    ]
    return "\n".join(lines)


def write_interpurchase_report(
    result: InterpurchaseDiagnosticResult, output_path: str | Path
) -> Path:
    """Write the Markdown diagnostic report to ``output_path``."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_interpurchase_report(result), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    """Execute the real-data diagnostic through ``python -m``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("outputs/reports/olist_interpurchase_audit.md"),
    )
    args = parser.parse_args(argv)
    try:
        result = run_interpurchase_diagnostic(args.data_dir)
        report = write_interpurchase_report(result, args.report)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"Interpurchase diagnostic failed: {exc}\n")
    print(f"Olist interpurchase diagnostic written to: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
