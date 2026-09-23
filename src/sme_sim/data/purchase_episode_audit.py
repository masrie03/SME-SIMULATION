"""Phase 1A.2 audit of near-zero Olist interpurchase intervals."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from collections.abc import Collection
from typing import Any

import numpy as np
import pandas as pd

from sme_sim.data.interpurchase import (
    build_consecutive_intervals,
    prepare_delivered_purchase_events,
)
from sme_sim.data.loader import OLIST_FILES, load_olist_table
from sme_sim.data.schema import validate_schema

SHORT_BUCKETS: tuple[tuple[str, str, float | None, float | None], ...] = (
    ("exactly_zero_seconds", "seconds == 0", 0.0, 0.0),
    ("over_0_to_5_minutes", "0 < seconds <= 300", 0.0, 300.0),
    ("over_5_to_30_minutes", "300 < seconds <= 1,800", 300.0, 1_800.0),
    ("over_30_minutes_to_1_hour", "1,800 < seconds <= 3,600", 1_800.0, 3_600.0),
    ("over_1_to_6_hours", "3,600 < seconds <= 21,600", 3_600.0, 21_600.0),
    ("over_6_to_24_hours", "21,600 < seconds <= 86,400", 21_600.0, 86_400.0),
    ("over_24_hours_to_7_days", "86,400 < seconds <= 604,800", 86_400.0, 604_800.0),
    ("over_7_to_30_days", "604,800 < seconds <= 2,592,000", 604_800.0, 2_592_000.0),
    ("over_30_days", "seconds > 2,592,000", 2_592_000.0, None),
)

CUMULATIVE_THRESHOLDS: tuple[tuple[str, float], ...] = (
    ("within_5_minutes", 300.0),
    ("within_30_minutes", 1_800.0),
    ("within_1_hour", 3_600.0),
    ("within_6_hours", 21_600.0),
    ("within_24_hours", 86_400.0),
    ("within_7_days", 604_800.0),
    ("within_30_days", 2_592_000.0),
)


@dataclass(frozen=True)
class PurchaseEpisodeAuditResult:
    """Structured Phase 1A.2 diagnostic result."""

    analysis_population: dict[str, Any]
    first_to_second_short_intervals: dict[str, Any]
    all_consecutive_short_intervals: dict[str, Any]
    identical_timestamp_groups: dict[str, Any]
    order_level_summary: dict[str, Any]
    near_simultaneous_characteristics: dict[str, Any]
    data_quality: dict[str, Any]
    methodological_notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["methodological_notes"] = list(self.methodological_notes)
        return result


def _native(value: Any) -> int | float | None:
    if pd.isna(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def classify_short_intervals(intervals: pd.DataFrame) -> dict[str, Any]:
    """Classify precise elapsed seconds into exclusive and cumulative bands."""
    if "interpurchase_seconds" not in intervals:
        raise ValueError("Interval data must contain 'interpurchase_seconds'.")
    seconds = pd.to_numeric(intervals["interpurchase_seconds"].copy(), errors="coerce")
    valid = seconds.loc[seconds.notna() & (seconds >= 0)]
    denominator = int(valid.size)
    buckets: list[dict[str, Any]] = []
    for name, boundary, lower, upper in SHORT_BUCKETS:
        if lower == 0.0 and upper == 0.0:
            mask = valid == 0
        elif upper is None:
            mask = valid > float(lower)
        else:
            mask = (valid > float(lower)) & (valid <= upper)
        count = int(mask.sum())
        buckets.append(
            {
                "bucket": name,
                "boundary": boundary,
                "interval_count": count,
                "percentage": float(count / denominator * 100) if denominator else None,
            }
        )
    cumulative = {
        name: {
            "interval_count": int((valid <= threshold).sum()),
            "percentage": (
                float((valid <= threshold).sum() / denominator * 100)
                if denominator
                else None
            ),
            "denominator": denominator,
        }
        for name, threshold in CUMULATIVE_THRESHOLDS
    }
    return {
        "valid_interval_count": denominator,
        "negative_interval_count": int((seconds < 0).sum()),
        "missing_or_unparsable_interval_count": int(seconds.isna().sum()),
        "buckets": buckets,
        "cumulative_coverage": cumulative,
    }


def _value_set(series: pd.Series) -> frozenset[Any]:
    return frozenset(series.dropna().tolist())


def build_order_level_summary(
    order_items: pd.DataFrame,
    products: pd.DataFrame | None = None,
    payments: pd.DataFrame | None = None,
    comparison_order_ids: Collection[str] | None = None,
) -> pd.DataFrame:
    """Construct order totals, plus sets only where pair comparison needs them."""
    schema = validate_schema("order_items", order_items)
    if not schema.is_valid:
        raise ValueError("Order items must pass the Phase 1A minimum schema.")
    items = order_items.copy()
    items["price"] = pd.to_numeric(items["price"], errors="coerce")
    items["freight_value"] = pd.to_numeric(items["freight_value"], errors="coerce")
    grouped_items = items.groupby("order_id", sort=False)
    summary = grouped_items.agg(
        item_count=("order_item_id", "size"),
        distinct_product_count=("product_id", "nunique"),
        distinct_seller_count=("seller_id", "nunique"),
    ).reset_index()
    totals = grouped_items[["price", "freight_value"]].sum(min_count=1).rename(
        columns={"price": "item_price_total", "freight_value": "freight_total"}
    )
    summary = summary.merge(totals, on="order_id", how="left")

    comparison_items = (
        items
        if comparison_order_ids is None
        else items.loc[items["order_id"].isin(comparison_order_ids)]
    )
    comparison_sets = comparison_items.groupby("order_id", sort=False).agg(
        product_ids=("product_id", _value_set),
        seller_ids=("seller_id", _value_set),
    )
    summary = summary.merge(comparison_sets, on="order_id", how="left")

    if products is not None and validate_schema("products", products).is_valid:
        item_categories = comparison_items[["order_id", "product_id"]].merge(
            products[["product_id", "product_category_name"]],
            on="product_id",
            how="left",
        )
        category_sets = (
            item_categories.groupby("order_id")["product_category_name"]
            .agg(_value_set)
            .rename("product_categories")
        )
        summary = summary.merge(category_sets, on="order_id", how="left")
    else:
        summary["product_categories"] = None

    if payments is not None and validate_schema("payments", payments).is_valid:
        comparison_payments = (
            payments
            if comparison_order_ids is None
            else payments.loc[payments["order_id"].isin(comparison_order_ids)]
        )
        payment_sets = (
            comparison_payments.groupby("order_id")["payment_type"]
            .agg(_value_set)
            .rename("payment_types")
        )
        summary = summary.merge(payment_sets, on="order_id", how="left")
    else:
        summary["payment_types"] = None
    return summary


def _numeric_summary(series: pd.Series) -> dict[str, Any]:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    return {
        "valid_count": int(numeric.size),
        "mean": _native(numeric.mean()),
        "median": _native(numeric.median()),
        "minimum": _native(numeric.min()),
        "maximum": _native(numeric.max()),
    }


def _attach_order_characteristics(
    intervals: pd.DataFrame, order_summary: pd.DataFrame
) -> pd.DataFrame:
    fields = [column for column in order_summary.columns if column != "order_id"]
    first = order_summary.rename(
        columns={"order_id": "previous_order_id", **{name: f"first_{name}" for name in fields}}
    )
    second = order_summary.rename(
        columns={"order_id": "order_id", **{name: f"second_{name}" for name in fields}}
    )
    return intervals.merge(first, on="previous_order_id", how="left").merge(
        second, on="order_id", how="left"
    )


def _overlap(pairs: pd.DataFrame, field: str) -> tuple[int, int, float | None]:
    first_name = f"first_{field}"
    second_name = f"second_{field}"
    available = pairs[first_name].map(lambda value: isinstance(value, frozenset) and bool(value)) & pairs[
        second_name
    ].map(lambda value: isinstance(value, frozenset) and bool(value))
    denominator = int(available.sum())
    if not denominator:
        return 0, 0, None
    shared = int(
        pairs.loc[available].apply(
            lambda row: bool(row[first_name].intersection(row[second_name])), axis=1
        ).sum()
    )
    return shared, denominator, float(shared / denominator) if denominator else None


def _pair_characteristics(pairs: pd.DataFrame) -> dict[str, Any]:
    separate_order_count = int((pairs["previous_order_id"] != pairs["order_id"]).sum())
    result: dict[str, Any] = {
        "interval_count": len(pairs),
        "customer_count": int(pairs["customer_unique_id"].nunique()),
        "median_interval_seconds": _native(pairs["interpurchase_seconds"].median()),
        "median_interval_minutes": _native(pairs["interpurchase_minutes"].median()),
        "separate_order_id_count": separate_order_count,
        "proportion_with_separate_order_ids": (
            float(separate_order_count / len(pairs)) if len(pairs) else None
        ),
        "median_first_order_item_count": _native(pairs["first_item_count"].median()),
        "median_second_order_item_count": _native(pairs["second_item_count"].median()),
        "median_first_order_item_price_total": _native(
            pairs["first_item_price_total"].median()
        ),
        "median_second_order_item_price_total": _native(
            pairs["second_item_price_total"].median()
        ),
        "median_absolute_item_price_total_difference": _native(
            (pairs["second_item_price_total"] - pairs["first_item_price_total"])
            .abs()
            .median()
        ),
    }
    for field, label in (
        ("seller_ids", "seller"),
        ("product_ids", "product"),
        ("product_categories", "product_category"),
        ("payment_types", "payment_type"),
    ):
        shared, denominator, proportion = _overlap(pairs, field)
        result[f"shared_{label}_pair_count"] = shared
        result[f"{label}_comparison_denominator"] = denominator
        result[f"proportion_sharing_{label}"] = proportion
    return result


def _identical_timestamp_summary(valid_events: pd.DataFrame) -> dict[str, Any]:
    groups = (
        valid_events.groupby(["customer_unique_id", "purchase_timestamp"])
        .size()
        .rename("order_count")
    )
    repeated = groups.loc[groups >= 2]
    return {
        "affected_customer_count": int(
            repeated.index.get_level_values("customer_unique_id").nunique()
        ),
        "affected_timestamp_group_count": int(repeated.size),
        "orders_in_affected_groups": int(repeated.sum()),
        "group_size_distribution": {
            "2_orders": int((repeated == 2).sum()),
            "3_orders": int((repeated == 3).sum()),
            "4_or_more_orders": int((repeated >= 4).sum()),
        },
        "maximum_orders_sharing_customer_timestamp": (
            int(repeated.max()) if not repeated.empty else 0
        ),
    }


def calculate_purchase_episode_audit(
    customers: pd.DataFrame,
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    products: pd.DataFrame | None = None,
    payments: pd.DataFrame | None = None,
) -> PurchaseEpisodeAuditResult:
    """Calculate the Phase 1A.2 diagnostic without modifying source frames."""
    joined = prepare_delivered_purchase_events(customers, orders)
    del customers, orders
    valid_events = joined.loc[
        joined["customer_unique_id"].notna() & joined["purchase_timestamp"].notna(),
        ["order_id", "customer_id", "customer_unique_id", "purchase_timestamp"],
    ].copy()
    intervals = build_consecutive_intervals(valid_events)
    intervals["interpurchase_seconds"] = (
        intervals["purchase_timestamp"] - intervals["previous_purchase_timestamp"]
    ).dt.total_seconds()
    intervals["interpurchase_minutes"] = intervals["interpurchase_seconds"] / 60
    first_intervals = intervals.loc[intervals["purchase_sequence"].eq(2)].copy()

    comparison_order_ids = set(intervals["order_id"]).union(
        intervals["previous_order_id"].dropna()
    )
    product_category_data_available = products is not None
    payment_type_data_available = payments is not None
    order_summary = build_order_level_summary(
        order_items,
        products,
        payments,
        comparison_order_ids=comparison_order_ids,
    )
    del order_items, products, payments
    enriched_all = _attach_order_characteristics(intervals, order_summary)
    enriched_first = enriched_all.loc[enriched_all["purchase_sequence"].eq(2)].copy()

    all_thresholds: dict[str, Any] = {}
    for name, threshold in (
        ("within_5_minutes", 300.0),
        ("within_30_minutes", 1_800.0),
        ("within_1_hour", 3_600.0),
        ("within_24_hours", 86_400.0),
    ):
        subset = enriched_all.loc[
            enriched_all["interpurchase_seconds"].between(0, threshold, inclusive="both")
        ]
        all_thresholds[name] = _pair_characteristics(subset)

    first_categories: dict[str, Any] = {}
    category_masks = {
        "within_5_minutes": enriched_first["interpurchase_seconds"].between(
            0, 300, inclusive="both"
        ),
        "over_5_minutes_to_1_hour": (
            (enriched_first["interpurchase_seconds"] > 300)
            & (enriched_first["interpurchase_seconds"] <= 3_600)
        ),
        "over_1_to_24_hours": (
            (enriched_first["interpurchase_seconds"] > 3_600)
            & (enriched_first["interpurchase_seconds"] <= 86_400)
        ),
        "over_24_hours_to_30_days": (
            (enriched_first["interpurchase_seconds"] > 86_400)
            & (enriched_first["interpurchase_seconds"] <= 2_592_000)
        ),
        "over_30_days": enriched_first["interpurchase_seconds"] > 2_592_000,
    }
    for name, mask in category_masks.items():
        first_categories[name] = _pair_characteristics(enriched_first.loc[mask])

    order_metrics = {
        column: _numeric_summary(order_summary[column])
        for column in (
            "item_count",
            "distinct_product_count",
            "distinct_seller_count",
            "item_price_total",
            "freight_total",
        )
    }
    raw_timestamp = joined["order_purchase_timestamp"]
    duplicate_customer_order = joined.duplicated(
        subset=["customer_unique_id", "order_id"]
    ).sum()
    identical = _identical_timestamp_summary(valid_events)
    return PurchaseEpisodeAuditResult(
        analysis_population={
            "delivered_order_count": int(len(joined)),
            "valid_delivered_purchase_event_count": int(len(valid_events)),
            "repeat_customer_count": int(first_intervals["customer_unique_id"].nunique()),
            "first_to_second_interval_count": int(len(first_intervals)),
            "all_consecutive_interval_count": int(len(intervals)),
        },
        first_to_second_short_intervals=classify_short_intervals(first_intervals),
        all_consecutive_short_intervals=classify_short_intervals(intervals),
        identical_timestamp_groups=identical,
        order_level_summary={
            "orders_with_item_records": int(len(order_summary)),
            "product_category_data_available": product_category_data_available,
            "payment_type_data_available": payment_type_data_available,
            "metrics": order_metrics,
        },
        near_simultaneous_characteristics={
            "all_consecutive_cumulative_thresholds": all_thresholds,
            "first_to_second_categories": first_categories,
        },
        data_quality={
            "missing_order_purchase_timestamp_count": int(raw_timestamp.isna().sum()),
            "unparsable_order_purchase_timestamp_count": int(
                (raw_timestamp.notna() & joined["purchase_timestamp"].isna()).sum()
            ),
            "duplicate_order_id_count": int(joined["order_id"].duplicated().sum()),
            "duplicate_customer_order_combination_count": int(duplicate_customer_order),
            "delivered_orders_without_customer_unique_id": int(
                joined["customer_unique_id"].isna().sum()
            ),
            "negative_consecutive_interval_count": int(
                (intervals["interpurchase_seconds"] < 0).sum()
            ),
            "exact_zero_consecutive_interval_count": int(
                (intervals["interpurchase_seconds"] == 0).sum()
            ),
            "identical_timestamp_group_count": identical[
                "affected_timestamp_group_count"
            ],
        },
        methodological_notes=(
            "No orders or timestamps were changed, merged, or collapsed.",
            "Transaction comparisons are descriptive and do not establish why orders occurred.",
            "Product-category and payment-type comparisons are included only when source tables are available.",
            "No purchase-episode threshold or repeat-purchase outcome is selected.",
        ),
    )


def run_purchase_episode_audit(data_dir: str | Path) -> PurchaseEpisodeAuditResult:
    """Load real Olist tables and calculate the Phase 1A.2 diagnostic."""
    directory = Path(data_dir)
    products_path = directory / OLIST_FILES["products"]
    payments_path = directory / OLIST_FILES["payments"]
    return calculate_purchase_episode_audit(
        load_olist_table(directory, OLIST_FILES["customers"]),
        load_olist_table(directory, OLIST_FILES["orders"]),
        load_olist_table(directory, OLIST_FILES["order_items"]),
        load_olist_table(directory, OLIST_FILES["products"])
        if products_path.is_file()
        else None,
        load_olist_table(directory, OLIST_FILES["payments"])
        if payments_path.is_file()
        else None,
    )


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


def _interval_section(title: str, section: dict[str, Any]) -> list[str]:
    lines = [title, "", f"Valid interval denominator: {_format(section['valid_interval_count'])}.", ""]
    lines += _table(
        ["Bucket", "Boundary", "Count", "Percentage"],
        [[row["bucket"], row["boundary"], row["interval_count"], row["percentage"]] for row in section["buckets"]],
    )
    lines += ["", "### Cumulative coverage", ""]
    lines += _table(
        ["Threshold", "Count", "Percentage", "Denominator"],
        [[name, values["interval_count"], values["percentage"], values["denominator"]] for name, values in section["cumulative_coverage"].items()],
    )
    return lines


def render_purchase_episode_report(result: PurchaseEpisodeAuditResult) -> str:
    """Render the structured result as a human-readable Markdown report."""
    lines = [
        "# Olist Near-Zero Interpurchase / Purchase-Episode Diagnostic",
        "",
        "This diagnostic describes Brazilian Olist proxy data and does not establish Malaysian repeat-purchase behaviour.",
        "",
        "## 1. Purpose and evidence boundary",
        "",
        "This Phase 1A.2 audit describes same-time and near-simultaneous delivered orders without deciding whether they represent one purchase episode or separate behavioural events.",
        "",
        "## 2. Analysis population",
        "",
    ]
    lines += _table(["Metric", "Value"], [[key, value] for key, value in result.analysis_population.items()])
    lines += ["", "Persistent identity is `customer_unique_id`; event time is the precise `order_purchase_timestamp`.", ""]
    lines += _interval_section("## 3. First-to-second short-interval distribution", result.first_to_second_short_intervals)
    lines += [""] + _interval_section("## 4. All-consecutive short-interval distribution", result.all_consecutive_short_intervals)
    identical = result.identical_timestamp_groups
    lines += ["", "## 5. Identical-timestamp groups", ""]
    lines += _table(
        ["Metric", "Value"],
        [[key, value] for key, value in identical.items() if key != "group_size_distribution"],
    )
    lines += ["", "### Group-size distribution", ""]
    lines += _table(["Group size", "Timestamp groups"], [[key, value] for key, value in identical["group_size_distribution"].items()])
    lines += ["", "## 6. Near-simultaneous transaction characteristics", ""]
    for heading, sections in (
        ("All consecutive intervals: cumulative thresholds", result.near_simultaneous_characteristics["all_consecutive_cumulative_thresholds"]),
        ("First-to-second intervals: exclusive comparison categories", result.near_simultaneous_characteristics["first_to_second_categories"]),
    ):
        lines += [f"### {heading}", ""]
        rows = []
        for name, values in sections.items():
            rows.append([
                name,
                values["interval_count"],
                values["median_interval_minutes"],
                values["median_first_order_item_count"],
                values["median_second_order_item_count"],
                values["median_first_order_item_price_total"],
                values["median_second_order_item_price_total"],
                values["median_absolute_item_price_total_difference"],
                values["proportion_with_separate_order_ids"],
                values["proportion_sharing_seller"],
                values["proportion_sharing_product"],
                values["proportion_sharing_product_category"],
                values["proportion_sharing_payment_type"],
            ])
        lines += _table(
            ["Category", "Intervals", "Median minutes", "Median first items", "Median second items", "Median first price", "Median second price", "Median absolute price difference", "Separate order IDs", "Share seller", "Share product", "Share category", "Share payment type"],
            rows,
        )
        lines.append("")
    lines += [
        "Comparisons describe separate order records, item totals, and overlap in available seller, product, category, and payment-type fields. They do not identify the reason for near-simultaneous ordering.",
        "",
        "## 7. Order-level audit summary",
        "",
    ]
    lines += _table(
        ["Metric", "Value"],
        [[key, value] for key, value in result.order_level_summary.items() if key != "metrics"],
    )
    for metric, values in result.order_level_summary["metrics"].items():
        lines += ["", f"### {metric}", ""]
        lines += _table(["Statistic", "Value"], [[key, value] for key, value in values.items()])
    lines += ["", "## 8. Data-quality diagnostics", ""]
    lines += _table(["Metric", "Value"], [[key, value] for key, value in result.data_quality.items()])
    lines += [
        "",
        "## 9. Interpretation boundary",
        "",
        "**Near-simultaneous orders are not automatically classified as duplicate transactions or separate retention events in Phase 1A.2.**",
        "",
        "**This diagnostic does not select a purchase-episode threshold. Any later rule for collapsing or separating near-simultaneous orders must be justified as a methodological decision and tested for sensitivity.**",
        "",
        "No timestamps were altered and no orders were collapsed.",
        "",
        "## 10. Methodological implications to be decided later",
        "",
    ]
    lines.extend(f"- {note}" for note in result.methodological_notes)
    lines += ["", "Phase 1B outcome, temporal-window, eligibility, and censoring decisions remain unimplemented.", ""]
    return "\n".join(lines)


def write_purchase_episode_report(
    result: PurchaseEpisodeAuditResult, output_path: str | Path
) -> Path:
    """Write the Markdown report without modifying source data."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_purchase_episode_report(result), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("outputs/reports/olist_near_zero_interval_audit.md"),
    )
    args = parser.parse_args(argv)
    try:
        result = run_purchase_episode_audit(args.data_dir)
        report = write_purchase_episode_report(result, args.report)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"Near-zero interval audit failed: {exc}\n")
    print(f"Olist near-zero interval audit written to: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
