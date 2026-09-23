"""Phase 1A.3 sensitivity diagnostic for alternative purchase-episode rules."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sme_sim.data.interpurchase import (
    prepare_delivered_purchase_events,
    summarize_interval_distribution,
)
from sme_sim.data.loader import OLIST_FILES, load_olist_table
from sme_sim.data.schema import validate_schema

SPECIFICATIONS: tuple[tuple[str, str, float | None], ...] = (
    ("no_grouping", "No grouping", None),
    ("5_minutes", "5-minute episode", 300.0),
    ("1_hour", "1-hour episode", 3_600.0),
    ("24_hours", "24-hour episode", 86_400.0),
)
HORIZONS: tuple[int, ...] = (30, 60, 90, 120, 180, 270, 365)


@dataclass(frozen=True)
class PurchaseEpisodeSensitivityResult:
    """Structured output for all four episode specifications."""

    specifications: dict[str, dict[str, Any]]
    comparison: list[dict[str, Any]]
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


def _aggregate_episode_items(
    assignments: pd.DataFrame, order_items: pd.DataFrame
) -> pd.DataFrame:
    """Aggregate observed item rows by diagnostic episode."""
    item_columns = [
        "order_id",
        "order_item_id",
        "product_id",
        "seller_id",
        "price",
        "freight_value",
    ]
    items = order_items[item_columns].copy()
    items["price"] = pd.to_numeric(items["price"], errors="coerce")
    items["freight_value"] = pd.to_numeric(items["freight_value"], errors="coerce")
    episode_items = items.merge(
        assignments[["order_id", "customer_unique_id", "episode_index"]],
        on="order_id",
        how="inner",
    )
    keys = ["customer_unique_id", "episode_index"]
    grouped = episode_items.groupby(keys, sort=False)
    counts = grouped.agg(
        item_count=("order_item_id", "size"),
        distinct_product_count=("product_id", "nunique"),
        distinct_seller_count=("seller_id", "nunique"),
    )
    totals = grouped[["price", "freight_value"]].sum(min_count=1).rename(
        columns={"price": "item_price_total", "freight_value": "freight_total"}
    )
    return counts.join(totals).reset_index()


def build_purchase_episodes(
    valid_events: pd.DataFrame,
    order_items: pd.DataFrame,
    threshold_seconds: float | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build episodes with sequential chain grouping using exact timestamps.

    With a threshold, an event stays in the current episode when its elapsed
    time from the immediately previous customer event is at most the threshold.
    It is never compared only with the first event in that episode.
    """
    required = {"order_id", "customer_unique_id", "purchase_timestamp"}
    missing = required.difference(valid_events.columns)
    if missing:
        raise ValueError("Valid events missing columns: " + ", ".join(sorted(missing)))
    ordered = valid_events.sort_values(
        ["customer_unique_id", "purchase_timestamp", "order_id"], kind="mergesort"
    ).copy()
    grouped_customer = ordered.groupby("customer_unique_id", sort=False)
    ordered["previous_purchase_timestamp"] = grouped_customer[
        "purchase_timestamp"
    ].shift(1)
    ordered["gap_seconds"] = (
        ordered["purchase_timestamp"] - ordered["previous_purchase_timestamp"]
    ).dt.total_seconds()
    if threshold_seconds is None:
        new_episode = pd.Series(True, index=ordered.index)
    else:
        new_episode = ordered["gap_seconds"].isna() | (
            ordered["gap_seconds"] > threshold_seconds
        )
    ordered["episode_index"] = (
        new_episode.groupby(ordered["customer_unique_id"], sort=False).cumsum().astype(int)
    )

    keys = ["customer_unique_id", "episode_index"]
    episodes = (
        ordered.groupby(keys, sort=False)
        .agg(
            episode_start_timestamp=("purchase_timestamp", "min"),
            episode_end_timestamp=("purchase_timestamp", "max"),
            episode_order_count=("order_id", "size"),
            order_ids=("order_id", tuple),
        )
        .reset_index()
    )
    item_summary = _aggregate_episode_items(ordered, order_items)
    episodes = episodes.merge(item_summary, on=keys, how="left")
    for column in ("item_count", "distinct_product_count", "distinct_seller_count"):
        episodes[column] = episodes[column].fillna(0).astype(int)
    return episodes, ordered


def _episode_intervals(episodes: pd.DataFrame) -> pd.DataFrame:
    ordered = episodes.sort_values(
        ["customer_unique_id", "episode_index"], kind="mergesort"
    ).copy()
    grouped = ordered.groupby("customer_unique_id", sort=False)
    ordered["episode_sequence"] = grouped.cumcount() + 1
    ordered["previous_episode_start_timestamp"] = grouped[
        "episode_start_timestamp"
    ].shift(1)
    ordered["interpurchase_days"] = (
        ordered["episode_start_timestamp"]
        - ordered["previous_episode_start_timestamp"]
    ).dt.total_seconds() / 86_400
    return ordered.loc[ordered["previous_episode_start_timestamp"].notna()].copy()


def _horizon_coverage(first_intervals: pd.DataFrame) -> dict[str, dict[str, Any]]:
    days = pd.to_numeric(first_intervals["interpurchase_days"], errors="coerce")
    valid = days.loc[days.notna() & (days >= 0)]
    denominator = int(valid.size)
    return {
        f"within_{horizon}_days": {
            "customer_count": int((valid <= horizon).sum()),
            "percentage": (
                float((valid <= horizon).sum() / denominator * 100)
                if denominator
                else None
            ),
            "denominator": denominator,
        }
        for horizon in HORIZONS
    }


def _episode_sizes(episodes: pd.DataFrame) -> dict[str, Any]:
    sizes = episodes["episode_order_count"]
    multi = int((sizes > 1).sum())
    return {
        "distribution": {
            "1_order": int((sizes == 1).sum()),
            "2_orders": int((sizes == 2).sum()),
            "3_orders": int((sizes == 3).sum()),
            "4_or_more_orders": int((sizes >= 4).sum()),
        },
        "maximum_orders_in_one_episode": int(sizes.max()) if len(sizes) else 0,
        "multi_order_episode_count": multi,
        "percentage_episodes_with_multiple_orders": (
            float(multi / len(sizes) * 100) if len(sizes) else None
        ),
    }


def _specification_summary(
    label: str, threshold_seconds: float | None, episodes: pd.DataFrame
) -> tuple[dict[str, Any], pd.Series, pd.Series]:
    episode_counts = episodes.groupby("customer_unique_id").size()
    intervals = _episode_intervals(episodes)
    first = intervals.loc[intervals["episode_sequence"].eq(2)].copy()
    earliest = episodes["episode_start_timestamp"].min()
    latest = episodes["episode_start_timestamp"].max()
    first_by_customer = first.set_index("customer_unique_id")["interpurchase_days"]
    summary = {
        "definition": {
            "label": label,
            "threshold_seconds": threshold_seconds,
            "chain_grouping": threshold_seconds is not None,
        },
        "episode_population": {
            "total_delivered_orders": int(episodes["episode_order_count"].sum()),
            "total_purchase_episodes": int(len(episodes)),
            "unique_customers": int(episode_counts.size),
        },
        "repeat_population": {
            "customers_with_exactly_1_episode": int((episode_counts == 1).sum()),
            "customers_with_2_or_more_episodes": int((episode_counts >= 2).sum()),
            "customers_with_3_or_more_episodes": int((episode_counts >= 3).sum()),
            "maximum_episodes_for_one_customer": int(episode_counts.max()),
            "mean_episodes_per_customer": float(episode_counts.mean()),
            "median_episodes_per_customer": float(episode_counts.median()),
            "percentage_customers_with_2_or_more_episodes": float(
                (episode_counts >= 2).mean() * 100
            ),
        },
        "first_to_second": summarize_interval_distribution(first),
        "all_consecutive": summarize_interval_distribution(intervals),
        "horizon_coverage": _horizon_coverage(first),
        "episode_sizes": _episode_sizes(episodes),
        "grouping_effects": {},
        "temporal_coverage": {
            "earliest_episode_start": earliest.isoformat() if pd.notna(earliest) else None,
            "latest_episode_start": latest.isoformat() if pd.notna(latest) else None,
            "observed_span_days": (
                float((latest - earliest).total_seconds() / 86_400)
                if pd.notna(earliest) and pd.notna(latest)
                else None
            ),
        },
        "data_quality": {
            "negative_episode_interval_count": int(
                (intervals["interpurchase_days"] < 0).sum()
            ),
            "zero_episode_interval_count": int(
                (intervals["interpurchase_days"] == 0).sum()
            ),
            "unexpected_episode_ordering_problem_count": int(
                (intervals["episode_start_timestamp"] < intervals["previous_episode_start_timestamp"]).sum()
            ),
        },
    }
    return summary, episode_counts, first_by_customer


def calculate_purchase_episode_sensitivity(
    customers: pd.DataFrame, orders: pd.DataFrame, order_items: pd.DataFrame
) -> PurchaseEpisodeSensitivityResult:
    """Evaluate the four predefined specifications without selecting one."""
    if not validate_schema("order_items", order_items).is_valid:
        raise ValueError("Order items must pass the Phase 1A minimum schema.")
    joined = prepare_delivered_purchase_events(customers, orders)
    del customers, orders
    raw_timestamp = joined["order_purchase_timestamp"]
    valid_events = joined.loc[
        joined["customer_unique_id"].notna() & joined["purchase_timestamp"].notna(),
        ["order_id", "customer_id", "customer_unique_id", "purchase_timestamp"],
    ].copy()

    specifications: dict[str, dict[str, Any]] = {}
    episode_counts_by_spec: dict[str, pd.Series] = {}
    first_by_spec: dict[str, pd.Series] = {}
    for key, label, threshold in SPECIFICATIONS:
        episodes, _ = build_purchase_episodes(valid_events, order_items, threshold)
        summary, episode_counts, first_by_customer = _specification_summary(
            label, threshold, episodes
        )
        specifications[key] = summary
        episode_counts_by_spec[key] = episode_counts
        first_by_spec[key] = first_by_customer

    no_counts = episode_counts_by_spec["no_grouping"]
    no_first = first_by_spec["no_grouping"]
    for key, _, threshold in SPECIFICATIONS:
        summary = specifications[key]
        sizes = summary["episode_sizes"]
        if threshold is None:
            summary["grouping_effects"] = {
                "orders_absorbed_beyond_first_in_multi_order_episodes": 0,
                "orders_contained_in_multi_order_episodes": 0,
                "multi_order_episode_count": 0,
                "customers_changing_from_2plus_orders_to_1_episode": 0,
                "customers_whose_first_to_second_interval_changes": 0,
                "comparable_customer_count": int(no_first.size),
                "median_first_to_second_change_days": 0.0,
                "maximum_absolute_first_to_second_change_days": 0.0,
            }
            continue
        spec_counts = episode_counts_by_spec[key].reindex(no_counts.index, fill_value=0)
        changed_status = int(((no_counts >= 2) & (spec_counts == 1)).sum())
        comparison = pd.concat(
            [no_first.rename("no_grouping"), first_by_spec[key].rename("grouped")],
            axis=1,
            join="inner",
        ).dropna()
        changes = comparison["grouped"] - comparison["no_grouping"]
        changed_intervals = int((changes != 0).sum())
        total_episodes = summary["episode_population"]["total_purchase_episodes"]
        total_orders = summary["episode_population"]["total_delivered_orders"]
        multi_episodes = sizes["multi_order_episode_count"]
        distribution = sizes["distribution"]
        orders_in_multi = total_orders - distribution["1_order"]
        summary["grouping_effects"] = {
            "orders_absorbed_beyond_first_in_multi_order_episodes": total_orders
            - total_episodes,
            "orders_contained_in_multi_order_episodes": orders_in_multi,
            "multi_order_episode_count": multi_episodes,
            "customers_changing_from_2plus_orders_to_1_episode": changed_status,
            "customers_whose_first_to_second_interval_changes": changed_intervals,
            "comparable_customer_count": int(len(comparison)),
            "median_first_to_second_change_days": _native(changes.median()),
            "maximum_absolute_first_to_second_change_days": _native(changes.abs().max()),
        }

    comparison_rows: list[dict[str, Any]] = []
    for key, label, _ in SPECIFICATIONS:
        spec = specifications[key]
        first = spec["first_to_second"]
        row: dict[str, Any] = {
            "specification": label,
            "total_episodes": spec["episode_population"]["total_purchase_episodes"],
            "customers_with_2_or_more_episodes": spec["repeat_population"][
                "customers_with_2_or_more_episodes"
            ],
            "percentage_customers_with_2_or_more_episodes": spec[
                "repeat_population"
            ]["percentage_customers_with_2_or_more_episodes"],
            "median_first_to_second_days": first["median_days"],
            "percentile_25_days": first["percentile_25_days"],
            "percentile_75_days": first["percentile_75_days"],
            "percentile_90_days": first["percentile_90_days"],
            "percentile_95_days": first["percentile_95_days"],
        }
        for horizon in HORIZONS:
            row[f"within_{horizon}_days_percentage"] = spec["horizon_coverage"][
                f"within_{horizon}_days"
            ]["percentage"]
        comparison_rows.append(row)

    return PurchaseEpisodeSensitivityResult(
        specifications=specifications,
        comparison=comparison_rows,
        data_quality={
            "missing_purchase_timestamp_count": int(raw_timestamp.isna().sum()),
            "unparsable_purchase_timestamp_count": int(
                (raw_timestamp.notna() & joined["purchase_timestamp"].isna()).sum()
            ),
            "unmapped_customer_identity_count": int(
                joined["customer_unique_id"].isna().sum()
            ),
            "duplicate_order_id_count": int(joined["order_id"].duplicated().sum()),
            "delivered_orders_without_item_rows": int(
                (~joined["order_id"].isin(order_items["order_id"])).sum()
            ),
        },
        methodological_notes=(
            "Grouped specifications use sequential chain grouping against the immediately previous order.",
            "No purchase-episode threshold is selected in Phase 1A.3.",
            "No final repeat-purchase outcome horizon is selected in Phase 1A.3.",
            "Observed interval coverage among repeat customers is not repeat-purchase probability among all eligible customers.",
            "Phase 1B must define observable-follow-up eligibility to address right censoring.",
        ),
    )


def run_purchase_episode_sensitivity(
    data_dir: str | Path,
) -> PurchaseEpisodeSensitivityResult:
    """Load required Olist tables and run the real-data sensitivity diagnostic."""
    directory = Path(data_dir)
    return calculate_purchase_episode_sensitivity(
        load_olist_table(directory, OLIST_FILES["customers"]),
        load_olist_table(directory, OLIST_FILES["orders"]),
        load_olist_table(directory, OLIST_FILES["order_items"]),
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


def _metric_table(title: str, values: dict[str, Any]) -> list[str]:
    return [title, ""] + _table(
        ["Metric", "Value"], [[key, value] for key, value in values.items()]
    )


def render_purchase_episode_sensitivity_report(
    result: PurchaseEpisodeSensitivityResult,
) -> str:
    """Render the machine-readable result as Markdown."""
    lines = [
        "# Olist Purchase-Episode Sensitivity Diagnostic",
        "",
        "This diagnostic describes the Brazilian Olist proxy dataset and does not establish Malaysian repeat-purchase behaviour.",
        "",
        "**No purchase-episode threshold is selected in Phase 1A.3.**",
        "",
        "**No final repeat-purchase outcome horizon is selected in Phase 1A.3.**",
        "",
        "## 1. Purpose and evidence boundary",
        "",
        "The analysis tests how observed repeat-customer timing changes under four alternative diagnostic episode definitions. It does not select or validate any definition.",
        "",
        "## 2. Episode grouping definitions",
        "",
        "- **No grouping:** every delivered order remains a separate event.",
        "- **5 minutes, 1 hour, and 24 hours:** an order remains in the current episode when its exact timestamp is within the threshold of the immediately previous order for that customer.",
        "- Grouping is sequential and chained. For example, 10:00, 10:04, and 10:08 form one 5-minute episode.",
        "",
        "## 3. Analysis population",
        "",
    ]
    first_spec = result.specifications["no_grouping"]
    lines += _table(
        ["Metric", "Value"],
        [[key, value] for key, value in first_spec["episode_population"].items()],
    )
    lines += ["", "## 4. Repeat-customer population by specification", ""]
    lines += _table(
        ["Specification", "Episodes", "Customers", "Exactly 1", "2+", "3+", "Max", "Mean", "Median", "% 2+"],
        [
            [
                spec["definition"]["label"],
                spec["episode_population"]["total_purchase_episodes"],
                spec["episode_population"]["unique_customers"],
                spec["repeat_population"]["customers_with_exactly_1_episode"],
                spec["repeat_population"]["customers_with_2_or_more_episodes"],
                spec["repeat_population"]["customers_with_3_or_more_episodes"],
                spec["repeat_population"]["maximum_episodes_for_one_customer"],
                spec["repeat_population"]["mean_episodes_per_customer"],
                spec["repeat_population"]["median_episodes_per_customer"],
                spec["repeat_population"]["percentage_customers_with_2_or_more_episodes"],
            ]
            for spec in result.specifications.values()
        ],
    )
    for number, key_name, title in (
        (5, "first_to_second", "First-to-second episode intervals"),
        (6, "all_consecutive", "All-consecutive episode intervals"),
    ):
        lines += ["", f"## {number}. {title}", ""]
        for spec in result.specifications.values():
            lines += _metric_table(
                f"### {spec['definition']['label']}", spec[key_name]
            ) + [""]
    lines += ["## 7. Candidate horizon coverage", ""]
    for spec in result.specifications.values():
        lines += [f"### {spec['definition']['label']}", ""]
        lines += _table(
            ["Threshold", "Count", "Percentage", "Denominator"],
            [[name, values["customer_count"], values["percentage"], values["denominator"]] for name, values in spec["horizon_coverage"].items()],
        ) + [""]
    lines += ["## 8. Side-by-side sensitivity comparison", ""]
    comparison_headers = [
        "Specification", "Episodes", "Customers 2+", "% 2+", "Median", "P25", "P75", "P90", "P95",
        "<=30d %", "<=60d %", "<=90d %", "<=120d %", "<=180d %", "<=270d %", "<=365d %",
    ]
    lines += _table(
        comparison_headers,
        [[row["specification"], row["total_episodes"], row["customers_with_2_or_more_episodes"], row["percentage_customers_with_2_or_more_episodes"], row["median_first_to_second_days"], row["percentile_25_days"], row["percentile_75_days"], row["percentile_90_days"], row["percentile_95_days"], *[row[f"within_{horizon}_days_percentage"] for horizon in HORIZONS]] for row in result.comparison],
    )
    lines += ["", "## 9. Effect of episode grouping", ""]
    for spec in result.specifications.values():
        lines += _metric_table(
            f"### {spec['definition']['label']}", spec["grouping_effects"]
        ) + [""]
    lines += ["## 10. Episode-size distributions", ""]
    for key, spec in result.specifications.items():
        if key == "no_grouping":
            continue
        sizes = spec["episode_sizes"]
        lines += [f"### {spec['definition']['label']}", ""]
        lines += _table(
            ["Episode size", "Count"],
            [[name, value] for name, value in sizes["distribution"].items()],
        )
        lines += ["", f"Maximum orders in one episode: {_format(sizes['maximum_orders_in_one_episode'])}.  ", f"Episodes containing multiple orders: {_format(sizes['percentage_episodes_with_multiple_orders'])}%.", ""]
    lines += ["## 11. Temporal coverage and right-censoring warning", ""]
    lines += _table(
        ["Specification", "Earliest episode", "Latest episode", "Span days"],
        [[spec["definition"]["label"], spec["temporal_coverage"]["earliest_episode_start"], spec["temporal_coverage"]["latest_episode_start"], spec["temporal_coverage"]["observed_span_days"]] for spec in result.specifications.values()],
    )
    lines += [
        "",
        "Observed repeat-episode percentages are conditional on customers who were actually observed to repeat. They must not be interpreted as the eventual probability of repeat purchase within a horizon among all eligible customers.",
        "",
        "A final binary repeat/non-repeat target cannot be constructed until Phase 1B applies an explicit observable-follow-up eligibility rule to address right censoring. That rule is not implemented here.",
        "",
        "## 12. Data-quality diagnostics",
        "",
    ]
    lines += _table(["Metric", "Value"], [[key, value] for key, value in result.data_quality.items()])
    for spec in result.specifications.values():
        lines += ["", f"### {spec['definition']['label']}", ""]
        lines += _table(["Metric", "Value"], [[key, value] for key, value in spec["data_quality"].items()])
    lines += ["", "## 13. Methodological interpretation boundary", ""]
    lines.extend(f"- {note}" for note in result.methodological_notes)
    lines += ["", "No Phase 1B functionality is implemented.", ""]
    return "\n".join(lines)


def write_purchase_episode_sensitivity_report(
    result: PurchaseEpisodeSensitivityResult, output_path: str | Path
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        render_purchase_episode_sensitivity_report(result), encoding="utf-8"
    )
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("outputs/reports/olist_purchase_episode_sensitivity.md"),
    )
    args = parser.parse_args(argv)
    try:
        result = run_purchase_episode_sensitivity(args.data_dir)
        report = write_purchase_episode_sensitivity_report(result, args.report)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"Purchase-episode sensitivity failed: {exc}\n")
    print(f"Olist purchase-episode sensitivity report written to: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
