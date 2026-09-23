"""Phase 2A leakage-controlled historical feature foundation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sme_sim.data.loader import OLIST_FILES, load_olist_table

DATETIME_COLUMNS: tuple[str, ...] = (
    "episode_start_timestamp",
    "episode_end_timestamp",
    "episode_completion_timestamp",
    "index_timestamp",
    "next_episode_start_timestamp",
    "next_future_episode_start_timestamp",
)
OUTCOME_COLUMNS: tuple[str, ...] = (
    "repeat_within_90d",
    "repeat_within_180d",
    "repeat_within_270d",
)


@dataclass(frozen=True)
class HistoricalFeatureResult:
    """Feature artifact and its structured audit information."""

    features: pd.DataFrame
    summary: dict[str, Any]
    distributions: dict[str, Any]
    missingness: dict[str, int]
    leakage_verification: dict[str, bool]


def _native(value: Any) -> int | float | None:
    if pd.isna(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _describe(
    series: pd.Series,
    percentiles: tuple[float, ...] = (0.25, 0.75, 0.90, 0.95),
) -> dict[str, Any]:
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    result: dict[str, Any] = {
        "valid_count": int(valid.size),
        "missing_count": int(numeric.isna().sum()),
        "mean": _native(valid.mean()),
        "median": _native(valid.median()),
        "standard_deviation": _native(valid.std()),
        "minimum": _native(valid.min()),
        "maximum": _native(valid.max()),
    }
    for percentile in percentiles:
        result[f"percentile_{int(percentile * 100)}"] = _native(
            valid.quantile(percentile)
        )
    return result


def load_temporal_index_csv(path: str | Path) -> pd.DataFrame:
    """Load the Phase 1B CSV with explicit temporal and nullable-outcome types."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Temporal-index artifact not found: {source}")
    frame = pd.read_csv(source, low_memory=False)
    for column in DATETIME_COLUMNS:
        if column in frame:
            frame[column] = pd.to_datetime(frame[column], errors="coerce", format="mixed")
    for column in OUTCOME_COLUMNS:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("Int64")
    return frame


def _order_id_list(value: Any) -> list[str]:
    if isinstance(value, (tuple, list)):
        return [str(item) for item in value]
    if pd.isna(value) or value == "":
        return []
    return str(value).split("|")


def _delivery_foundation(
    eligible: pd.DataFrame, orders: pd.DataFrame
) -> pd.DataFrame:
    """Calculate episode order-level lateness summaries for eligible indices only."""
    membership = eligible[
        ["customer_unique_id", "episode_index", "episode_order_count", "order_ids"]
    ].copy()
    membership["order_id"] = membership["order_ids"].map(_order_id_list)
    membership = membership.explode("order_id", ignore_index=True)
    delivered = orders.loc[
        orders["order_status"].eq("delivered"),
        ["order_id", "order_delivered_customer_date", "order_estimated_delivery_date"],
    ].copy()
    delivered["delivered_timestamp"] = pd.to_datetime(
        delivered["order_delivered_customer_date"], errors="coerce", format="mixed"
    )
    delivered["estimated_timestamp"] = pd.to_datetime(
        delivered["order_estimated_delivery_date"], errors="coerce", format="mixed"
    )
    delivered["delivery_difference_days"] = (
        delivered["delivered_timestamp"] - delivered["estimated_timestamp"]
    ).dt.total_seconds() / 86_400
    joined = membership.merge(delivered, on="order_id", how="left")
    keys = ["customer_unique_id", "episode_index"]
    grouped = joined.groupby(keys, sort=False)
    foundation = grouped.agg(
        delivery_difference_valid_order_count=("delivery_difference_days", "count"),
        index_episode_max_delivery_difference_days=("delivery_difference_days", "max"),
        index_episode_mean_delivery_difference_days=("delivery_difference_days", "mean"),
    ).reset_index()
    expected = membership.groupby(keys)["episode_order_count"].first()
    foundation = foundation.merge(expected.rename("expected_order_count"), on=keys)
    complete = (
        foundation["delivery_difference_valid_order_count"]
        == foundation["expected_order_count"]
    )
    foundation.loc[
        ~complete,
        [
            "index_episode_max_delivery_difference_days",
            "index_episode_mean_delivery_difference_days",
        ],
    ] = np.nan
    foundation["index_episode_delivery_difference_complete"] = complete
    foundation["index_episode_any_late_order"] = pd.array(
        foundation["index_episode_max_delivery_difference_days"].gt(0).where(complete),
        dtype="boolean",
    )
    return foundation.drop(columns="expected_order_count")


def _assert_labels_preserved(source: pd.DataFrame, features: pd.DataFrame) -> None:
    keys = ["customer_unique_id", "episode_index"]
    expected = source.loc[source["primary_index_eligible"], keys + list(OUTCOME_COLUMNS)].copy()
    actual = features[keys + list(OUTCOME_COLUMNS)].copy()
    expected = expected.sort_values(keys).reset_index(drop=True)
    actual = actual.sort_values(keys).reset_index(drop=True)
    for column in OUTCOME_COLUMNS:
        expected[column] = pd.to_numeric(expected[column], errors="coerce").astype("Int64")
        actual[column] = pd.to_numeric(actual[column], errors="coerce").astype("Int64")
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)


def build_historical_feature_foundation(
    temporal_index: pd.DataFrame, orders: pd.DataFrame
) -> HistoricalFeatureResult:
    """Build as-of-index historical features without changing Phase 1B labels."""
    source = temporal_index.copy(deep=True)
    for column in DATETIME_COLUMNS:
        if column in source:
            source[column] = pd.to_datetime(source[column], errors="coerce", format="mixed")
    source = source.sort_values(
        ["customer_unique_id", "episode_index"], kind="mergesort"
    ).reset_index(drop=True)
    grouped = source.groupby("customer_unique_id", sort=False)

    source["history_episode_count_including_index"] = grouped.cumcount() + 1
    source["prior_episode_count"] = source[
        "history_episode_count_including_index"
    ] - 1
    source["cumulative_episode_count"] = source[
        "history_episode_count_including_index"
    ]
    source["cumulative_order_count"] = grouped["episode_order_count"].cumsum()
    source["cumulative_item_count"] = grouped["item_count"].cumsum()

    for source_column, cumulative_column, prior_column in (
        (
            "item_price_total",
            "cumulative_item_price_total",
            "prior_cumulative_item_price_total",
        ),
        ("freight_total", "cumulative_freight_total", "prior_cumulative_freight_total"),
    ):
        values = pd.to_numeric(source[source_column], errors="coerce")
        customer_key = source["customer_unique_id"]
        cumulative = values.fillna(0).groupby(customer_key, sort=False).cumsum()
        valid_count = values.notna().astype(int).groupby(customer_key, sort=False).cumsum()
        complete = valid_count == source["history_episode_count_including_index"]
        source[cumulative_column] = cumulative.where(complete)
        prior_cumulative = cumulative.groupby(customer_key, sort=False).shift(1).fillna(0)
        prior_valid = valid_count.groupby(customer_key, sort=False).shift(1).fillna(0)
        prior_complete = prior_valid == source["prior_episode_count"]
        source[prior_column] = prior_cumulative.where(prior_complete)
        source[f"{cumulative_column}_complete"] = complete

    source["historical_mean_episode_price_total"] = (
        source["cumulative_item_price_total"]
        / source["history_episode_count_including_index"]
    )
    source["historical_mean_episode_freight_total"] = (
        source["cumulative_freight_total"]
        / source["history_episode_count_including_index"]
    )
    source["historical_mean_item_count_per_episode"] = (
        source["cumulative_item_count"]
        / source["history_episode_count_including_index"]
    )
    source["historical_median_episode_price_total"] = (
        grouped["item_price_total"]
        .expanding()
        .median()
        .reset_index(level=0, drop=True)
        .sort_index()
    )

    source["previous_episode_start_timestamp"] = grouped[
        "episode_start_timestamp"
    ].shift(1)
    source["previous_episode_completion_timestamp"] = grouped[
        "episode_completion_timestamp"
    ].shift(1)
    previous_exists = source["prior_episode_count"].gt(0)
    previous_completion_observable = (
        source["previous_episode_completion_timestamp"].notna()
        & source["previous_episode_completion_timestamp"].le(source["index_timestamp"])
    )
    source["previous_episode_completion_observable"] = pd.array(
        previous_completion_observable.where(previous_exists), dtype="boolean"
    )
    source.loc[
        ~previous_completion_observable, "previous_episode_completion_timestamp"
    ] = pd.NaT
    source["previous_episode_item_price_total"] = grouped["item_price_total"].shift(1)
    source["previous_episode_freight_total"] = grouped["freight_total"].shift(1)
    source["previous_episode_item_count"] = grouped["item_count"].shift(1)

    source["latest_episode_start_timestamp"] = source["episode_start_timestamp"]
    source["days_since_latest_episode_start"] = (
        source["index_timestamp"] - source["latest_episode_start_timestamp"]
    ).dt.total_seconds() / 86_400
    source["days_since_previous_episode_start"] = (
        source["index_timestamp"] - source["previous_episode_start_timestamp"]
    ).dt.total_seconds() / 86_400
    source["gap_from_previous_episode_to_index_episode_days"] = (
        source["episode_start_timestamp"]
        - source["previous_episode_start_timestamp"]
    ).dt.total_seconds() / 86_400

    eligible = source.loc[source["primary_index_eligible"]].copy()
    delivery = _delivery_foundation(eligible, orders)
    eligible = eligible.merge(
        delivery, on=["customer_unique_id", "episode_index"], how="left"
    )

    rename = {
        "episode_order_count": "index_episode_order_count",
        "item_count": "index_episode_item_count",
        "distinct_product_count": "index_episode_distinct_product_count",
        "distinct_seller_count": "index_episode_distinct_seller_count",
        "item_price_total": "index_episode_item_price_total",
        "freight_total": "index_episode_freight_total",
        "episode_start_timestamp": "index_episode_start_timestamp",
        "episode_completion_timestamp": "index_episode_completion_timestamp",
        "episode_actual_delivery_days": "index_episode_actual_delivery_days",
        "episode_estimated_delivery_days": "index_episode_estimated_delivery_days",
        "episode_delivery_difference_days": "index_episode_delivery_difference_days",
    }
    eligible = eligible.rename(columns=rename)
    eligible["index_episode_total_paid_proxy"] = (
        eligible["index_episode_item_price_total"]
        + eligible["index_episode_freight_total"]
    )
    eligible["index_episode_late_delivery"] = pd.array(
        eligible["index_episode_max_delivery_difference_days"].gt(0).where(
            eligible["index_episode_delivery_difference_complete"]
        ),
        dtype="boolean",
    )

    keep = [
        "customer_unique_id",
        "episode_index",
        "index_timestamp",
        "primary_index_eligible",
        "primary_outcome_observable",
        "full_followup_90d",
        "full_followup_180d",
        "full_followup_270d",
        *OUTCOME_COLUMNS,
        "index_episode_order_count",
        "index_episode_item_count",
        "index_episode_distinct_product_count",
        "index_episode_distinct_seller_count",
        "index_episode_item_price_total",
        "index_episode_freight_total",
        "index_episode_total_paid_proxy",
        "index_episode_start_timestamp",
        "index_episode_completion_timestamp",
        "history_episode_count_including_index",
        "prior_episode_count",
        "latest_episode_start_timestamp",
        "days_since_latest_episode_start",
        "previous_episode_start_timestamp",
        "previous_episode_completion_timestamp",
        "previous_episode_completion_observable",
        "days_since_previous_episode_start",
        "gap_from_previous_episode_to_index_episode_days",
        "previous_episode_item_price_total",
        "previous_episode_freight_total",
        "previous_episode_item_count",
        "cumulative_episode_count",
        "cumulative_order_count",
        "cumulative_item_count",
        "cumulative_item_price_total",
        "cumulative_freight_total",
        "prior_cumulative_item_price_total",
        "prior_cumulative_freight_total",
        "historical_mean_episode_price_total",
        "historical_median_episode_price_total",
        "historical_mean_episode_freight_total",
        "historical_mean_item_count_per_episode",
        "index_episode_actual_delivery_days",
        "index_episode_estimated_delivery_days",
        "index_episode_delivery_difference_days",
        "index_episode_max_delivery_difference_days",
        "index_episode_mean_delivery_difference_days",
        "index_episode_delivery_difference_complete",
        "index_episode_any_late_order",
        "index_episode_late_delivery",
    ]
    features = eligible[keep].sort_values(
        ["customer_unique_id", "episode_index"], kind="mergesort"
    ).reset_index(drop=True)
    _assert_labels_preserved(source, features)

    next_start = source.groupby("customer_unique_id", sort=False)[
        "episode_start_timestamp"
    ].shift(-1)
    eligible_source = source.loc[source["primary_index_eligible"]]
    leakage_verification = {
        "current_episode_included": bool(
            (
                eligible_source["history_episode_count_including_index"]
                == eligible_source["prior_episode_count"] + 1
            ).all()
        ),
        "no_future_episode_in_history": bool(
            (next_start.loc[eligible_source.index].isna()
             | (next_start.loc[eligible_source.index] > eligible_source["index_timestamp"])).all()
        ),
        "index_episode_completed_by_index": bool(
            (
                eligible_source["episode_completion_timestamp"]
                <= eligible_source["index_timestamp"]
            ).all()
        ),
        "no_future_delivery_completion_exposed": bool(
            (
                features["previous_episode_completion_timestamp"].isna()
                | (
                    features["previous_episode_completion_timestamp"]
                    <= features["index_timestamp"]
                )
            ).all()
        ),
        "outcome_labels_preserved": True,
    }
    if not all(leakage_verification.values()):
        raise AssertionError(f"Historical feature leakage check failed: {leakage_verification}")

    observable = features["primary_outcome_observable"]
    positive = int((features.loc[observable, "repeat_within_180d"] == 1).sum())
    negative = int((features.loc[observable, "repeat_within_180d"] == 0).sum())
    summary = {
        "primary_index_eligible_rows": int(len(features)),
        "primary_180d_observable_rows": int(observable.sum()),
        "primary_180d_right_censored_rows": int((~observable).sum()),
        "primary_180d_positive_count": positive,
        "primary_180d_negative_count": negative,
        "no_prior_episode_count": int((features["prior_episode_count"] == 0).sum()),
        "exactly_1_prior_episode_count": int((features["prior_episode_count"] == 1).sum()),
        "two_or_more_prior_episode_count": int((features["prior_episode_count"] >= 2).sum()),
        "three_or_more_prior_episode_count": int((features["prior_episode_count"] >= 3).sum()),
        "maximum_historical_episode_count": int(
            features["history_episode_count_including_index"].max()
        ),
        "with_previous_episode_count": int(
            features["previous_episode_start_timestamp"].notna().sum()
        ),
        "without_previous_episode_count": int(
            features["previous_episode_start_timestamp"].isna().sum()
        ),
        "previous_episode_completion_not_yet_observable_count": int(
            features["previous_episode_completion_observable"].eq(False).sum()
        ),
        "customers_with_multiple_feature_rows": int(
            (features.groupby("customer_unique_id").size() > 1).sum()
        ),
    }
    distributions = {
        "index_episode_item_price_total": _describe(
            features["index_episode_item_price_total"],
            (0.25, 0.75, 0.90, 0.95, 0.99),
        ),
        "cumulative_item_price_total": _describe(
            features["cumulative_item_price_total"],
            (0.25, 0.75, 0.90, 0.95, 0.99),
        ),
        "cumulative_freight_total": _describe(
            features["cumulative_freight_total"],
            (0.25, 0.75, 0.90, 0.95, 0.99),
        ),
        "index_episode_actual_delivery_days": _describe(
            features["index_episode_actual_delivery_days"]
        ),
        "index_episode_estimated_delivery_days": _describe(
            features["index_episode_estimated_delivery_days"]
        ),
        "index_episode_max_delivery_difference_days": _describe(
            features["index_episode_max_delivery_difference_days"]
        ),
        "index_episode_mean_delivery_difference_days": _describe(
            features["index_episode_mean_delivery_difference_days"]
        ),
    }
    feature_columns = [
        column
        for column in features.columns
        if column not in {"customer_unique_id", "episode_index", *OUTCOME_COLUMNS}
    ]
    missingness = {
        column: int(features[column].isna().sum()) for column in feature_columns
    }
    return HistoricalFeatureResult(
        features=features,
        summary=summary,
        distributions=distributions,
        missingness=missingness,
        leakage_verification=leakage_verification,
    )


def validate_real_primary_counts(result: HistoricalFeatureResult) -> None:
    """Fail if Phase 2A does not preserve the frozen real Phase 1B primary labels."""
    expected = {
        "primary_180d_observable_rows": 53_142,
        "primary_180d_positive_count": 1_035,
        "primary_180d_negative_count": 52_107,
    }
    mismatches = {
        key: (result.summary[key], value)
        for key, value in expected.items()
        if result.summary[key] != value
    }
    if mismatches:
        raise AssertionError(f"Phase 1B primary label cross-check failed: {mismatches}")


def write_historical_features(
    result: HistoricalFeatureResult, output_path: str | Path
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    result.features.to_csv(path, index=False)
    return path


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


def render_historical_feature_report(result: HistoricalFeatureResult) -> str:
    """Render the Phase 2A feature audit without modelling conclusions."""
    summary = result.summary
    lines = [
        "# Olist Historical Feature Foundation Audit",
        "",
        "This audit describes leakage-controlled features from the Brazilian Olist proxy dataset. It does not establish Malaysian behavioural parameters, causal effects, or predictive validity.",
        "",
        "## 1. Purpose and evidence boundary",
        "",
        "Phase 2A constructs transparent historical ingredients for every primary-index-eligible episode. It does not implement final RFM, price representation, calibration, or regression.",
        "",
        "## 2. Input population",
        "",
    ]
    lines += _table(
        ["Metric", "Value"],
        [[key, value] for key, value in summary.items() if "prior" not in key and "maximum_historical" not in key and "previous" not in key and "multiple" not in key],
    )
    lines += [
        "",
        "## 3. Leakage-control definition",
        "",
        "Every predictor is calculated as of `index_timestamp`. The completed current index episode is included; later episodes, prices, freight, deliveries, and outcomes never contribute to predictors for an earlier row.",
        "",
        "## 4. Feature-family definitions",
        "",
        "- `index_episode_*`: completed current episode fields observable at index.",
        "- `cumulative_*` and `historical_*`: history through and including the index episode.",
        "- `previous_episode_*` and `prior_*`: strictly pre-index-episode history.",
        "- timing/history-depth fields: raw temporal ingredients, not final RFM variables.",
        "- delivery fields: alternative transparent completed-delivery representations.",
        "",
        "## 5. History-depth distribution",
        "",
    ]
    history_rows = [
        ["No prior episode", summary["no_prior_episode_count"]],
        ["Exactly 1 prior episode", summary["exactly_1_prior_episode_count"]],
        ["2+ prior episodes", summary["two_or_more_prior_episode_count"]],
        ["3+ prior episodes", summary["three_or_more_prior_episode_count"]],
        ["Maximum historical episode count", summary["maximum_historical_episode_count"]],
    ]
    lines += _table(["Depth", "Observations"], history_rows)
    lines += ["", "## 6. Index-episode characteristics", ""]
    lines += _table(
        ["Statistic", "Value"],
        [[key, value] for key, value in result.distributions["index_episode_item_price_total"].items()],
    )
    lines += ["", "## 7. Prior-episode availability", ""]
    lines += _table(
        ["Status", "Count"],
        [
            ["Previous episode available", summary["with_previous_episode_count"]],
            ["No previous episode", summary["without_previous_episode_count"]],
            [
                "Prior completion not yet observable at current index",
                summary["previous_episode_completion_not_yet_observable_count"],
            ],
        ],
    )
    lines += ["", "## 8. Cumulative purchase-history distributions", ""]
    for name in ("cumulative_item_price_total", "cumulative_freight_total"):
        lines += [f"### {name}", ""]
        lines += _table(
            ["Statistic", "Value"],
            [[key, value] for key, value in result.distributions[name].items()],
        ) + [""]
    lines += ["## 9. Delivery-experience foundation", ""]
    for name in (
        "index_episode_actual_delivery_days",
        "index_episode_estimated_delivery_days",
        "index_episode_max_delivery_difference_days",
        "index_episode_mean_delivery_difference_days",
    ):
        lines += [f"### {name}", ""]
        lines += _table(
            ["Statistic", "Value"],
            [[key, value] for key, value in result.distributions[name].items()],
        ) + [""]
    lines += [
        "## 10. Price and monetary foundation",
        "",
        "Untransformed episode price, freight, paid proxy, cumulative totals, means, median price, and prior totals are retained. No relative, normalized, logged, or category-adjusted price is calculated.",
        "",
        "## 11. Missingness by feature",
        "",
    ]
    missing_rows = [[name, count] for name, count in result.missingness.items() if count]
    lines += _table(["Feature", "Missing"], missing_rows or [["No feature missingness", 0]])
    lines += [
        "",
        "## 12. Observable 180-day modelling subset",
        "",
        f"The artifact preserves {_format(summary['primary_180d_observable_rows'])} observable rows: {_format(summary['primary_180d_positive_count'])} positive and {_format(summary['primary_180d_negative_count'])} negative labels. Right-censored rows remain in the feature artifact with missing outcomes.",
        "",
        "## 13. Multiple observations per customer",
        "",
        f"Customers contributing multiple feature rows: {_format(summary['customers_with_multiple_feature_rows'])}. Later inference must account for within-customer dependence.",
        "",
        "## 14. Leakage verification",
        "",
    ]
    lines += _table(
        ["Check", "Passed"],
        [[key, value] for key, value in result.leakage_verification.items()],
    )
    lines += [
        "",
        "## 15. Data-quality warnings",
        "",
        "Empty prior cumulative monetary history is represented as zero only when `prior_episode_count == 0`; undefined previous-episode characteristics remain missing. A previous completion that occurs after the current index is masked as missing, with its observability indicator set to false. Cumulative monetary means are missing when constituent monetary history is incomplete.",
        "",
        "## 16. Decisions deferred to Phase 2B/2C",
        "",
        "Final RFM interpretation, bins, scores, and segments remain deferred to Phase 2B. Relative/effective price design, normalization, and price-response modelling remain deferred to Phase 2C or later. No model is fitted here.",
        "",
    ]
    return "\n".join(lines)


def write_historical_feature_report(
    result: HistoricalFeatureResult, output_path: str | Path
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_historical_feature_report(result), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--temporal-index",
        type=Path,
        default=Path("data/processed/olist_temporal_index.csv"),
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/olist_historical_feature_foundation.csv"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("outputs/reports/olist_historical_feature_audit.md"),
    )
    args = parser.parse_args(argv)
    try:
        temporal = load_temporal_index_csv(args.temporal_index)
        orders = load_olist_table(args.data_dir, OLIST_FILES["orders"])
        result = build_historical_feature_foundation(temporal, orders)
        validate_real_primary_counts(result)
        output = write_historical_features(result, args.output)
        report = write_historical_feature_report(result, args.report)
    except (FileNotFoundError, ValueError, AssertionError) as exc:
        parser.exit(2, f"Historical feature foundation failed: {exc}\n")
    print(f"Historical feature artifact written to: {output}")
    print(f"Historical feature audit written to: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
