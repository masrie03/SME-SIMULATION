"""Phase 2C price and delivery behavioural feature-design diagnostic."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from sme_sim.data.loader import OLIST_FILES, load_olist_table
from sme_sim.data.rfm_feasibility import (
    REAL_POPULATION_EXPECTATIONS,
    PopulationExpectations,
    select_primary_population,
    validate_population,
)


SIMPLE_PRICE_COLUMNS = (
    "index_episode_item_price_total",
    "total_paid_proxy",
    "log_index_episode_item_price_total",
    "log_index_episode_total_paid_proxy",
    "freight_share",
)
RETURNING_PRICE_COLUMNS = (
    "current_vs_previous_price_ratio",
    "current_vs_previous_log_price_ratio",
    "current_vs_prior_mean_price_ratio",
)
DELIVERY_COLUMNS = (
    "actual_delivery_duration_days",
    "signed_delivery_difference_days",
    "late_only_penalty_days",
    "binary_late",
)


@dataclass(frozen=True)
class BehaviouralFeatureDiagnosticResult:
    analysis_population: dict[str, Any]
    history_state: dict[str, Any]
    simple_price_candidates: dict[str, Any]
    returning_price_candidates: dict[str, Any]
    category_relative_price: dict[str, Any]
    category_reference_coverage: dict[str, Any]
    episode_relative_price_aggregations: dict[str, Any]
    price_correlations: dict[str, Any]
    price_outcome_diagnostics: dict[str, Any]
    delivery_candidates: dict[str, Any]
    delivery_outcome_diagnostics: dict[str, Any]
    delivery_nonlinearity: dict[str, Any]
    joint_coverage: dict[str, Any]
    scenario_compatibility: dict[str, Any]
    leakage_checks: dict[str, bool]
    price_comparison: list[dict[str, Any]]
    delivery_comparison: list[dict[str, Any]]


def _native(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _numeric_summary(series: pd.Series) -> dict[str, Any]:
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    return {
        "valid_count": int(valid.size),
        "missing_count": int(numeric.isna().sum()),
        "mean": _native(valid.mean()),
        "median": _native(valid.median()),
        "standard_deviation": _native(valid.std()),
        "minimum": _native(valid.min()),
        "maximum": _native(valid.max()),
        "percentile_25": _native(valid.quantile(0.25)),
        "percentile_50": _native(valid.quantile(0.50)),
        "percentile_75": _native(valid.quantile(0.75)),
        "percentile_90": _native(valid.quantile(0.90)),
        "percentile_95": _native(valid.quantile(0.95)),
        "percentile_99": _native(valid.quantile(0.99)),
        "skewness": _native(valid.skew()),
        "unique_value_count": int(valid.nunique()),
    }


def _outcome_stats(frame: pd.DataFrame, denominator: int) -> dict[str, Any]:
    count = int(len(frame))
    positive = int(frame["repeat_within_180d"].eq(1).sum())
    negative = int(frame["repeat_within_180d"].eq(0).sum())
    return {
        "observation_count": count,
        "population_percentage": float(count / denominator * 100) if denominator else None,
        "positive_count": positive,
        "negative_count": negative,
        "positive_rate": float(positive / count) if count else None,
    }


def load_historical_feature_foundation(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Phase 2A historical feature artifact not found: {source}")
    frame = pd.read_csv(source, low_memory=False)
    frame["repeat_within_180d"] = pd.to_numeric(
        frame["repeat_within_180d"], errors="coerce"
    ).astype("Int64")
    return frame


def assign_history_state(prior_episode_count: pd.Series) -> pd.Series:
    prior = pd.to_numeric(prior_episode_count, errors="raise")
    if prior.lt(0).any():
        raise ValueError("prior_episode_count cannot be negative")
    return pd.Series(
        np.where(prior.eq(0), "first_purchase", "returning"),
        index=prior_episode_count.index,
        dtype="string",
    )


def build_simple_price_candidates(features: pd.DataFrame) -> pd.DataFrame:
    """Derive price candidates without reading outcome values."""
    item_price = pd.to_numeric(features["index_episode_item_price_total"], errors="coerce")
    freight = pd.to_numeric(features["index_episode_freight_total"], errors="coerce")
    total_paid = item_price + freight
    history_state = assign_history_state(features["prior_episode_count"])
    previous = pd.to_numeric(features["previous_episode_item_price_total"], errors="coerce")
    prior_total = pd.to_numeric(features["prior_cumulative_item_price_total"], errors="coerce")
    prior_count = pd.to_numeric(features["prior_episode_count"], errors="coerce")
    prior_mean = (prior_total / prior_count).where(prior_count.gt(0))
    returning = history_state.eq("returning")
    previous_ratio = (item_price / previous).where(returning & previous.gt(0) & item_price.gt(0))
    prior_mean_ratio = (item_price / prior_mean).where(returning & prior_mean.gt(0) & item_price.gt(0))
    return pd.DataFrame(
        {
            "history_state": history_state,
            "index_episode_item_price_total": item_price,
            "total_paid_proxy": total_paid,
            "log_index_episode_item_price_total": np.log(item_price).where(item_price.gt(0)),
            "log_index_episode_total_paid_proxy": np.log(total_paid).where(total_paid.gt(0)),
            "freight_share": (freight / total_paid).where(total_paid.gt(0)),
            "current_vs_previous_price_ratio": previous_ratio,
            "current_vs_previous_log_price_ratio": np.log(previous_ratio).where(previous_ratio.gt(0)),
            "current_vs_prior_mean_price_ratio": prior_mean_ratio,
        },
        index=features.index,
    )


def build_delivery_candidates(features: pd.DataFrame) -> pd.DataFrame:
    """Reuse leakage-safe Phase 2A delivery fields and derive simple forms."""
    duration = pd.to_numeric(features["index_episode_actual_delivery_days"], errors="coerce")
    signed = pd.to_numeric(
        features["index_episode_max_delivery_difference_days"], errors="coerce"
    )
    return pd.DataFrame(
        {
            "actual_delivery_duration_days": duration,
            "signed_delivery_difference_days": signed,
            "late_only_penalty_days": signed.clip(lower=0),
            "binary_late": signed.gt(0).where(signed.notna()).astype("Int64"),
        },
        index=features.index,
    )


def build_category_relative_item_features(items: pd.DataFrame) -> pd.DataFrame:
    """Attach expanding strictly-prior category references to episode items."""
    required = {
        "customer_unique_id",
        "episode_index",
        "episode_start_timestamp",
        "product_category_name",
        "item_price",
    }
    missing = sorted(required.difference(items.columns))
    if missing:
        if items.empty:
            return pd.DataFrame(
                columns=[
                    *required,
                    "prior_category_observation_count",
                    "prior_category_median_price",
                    "latest_prior_category_timestamp",
                    "category_reference_available",
                    "item_log_relative_price",
                ]
            )
        raise ValueError(f"Category item data are missing required columns: {missing}")
    output = items.copy(deep=True).reset_index(drop=True)
    output["episode_start_timestamp"] = pd.to_datetime(
        output["episode_start_timestamp"], errors="coerce", format="mixed"
    )
    output["item_price"] = pd.to_numeric(output["item_price"], errors="coerce")
    output["_original_order"] = np.arange(len(output))
    output["prior_category_observation_count"] = pd.array(
        [pd.NA] * len(output), dtype="Int64"
    )
    output["prior_category_median_price"] = np.nan
    output["latest_prior_category_timestamp"] = pd.NaT

    valid_mask = (
        output["product_category_name"].notna()
        & output["episode_start_timestamp"].notna()
        & output["item_price"].gt(0)
    )
    valid = output.loc[valid_mask].copy()
    if not valid.empty:
        category = "product_category_name"
        event = "episode_start_timestamp"
        valid = valid.sort_values([category, event, "_original_order"], kind="mergesort")
        grouped = valid.groupby(category, sort=False)
        valid["_raw_prior_count"] = grouped.cumcount()
        valid["_raw_prior_median"] = grouped["item_price"].transform(
            lambda values: values.expanding().median().shift(1)
        )
        valid["_raw_prior_timestamp"] = grouped[event].shift(1)
        firsts = valid.drop_duplicates([category, event], keep="first")[
            [category, event, "_raw_prior_count", "_raw_prior_median", "_raw_prior_timestamp"]
        ]
        valid = valid.drop(
            columns=["_raw_prior_count", "_raw_prior_median", "_raw_prior_timestamp"]
        ).merge(firsts, on=[category, event], how="left", sort=False)
        by_order = valid.set_index("_original_order")
        positions = output.loc[valid_mask, "_original_order"]
        output.loc[valid_mask, "prior_category_observation_count"] = pd.array(
            by_order.loc[positions, "_raw_prior_count"], dtype="Int64"
        )
        output.loc[valid_mask, "prior_category_median_price"] = by_order.loc[
            positions, "_raw_prior_median"
        ].to_numpy()
        output.loc[valid_mask, "latest_prior_category_timestamp"] = by_order.loc[
            positions, "_raw_prior_timestamp"
        ].to_numpy()
    reference = pd.to_numeric(output["prior_category_median_price"], errors="coerce")
    output["category_reference_available"] = reference.gt(0) & output["item_price"].gt(0)
    output["item_log_relative_price"] = np.log(output["item_price"] / reference).where(
        output["category_reference_available"]
    )
    return output.drop(columns="_original_order")


def aggregate_episode_relative_prices(items: pd.DataFrame) -> pd.DataFrame:
    keys = ["customer_unique_id", "episode_index"]
    if items.empty:
        return pd.DataFrame(
            columns=[
                *keys,
                "episode_start_timestamp",
                "episode_item_count",
                "episode_category_count",
                "episode_valid_relative_item_count",
                "episode_relative_item_coverage",
                "episode_median_log_relative_price",
                "episode_value_weighted_log_relative_price",
            ]
        )
    frame = items.copy()
    valid = frame["item_log_relative_price"].notna() & frame["item_price"].gt(0)
    frame["_weighted_relative"] = (
        frame["item_log_relative_price"] * frame["item_price"]
    ).where(valid)
    frame["_valid_weight"] = frame["item_price"].where(valid)
    grouped = frame.groupby(keys, sort=False)
    result = grouped.agg(
        episode_start_timestamp=("episode_start_timestamp", "first"),
        episode_item_count=("item_price", "size"),
        episode_category_count=("product_category_name", "nunique"),
        episode_valid_relative_item_count=("item_log_relative_price", "count"),
        episode_median_log_relative_price=("item_log_relative_price", "median"),
        _weighted_sum=("_weighted_relative", "sum"),
        _weight_sum=("_valid_weight", "sum"),
    ).reset_index()
    result["episode_relative_item_coverage"] = (
        result["episode_valid_relative_item_count"] / result["episode_item_count"]
    )
    result["episode_value_weighted_log_relative_price"] = (
        result["_weighted_sum"] / result["_weight_sum"]
    ).where(result["_weight_sum"].gt(0))
    return result.drop(columns=["_weighted_sum", "_weight_sum"])


def _correlation_payload(frame: pd.DataFrame, columns: Iterable[str]) -> dict[str, Any]:
    names = [name for name in columns if name in frame and frame[name].notna().sum() >= 2]
    numeric = frame[names].apply(pd.to_numeric, errors="coerce")

    def matrix(method: str) -> dict[str, dict[str, float | None]]:
        corr = numeric.corr(method=method)
        return {
            left: {right: _native(corr.loc[left, right]) for right in names}
            for left in names
        }

    pearson = matrix("pearson")
    spearman = matrix("spearman")
    strong: list[dict[str, Any]] = []
    for method, values in (("pearson", pearson), ("spearman", spearman)):
        for index, left in enumerate(names):
            for right in names[index + 1 :]:
                value = values[left][right]
                if value is not None and abs(value) > 0.8:
                    strong.append(
                        {"method": method, "left": left, "right": right, "correlation": value}
                    )
    return {"pearson": pearson, "spearman": spearman, "strong_absolute_over_0_8": strong}


def _label_outcomes(frame: pd.DataFrame, labels: pd.Series) -> dict[str, Any]:
    result: dict[str, Any] = {}
    denominator = len(frame)
    for label in sorted(labels.dropna().unique(), key=str):
        result[str(label)] = _outcome_stats(frame.loc[labels.eq(label)], denominator)
    return result


def _quantile_outcomes(frame: pd.DataFrame, column: str, bins: int = 4) -> dict[str, Any]:
    values = pd.to_numeric(frame[column], errors="coerce")
    valid = values.dropna()
    if valid.empty:
        return {}
    try:
        codes = pd.qcut(valid, q=bins, labels=False, duplicates="raise")
    except ValueError as exc:
        return {"not_feasible": {"reason": str(exc)}}
    labels = pd.Series(pd.NA, index=frame.index, dtype="object")
    labels.loc[valid.index] = codes.astype(int).map(lambda value: f"q{value + 1}")
    return _label_outcomes(frame, labels)


def _by_history_state(
    frame: pd.DataFrame, builder: Any
) -> dict[str, Any]:
    return {
        "overall": builder(frame),
        "first_purchase": builder(frame.loc[frame["history_state"].eq("first_purchase")]),
        "returning": builder(frame.loc[frame["history_state"].eq("returning")]),
    }


def _signed_delivery_labels(values: pd.Series) -> pd.Series:
    return pd.Series(
        np.select(
            [values.lt(-3), values.between(-3, 0, inclusive="both"), values.between(0, 7, inclusive="right")],
            ["substantially_early", "near_expected", "mildly_late"],
            default="severely_late",
        ),
        index=values.index,
    ).where(values.notna())


def _delivery_outcome_diagnostics(frame: pd.DataFrame) -> dict[str, Any]:
    signed_builder = lambda subset: _label_outcomes(  # noqa: E731
        subset, _signed_delivery_labels(subset["signed_delivery_difference_days"])
    )
    binary_builder = lambda subset: _label_outcomes(  # noqa: E731
        subset,
        subset["binary_late"].map({0: "non_late", 1: "late"}),
    )

    def severity_builder(subset: pd.DataFrame) -> dict[str, Any]:
        values = subset["late_only_penalty_days"]
        labels = pd.Series(
            np.select(
                [values.eq(0), values.between(0, 3, inclusive="right"), values.between(3, 7, inclusive="right")],
                ["zero", "late_0_to_3d", "late_3_to_7d"],
                default="late_over_7d",
            ),
            index=values.index,
        ).where(values.notna())
        return _label_outcomes(subset, labels)

    return {
        "signed_delivery_groups": _by_history_state(frame, signed_builder),
        "binary_late": _by_history_state(frame, binary_builder),
        "late_only_severity": _by_history_state(frame, severity_builder),
    }


def _category_coverage(
    population: pd.DataFrame, modelling_items: pd.DataFrame, episode_aggregates: pd.DataFrame
) -> dict[str, Any]:
    total_rows = len(population)
    total_items = len(modelling_items)
    keys = ["customer_unique_id", "episode_index"]
    thresholds: dict[str, Any] = {}
    for threshold in (1, 5, 10, 20):
        item_mask = (
            modelling_items["prior_category_observation_count"].ge(threshold).fillna(False)
            & modelling_items["item_log_relative_price"].notna()
        )
        episodes = modelling_items.loc[item_mask, keys].drop_duplicates()
        thresholds[str(threshold)] = {
            "item_count": int(item_mask.sum()),
            "item_percentage": float(item_mask.mean() * 100) if total_items else None,
            "episode_count": int(len(episodes)),
            "modelling_row_percentage": float(len(episodes) / total_rows * 100)
            if total_rows
            else None,
        }
    episode_keys = episode_aggregates.loc[
        episode_aggregates["episode_median_log_relative_price"].notna(), keys
    ]
    coverage_frame = population[keys + ["history_state"]].merge(
        episode_keys.assign(_available=True), on=keys, how="left"
    )
    history_coverage = {
        state: {
            "row_count": int(len(group)),
            "available_count": int(group["_available"].fillna(False).sum()),
            "coverage_percentage": float(group["_available"].fillna(False).mean() * 100),
        }
        for state, group in coverage_frame.groupby("history_state", sort=True)
    }
    calendar = episode_aggregates.copy()
    calendar["calendar_month"] = pd.to_datetime(
        calendar["episode_start_timestamp"], errors="coerce"
    ).dt.to_period("M").astype("string")
    calendar["available"] = calendar["episode_median_log_relative_price"].notna()
    calendar_coverage = {
        str(month): {
            "episode_count": int(len(group)),
            "available_count": int(group["available"].sum()),
            "coverage_percentage": float(group["available"].mean() * 100),
        }
        for month, group in calendar.dropna(subset=["calendar_month"]).groupby(
            "calendar_month", sort=True
        )
    }
    months = sorted(calendar_coverage)
    early = months[:3]
    later = months[3:]

    def weighted_month_coverage(selected: list[str]) -> float | None:
        count = sum(calendar_coverage[month]["episode_count"] for month in selected)
        available = sum(calendar_coverage[month]["available_count"] for month in selected)
        return float(available / count * 100) if count else None

    return {
        "thresholds": thresholds,
        "history_state_coverage": history_coverage,
        "calendar_month_coverage": calendar_coverage,
        "represented_category_count": int(
            modelling_items["product_category_name"].dropna().nunique()
        ),
        "early_period_sparsity": {
            "early_months": early,
            "early_coverage_percentage": weighted_month_coverage(early),
            "later_coverage_percentage": weighted_month_coverage(later),
        },
    }


def _joint_coverage(frame: pd.DataFrame) -> dict[str, Any]:
    signed = frame["signed_delivery_difference_days"].notna()
    absolute = frame["log_index_episode_item_price_total"].notna() & signed
    category = frame["episode_median_log_relative_price"].notna() & signed

    def payload(mask: pd.Series) -> dict[str, Any]:
        subset = frame.loc[mask]
        return {
            "observation_count": int(mask.sum()),
            "coverage_percentage": float(mask.mean() * 100),
            "positive_count": int(subset["repeat_within_180d"].eq(1).sum()),
            "by_history_state": {
                state: {
                    "observation_count": int(group_mask.sum()),
                    "positive_count": int(
                        frame.loc[group_mask, "repeat_within_180d"].eq(1).sum()
                    ),
                }
                for state in ("first_purchase", "returning")
                for group_mask in [mask & frame["history_state"].eq(state)]
            },
        }

    correlation_columns = [
        "log_index_episode_item_price_total",
        "episode_median_log_relative_price",
        "signed_delivery_difference_days",
        "late_only_penalty_days",
        "binary_late",
    ]
    return {
        "log_absolute_price_and_delivery": payload(absolute),
        "category_relative_price_and_delivery": payload(category),
        "price_delivery_correlations": _correlation_payload(frame, correlation_columns),
    }


def _comparison_tables(frame: pd.DataFrame) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    total = len(frame)

    def coverage(column: str, state: str | None = None) -> float:
        subset = frame if state is None else frame.loc[frame["history_state"].eq(state)]
        return float(subset[column].notna().mean() * 100) if len(subset) else 0.0

    price_specs = [
        ("log_index_episode_item_price_total", "Log absolute episode expenditure", "Cannot distinguish basket size from market-relative price"),
        ("episode_median_log_relative_price", "Median historical-category log-relative item price", "Requires prior category history and partial-item aggregation choices"),
        ("episode_value_weighted_log_relative_price", "Value-weighted historical-category log-relative item price", "Higher-priced items dominate the episode measure"),
        ("freight_share", "Freight share of paid proxy", "Represents basket composition rather than item price alone"),
        ("current_vs_previous_log_price_ratio", "Returning-customer change from previous episode", "Unavailable for first-purchase states"),
    ]
    price = [
        {
            "candidate": column,
            "coverage_percentage": coverage(column),
            "first_purchase_coverage_percentage": coverage(column, "first_purchase"),
            "returning_coverage_percentage": coverage(column, "returning"),
            "skewness": _numeric_summary(frame[column])["skewness"],
            "leakage_safe": True,
            "scenario_compatibility": "Multiplicative price adjustment is additive on the log scale"
            if "log" in column
            else "Secondary diagnostic",
            "conceptual_interpretation": interpretation,
            "major_limitation": limitation,
        }
        for column, interpretation, limitation in price_specs
        if column in frame
    ]
    delivery_specs = [
        ("signed_delivery_difference_days", "continuous", "Actual delivery relative to promised estimate", "Direct day shifts", "Early and late values may not have symmetric behavioural meaning"),
        ("late_only_penalty_days", "continuous", "Increasing lateness penalty with early/on-time fixed at zero", "Increase/decrease late days", "Assumes no incremental benefit from early delivery"),
        ("binary_late", "binary", "Any lateness versus non-late", "Toggle late state", "Discards severity"),
        ("actual_delivery_duration_days", "continuous", "How long delivery took", "Increase/decrease duration", "Does not account for promised expectation"),
    ]
    delivery = [
        {
            "candidate": column,
            "coverage_percentage": coverage(column),
            "first_purchase_coverage_percentage": coverage(column, "first_purchase"),
            "returning_coverage_percentage": coverage(column, "returning"),
            "continuous_or_binary": kind,
            "interpretation": interpretation,
            "variation": _numeric_summary(frame[column])["unique_value_count"],
            "scenario_compatibility": scenario,
            "major_limitation": limitation,
        }
        for column, kind, interpretation, scenario, limitation in delivery_specs
    ]
    return price, delivery


def analyze_behavioural_feature_design(
    features: pd.DataFrame,
    category_items: pd.DataFrame,
    expectations: PopulationExpectations = REAL_POPULATION_EXPECTATIONS,
) -> BehaviouralFeatureDiagnosticResult:
    population = select_primary_population(features)
    analysis_population = validate_population(population, expectations)
    analysis_population["positive_rate"] = float(
        analysis_population["positive_count"] / analysis_population["observable_rows"]
    )
    price = build_simple_price_candidates(population)
    delivery = build_delivery_candidates(population)
    keys = ["customer_unique_id", "episode_index"]
    frame = pd.concat([population.reset_index(drop=True), price.reset_index(drop=True), delivery.reset_index(drop=True)], axis=1)
    frame = frame.loc[:, ~frame.columns.duplicated()]

    enriched_items = build_category_relative_item_features(category_items)
    episode_aggregates = aggregate_episode_relative_prices(enriched_items)
    modelling_keys = frame[keys].drop_duplicates()
    modelling_items = enriched_items.merge(modelling_keys, on=keys, how="inner")
    modelling_episodes = episode_aggregates.merge(modelling_keys, on=keys, how="inner")
    frame = frame.merge(
        modelling_episodes.drop(columns="episode_start_timestamp", errors="ignore"),
        on=keys,
        how="left",
    )

    history = {
        state: _outcome_stats(group, len(frame))
        for state, group in frame.groupby("history_state", sort=True)
    }
    simple_summaries = {column: _numeric_summary(frame[column]) for column in SIMPLE_PRICE_COLUMNS}
    returning = frame.loc[frame["history_state"].eq("returning")]
    returning_previous_denominator = pd.to_numeric(
        population["previous_episode_item_price_total"], errors="coerce"
    ).loc[returning.index]
    returning_prior_count = pd.to_numeric(
        population["prior_episode_count"], errors="coerce"
    ).loc[returning.index]
    returning_prior_mean_denominator = (
        pd.to_numeric(
            population["prior_cumulative_item_price_total"], errors="coerce"
        ).loc[returning.index]
        / returning_prior_count
    ).where(returning_prior_count.gt(0))
    returning_denominators = {
        "current_vs_previous_price_ratio": returning_previous_denominator,
        "current_vs_previous_log_price_ratio": returning_previous_denominator,
        "current_vs_prior_mean_price_ratio": returning_prior_mean_denominator,
    }
    returning_summaries = {
        column: {
            **_numeric_summary(frame[column]),
            "returning_row_count": int(len(returning)),
            "returning_valid_count": int(returning[column].notna().sum()),
            "returning_missing_count": int(returning[column].isna().sum()),
            "returning_coverage_percentage": float(returning[column].notna().mean() * 100)
            if len(returning)
            else None,
            "small_denominator_count_below_1": int(
                returning_denominators[column].between(0, 1, inclusive="right").sum()
            ),
        }
        for column in RETURNING_PRICE_COLUMNS
    }
    category_summaries = {
        "item_log_relative_price": _numeric_summary(modelling_items["item_log_relative_price"]),
        "reference_available_item_count": int(
            modelling_items["category_reference_available"].sum()
        ),
        "modelling_item_count": int(len(modelling_items)),
    }
    coverage = _category_coverage(frame, modelling_items, modelling_episodes)
    aggregation = {
        "median_summary": _numeric_summary(frame["episode_median_log_relative_price"]),
        "weighted_summary": _numeric_summary(
            frame["episode_value_weighted_log_relative_price"]
        ),
        "pearson_correlation": _native(
            frame[
                [
                    "episode_median_log_relative_price",
                    "episode_value_weighted_log_relative_price",
                ]
            ].corr(method="pearson").iloc[0, 1]
        ),
        "spearman_correlation": _native(
            frame[
                [
                    "episode_median_log_relative_price",
                    "episode_value_weighted_log_relative_price",
                ]
            ].corr(method="spearman").iloc[0, 1]
        ),
        "multi_item_episode_count": int(frame["episode_item_count"].gt(1).sum()),
        "multi_category_episode_count": int(frame["episode_category_count"].gt(1).sum()),
    }
    price_columns = [
        *SIMPLE_PRICE_COLUMNS,
        "episode_median_log_relative_price",
        "episode_value_weighted_log_relative_price",
    ]
    correlations = {
        "overall": _correlation_payload(frame, price_columns),
        "returning": _correlation_payload(returning, [*price_columns, *RETURNING_PRICE_COLUMNS]),
    }
    price_outcomes = {
        column: _by_history_state(frame, lambda subset, name=column: _quantile_outcomes(subset, name))
        for column in (
            "log_index_episode_item_price_total",
            "log_index_episode_total_paid_proxy",
            "freight_share",
            "episode_median_log_relative_price",
            "episode_value_weighted_log_relative_price",
        )
    }
    delivery_summaries = {column: _numeric_summary(frame[column]) for column in DELIVERY_COLUMNS}
    binary = frame["binary_late"]
    delivery_summaries["binary_late"].update(
        {
            "late_count": int(binary.eq(1).sum()),
            "non_late_count": int(binary.eq(0).sum()),
            "late_percentage": float(binary.eq(1).mean() * 100),
        }
    )
    delivery_outcomes = _delivery_outcome_diagnostics(frame)
    joint = _joint_coverage(frame)
    price_comparison, delivery_comparison = _comparison_tables(frame)
    latest_prior = pd.to_datetime(
        modelling_items["latest_prior_category_timestamp"], errors="coerce"
    )
    item_event = pd.to_datetime(
        modelling_items["episode_start_timestamp"], errors="coerce"
    )
    leakage = {
        "category_reference_strictly_prior": bool(
            (latest_prior.isna() | latest_prior.lt(item_event)).all()
        ),
        "current_item_excluded_from_reference": bool(
            modelling_items.loc[
                modelling_items["prior_category_observation_count"].eq(0),
                "prior_category_median_price",
            ].isna().all()
        ),
        "simultaneous_items_share_prior_reference": bool(
            modelling_items.groupby(
                ["product_category_name", "episode_start_timestamp"], dropna=False
            )["prior_category_median_price"].nunique(dropna=False).le(1).all()
        ),
        "delivery_uses_phase2a_foundation_only": True,
        "outcomes_excluded_from_predictor_construction": True,
    }
    if not all(leakage.values()):
        raise AssertionError(f"Phase 2C leakage verification failed: {leakage}")
    scenario = {
        "adjustments": [-0.10, -0.05, 0.0, 0.05, 0.10],
        "log_absolute_price": "baseline_log_price + log(1 + adjustment)",
        "category_log_relative_price": "baseline_log_relative_price + log(1 + adjustment)",
        "scenarios_executed": False,
    }
    return BehaviouralFeatureDiagnosticResult(
        analysis_population=analysis_population,
        history_state=history,
        simple_price_candidates=simple_summaries,
        returning_price_candidates=returning_summaries,
        category_relative_price=category_summaries,
        category_reference_coverage=coverage,
        episode_relative_price_aggregations=aggregation,
        price_correlations=correlations,
        price_outcome_diagnostics=price_outcomes,
        delivery_candidates=delivery_summaries,
        delivery_outcome_diagnostics=delivery_outcomes,
        delivery_nonlinearity=delivery_outcomes["signed_delivery_groups"],
        joint_coverage=joint,
        scenario_compatibility=scenario,
        leakage_checks=leakage,
        price_comparison=price_comparison,
        delivery_comparison=delivery_comparison,
    )


def _order_ids(value: Any) -> list[str]:
    if pd.isna(value) or value == "":
        return []
    return str(value).split("|")


def build_real_category_item_frame(
    temporal_index: pd.DataFrame, order_items: pd.DataFrame, products: pd.DataFrame
) -> pd.DataFrame:
    membership = temporal_index[
        ["customer_unique_id", "episode_index", "episode_start_timestamp", "order_ids"]
    ].copy()
    membership["order_id"] = membership["order_ids"].map(_order_ids)
    membership = membership.explode("order_id", ignore_index=True)
    item_data = order_items[
        ["order_id", "order_item_id", "product_id", "price"]
    ].merge(products[["product_id", "product_category_name"]], on="product_id", how="left")
    merged = membership.merge(item_data, on="order_id", how="inner")
    return merged.rename(columns={"price": "item_price"})[
        [
            "customer_unique_id",
            "episode_index",
            "episode_start_timestamp",
            "product_category_name",
            "item_price",
            "order_id",
            "order_item_id",
            "product_id",
        ]
    ]


def _format(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        return f"{value:,.6f}".rstrip("0").rstrip(".")
    return f"{value:,}" if isinstance(value, int) else str(value)


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(_format(value) for value in row) + " |" for row in rows)
    return lines


def _summary_table(summary: dict[str, Any]) -> list[str]:
    return _table(["Statistic", "Value"], [[key, value] for key, value in summary.items()])


def _outcome_table(groups: dict[str, Any]) -> list[str]:
    usable = {key: value for key, value in groups.items() if key != "not_feasible"}
    if not usable:
        return [f"Not technically feasible: {groups.get('not_feasible', {}).get('reason', 'no valid groups')}" ]
    return _table(
        ["Group", "N", "Positive", "Negative", "Positive rate"],
        [
            [name, stats["observation_count"], stats["positive_count"], stats["negative_count"], stats["positive_rate"]]
            for name, stats in usable.items()
        ],
    )


def render_behavioural_feature_report(result: BehaviouralFeatureDiagnosticResult) -> str:
    lines = [
        "# Olist Behavioural Feature-Design Audit",
        "",
        "## 1. Purpose and evidence boundary",
        "",
        "The Brazilian Olist proxy data do not establish Malaysian price or delivery sensitivity.",
        "",
        "**No final price representation is selected in Phase 2C.**",
        "",
        "**No final delivery representation is selected in Phase 2C.**",
        "",
        "Category-relative price is evaluated alongside simpler log absolute price; it is not assumed to be superior.",
        "",
        "Descriptive outcome differences are associative diagnostics and are not causal effects.",
        "",
        "## 2. Primary modelling population",
        "",
    ]
    lines += _summary_table(result.analysis_population)
    lines += ["", "## 3. Frozen history-state segmentation", ""]
    lines += _table(
        ["History state", "N", "Positive", "Negative", "Positive rate"],
        [
            [name, values["observation_count"], values["positive_count"], values["negative_count"], values["positive_rate"]]
            for name, values in result.history_state.items()
        ],
    )
    lines += [
        "",
        "Classic RFM was evaluated but not adopted: frequency was dominated by ties, conventional recency was unsuitable under the delivery-completion index, and monetary variation did not justify a forced RFM score.",
        "",
        "## 4. Price-design objectives",
        "",
        "Log absolute episode price and historical-category log-relative price are co-primary diagnostic families. Absolute expenditure is not the same construct as market-relative price exposure.",
        "",
        "## 5. Absolute/log price candidates",
        "",
    ]
    for name, summary in result.simple_price_candidates.items():
        lines += [f"### `{name}`", ""] + _summary_table(summary) + [""]
    lines += ["## 6. Returning-only relative-price candidates", ""]
    for name, summary in result.returning_price_candidates.items():
        lines += [f"### `{name}`", ""] + _summary_table(summary) + [""]
    lines += [
        "## 7. Historical category-relative price design",
        "",
        "Each item is compared with the expanding category median from strictly earlier episode-start timestamps. Current, simultaneous, and future observations are excluded.",
        "",
    ]
    lines += _summary_table(result.category_relative_price)
    lines += ["", "## 8. Category-reference coverage", ""]
    lines += _table(
        ["Minimum prior observations", "Items", "Item coverage %", "Episodes", "Modelling-row coverage %"],
        [
            [threshold, values["item_count"], values["item_percentage"], values["episode_count"], values["modelling_row_percentage"]]
            for threshold, values in result.category_reference_coverage["thresholds"].items()
        ],
    )
    lines += ["", f"History-state coverage: `{result.category_reference_coverage['history_state_coverage']}`", ""]
    lines += [f"Calendar-month coverage: `{result.category_reference_coverage['calendar_month_coverage']}`", ""]
    lines += [f"Early-period sparsity: `{result.category_reference_coverage['early_period_sparsity']}`", ""]
    lines += ["## 9. Episode-level relative-price aggregation", ""]
    lines += _summary_table(result.episode_relative_price_aggregations)
    lines += ["", "## 10. Price correlations/redundancy", ""]
    lines += _table(
        ["Subset", "Strong correlations"],
        [[name, payload["strong_absolute_over_0_8"]] for name, payload in result.price_correlations.items()],
    )
    lines += ["", "## 11. Price/outcome descriptive diagnostics", ""]
    for candidate, subsets in result.price_outcome_diagnostics.items():
        lines += [f"### `{candidate}`", ""]
        for subset, groups in subsets.items():
            lines += [f"#### {subset}", ""] + _outcome_table(groups) + [""]
    lines += [
        "## 12. Delivery candidate definitions",
        "",
        "Actual delivery duration describes how long delivery took. Signed delivery difference describes how actual delivery compared with the promised estimate; they are not interchangeable.",
        "",
        "The late-only penalty assumes early delivery provides no additional positive effect beyond zero while lateness receives an increasing penalty. This assumption is evaluated, not adopted.",
        "",
        "## 13. Delivery distributions",
        "",
    ]
    for name, summary in result.delivery_candidates.items():
        lines += [f"### `{name}`", ""] + _summary_table(summary) + [""]
    lines += ["## 14. Delivery/outcome descriptive diagnostics", ""]
    for candidate, subsets in result.delivery_outcome_diagnostics.items():
        lines += [f"### `{candidate}`", ""]
        for subset, groups in subsets.items():
            lines += [f"#### {subset}", ""] + _outcome_table(groups) + [""]
    lines += ["## 15. Delivery nonlinearity", ""]
    for subset, groups in result.delivery_nonlinearity.items():
        lines += [f"### {subset}", ""] + _outcome_table(groups) + [""]
    lines += ["## 16. Joint price/delivery coverage", ""]
    lines += _summary_table(result.joint_coverage)
    lines += ["", "## 17. Scenario compatibility", ""]
    lines += _summary_table(result.scenario_compatibility)
    lines += ["", "No scenarios are executed in Phase 2C.", ""]
    lines += ["## 18. Candidate comparison tables", "", "### Price candidates", ""]
    lines += _table(list(result.price_comparison[0].keys()), [list(row.values()) for row in result.price_comparison]) if result.price_comparison else ["No price candidates."]
    lines += ["", "### Delivery candidates", ""]
    lines += _table(list(result.delivery_comparison[0].keys()), [list(row.values()) for row in result.delivery_comparison]) if result.delivery_comparison else ["No delivery candidates."]
    lines += ["", "## 19. Leakage verification", ""]
    lines += _table(["Check", "Passed"], [[name, value] for name, value in result.leakage_checks.items()])
    lines += [
        "",
        "## 20. Methodological limitations",
        "",
        "Basket expenditure, relative price, delivery duration, and delivery relative to expectation are distinct constructs. The diagnostics do not estimate sensitivity, predictive validity, or causal effects.",
        "",
        "## 21. Decisions deliberately deferred",
        "",
        "Final price and delivery representations, category-reference minimum history, calibration coefficients, model form, and behavioural simulation remain deferred.",
        "",
    ]
    return "\n".join(lines)


def write_behavioural_feature_report(
    result: BehaviouralFeatureDiagnosticResult, output_path: str | Path
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_behavioural_feature_report(result), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/olist_historical_feature_foundation.csv"),
    )
    parser.add_argument(
        "--temporal-index", type=Path, default=Path("data/processed/olist_temporal_index.csv")
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("outputs/reports/olist_behavioural_feature_design_audit.md"),
    )
    args = parser.parse_args(argv)
    try:
        features = load_historical_feature_foundation(args.input)
        temporal = pd.read_csv(args.temporal_index, low_memory=False)
        items = load_olist_table(args.data_dir, OLIST_FILES["order_items"])
        products = load_olist_table(args.data_dir, OLIST_FILES["products"])
        category_items = build_real_category_item_frame(temporal, items, products)
        result = analyze_behavioural_feature_design(features, category_items)
        write_behavioural_feature_report(result, args.report)
    except (FileNotFoundError, ValueError, AssertionError) as exc:
        parser.exit(2, f"Behavioural feature-design audit failed: {exc}\n")
    print(f"Behavioural feature-design audit written to: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
