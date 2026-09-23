"""Phase 1B temporal eligibility and repeat-purchase outcome specification."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from sme_sim.config import ConfigError, load_yaml_config
from sme_sim.data.interpurchase import prepare_delivered_purchase_events
from sme_sim.data.loader import OLIST_FILES, load_olist_table
from sme_sim.data.purchase_episode_sensitivity import build_purchase_episodes


@dataclass(frozen=True)
class TemporalDesignConfig:
    """Frozen primary and sensitivity temporal-design values."""

    purchase_episode_minutes: int
    primary_outcome_horizon_days: int
    sensitivity_outcome_horizons_days: tuple[int, ...]

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "TemporalDesignConfig":
        episode = values.get("purchase_episode_minutes")
        primary = values.get("primary_outcome_horizon_days")
        sensitivity = values.get("sensitivity_outcome_horizons_days")
        if isinstance(episode, bool) or not isinstance(episode, int) or episode <= 0:
            raise ConfigError("purchase_episode_minutes must be a positive integer.")
        if isinstance(primary, bool) or not isinstance(primary, int) or primary <= 0:
            raise ConfigError("primary_outcome_horizon_days must be a positive integer.")
        if not isinstance(sensitivity, list) or not sensitivity:
            raise ConfigError("sensitivity_outcome_horizons_days must be a non-empty list.")
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in sensitivity):
            raise ConfigError("Every sensitivity horizon must be a positive integer.")
        if primary in sensitivity:
            raise ConfigError("Primary and sensitivity horizons must be distinct.")
        return cls(episode, primary, tuple(sensitivity))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TemporalDesignConfig":
        return cls.from_mapping(load_yaml_config(path))

    @property
    def all_horizons_days(self) -> tuple[int, ...]:
        return tuple(sorted((*self.sensitivity_outcome_horizons_days, self.primary_outcome_horizon_days)))


@dataclass(frozen=True)
class TemporalDesignResult:
    """Temporal index artifact plus structured audit summaries."""

    temporal_index: pd.DataFrame
    observation_end_timestamp: pd.Timestamp
    summary: dict[str, Any]
    in_transit_audit: dict[str, Any]
    customer_observation_audit: dict[str, Any]
    data_quality: dict[str, Any]
    config: TemporalDesignConfig


def _native(value: Any) -> int | float | None:
    if pd.isna(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _describe_days(values: pd.Series) -> dict[str, Any]:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    return {
        "valid_count": int(numeric.size),
        "mean_days": _native(numeric.mean()),
        "median_days": _native(numeric.median()),
        "standard_deviation_days": _native(numeric.std()),
        "minimum_days": _native(numeric.min()),
        "maximum_days": _native(numeric.max()),
        "percentile_25_days": _native(numeric.quantile(0.25)),
        "percentile_75_days": _native(numeric.quantile(0.75)),
        "percentile_90_days": _native(numeric.quantile(0.90)),
        "percentile_95_days": _native(numeric.quantile(0.95)),
    }


def _episode_delivery_fields(
    episodes: pd.DataFrame,
    assignments: pd.DataFrame,
    orders: pd.DataFrame,
) -> pd.DataFrame:
    """Attach delivery completeness and transparent episode delivery summaries."""
    delivered = orders.loc[
        orders["order_status"].eq("delivered"),
        [
            "order_id",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    ].copy()
    delivered["order_delivery_timestamp"] = pd.to_datetime(
        delivered["order_delivered_customer_date"], errors="coerce", format="mixed"
    )
    delivered["order_estimated_delivery_timestamp"] = pd.to_datetime(
        delivered["order_estimated_delivery_date"], errors="coerce", format="mixed"
    )
    order_episode = assignments[
        ["order_id", "customer_unique_id", "episode_index"]
    ].merge(delivered, on="order_id", how="left")
    order_episode["order_delivery_difference_days"] = (
        order_episode["order_delivery_timestamp"]
        - order_episode["order_estimated_delivery_timestamp"]
    ).dt.total_seconds() / 86_400
    keys = ["customer_unique_id", "episode_index"]
    grouped = order_episode.groupby(keys, sort=False)
    delivery = grouped.agg(
        episode_delivery_valid_order_count=("order_delivery_timestamp", "count"),
        episode_estimate_valid_order_count=("order_estimated_delivery_timestamp", "count"),
        maximum_observed_delivery_timestamp=("order_delivery_timestamp", "max"),
        maximum_observed_estimated_delivery_timestamp=(
            "order_estimated_delivery_timestamp",
            "max",
        ),
        episode_delivery_difference_days=("order_delivery_difference_days", "max"),
    ).reset_index()
    enriched = episodes.merge(delivery, on=keys, how="left")
    enriched["episode_delivery_complete"] = (
        enriched["episode_delivery_valid_order_count"]
        == enriched["episode_order_count"]
    ) & enriched["maximum_observed_delivery_timestamp"].notna()
    enriched["episode_estimate_complete"] = (
        enriched["episode_estimate_valid_order_count"]
        == enriched["episode_order_count"]
    ) & enriched["maximum_observed_estimated_delivery_timestamp"].notna()
    enriched["episode_completion_timestamp"] = enriched[
        "maximum_observed_delivery_timestamp"
    ].where(enriched["episode_delivery_complete"])
    enriched["episode_actual_delivery_days"] = (
        enriched["episode_completion_timestamp"]
        - enriched["episode_start_timestamp"]
    ).dt.total_seconds() / 86_400
    enriched["episode_estimated_delivery_days"] = (
        enriched["maximum_observed_estimated_delivery_timestamp"]
        - enriched["episode_start_timestamp"]
    ).dt.total_seconds() / 86_400
    enriched.loc[
        ~enriched["episode_estimate_complete"], "episode_estimated_delivery_days"
    ] = np.nan
    return enriched


def _next_strict_future_starts(episodes: pd.DataFrame) -> pd.Series:
    """Find the first later episode start strictly after each index timestamp."""
    result = pd.Series(pd.NaT, index=episodes.index, dtype="datetime64[ns]")
    for _, group in episodes.groupby("customer_unique_id", sort=False):
        starts = group["episode_start_timestamp"].to_numpy(dtype="datetime64[ns]")
        indices = group.index.to_numpy()
        for row_index, index_timestamp in zip(indices, group["index_timestamp"]):
            if pd.isna(index_timestamp):
                continue
            position = int(
                np.searchsorted(
                    starts,
                    np.datetime64(index_timestamp.to_datetime64()),
                    side="right",
                )
            )
            if position < len(starts):
                result.at[row_index] = pd.Timestamp(starts[position])
    return result


def validate_temporal_index(
    frame: pd.DataFrame, horizons_days: tuple[int, ...]
) -> None:
    """Assert the Phase 1B leakage, observability, and labelling invariants."""
    for horizon in horizons_days:
        outcome = f"repeat_within_{horizon}d"
        followup = f"full_followup_{horizon}d"
        labelled = frame[outcome].notna()
        positive = frame[outcome].eq(1).fillna(False)
        negative = frame[outcome].eq(0).fillna(False)
        observable = frame["primary_index_eligible"] & frame[followup]
        assert not (labelled & ~observable).any(), f"{outcome} labelled without eligibility/follow-up"
        assert not (negative & ~frame[followup]).any(), f"{outcome}=0 without full follow-up"
        assert not (positive & (frame["next_future_episode_start_timestamp"] <= frame["index_timestamp"])).any()
        horizon_end = frame["index_timestamp"] + pd.to_timedelta(horizon, unit="D")
        assert not (positive & (frame["next_future_episode_start_timestamp"] > horizon_end)).any()
        assert frame.loc[~observable, outcome].isna().all(), f"Censored {outcome} must be missing"
    assert frame.loc[~frame["primary_index_eligible"], [f"repeat_within_{h}d" for h in horizons_days]].isna().all().all()


def build_temporal_index(
    customers: pd.DataFrame,
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    config: TemporalDesignConfig,
) -> TemporalDesignResult:
    """Build the deterministic Phase 1B episode/index artifact on source copies."""
    joined = prepare_delivered_purchase_events(customers, orders)
    valid_events = joined.loc[
        joined["customer_unique_id"].notna() & joined["purchase_timestamp"].notna(),
        ["order_id", "customer_id", "customer_unique_id", "purchase_timestamp"],
    ].copy()
    observation_end = valid_events["purchase_timestamp"].max()
    episodes, assignments = build_purchase_episodes(
        valid_events,
        order_items,
        threshold_seconds=float(config.purchase_episode_minutes * 60),
    )
    episodes = _episode_delivery_fields(episodes, assignments, orders)
    episodes = episodes.sort_values(
        ["customer_unique_id", "episode_index"], kind="mergesort"
    ).reset_index(drop=True)
    episodes["next_episode_start_timestamp"] = episodes.groupby(
        "customer_unique_id", sort=False
    )["episode_start_timestamp"].shift(-1)
    episodes["index_timestamp"] = episodes["episode_completion_timestamp"]
    episodes["has_valid_index_timestamp"] = episodes["index_timestamp"].notna()
    episodes["has_purchase_before_episode_completion"] = (
        episodes["episode_delivery_complete"]
        & episodes["next_episode_start_timestamp"].notna()
        & (
            episodes["next_episode_start_timestamp"]
            < episodes["episode_completion_timestamp"]
        )
    )
    episodes["primary_index_eligible"] = (
        episodes["episode_delivery_complete"]
        & episodes["has_valid_index_timestamp"]
        & ~episodes["has_purchase_before_episode_completion"]
    )
    episodes["next_future_episode_start_timestamp"] = _next_strict_future_starts(
        episodes
    )

    for horizon in config.all_horizons_days:
        followup_column = f"full_followup_{horizon}d"
        outcome_column = f"repeat_within_{horizon}d"
        horizon_end = episodes["index_timestamp"] + pd.to_timedelta(horizon, unit="D")
        episodes[followup_column] = (
            episodes["has_valid_index_timestamp"] & (horizon_end <= observation_end)
        )
        observable = episodes["primary_index_eligible"] & episodes[followup_column]
        positive = (
            observable
            & episodes["next_future_episode_start_timestamp"].notna()
            & (episodes["next_future_episode_start_timestamp"] > episodes["index_timestamp"])
            & (episodes["next_future_episode_start_timestamp"] <= horizon_end)
        )
        outcome = pd.Series(pd.NA, index=episodes.index, dtype="Int64")
        outcome.loc[observable] = 0
        outcome.loc[positive] = 1
        episodes[outcome_column] = outcome

    primary_horizon = config.primary_outcome_horizon_days
    episodes["primary_outcome_observable"] = (
        episodes["primary_index_eligible"]
        & episodes[f"full_followup_{primary_horizon}d"]
    )
    validate_temporal_index(episodes, config.all_horizons_days)

    in_transit = episodes.loc[episodes["has_purchase_before_episode_completion"]].copy()
    in_transit["purchase_lead_before_completion_days"] = (
        in_transit["episode_completion_timestamp"]
        - in_transit["next_episode_start_timestamp"]
    ).dt.total_seconds() / 86_400
    complete_count = int(episodes["episode_delivery_complete"].sum())
    in_transit_audit = {
        "affected_episode_count": int(len(in_transit)),
        "affected_customer_count": int(in_transit["customer_unique_id"].nunique()),
        "percentage_of_delivery_complete_episodes": (
            float(len(in_transit) / complete_count * 100) if complete_count else None
        ),
        "purchase_lead_before_completion": _describe_days(
            in_transit["purchase_lead_before_completion_days"]
        ),
    }

    eligible_counts = episodes.loc[episodes["primary_index_eligible"]].groupby(
        "customer_unique_id"
    ).size()
    customer_observation_audit = {
        "customers_with_eligible_observations": int(eligible_counts.size),
        "customers_with_multiple_eligible_observations": int(
            (eligible_counts > 1).sum()
        ),
        "maximum_eligible_observations_for_one_customer": (
            int(eligible_counts.max()) if eligible_counts.size else 0
        ),
        "mean_eligible_observations_per_contributing_customer": (
            float(eligible_counts.mean()) if eligible_counts.size else None
        ),
        "distribution": {
            str(count): int(customers_count)
            for count, customers_count in eligible_counts.value_counts().sort_index().items()
        },
    }

    summary: dict[str, Any] = {
        "total_delivered_orders": int(len(joined)),
        "total_purchase_episodes": int(len(episodes)),
        "total_customers": int(episodes["customer_unique_id"].nunique()),
        "delivery_complete_episodes": complete_count,
        "in_transit_repurchase_exclusions": int(
            episodes["has_purchase_before_episode_completion"].sum()
        ),
        "primary_index_eligible_episodes": int(
            episodes["primary_index_eligible"].sum()
        ),
        "observation_end_timestamp": observation_end.isoformat(),
        "horizons": {},
    }
    for horizon in config.all_horizons_days:
        observable = episodes["primary_index_eligible"] & episodes[
            f"full_followup_{horizon}d"
        ]
        outcome = episodes[f"repeat_within_{horizon}d"]
        positive_count = int((outcome == 1).sum())
        negative_count = int((outcome == 0).sum())
        summary["horizons"][str(horizon)] = {
            "observable_count": int(observable.sum()),
            "right_censored_eligible_count": int(
                (episodes["primary_index_eligible"] & ~episodes[f"full_followup_{horizon}d"]).sum()
            ),
            "positive_count": positive_count,
            "negative_count": negative_count,
            "positive_rate_percent": (
                float(positive_count / int(observable.sum()) * 100)
                if observable.any()
                else None
            ),
        }

    data_quality = {
        "missing_purchase_timestamp_count": int(
            joined["order_purchase_timestamp"].isna().sum()
        ),
        "unparsable_purchase_timestamp_count": int(
            (
                joined["order_purchase_timestamp"].notna()
                & joined["purchase_timestamp"].isna()
            ).sum()
        ),
        "unmapped_customer_identity_count": int(
            joined["customer_unique_id"].isna().sum()
        ),
        "duplicate_order_id_count": int(joined["order_id"].duplicated().sum()),
        "delivery_incomplete_episode_count": int(
            (~episodes["episode_delivery_complete"]).sum()
        ),
        "estimate_incomplete_episode_count": int(
            (~episodes["episode_estimate_complete"]).sum()
        ),
        "episode_item_totals_missing_count": int(
            episodes["item_price_total"].isna().sum()
        ),
    }
    return TemporalDesignResult(
        temporal_index=episodes,
        observation_end_timestamp=observation_end,
        summary=summary,
        in_transit_audit=in_transit_audit,
        customer_observation_audit=customer_observation_audit,
        data_quality=data_quality,
        config=config,
    )


def write_temporal_index(result: TemporalDesignResult, output_path: str | Path) -> Path:
    """Write the temporal-design artifact as CSV without additional dependencies."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = result.temporal_index.copy()
    frame["order_ids"] = frame["order_ids"].map(lambda values: "|".join(map(str, values)))
    frame.to_csv(path, index=False)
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


def render_temporal_design_report(result: TemporalDesignResult) -> str:
    """Render the Phase 1B temporal-design audit as Markdown."""
    config = result.config
    summary = result.summary
    lines = [
        "# Olist Phase 1B Temporal-Design Audit",
        "",
        "These rules operationalise the Brazilian Olist proxy dataset and do not establish Malaysian behavioural timing or causal effects.",
        "",
        "## 1. Purpose and evidence boundary",
        "",
        "This report documents the frozen temporal design, delivery-completion index, follow-up observability, and repeat-purchase labels. It is not a calibration model or Malaysian validation exercise.",
        "",
        "## 2. Frozen primary methodological rules",
        "",
        f"- Persistent identity: `customer_unique_id`.",
        f"- Realised purchase: delivered order.",
        f"- Primary purchase episode: sequential chain grouping within {config.purchase_episode_minutes} minutes.",
        f"- Primary outcome horizon: {config.primary_outcome_horizon_days} days.",
        f"- Sensitivity horizons: {', '.join(map(str, config.sensitivity_outcome_horizons_days))} days.",
        "",
        "## 3. Purchase-episode definition",
        "",
        "Exact purchase timestamps are grouped sequentially against the immediately previous delivered order. Raw orders and timestamps are retained unchanged.",
        "",
        "## 4. Index-timestamp definition",
        "",
        "`index_timestamp = episode_completion_timestamp`. The modelling index therefore occurs only after completed delivery experience is observable.",
        "",
        "## 5. Delivery-completion rule",
        "",
        "An episode is delivery-complete only when every constituent order has a valid customer-delivery timestamp. Completion is the maximum constituent delivery timestamp; missing timestamps are never imputed.",
        "",
        "## 6. In-transit repurchase audit",
        "",
    ]
    lines += _table(
        ["Metric", "Value"],
        [[key, value] for key, value in result.in_transit_audit.items() if key != "purchase_lead_before_completion"],
    )
    lines += ["", "### Purchase lead before completion", ""]
    lines += _table(
        ["Statistic", "Value"],
        [[key, value] for key, value in result.in_transit_audit["purchase_lead_before_completion"].items()],
    )
    lines += [
        "",
        "Affected episodes are retained in the artifact but are not eligible primary indices.",
        "",
        "## 7. Observation-end timestamp",
        "",
        f"The outcome observation end is the latest valid delivered purchase-event timestamp: `{result.observation_end_timestamp.isoformat()}`.",
        "",
        "## 8. Follow-up eligibility",
        "",
        "Primary index eligibility requires complete delivery, a valid completion/index timestamp, and no later purchase episode beginning before completion.",
        "",
        "## 9. Right-censoring counts",
        "",
    ]
    lines += _table(
        ["Horizon days", "Observable", "Right-censored eligible"],
        [[horizon, values["observable_count"], values["right_censored_eligible_count"]] for horizon, values in summary["horizons"].items()],
    )
    lines += [
        "",
        "**The 180-day primary outcome is assigned only where the full 180-day follow-up window is observable.**",
        "",
        "**Right-censored observations are not labelled as non-repeaters.**",
        "",
    ]
    for number, horizon in (("10", 180), ("11.1", 90), ("11.2", 270)):
        values = summary["horizons"][str(horizon)]
        title = "Primary 180-day outcome" if horizon == 180 else f"{horizon}-day sensitivity outcome"
        lines += [f"## {number}. {title}", ""]
        lines += _table(
            ["Observable", "Positive", "Negative", "Positive rate %"],
            [[values["observable_count"], values["positive_count"], values["negative_count"], values["positive_rate_percent"]]],
        ) + [""]
    lines += ["## 12. Multiple observations per customer", ""]
    lines += _table(
        ["Metric", "Value"],
        [[key, value] for key, value in result.customer_observation_audit.items() if key != "distribution"],
    )
    lines += ["", "Later regression must account for repeated observations within customers; row-level independence is not assumed.", ""]
    lines += [
        "## 13. Leakage-control rules",
        "",
        "Predictors and customer state must be computable from information observable at or before `index_timestamp`. Future purchases, deliveries, reviews, statuses, and prices are prohibited from predictors. RFM and a final RFM lookback are not implemented.",
        "",
        "**The modelling index occurs after the latest eligible purchase episode has completed delivery, preventing future delivery information from entering the lagged delivery predictor.**",
        "",
        "## 14. Missing and ineligible reasons",
        "",
    ]
    reason_rows = [
        ["Delivery-incomplete episodes", result.data_quality["delivery_incomplete_episode_count"]],
        ["In-transit later purchase", summary["in_transit_repurchase_exclusions"]],
        ["Primary eligible episodes", summary["primary_index_eligible_episodes"]],
    ]
    lines += _table(["Reason/status", "Count"], reason_rows)
    lines += ["", "## 15. Data-quality findings", ""]
    lines += _table(
        ["Metric", "Value"], [[key, value] for key, value in result.data_quality.items()]
    )
    lines += [
        "",
        "## 16. Methodological limitations",
        "",
        "The five-minute episode and 180-day horizon are operational modelling choices supported by proxy-data diagnostics, not claims about Malaysian shopping sessions or causal behaviour. Multiple-order episode delivery fields use maximum completion and maximum order-level lateness; final calibration feature design remains separate.",
        "",
        "## 17. Handoff to Phase 2",
        "",
        "This artifact freezes temporal alignment and outcome observability only. Phase 2 may build historical features subject to the strict index-time leakage boundary. No RFM, regression, calibration, or simulation is implemented here.",
        "",
    ]
    return "\n".join(lines)


def write_temporal_design_report(
    result: TemporalDesignResult, output_path: str | Path
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_temporal_design_report(result), encoding="utf-8")
    return path


def run_temporal_design(
    data_dir: str | Path, config: TemporalDesignConfig
) -> TemporalDesignResult:
    directory = Path(data_dir)
    return build_temporal_index(
        load_olist_table(directory, OLIST_FILES["customers"]),
        load_olist_table(directory, OLIST_FILES["orders"]),
        load_olist_table(directory, OLIST_FILES["order_items"]),
        config,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--config", type=Path, default=Path("configs/temporal_design.yaml")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/processed/olist_temporal_index.csv")
    )
    parser.add_argument(
        "--report", type=Path, default=Path("outputs/reports/olist_temporal_design_audit.md")
    )
    args = parser.parse_args(argv)
    try:
        config = TemporalDesignConfig.from_yaml(args.config)
        result = run_temporal_design(args.data_dir, config)
        output = write_temporal_index(result, args.output)
        report = write_temporal_design_report(result, args.report)
    except (FileNotFoundError, ValueError, AssertionError) as exc:
        parser.exit(2, f"Temporal design failed: {exc}\n")
    print(f"Temporal index written to: {output}")
    print(f"Temporal-design report written to: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
