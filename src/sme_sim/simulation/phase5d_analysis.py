"""Frozen Phase 5D matrix validation and descriptive aggregation."""

from __future__ import annotations

from math import sqrt
from typing import Mapping

import numpy as np
import pandas as pd


PRIMARY_SCENARIOS: tuple[tuple[str, float, float], ...] = (
    ("P-10_D0", -0.10, 0.0), ("P-5_D0", -0.05, 0.0),
    ("P0_D0", 0.0, 0.0), ("P+5_D0", 0.05, 0.0),
    ("P+10_D0", 0.10, 0.0), ("P0_D-5", 0.0, -5.0),
    ("P0_D-2", 0.0, -2.0), ("P0_D+2", 0.0, 2.0),
    ("P0_D+5", 0.0, 5.0), ("P-10_D-5", -0.10, -5.0),
    ("P-10_D+5", -0.10, 5.0), ("P+10_D-5", 0.10, -5.0),
    ("P+10_D+5", 0.10, 5.0),
)
SEEDS: tuple[int, ...] = tuple(range(51001, 51031))
_SCENARIO_MAP = {name: (price, delivery) for name, price, delivery in PRIMARY_SCENARIOS}
_METRICS = (
    "retention_rate_52w", "purchases_per_customer",
    "opportunity_conversion_rate", "total_repeat_purchases",
    "retained_customer_count", "opportunities_per_customer",
)


def validate_complete_matrix(frame: pd.DataFrame) -> None:
    required = {"scenario_id", "seed", "price_change", "delivery_shift_days", *_METRICS}
    missing = required - set(frame)
    if missing:
        raise ValueError(f"complete matrix missing fields: {sorted(missing)}")
    if frame.duplicated(["scenario_id", "seed"]).any():
        raise ValueError("duplicate scenario-seed combinations")
    expected = {(scenario, seed) for scenario in _SCENARIO_MAP for seed in SEEDS}
    observed = set(zip(frame["scenario_id"].astype(str), frame["seed"].astype(int)))
    if observed != expected:
        raise ValueError("complete matrix differs from frozen 13 x 30 registry")
    for scenario, (price, delivery) in _SCENARIO_MAP.items():
        subset = frame.loc[frame["scenario_id"].eq(scenario)]
        if not subset["price_change"].astype(float).eq(price).all() or not subset[
            "delivery_shift_days"
        ].astype(float).eq(delivery).all():
            raise ValueError(f"scenario values differ: {scenario}")


def validate_reuse_row(row: Mapping[str, object], expected: Mapping[str, object]) -> None:
    missing = sorted(set(expected) - set(row))
    if missing:
        raise ValueError(f"reuse row incomplete: {missing}")
    for field, value in expected.items():
        if row[field] != value:
            raise ValueError(f"reuse mismatch: {field}")


def _stats(values: pd.Series, prefix: str = "") -> dict[str, float | int]:
    array = values.astype(float).to_numpy()
    n = len(array)
    sd = float(np.std(array, ddof=1))
    return {
        f"{prefix}n": n, f"{prefix}mean": float(np.mean(array)),
        f"{prefix}median": float(np.median(array)), f"{prefix}sd": sd,
        f"{prefix}mcse": sd / sqrt(n), f"{prefix}minimum": float(np.min(array)),
        f"{prefix}maximum": float(np.max(array)),
        f"{prefix}q025": float(np.quantile(array, 0.025)),
        f"{prefix}q975": float(np.quantile(array, 0.975)),
    }


def summarize_scenarios(frame: pd.DataFrame) -> pd.DataFrame:
    validate_complete_matrix(frame)
    rows = []
    for scenario, price, delivery in PRIMARY_SCENARIOS:
        subset = frame.loc[frame["scenario_id"].eq(scenario)]
        row: dict[str, object] = {
            "scenario_id": scenario, "price_change": price,
            "delivery_shift_days": delivery,
            **_stats(subset["retention_rate_52w"]),
        }
        for metric in _METRICS[1:]:
            row[f"{metric}_mean"] = float(subset[metric].astype(float).mean())
        if "mean_repeat_purchases_among_retained_customers" in subset:
            row["mean_repeat_purchases_among_retained_customers_mean"] = float(
                subset["mean_repeat_purchases_among_retained_customers"].astype(float).mean()
            )
        if "delivery_difference_mean_days" in subset:
            available = subset["delivery_summary_available"].astype(bool)
            row["delivery_summary_seed_count"] = int(available.sum())
            row["delivery_difference_mean_days_mean"] = float(
                subset.loc[available, "delivery_difference_mean_days"].astype(float).mean()
            ) if available.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def build_paired_deltas(frame: pd.DataFrame) -> pd.DataFrame:
    validate_complete_matrix(frame)
    baseline = frame.loc[frame["scenario_id"].eq("P0_D0"), [
        "seed", "retention_rate_52w", "purchases_per_customer",
        "opportunity_conversion_rate",
    ]].rename(columns={
        "retention_rate_52w": "baseline_retention",
        "purchases_per_customer": "baseline_purchases_per_customer",
        "opportunity_conversion_rate": "baseline_conversion",
    })
    rows = frame.loc[~frame["scenario_id"].eq("P0_D0")].merge(
        baseline, on="seed", validate="many_to_one",
    )
    if len(rows) != 12 * 30:
        raise ValueError("reference pairing is incomplete")
    rows["delta_retention"] = rows["retention_rate_52w"] - rows["baseline_retention"]
    rows["delta_purchases_per_customer"] = rows["purchases_per_customer"] - rows["baseline_purchases_per_customer"]
    rows["delta_opportunity_conversion_rate"] = rows["opportunity_conversion_rate"] - rows["baseline_conversion"]
    return rows[["scenario_id", "seed", "delta_retention", "delta_purchases_per_customer", "delta_opportunity_conversion_rate"]]


def summarize_paired(paired: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scenario in [name for name in _SCENARIO_MAP if name != "P0_D0"]:
        values = paired.loc[paired["scenario_id"].eq(scenario), "delta_retention"]
        if len(values) != 30:
            raise ValueError("paired summary requires exactly 30 seeds")
        stats = _stats(values)
        rows.append({
            "scenario_id": scenario, "n_pairs": stats.pop("n"),
            **{f"difference_{key}": value for key, value in stats.items()},
            "count_positive": int((values > 0).sum()),
            "count_zero": int((values == 0).sum()),
            "count_negative": int((values < 0).sum()),
        })
    return pd.DataFrame(rows)


def build_corner_contrast(frame: pd.DataFrame) -> pd.DataFrame:
    validate_complete_matrix(frame)
    wide = frame.pivot(index="seed", columns="scenario_id", values="retention_rate_52w")
    contrast = (
        (wide["P+10_D+5"] - wide["P+10_D-5"])
        - (wide["P-10_D+5"] - wide["P-10_D-5"])
    )
    return contrast.rename("joint_corner_contrast").reset_index()

