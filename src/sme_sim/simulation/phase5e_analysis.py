"""Frozen Phase 5E robustness registries and descriptive analysis."""

from __future__ import annotations

from math import sqrt
from typing import Mapping

import numpy as np
import pandas as pd


PRICE_ASSUMPTIONS: dict[str, float] = {"low": -1.0, "central": -2.5, "high": -4.0}
DELIVERY_IDS: tuple[str, ...] = (
    "central_refit", "clustered_ci_lower", "clustered_ci_upper",
    "T10", "T15", "T20", "T25", "zero_effect",
)
OPPORTUNITY_REGIMES: tuple[str, ...] = (
    "shifted_c7_m30", "shifted_c14_m60", "periodic_c7_i30", "periodic_c14_i60",
)
SEEDS: tuple[int, ...] = tuple(range(51001, 51031))

_METRICS = (
    "retention_rate_52w", "purchases_per_customer", "opportunity_conversion_rate",
    "total_repeat_purchases", "retained_customer_count", "opportunities_per_customer",
)


def build_analytical_cells() -> pd.DataFrame:
    """Return only the three independently frozen robustness components."""

    rows: list[dict[str, object]] = []
    price_tokens = {-0.1: "m10", 0.0: "zero", 0.1: "p10"}
    for price_id, theta in PRICE_ASSUMPTIONS.items():
        reference = f"price__{price_id}__zero"
        for price_change in (-0.1, 0.0, 0.1):
            rows.append({
                "component": "price_uncertainty",
                "analytical_cell_id": f"price__{price_id}__{price_tokens[price_change]}",
                "reference_cell_id": reference,
                "theta_price_id": price_id,
                "theta_price_value": theta,
                "delivery_sensitivity_id": "central_refit",
                "opportunity_regime_id": "shifted_c7_m30",
                "context_id": "",
                "price_change": price_change,
                "delivery_shift_days": 0.0,
            })

    shift_tokens = {-5.0: "m5", 0.0: "zero", 5.0: "p5"}
    for delivery_id in DELIVERY_IDS:
        reference = f"delivery__{delivery_id}__zero"
        for shift in (-5.0, 0.0, 5.0):
            rows.append({
                "component": "delivery_uncertainty",
                "analytical_cell_id": f"delivery__{delivery_id}__{shift_tokens[shift]}",
                "reference_cell_id": reference,
                "theta_price_id": "central",
                "theta_price_value": -2.5,
                "delivery_sensitivity_id": delivery_id,
                "opportunity_regime_id": "shifted_c7_m30",
                "context_id": "",
                "price_change": 0.0,
                "delivery_shift_days": shift,
            })

    contexts = (
        ("REFERENCE", 0.0, 0.0),
        ("LOW_PRICE_NEGATIVE_DELIVERY_SHIFT", -0.1, -5.0),
        ("HIGH_PRICE_POSITIVE_DELIVERY_SHIFT", 0.1, 5.0),
    )
    for regime in OPPORTUNITY_REGIMES:
        reference = f"opportunity__{regime}__REFERENCE"
        for context_id, price_change, shift in contexts:
            rows.append({
                "component": "opportunity_robustness",
                "analytical_cell_id": f"opportunity__{regime}__{context_id}",
                "reference_cell_id": reference,
                "theta_price_id": "central",
                "theta_price_value": -2.5,
                "delivery_sensitivity_id": "central_refit",
                "opportunity_regime_id": regime,
                "context_id": context_id,
                "price_change": price_change,
                "delivery_shift_days": shift,
            })
    return pd.DataFrame(rows)


def validate_component_matrix(frame: pd.DataFrame, cells: pd.DataFrame, component: str) -> None:
    required = {"component", "analytical_cell_id", "seed", *_METRICS}
    missing = required - set(frame)
    if missing:
        raise ValueError(f"component matrix missing fields: {sorted(missing)}")
    if frame.duplicated(["analytical_cell_id", "seed"]).any():
        raise ValueError("duplicate analytical cell-seed rows")
    approved = set(cells.loc[cells["component"].eq(component), "analytical_cell_id"])
    expected = {(cell, seed) for cell in approved for seed in SEEDS}
    observed = set(zip(frame["analytical_cell_id"].astype(str), frame["seed"].astype(int)))
    if observed != expected or not frame["component"].astype(str).eq(component).all():
        raise ValueError(f"{component} matrix differs from its frozen registry")


def _stats(values: pd.Series) -> dict[str, float | int]:
    array = values.astype(float).to_numpy()
    n = len(array)
    sd = float(np.std(array, ddof=1))
    return {
        "n": n, "mean": float(np.mean(array)), "median": float(np.median(array)),
        "sd": sd, "mcse": sd / sqrt(n), "minimum": float(np.min(array)),
        "maximum": float(np.max(array)), "q025": float(np.quantile(array, 0.025)),
        "q975": float(np.quantile(array, 0.975)),
    }


def summarize_cells(frame: pd.DataFrame, cells: pd.DataFrame, component: str) -> pd.DataFrame:
    validate_component_matrix(frame, cells, component)
    rows: list[dict[str, object]] = []
    metadata = cells.loc[cells["component"].eq(component)].set_index("analytical_cell_id")
    for cell_id, group in frame.groupby("analytical_cell_id", sort=False):
        row = {"component": component, "analytical_cell_id": cell_id, **metadata.loc[cell_id].to_dict()}
        row.update(_stats(group["retention_rate_52w"]))
        for metric in _METRICS[1:]:
            row[f"{metric}_mean"] = float(group[metric].astype(float).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def build_paired_deltas(frame: pd.DataFrame, cells: pd.DataFrame, component: str) -> pd.DataFrame:
    validate_component_matrix(frame, cells, component)
    rows: list[pd.DataFrame] = []
    registry = cells.loc[cells["component"].eq(component)]
    for cell in registry.itertuples(index=False):
        if cell.analytical_cell_id == cell.reference_cell_id:
            continue
        current = frame.loc[frame["analytical_cell_id"].eq(cell.analytical_cell_id)].copy()
        reference = frame.loc[frame["analytical_cell_id"].eq(cell.reference_cell_id), [
            "seed", "retention_rate_52w", "purchases_per_customer", "opportunity_conversion_rate",
        ]].rename(columns={
            "retention_rate_52w": "reference_retention",
            "purchases_per_customer": "reference_purchases_per_customer",
            "opportunity_conversion_rate": "reference_conversion",
        })
        paired = current.merge(reference, on="seed", validate="one_to_one")
        if len(paired) != len(SEEDS):
            raise ValueError("paired simulation comparison is incomplete")
        paired["reference_cell_id"] = cell.reference_cell_id
        paired["delta_retention"] = paired["retention_rate_52w"] - paired["reference_retention"]
        paired["delta_purchases_per_customer"] = (
            paired["purchases_per_customer"] - paired["reference_purchases_per_customer"]
        )
        paired["delta_opportunity_conversion_rate"] = (
            paired["opportunity_conversion_rate"] - paired["reference_conversion"]
        )
        rows.append(paired[[
            "component", "analytical_cell_id", "reference_cell_id", "seed",
            "delta_retention", "delta_purchases_per_customer",
            "delta_opportunity_conversion_rate",
        ]])
    return pd.concat(rows, ignore_index=True)


def summarize_paired(paired: pd.DataFrame, cells: pd.DataFrame, component: str) -> pd.DataFrame:
    registry = cells.loc[cells["component"].eq(component)]
    expected_ids = set(registry.loc[
        registry["analytical_cell_id"].ne(registry["reference_cell_id"]), "analytical_cell_id"
    ])
    if set(paired["analytical_cell_id"]) != expected_ids:
        raise ValueError("paired summary differs from frozen contrasts")
    rows: list[dict[str, object]] = []
    for cell_id, group in paired.groupby("analytical_cell_id", sort=False):
        values = group["delta_retention"].astype(float)
        if len(values) != len(SEEDS) or group["seed"].nunique() != len(SEEDS):
            raise ValueError("paired summary requires exactly 30 matched seeds")
        stats = _stats(values)
        row: dict[str, object] = {
            "component": component, "analytical_cell_id": cell_id,
            "reference_cell_id": str(group["reference_cell_id"].iloc[0]),
            "n_pairs": stats.pop("n"),
            **{f"difference_{key}": value for key, value in stats.items()},
            "count_positive": int((values > 0).sum()),
            "count_zero": int((values == 0).sum()),
            "count_negative": int((values < 0).sum()),
        }
        for label, field in (
            ("purchases_per_customer", "delta_purchases_per_customer"),
            ("opportunity_conversion_rate", "delta_opportunity_conversion_rate"),
        ):
            secondary = _stats(group[field])
            secondary.pop("n")
            row.update({
                f"{label}_difference_{key}": value
                for key, value in secondary.items()
            })
        rows.append(row)
    return pd.DataFrame(rows)


def validate_reuse_row(row: Mapping[str, object], expected: Mapping[str, object]) -> None:
    missing = sorted(set(expected) - set(row))
    if missing:
        raise ValueError(f"reuse row incomplete: {missing}")
    for field, value in expected.items():
        if row[field] != value:
            raise ValueError(f"reuse mismatch: {field}")


def validate_zero_price_reconciliation(frame: pd.DataFrame) -> None:
    """Require actual behavioural equality for the three zero-price bindings."""

    zero_ids = ("price__low__zero", "price__central__zero", "price__high__zero")
    subset = frame.loc[frame["analytical_cell_id"].isin(zero_ids)].copy()
    expected = {(cell_id, seed) for cell_id in zero_ids for seed in SEEDS}
    observed = set(zip(subset["analytical_cell_id"].astype(str), subset["seed"].astype(int)))
    if observed != expected:
        raise ValueError("zero-price reconciliation is incomplete")
    fields = list(_METRICS)
    fields.extend(field for field in (
        "mean_repeat_purchases_among_retained_customers",
        "realised_delivery_count", "pending_delivery_count_at_end",
        "delivery_difference_valid_count", "delivery_difference_mean_days",
        "delivery_difference_min_days", "delivery_difference_max_days",
        "pairing_identity",
    ) if field in subset and subset[field].notna().all())
    for seed, group in subset.groupby("seed"):
        for field in fields:
            if group[field].nunique(dropna=False) != 1:
                raise ValueError(
                    f"zero-price reconciliation failed: seed={seed}, field={field}"
                )
