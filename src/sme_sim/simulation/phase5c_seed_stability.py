from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Mapping, Sequence

import numpy as np
import pandas as pd


CANDIDATE_SEEDS: tuple[int, ...] = tuple(range(51001, 51041))
CHECKPOINTS: tuple[int, ...] = (5, 10, 20, 30, 40)
PRIMARY_SCENARIOS: tuple[str, ...] = ("P0_D0", "P-10_D-5", "P+10_D+5")
PRIMARY_QUANTITIES: tuple[str, ...] = (
    "baseline_retention",
    "delta_retention_favorable",
    "delta_retention_adverse",
)

DEFAULT_ABSOLUTE_TOLERANCE = 0.001
DEFAULT_Z_95 = 1.96


@dataclass(frozen=True)
class StabilitySummary:
    quantity: str
    checkpoint_n: int
    mean: float
    sd: float
    mcse: float
    mc_95_half_width: float
    previous_checkpoint_n: int | None
    previous_checkpoint_mean: float | None
    absolute_drift: float | None
    precision_pass: bool
    drift_pass: bool | None


@dataclass(frozen=True)
class Phase5CDecision:
    final_seed_count: int
    extend_to_40: bool
    stability_limitation: bool
    failed_quantities_at_30: tuple[str, ...]
    failed_quantities_at_40: tuple[str, ...]


def validate_seed_registry(
    seeds: Sequence[int], *, expected: Sequence[int] = CANDIDATE_SEEDS,
) -> tuple[int, ...]:
    values = tuple(int(seed) for seed in seeds)
    expected_values = tuple(int(seed) for seed in expected)
    if values != expected_values:
        raise ValueError(
            "Seed registry must match the frozen Phase 5C registry exactly: "
            f"{expected_values[0]}-{expected_values[-1]}"
        )
    if len(set(values)) != len(values):
        raise ValueError("Seed registry contains duplicates")
    return values


def checkpoint_seed_prefix(
    checkpoint_n: int, *, seeds: Sequence[int] = CANDIDATE_SEEDS,
) -> tuple[int, ...]:
    seed_values = validate_seed_registry(seeds)
    if checkpoint_n not in CHECKPOINTS:
        raise ValueError(f"Unsupported checkpoint: {checkpoint_n}")
    return seed_values[:checkpoint_n]


def validate_run_frame(
    frame: pd.DataFrame,
    *,
    required_scenarios: Sequence[str] = PRIMARY_SCENARIOS,
    allowed_seeds: Sequence[int] = CANDIDATE_SEEDS,
) -> None:
    required_columns = {"scenario_id", "seed", "retention_rate_52w"}
    missing = sorted(required_columns - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    unknown_scenarios = sorted(
        set(frame["scenario_id"].dropna().astype(str)) - set(required_scenarios)
    )
    if unknown_scenarios:
        raise ValueError(f"Unexpected scenarios: {unknown_scenarios}")
    unknown_seeds = sorted(
        set(int(seed) for seed in frame["seed"]) - set(int(seed) for seed in allowed_seeds)
    )
    if unknown_seeds:
        raise ValueError(f"Unexpected seeds: {unknown_seeds}")
    duplicates = frame.duplicated(subset=["scenario_id", "seed"], keep=False)
    if bool(duplicates.any()):
        repeated = frame.loc[duplicates, ["scenario_id", "seed"]].to_dict("records")
        raise ValueError(f"Duplicate scenario/seed results: {repeated}")
    if frame["retention_rate_52w"].isna().any():
        raise ValueError("retention_rate_52w contains missing values")
    retention = frame["retention_rate_52w"].astype(float)
    if (~np.isfinite(retention)).any():
        raise ValueError("retention_rate_52w contains non-finite values")
    if ((retention < 0.0) | (retention > 1.0)).any():
        raise ValueError("retention_rate_52w must lie in [0, 1]")


def _scenario_series_for_checkpoint(
    frame: pd.DataFrame, *, scenario_id: str, checkpoint_n: int,
) -> pd.Series:
    seeds = checkpoint_seed_prefix(checkpoint_n)
    subset = (
        frame.loc[
            frame["scenario_id"].astype(str).eq(scenario_id)
            & frame["seed"].isin(seeds),
            ["seed", "retention_rate_52w"],
        ]
        .copy()
        .sort_values("seed")
    )
    expected = pd.DataFrame({"seed": list(seeds)})
    merged = expected.merge(subset, on="seed", how="left", validate="one_to_one")
    if merged["retention_rate_52w"].isna().any():
        missing = merged.loc[merged["retention_rate_52w"].isna(), "seed"].tolist()
        raise ValueError(f"Missing {scenario_id} results for checkpoint {checkpoint_n}: {missing}")
    return pd.Series(
        merged["retention_rate_52w"].astype(float).to_numpy(),
        index=merged["seed"].astype(int).to_numpy(),
        name=scenario_id,
    )


def build_primary_quantity_series(
    frame: pd.DataFrame,
    *,
    checkpoint_n: int,
    baseline_scenario: str = "P0_D0",
    favorable_scenario: str = "P-10_D-5",
    adverse_scenario: str = "P+10_D+5",
) -> dict[str, pd.Series]:
    validate_run_frame(frame)
    baseline = _scenario_series_for_checkpoint(
        frame, scenario_id=baseline_scenario, checkpoint_n=checkpoint_n,
    )
    favorable = _scenario_series_for_checkpoint(
        frame, scenario_id=favorable_scenario, checkpoint_n=checkpoint_n,
    )
    adverse = _scenario_series_for_checkpoint(
        frame, scenario_id=adverse_scenario, checkpoint_n=checkpoint_n,
    )
    if not baseline.index.equals(favorable.index) or not baseline.index.equals(adverse.index):
        raise ValueError("Paired scenario results are not aligned by identical seed")
    return {
        "baseline_retention": baseline,
        "delta_retention_favorable": favorable - baseline,
        "delta_retention_adverse": adverse - baseline,
    }


def summarize_quantity(
    values: Sequence[float] | pd.Series | np.ndarray,
    *,
    quantity: str,
    checkpoint_n: int,
    previous_checkpoint_mean: float | None,
    previous_checkpoint_n: int | None,
    tolerance: float = DEFAULT_ABSOLUTE_TOLERANCE,
    z_value: float = DEFAULT_Z_95,
) -> StabilitySummary:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if len(array) != checkpoint_n:
        raise ValueError(
            f"Expected {checkpoint_n} values for checkpoint {checkpoint_n}, received {len(array)}"
        )
    if len(array) < 2:
        raise ValueError("At least two values are required to estimate Monte Carlo SD")
    if not np.isfinite(array).all():
        raise ValueError("values contain non-finite observations")
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    mean = float(np.mean(array))
    sd = float(np.std(array, ddof=1))
    mcse = float(sd / sqrt(checkpoint_n))
    half_width = float(z_value * mcse)
    if previous_checkpoint_mean is None:
        drift = None
        drift_pass = None
        if previous_checkpoint_n is not None:
            raise ValueError(
                "previous_checkpoint_n must be None when previous_checkpoint_mean is None"
            )
    else:
        if previous_checkpoint_n is None:
            raise ValueError(
                "previous_checkpoint_n is required when previous_checkpoint_mean is supplied"
            )
        drift = float(abs(mean - previous_checkpoint_mean))
        drift_pass = bool(drift <= tolerance)
    return StabilitySummary(
        quantity=quantity,
        checkpoint_n=checkpoint_n,
        mean=mean,
        sd=sd,
        mcse=mcse,
        mc_95_half_width=half_width,
        previous_checkpoint_n=previous_checkpoint_n,
        previous_checkpoint_mean=previous_checkpoint_mean,
        absolute_drift=drift,
        precision_pass=bool(half_width <= tolerance),
        drift_pass=drift_pass,
    )


def compute_checkpoint_summaries(
    frame: pd.DataFrame,
    *,
    executed_checkpoints: Sequence[int],
    tolerance: float = DEFAULT_ABSOLUTE_TOLERANCE,
    z_value: float = DEFAULT_Z_95,
) -> pd.DataFrame:
    if not executed_checkpoints:
        raise ValueError("executed_checkpoints cannot be empty")
    checkpoints = tuple(int(value) for value in executed_checkpoints)
    if tuple(sorted(set(checkpoints))) != checkpoints:
        raise ValueError("executed_checkpoints must be sorted and unique")
    if any(value not in CHECKPOINTS for value in checkpoints):
        raise ValueError(f"Checkpoints must be drawn from {CHECKPOINTS}")
    validate_run_frame(frame)
    rows: list[dict[str, object]] = []
    previous_means: dict[str, tuple[int, float]] = {}
    for checkpoint_n in checkpoints:
        quantity_series = build_primary_quantity_series(frame, checkpoint_n=checkpoint_n)
        for quantity in PRIMARY_QUANTITIES:
            previous = previous_means.get(quantity)
            previous_n = previous[0] if previous else None
            previous_mean = previous[1] if previous else None
            summary = summarize_quantity(
                quantity_series[quantity],
                quantity=quantity,
                checkpoint_n=checkpoint_n,
                previous_checkpoint_mean=previous_mean,
                previous_checkpoint_n=previous_n,
                tolerance=tolerance,
                z_value=z_value,
            )
            rows.append({
                "quantity": summary.quantity,
                "checkpoint_n": summary.checkpoint_n,
                "mean": summary.mean,
                "sd": summary.sd,
                "mcse": summary.mcse,
                "mc_95_half_width": summary.mc_95_half_width,
                "previous_checkpoint_n": summary.previous_checkpoint_n,
                "previous_checkpoint_mean": summary.previous_checkpoint_mean,
                "absolute_drift": summary.absolute_drift,
                "precision_pass": summary.precision_pass,
                "drift_pass": summary.drift_pass,
            })
            previous_means[quantity] = (checkpoint_n, summary.mean)
    return pd.DataFrame(rows)


def decide_final_seed_count(stability: pd.DataFrame) -> Phase5CDecision:
    required_columns = {"quantity", "checkpoint_n", "precision_pass", "drift_pass"}
    missing = sorted(required_columns - set(stability.columns))
    if missing:
        raise ValueError(f"Missing required stability columns: {missing}")

    def failures_for(checkpoint_n: int) -> tuple[str, ...]:
        subset = stability.loc[stability["checkpoint_n"].eq(checkpoint_n)].copy()
        if set(subset["quantity"]) != set(PRIMARY_QUANTITIES):
            raise ValueError(
                f"Checkpoint {checkpoint_n} must contain exactly {PRIMARY_QUANTITIES}"
            )
        precision_ok = subset["precision_pass"].map(bool)
        drift_ok = subset["drift_pass"].map(
            lambda value: bool(value) if pd.notna(value) else False
        )
        failed = subset.loc[(~precision_ok) | (~drift_ok), "quantity"].tolist()
        return tuple(sorted(str(value) for value in failed))

    if 30 not in set(stability["checkpoint_n"]):
        raise ValueError("Checkpoint 30 is required before making the Phase 5C decision")
    failed_30 = failures_for(30)
    if not failed_30:
        return Phase5CDecision(30, False, False, (), ())
    if 40 not in set(stability["checkpoint_n"]):
        return Phase5CDecision(40, True, False, failed_30, ())
    failed_40 = failures_for(40)
    return Phase5CDecision(40, True, bool(failed_40), failed_30, failed_40)


def summarize_secondary_metrics(
    frame: pd.DataFrame,
    *,
    checkpoint_n: int,
    metrics: Sequence[str] = (
        "purchases_per_customer",
        "opportunity_conversion_rate",
        "total_repeat_purchases",
        "retained_customer_count",
        "opportunities_per_customer",
    ),
) -> pd.DataFrame:
    validate_run_frame(frame)
    seeds = checkpoint_seed_prefix(checkpoint_n)
    missing_metrics = [metric for metric in metrics if metric not in frame.columns]
    if missing_metrics:
        raise ValueError(f"Missing secondary metric columns: {missing_metrics}")
    subset = frame.loc[
        frame["scenario_id"].isin(PRIMARY_SCENARIOS) & frame["seed"].isin(seeds)
    ].copy()
    rows: list[dict[str, object]] = []
    for scenario_id in PRIMARY_SCENARIOS:
        scenario = subset.loc[subset["scenario_id"].eq(scenario_id)]
        if len(scenario) != checkpoint_n:
            raise ValueError(
                f"Scenario {scenario_id} requires {checkpoint_n} rows, found {len(scenario)}"
            )
        for metric in metrics:
            values = scenario[metric].astype(float).to_numpy()
            if not np.isfinite(values).all():
                raise ValueError(f"{metric} contains non-finite values")
            rows.append({
                "scenario_id": scenario_id,
                "checkpoint_n": checkpoint_n,
                "metric": metric,
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "sd": float(np.std(values, ddof=1)),
                "minimum": float(np.min(values)),
                "maximum": float(np.max(values)),
            })
    return pd.DataFrame(rows)


def validate_phase5d_reuse_metadata(
    rows: pd.DataFrame, *, expected_values: Mapping[str, object],
) -> None:
    for field, expected in expected_values.items():
        if field not in rows.columns:
            raise ValueError(f"Missing provenance field required for reuse: {field}")
        unique_values = rows[field].drop_duplicates().tolist()
        if unique_values != [expected]:
            raise ValueError(
                f"Phase 5D reuse mismatch for {field}: expected {expected!r}, observed {unique_values!r}"
            )
