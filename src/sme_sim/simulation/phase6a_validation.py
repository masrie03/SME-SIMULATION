"""Pure pattern extraction and comparison helpers for Phase 6A."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance as _scipy_wasserstein


CUMULATIVE_HORIZONS = (30, 60, 90, 120, 180)
HISTORY_STATES = ("first_purchase", "returning")


def build_empirical_agent_patterns(
    initialization: pd.DataFrame,
    episodes: pd.DataFrame,
    *,
    t0: pd.Timestamp,
    horizon_days: int = 180,
) -> pd.DataFrame:
    """Return one leakage-safe 180-day empirical validation record per customer."""

    required_initial = {"customer_unique_id", "history_state", "initialization_t0"}
    required_episodes = {"customer_unique_id", "episode_start_timestamp"}
    if not required_initial.issubset(initialization.columns):
        raise ValueError("initialization is missing required validation fields")
    if not required_episodes.issubset(episodes.columns):
        raise ValueError("episode stream is missing required validation fields")
    ids = initialization["customer_unique_id"].astype(str)
    if ids.duplicated().any():
        raise ValueError("initialization customer identities must be unique")
    cutoff = pd.Timestamp(t0)
    observed_t0 = pd.to_datetime(initialization["initialization_t0"], errors="raise")
    if not observed_t0.eq(cutoff).all():
        raise ValueError("initialization does not use the approved T0")
    states = initialization["history_state"].astype(str)
    if not states.isin(HISTORY_STATES).all():
        raise ValueError("initialization contains an unsupported history state")
    starts = pd.to_datetime(episodes["episode_start_timestamp"], errors="raise")
    end = cutoff + pd.Timedelta(days=int(horizon_days))
    future = episodes.loc[
        episodes["customer_unique_id"].astype(str).isin(set(ids))
        & starts.gt(cutoff)
        & starts.le(end),
        ["customer_unique_id"],
    ].copy()
    future["customer_unique_id"] = future["customer_unique_id"].astype(str)
    future["first_repeat_day"] = (
        starts.loc[future.index] - cutoff
    ) / pd.Timedelta(days=1)
    grouped = future.groupby("customer_unique_id", sort=False)["first_repeat_day"].agg(
        first_repeat_day="min", repeat_count_180d="size"
    )
    output = pd.DataFrame(
        {
            "customer_unique_id": ids.to_numpy(),
            "initial_history_state": states.to_numpy(),
        }
    ).merge(grouped, left_on="customer_unique_id", right_index=True, how="left", validate="one_to_one")
    output["repeat_count_180d"] = output["repeat_count_180d"].fillna(0).astype(int)
    return output.sort_values("customer_unique_id", kind="mergesort").reset_index(drop=True)


def summarize_time_to_first_repeat(values: Iterable[float]) -> dict[str, float | int]:
    array = np.asarray(tuple(values), dtype=float)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError("time-to-first-repeat values must be non-empty and finite")
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "sd": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "p25": float(np.quantile(array, 0.25)),
        "p75": float(np.quantile(array, 0.75)),
        "p90": float(np.quantile(array, 0.90)),
        "p95": float(np.quantile(array, 0.95)),
    }


def wasserstein_distance(empirical: Iterable[float], simulated: Iterable[float]) -> float:
    left = np.asarray(tuple(empirical), dtype=float)
    right = np.asarray(tuple(simulated), dtype=float)
    if left.size == 0 or right.size == 0 or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Wasserstein inputs must be non-empty and finite")
    return float(_scipy_wasserstein(left, right))


def jensen_shannon_divergence(
    empirical: Sequence[float], simulated: Sequence[float]
) -> float:
    """Return base-2 Jensen-Shannon divergence, bounded by zero and one."""

    p = np.asarray(empirical, dtype=float)
    q = np.asarray(simulated, dtype=float)
    if p.shape != q.shape or p.ndim != 1 or p.size == 0:
        raise ValueError("Jensen-Shannon inputs must be same-length vectors")
    if (p < 0).any() or (q < 0).any() or p.sum() <= 0 or q.sum() <= 0:
        raise ValueError("Jensen-Shannon inputs must be non-negative distributions")
    p = p / p.sum()
    q = q / q.sum()
    midpoint = 0.5 * (p + q)

    def kl(left: np.ndarray, right: np.ndarray) -> float:
        mask = left > 0
        return float(np.sum(left[mask] * np.log2(left[mask] / right[mask])))

    return 0.5 * kl(p, midpoint) + 0.5 * kl(q, midpoint)


def summarize_agent_patterns(frame: pd.DataFrame, *, seed: int | None = None) -> dict[str, object]:
    required = {"initial_history_state", "first_repeat_day", "repeat_count_180d"}
    if not required.issubset(frame.columns) or frame.empty:
        raise ValueError("agent validation records are empty or incomplete")
    states = frame["initial_history_state"].astype(str)
    if not states.isin(HISTORY_STATES).all():
        raise ValueError("agent validation records contain an unsupported history state")
    counts = pd.to_numeric(frame["repeat_count_180d"], errors="raise").astype(int)
    if (counts < 0).any():
        raise ValueError("repeat counts must be non-negative")
    times = pd.to_numeric(frame["first_repeat_day"], errors="coerce")
    if ((counts.eq(0)) != times.isna()).any():
        raise ValueError("first-repeat time and repeat count disagree")
    population = len(frame)
    cumulative = {
        day: float(times.le(day).sum() / population) for day in CUMULATIVE_HORIZONS
    }
    categories = {
        "0": float(counts.eq(0).mean()),
        "1": float(counts.eq(1).mean()),
        "2+": float(counts.ge(2).mean()),
    }
    history: dict[str, dict[str, float | int]] = {}
    for state in HISTORY_STATES:
        mask = states.eq(state)
        n = int(mask.sum())
        repeaters = int((mask & counts.ge(1)).sum())
        history[state] = {
            "population_count": n,
            "repeat_count": repeaters,
            "repeat_rate": float(repeaters / n) if n else float("nan"),
        }
    return {
        "seed": seed,
        "population_count": population,
        "cumulative_rates": cumulative,
        "time_to_first_days": tuple(float(value) for value in times.dropna()),
        "repeat_count_proportions": categories,
        "history_state": history,
    }


def aggregate_pattern_evidence(
    empirical: dict[str, object], simulated: Sequence[dict[str, object]]
) -> dict[str, object]:
    if not simulated:
        raise ValueError("at least one simulated pattern summary is required")
    rows: list[dict[str, object]] = []
    for day in CUMULATIVE_HORIZONS:
        values = np.asarray([item["cumulative_rates"][day] for item in simulated], dtype=float)
        empirical_value = float(empirical["cumulative_rates"][day])
        rows.append({
            "pattern": "cumulative_first_repeat", "dimension": str(day),
            "evidence_role": (
                "CALIBRATION_BOUND_ENDPOINT" if day == 180 else "TEMPORAL_PATTERN_EVIDENCE"
            ),
            "empirical_value": empirical_value,
            "simulation_mean": float(values.mean()),
            "simulation_sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "simulation_min": float(values.min()), "simulation_max": float(values.max()),
            "simulation_q025": float(np.quantile(values, 0.025)),
            "simulation_q975": float(np.quantile(values, 0.975)),
            "absolute_difference": float(values.mean() - empirical_value),
        })
    empirical_distribution = [empirical["repeat_count_proportions"][key] for key in ("0", "1", "2+")]
    simulated_distribution = [
        float(np.mean([item["repeat_count_proportions"][key] for item in simulated]))
        for key in ("0", "1", "2+")
    ]
    for key, observed, modelled in zip(("0", "1", "2+"), empirical_distribution, simulated_distribution):
        rows.append({
            "pattern": "repeat_count_distribution", "dimension": key,
            "evidence_role": "PATTERN_EVIDENCE", "empirical_value": observed,
            "simulation_mean": modelled, "simulation_sd": float(np.std(
                [item["repeat_count_proportions"][key] for item in simulated], ddof=1
            )) if len(simulated) > 1 else 0.0,
            "simulation_min": float(min(item["repeat_count_proportions"][key] for item in simulated)),
            "simulation_max": float(max(item["repeat_count_proportions"][key] for item in simulated)),
            "simulation_q025": float(np.quantile([item["repeat_count_proportions"][key] for item in simulated], 0.025)),
            "simulation_q975": float(np.quantile([item["repeat_count_proportions"][key] for item in simulated], 0.975)),
            "absolute_difference": modelled - observed,
        })
    empirical_times = empirical["time_to_first_days"]
    simulated_times = tuple(value for item in simulated for value in item["time_to_first_days"])
    history_rows: list[dict[str, object]] = []
    empirical_rates = empirical["history_state"]
    for state in HISTORY_STATES:
        values = np.asarray([item["history_state"][state]["repeat_rate"] for item in simulated])
        history_rows.append({
            "history_state": state,
            "empirical_population_count": empirical_rates[state]["population_count"],
            "empirical_repeat_count": empirical_rates[state]["repeat_count"],
            "empirical_repeat_rate": empirical_rates[state]["repeat_rate"],
            "simulation_mean_repeat_rate": float(values.mean()),
            "simulation_sd_repeat_rate": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        })
    empirical_gap = float(empirical_rates["returning"]["repeat_rate"] - empirical_rates["first_purchase"]["repeat_rate"])
    gaps = np.asarray([
        item["history_state"]["returning"]["repeat_rate"]
        - item["history_state"]["first_purchase"]["repeat_rate"]
        for item in simulated
    ])
    return {
        "pattern_comparison": pd.DataFrame(rows),
        "history_state_comparison": pd.DataFrame(history_rows),
        "empirical_time_summary": summarize_time_to_first_repeat(empirical_times),
        "simulated_time_summary": summarize_time_to_first_repeat(simulated_times),
        "wasserstein_distance_days": wasserstein_distance(empirical_times, simulated_times),
        "jensen_shannon_divergence": jensen_shannon_divergence(empirical_distribution, simulated_distribution),
        "empirical_history_gap": empirical_gap,
        "simulation_mean_history_gap": float(gaps.mean()),
        "history_gap_discrepancy": float(gaps.mean() - empirical_gap),
    }
