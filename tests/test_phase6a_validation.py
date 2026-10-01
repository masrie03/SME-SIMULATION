from __future__ import annotations

import math

import pandas as pd
import pytest

from sme_sim.simulation.phase6a_validation import (
    CUMULATIVE_HORIZONS,
    aggregate_pattern_evidence,
    build_empirical_agent_patterns,
    jensen_shannon_divergence,
    summarize_agent_patterns,
    summarize_time_to_first_repeat,
    wasserstein_distance,
)


T0 = pd.Timestamp("2018-03-02 15:00:37")


def test_empirical_patterns_reuse_exact_t0_window_and_history_state() -> None:
    initialization = pd.DataFrame(
        {
            "customer_unique_id": ["a", "b", "c", "d"],
            "history_state": ["first_purchase", "returning", "first_purchase", "returning"],
            "initialization_t0": [T0] * 4,
        }
    )
    episodes = pd.DataFrame(
        {
            "customer_unique_id": ["a", "a", "b", "c", "d", "d"],
            "episode_start_timestamp": [
                T0, T0 + pd.Timedelta(days=30), T0 + pd.Timedelta(days=60),
                T0 + pd.Timedelta(days=181), T0 + pd.Timedelta(days=1),
                T0 + pd.Timedelta(days=180),
            ],
        }
    )

    patterns = build_empirical_agent_patterns(initialization, episodes, t0=T0, horizon_days=180)

    assert tuple(CUMULATIVE_HORIZONS) == (30, 60, 90, 120, 180)
    indexed = patterns.set_index("customer_unique_id")
    assert indexed.loc["a", "first_repeat_day"] == 30.0
    assert indexed.loc["a", "repeat_count_180d"] == 1
    assert indexed.loc["b", "first_repeat_day"] == 60.0
    assert indexed.loc["c", "repeat_count_180d"] == 0
    assert indexed.loc["d", "repeat_count_180d"] == 2
    assert indexed.loc["d", "initial_history_state"] == "returning"


def test_pattern_distance_metrics_and_time_summary_are_exact() -> None:
    assert wasserstein_distance([1.0, 3.0], [2.0, 4.0]) == pytest.approx(1.0)
    assert jensen_shannon_divergence([0.5, 0.5, 0.0], [0.5, 0.0, 0.5]) == pytest.approx(0.5)
    summary = summarize_time_to_first_repeat([1.0, 2.0, 3.0, 4.0])
    assert summary["n"] == 4
    assert summary["mean"] == 2.5
    assert summary["median"] == 2.5
    assert summary["p25"] == 1.75
    assert summary["p75"] == 3.25
    assert math.isfinite(summary["sd"])


def test_empirical_patterns_reject_post_window_leakage_and_bad_population() -> None:
    initialization = pd.DataFrame(
        {
            "customer_unique_id": ["a", "a"],
            "history_state": ["first_purchase", "first_purchase"],
            "initialization_t0": [T0, T0],
        }
    )
    episodes = pd.DataFrame(
        {"customer_unique_id": ["a"], "episode_start_timestamp": [T0 + pd.Timedelta(days=1)]}
    )
    with pytest.raises(ValueError, match="unique"):
        build_empirical_agent_patterns(initialization, episodes, t0=T0, horizon_days=180)


def test_pattern_summary_and_aggregation_preserve_calibration_boundary() -> None:
    empirical_agents = pd.DataFrame(
        {
            "customer_unique_id": ["a", "b", "c", "d"],
            "initial_history_state": ["first_purchase", "first_purchase", "returning", "returning"],
            "first_repeat_day": [10.0, math.nan, 100.0, math.nan],
            "repeat_count_180d": [1, 0, 2, 0],
        }
    )
    simulated_agents = empirical_agents.rename(columns={"customer_unique_id": "agent_id"})
    empirical = summarize_agent_patterns(empirical_agents)
    simulated = [summarize_agent_patterns(simulated_agents, seed=51001)]
    evidence = aggregate_pattern_evidence(empirical, simulated)

    cumulative = evidence["pattern_comparison"]
    endpoint = cumulative.loc[
        cumulative["pattern"].eq("cumulative_first_repeat")
        & cumulative["dimension"].eq("180")
    ].iloc[0]
    assert endpoint["evidence_role"] == "CALIBRATION_BOUND_ENDPOINT"
    assert endpoint["empirical_value"] == 0.5
    assert endpoint["simulation_mean"] == 0.5
    repeat = evidence["pattern_comparison"].loc[
        evidence["pattern_comparison"]["pattern"].eq("repeat_count_distribution")
    ]
    assert set(repeat["dimension"]) == {"0", "1", "2+"}
    assert evidence["jensen_shannon_divergence"] == pytest.approx(0.0)
    assert evidence["wasserstein_distance_days"] == pytest.approx(0.0)


def test_summary_rejects_unknown_history_state() -> None:
    frame = pd.DataFrame(
        {
            "agent_id": ["a"],
            "initial_history_state": ["invented"],
            "first_repeat_day": [math.nan],
            "repeat_count_180d": [0],
        }
    )
    with pytest.raises(ValueError, match="history"):
        summarize_agent_patterns(frame, seed=51001)
