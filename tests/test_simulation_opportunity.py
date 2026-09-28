"""Tests for bounded Phase 4B calibration opportunity tooling."""

from __future__ import annotations

import pandas as pd
import pytest

from sme_sim.random_utils import RandomStreamKey
from sme_sim.simulation.calibration_config import (
    OpportunityFamily,
    OpportunityMember,
    OpportunityRole,
)
from sme_sim.simulation.opportunity import (
    OpportunityContractError,
    draw_next_opportunity_time,
    generate_first_repeat_opportunities,
    summarize_opportunity_plausibility,
    validate_candidate_assumption_table,
)


def _shifted() -> OpportunityMember:
    return OpportunityMember(
        "shifted-a", OpportunityFamily.SHIFTED_EXPONENTIAL,
        OpportunityRole.PRIMARY, 14.0, 30.0, None,
    )


def _periodic() -> OpportunityMember:
    return OpportunityMember(
        "periodic-a", OpportunityFamily.DETERMINISTIC_PERIODIC,
        OpportunityRole.STRUCTURAL_SENSITIVITY, 14.0, None, 21.0,
    )


def test_shifted_exponential_is_keyed_and_strictly_after_eligibility() -> None:
    key = RandomStreamKey(42, 0, "A", 1, "opportunity_wait")
    eligibility = pd.Timestamp("2020-01-15")
    assert draw_next_opportunity_time(_shifted(), eligibility, key) > eligibility
    assert draw_next_opportunity_time(_shifted(), eligibility, key) == draw_next_opportunity_time(
        _shifted(), eligibility, key
    )


def test_periodic_time_is_eligibility_plus_interval_and_ignores_rng() -> None:
    eligibility = pd.Timestamp("2020-01-15")
    first = draw_next_opportunity_time(
        _periodic(), eligibility, RandomStreamKey(1, 0, "A", 1, "opportunity_wait")
    )
    second = draw_next_opportunity_time(
        _periodic(), eligibility, RandomStreamKey(999, 4, "A", 1, "opportunity_wait")
    )
    assert first == second == pd.Timestamp("2020-02-05")


def test_first_repeat_generation_is_order_independent_and_has_at_most_one_row_per_agent() -> None:
    agents = pd.DataFrame(
        {"customer_unique_id": ["A", "B"], "eligibility_not_before": pd.to_datetime(["2020-01-01", "2020-01-03"])}
    )
    first = generate_first_repeat_opportunities(agents, _shifted(), horizon_end=pd.Timestamp("2020-12-31"), master_seed=7, run_id=1)
    second = generate_first_repeat_opportunities(agents.iloc[::-1], _shifted(), horizon_end=pd.Timestamp("2020-12-31"), master_seed=7, run_id=1)
    pd.testing.assert_frame_equal(first, second)
    assert first["customer_unique_id"].is_unique


def test_unknown_family_is_rejected() -> None:
    member = _shifted()
    object.__setattr__(member, "family", "weekly")
    with pytest.raises(OpportunityContractError, match="family"):
        draw_next_opportunity_time(member, pd.Timestamp("2020-01-01"), RandomStreamKey(1, 0, "A", 1, "opportunity_wait"))


def test_plausibility_summary_is_descriptive_not_an_opportunity_fit() -> None:
    cohort = pd.DataFrame({"customer_unique_id": ["A", "B", "C"]})
    opportunities = pd.DataFrame(
        {"customer_unique_id": ["A", "A", "B"], "opportunity_time": pd.to_datetime(["2020-01-10", "2020-02-01", "2020-04-01"]), "t0": pd.to_datetime(["2020-01-01"] * 3)}
    )
    repeats = pd.DataFrame(
        {"customer_unique_id": ["A", "B"], "first_repeat_days": [9.0, 91.0]}
    )
    intervals = pd.Series([2.0, 10.0, 40.0], name="successful_interpurchase_days")
    summary = summarize_opportunity_plausibility(cohort, opportunities, repeats, intervals)
    assert summary.zero_opportunity_customers == 1
    assert summary.mean_opportunities_per_customer == pytest.approx(1.0)
    assert summary.repeat_proportion_90d == pytest.approx(1 / 3)
    assert summary.repeat_proportion_180d == pytest.approx(2 / 3)
    assert summary.short_successful_interval_count == 1
    assert summary.historical_intervals_are_opportunity_waits is False


def test_candidate_table_requires_assumption_labels_and_rejects_selection_fields() -> None:
    valid = pd.DataFrame(
        [
            {"member_id": "s1", "family": "shifted_exponential", "role": "primary", "cooldown_days": 14.0, "mean_wait_days": 30.0, "interval_days": None, "assumption_not_empirically_identified": True, "provenance": "researcher candidate informed by plausibility audit"},
            {"member_id": "p1", "family": "deterministic_periodic", "role": "sensitivity", "cooldown_days": 14.0, "mean_wait_days": None, "interval_days": 30.0, "assumption_not_empirically_identified": True, "provenance": "researcher candidate informed by plausibility audit"},
        ]
    )
    checked = validate_candidate_assumption_table(valid)
    assert checked["assumption_not_empirically_identified"].all()
    with pytest.raises(OpportunityContractError, match="selection field"):
        validate_candidate_assumption_table(valid.assign(score=[1, 2]))
    with pytest.raises(OpportunityContractError, match="not empirical"):
        validate_candidate_assumption_table(valid.assign(assumption_not_empirically_identified=False))
