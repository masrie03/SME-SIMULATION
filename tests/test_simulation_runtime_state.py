from __future__ import annotations

from dataclasses import replace
import pandas as pd
import pytest

import sme_sim.simulation as simulation
from sme_sim.simulation.calibration_config import OpportunityFamily, OpportunityRole
from sme_sim.simulation.handoff import (
    BoundDeliverySensitivity,
    BoundOpportunityRegime,
    BoundPriceSensitivity,
    ValidatedSimulationHandoff,
)
from sme_sim.simulation.runtime_state import (
    RuntimeInitializationError,
    initialize_population,
    make_purchase_id,
)
from sme_sim.simulation.semantics import HistoryState


def bound():
    regime = BoundOpportunityRegime(
        "shifted_c7_m30", OpportunityFamily.SHIFTED_EXPONENTIAL,
        OpportunityRole.PRIMARY, 7.0, 30.0, None, "r" * 64, -6.0,
    )
    return ValidatedSimulationHandoff(
        regime,
        BoundPriceSensitivity("zero_effect", 0.0, "phase3d_scenario_controlled_reference"),
        BoundDeliverySensitivity("central_refit", -0.003, "signed_delivery_difference_days"),
        pd.Timestamp("2018-03-02 15:00:37"), "c" * 64, 2, {}, False,
    )


def frame() -> pd.DataFrame:
    handoff = bound()
    return pd.DataFrame(
        {
            "customer_unique_id": ["A", "B"],
            "last_purchase_time": ["2018-02-20 15:00:37", "2018-03-01 15:00:37"],
            "history_state": ["first_purchase", "returning"],
            "lagged_delivery_difference_days": [None, 0.0],
            "has_lagged_delivery_experience": [False, True],
            "eligibility_not_before__shifted_c7_m30": ["2018-02-27 15:00:37", "2018-03-08 15:00:37"],
            "initially_eligible__shifted_c7_m30": [True, False],
            "initialization_t0": [handoff.t0, handoff.t0],
            "cohort_identity_hash": [handoff.cohort_identity_hash] * 2,
        }
    )


def test_initialization_converts_exact_t0_relative_state() -> None:
    handoff = replace(bound(), population_count=2)
    population = initialize_population(frame(), handoff, handoff.opportunity_regime)
    first = population.agents.get("A")
    second = population.agents.get("B")
    assert population.t0 == handoff.t0
    assert len(population.agents) == 2
    assert first.last_purchase_time == -10.0
    assert first.eligibility_not_before == -3.0
    assert first.history_state is HistoryState.FIRST_PURCHASE
    assert first.has_lagged_delivery_experience is False
    assert first.lagged_delivery_difference_days is None
    assert second.eligibility_not_before == 6.0
    assert second.has_lagged_delivery_experience is True
    assert second.lagged_delivery_difference_days == 0.0
    assert second.simulated_repeat_count == second.next_opportunity_sequence == 0
    assert simulation.initialize_population is initialize_population


@pytest.mark.parametrize(
    "mutation, message",
    [
        (lambda data: data.assign(customer_unique_id=["A", "A"]), "unique"),
        (lambda data: data.assign(initialization_t0="2018-03-01"), "T0"),
        (lambda data: data.assign(last_purchase_time=["2018-03-03", "2018-03-01"]), "after T0"),
        (lambda data: data.assign(history_state=["unknown", "returning"]), "history_state"),
        (lambda data: data.assign(has_lagged_delivery_experience=[False, False]), "missing"),
        (lambda data: data.assign(repeat_within_180d=[0, 1]), "outcome"),
    ],
)
def test_initialization_rejects_invalid_or_leaking_rows(mutation, message) -> None:
    handoff = replace(bound(), population_count=2)
    with pytest.raises(RuntimeInitializationError, match=message):
        initialize_population(mutation(frame()), handoff, handoff.opportunity_regime)


def test_purchase_identity_is_stable_and_sensitive_to_all_identity_parts() -> None:
    base = make_purchase_id("run-a", "agent-a", 1)
    assert base == make_purchase_id("run-a", "agent-a", 1)
    assert len(base) == 64
    assert len({base, make_purchase_id("run-b", "agent-a", 1), make_purchase_id("run-a", "agent-b", 1), make_purchase_id("run-a", "agent-a", 2)}) == 4


def test_initialization_rejects_regime_different_from_handoff() -> None:
    handoff = replace(bound(), population_count=2)
    other = replace(
        handoff.opportunity_regime,
        member_id="shifted_c14_m60",
        regime_id="other-regime",
        cooldown_days=14.0,
        mean_wait_days=60.0,
    )
    altered = frame().assign(
        eligibility_not_before__shifted_c14_m60=[
            "2018-03-06 15:00:37", "2018-03-15 15:00:37"
        ],
        initially_eligible__shifted_c14_m60=[True, False],
    )
    with pytest.raises(RuntimeInitializationError, match="handoff"):
        initialize_population(altered, handoff, other)


def test_initially_eligible_flag_must_match_t0_boundary() -> None:
    handoff = replace(bound(), population_count=2)
    altered = frame().assign(initially_eligible__shifted_c7_m30=[False, False])
    with pytest.raises(RuntimeInitializationError, match="initially_eligible"):
        initialize_population(altered, handoff, handoff.opportunity_regime)
