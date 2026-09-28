from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType

import pandas as pd
import pytest

from sme_sim.simulation.calibration_config import OpportunityFamily, OpportunityRole
from sme_sim.simulation.decision_runtime import ScenarioInputs
from sme_sim.simulation.engine_config import (
    ClockConfig,
    PriceSensitivitySpec,
    SimulationEngineConfig,
    TraceConfig,
    TraceLevel,
)
from sme_sim.simulation.handoff import (
    BoundDeliverySensitivity,
    BoundOpportunityRegime,
    BoundPriceSensitivity,
    ValidatedSimulationHandoff,
)
from sme_sim.simulation.runtime_state import AgentStore, InitializedPopulation
from sme_sim.simulation.semantics import HistoryState
from sme_sim.simulation.state import CustomerState


def _prepared(*, seed: int = 7, trace_level: TraceLevel = TraceLevel.FULL):
    from sme_sim.simulation.engine import prepare_simulation_run

    regime = BoundOpportunityRegime(
        "periodic_c7_i30", OpportunityFamily.DETERMINISTIC_PERIODIC,
        OpportunityRole.STRUCTURAL_SENSITIVITY, 7.0, None, 30.0, "r" * 64, -1.0,
    )
    price = BoundPriceSensitivity("zero_effect", 0.0, "phase3d_scenario_controlled_reference")
    delivery = BoundDeliverySensitivity("central_refit", -0.02, "signed_delivery_difference_days")
    handoff = ValidatedSimulationHandoff(
        regime, price, delivery, pd.Timestamp("2018-03-02 15:00:37"), "c" * 64, 3,
        MappingProxyType({"handoff_manifest": "h" * 64}), False,
    )
    states = {
        "a": CustomerState("a", HistoryState.FIRST_PURCHASE, 0, -10.0, 0.0, 0, None, False),
        "b": CustomerState("b", HistoryState.RETURNING, 0, -20.0, 0.0, 0, -2.0, True),
        "c": CustomerState("c", HistoryState.RETURNING, 0, -5.0, 400.0, 0, 1.0, True),
    }
    population = InitializedPopulation(
        AgentStore(states), handoff.t0, handoff.cohort_identity_hash, len(states)
    )
    config = SimulationEngineConfig(
        1, ClockConfig(364, 7, 52, "half_open"), "global_min_heap",
        ("delivery_realization", "purchase_opportunity"),
        ("shifted_c7_m30", "shifted_c14_m60", "periodic_c7_i30", "periodic_c14_i60"),
        PriceSensitivitySpec("zero_effect", 0.0, "phase3d_scenario_controlled_reference"),
        TraceConfig(trace_level, 10000), MappingProxyType({}), MappingProxyType({}),
    )
    scenario = ScenarioInputs(0.0, price, delivery, 0.0)
    reference = pd.DataFrame({
        "source_order_id": ["x", "y"],
        "estimated_duration_days": [5.0, 8.0],
        "signed_deviation_days": [-1.0, 2.0],
        "actual_duration_days": [4.0, 10.0],
    })
    return prepare_simulation_run(
        config=config, handoff=handoff, initialization=population,
        delivery_reference=reference, scenario=scenario, master_seed=seed,
    )


def test_integrated_engine_replays_and_reconciles_closed_population() -> None:
    from sme_sim.simulation.engine import run_simulation

    prepared = _prepared()
    first = run_simulation(prepared)
    second = run_simulation(prepared)
    assert first == second
    assert len(first.weekly_metrics) == 52
    assert first.endpoint_convention == "half_open"
    assert first.run_metrics.initial_customer_count == 3
    assert first.run_metrics.realised_opportunity_count == sum(
        row.realised_opportunity_count for row in first.weekly_metrics
    )
    assert first.run_metrics.repeat_purchase_count == sum(
        row.repeat_purchase_count for row in first.weekly_metrics
    )
    assert first.diagnostics.invariant_checks
    assert len(first.final_states or ()) == 3
    assert all(state.agent_id in {"a", "b", "c"} for state in first.final_states or ())


def test_trace_observability_does_not_change_trajectory() -> None:
    from sme_sim.simulation.engine import run_simulation
    from sme_sim.simulation.trace import TraceCollector

    full_prepared = _prepared(trace_level=TraceLevel.FULL)
    none_prepared = replace(
        full_prepared,
        trace_collector=TraceCollector(level=TraceLevel.NONE, full_trace_max_records=10000),
    )
    full = run_simulation(full_prepared)
    none = run_simulation(none_prepared)
    assert full.run_identity == none.run_identity
    assert full.run_metrics == none.run_metrics
    assert full.weekly_metrics == none.weekly_metrics
    assert full.final_states == none.final_states
    assert full.trace_records
    assert none.trace_records == ()


def test_seed_changes_identity_and_no_outcome_or_fitted_intercept_is_consumed() -> None:
    one = _prepared(seed=1)
    two = _prepared(seed=2)
    assert one.identities.trajectory_identity != two.identities.trajectory_identity
    assert not hasattr(one, "outcome")
    assert not hasattr(one, "delivery_refit_intercept")


def test_preparation_rejects_bound_parameter_substitution() -> None:
    from sme_sim.simulation.engine import EngineContractError, prepare_simulation_run

    prepared = _prepared()
    bad = replace(
        prepared.scenario,
        delivery_sensitivity=replace(prepared.scenario.delivery_sensitivity, theta_delivery=9.0),
    )
    with pytest.raises(EngineContractError, match="delivery sensitivity"):
        prepare_simulation_run(
            config=prepared.config, handoff=prepared.handoff,
            initialization=prepared.initialization,
            delivery_reference=prepared.delivery_reference,
            scenario=bad, master_seed=prepared.master_seed,
        )
