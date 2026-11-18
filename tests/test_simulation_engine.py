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
        AgentStore(states), handoff.t0, handoff.cohort_identity_hash, len(states),
        regime.member_id, regime.regime_id,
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


def test_production_engine_golden_identity_and_metrics_remain_frozen() -> None:
    from sme_sim.simulation.engine import run_simulation

    result = run_simulation(_prepared(seed=7, trace_level=TraceLevel.FULL))
    assert result.run_identity == "eaac667f7d526834f2389aea7cb49b67fbbf3f4966cab673133496e8df595374"
    assert result.trajectory_identity == result.run_identity
    assert result.pairing_identity == "04cf4351d87c73b3d28f4ee6d06354254cc26b753fae6f7033c700a86e66d09c"
    assert result.run_metrics.initial_customer_count == 3
    assert result.run_metrics.realised_opportunity_count == 21
    assert result.run_metrics.repeat_purchase_count == 9
    assert result.run_metrics.retained_customer_count == 2
    assert result.run_metrics.realised_delivery_count == 9
    assert result.run_metrics.pending_delivery_count_at_end == 0
    assert len(result.trace_records) == 30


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
            delivery_reference=pd.DataFrame(
                [
                    {
                        "source_order_id": record.source_order_id,
                        "estimated_duration_days": record.estimated_duration_days,
                        "signed_deviation_days": record.signed_deviation_days,
                        "actual_duration_days": record.actual_duration_days,
                    }
                    for record in prepared.delivery_reference
                ]
            ),
            scenario=bad, master_seed=prepared.master_seed,
        )


def test_preparation_rejects_initialization_from_another_regime() -> None:
    from dataclasses import asdict

    from sme_sim.simulation.engine import EngineContractError, prepare_simulation_run

    prepared = _prepared()
    mismatched = replace(
        prepared.initialization,
        opportunity_registry_id="shifted_c7_m30",
        regime_id="another-regime",
    )
    with pytest.raises(EngineContractError, match="initialization opportunity regime"):
        prepare_simulation_run(
            config=prepared.config,
            handoff=prepared.handoff,
            initialization=mismatched,
            delivery_reference=pd.DataFrame(
                [asdict(record) for record in prepared.delivery_reference]
            ),
            scenario=prepared.scenario,
            master_seed=prepared.master_seed,
        )


def test_zero_effect_price_scenario_preserves_paired_delivery_trajectory() -> None:
    """Changing a behaviorally inert price lever must not perturb delivery RNG."""

    from dataclasses import asdict

    from sme_sim.simulation.engine import prepare_simulation_run, run_simulation

    baseline = _prepared(seed=23, trace_level=TraceLevel.FULL)
    changed_scenario = replace(baseline.scenario, price_adjustment=0.2)
    reference = (
        baseline.delivery_reference.copy(deep=True)
        if isinstance(baseline.delivery_reference, pd.DataFrame)
        else pd.DataFrame([asdict(record) for record in baseline.delivery_reference])
    )
    changed = prepare_simulation_run(
        config=baseline.config,
        handoff=baseline.handoff,
        initialization=baseline.initialization,
        delivery_reference=reference,
        scenario=changed_scenario,
        master_seed=baseline.master_seed,
        trace_level=TraceLevel.FULL,
    )
    first = run_simulation(baseline)
    second = run_simulation(changed)
    assert first.pairing_identity == second.pairing_identity
    assert first.trajectory_identity != second.trajectory_identity
    assert first.run_metrics == second.run_metrics
    assert first.final_states == second.final_states


def test_prepared_delivery_reference_is_not_publicly_mutable() -> None:
    prepared = _prepared()
    with pytest.raises((AttributeError, TypeError)):
        prepared.delivery_reference.loc[0, "signed_deviation_days"] = 999.0


def test_full_trace_contains_decision_inputs_and_delivery_linkage() -> None:
    from sme_sim.simulation.engine import run_simulation

    result = run_simulation(_prepared(seed=17, trace_level=TraceLevel.FULL))
    opportunities = [row for row in result.trace_records if row.event_type == "purchase_opportunity"]
    deliveries = [row for row in result.trace_records if row.event_type == "delivery_realization"]
    assert opportunities
    opportunity_fields = dict(opportunities[0].details)
    assert {
        "alpha", "theta_price", "theta_delivery", "price_exposure",
        "delivery_state_days", "delivery_state_available", "utility",
        "probability", "uniform_draw", "purchased", "purchase_id", "purchase_time",
    }.issubset(opportunity_fields)
    assert deliveries
    delivery_fields = dict(deliveries[0].details)
    assert {
        "originating_purchase_id", "originating_purchase_time",
        "signed_delivery_difference_days",
    }.issubset(delivery_fields)


def test_validation_instrumentation_is_behaviourally_neutral() -> None:
    from sme_sim.simulation.engine import prepare_simulation_run, run_simulation

    baseline_prepared = _prepared(seed=29, trace_level=TraceLevel.NONE)
    reference = pd.DataFrame(
        [
            {
                "source_order_id": row.source_order_id,
                "estimated_duration_days": row.estimated_duration_days,
                "signed_deviation_days": row.signed_deviation_days,
                "actual_duration_days": row.actual_duration_days,
            }
            for row in baseline_prepared.delivery_reference
        ]
    )
    instrumented_prepared = prepare_simulation_run(
        config=baseline_prepared.config,
        handoff=baseline_prepared.handoff,
        initialization=baseline_prepared.initialization,
        delivery_reference=reference,
        scenario=baseline_prepared.scenario,
        master_seed=baseline_prepared.master_seed,
        emit_final_states=True,
        trace_level=TraceLevel.NONE,
        validation_horizon_days=180.0,
    )

    baseline = run_simulation(baseline_prepared)
    instrumented = run_simulation(instrumented_prepared)

    assert instrumented.trajectory_identity == baseline.trajectory_identity
    assert instrumented.pairing_identity == baseline.pairing_identity
    assert instrumented.run_metrics == baseline.run_metrics
    assert instrumented.weekly_metrics == baseline.weekly_metrics
    assert instrumented.final_states == baseline.final_states
    assert baseline.validation_records is None
    assert instrumented.validation_records is not None
    assert len(instrumented.validation_records) == 3
    assert {row.initial_history_state for row in instrumented.validation_records} == {
        "first_purchase", "returning"
    }
