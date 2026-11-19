"""Prepared-run API and deterministic Phase 4C global-heap event loop."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType

import pandas as pd

from sme_sim.simulation.decision_runtime import ScenarioInputs, process_opportunity_event
from sme_sim.simulation.delivery_runtime import (
    DeliveryScheduler,
    PendingDeliveryRegistry,
    realize_delivery_event,
)
from sme_sim.simulation.engine_config import SimulationEngineConfig, TraceLevel
from sme_sim.simulation.engine_rng import (
    EngineRandomService,
    RandomDomain,
    RunIdentities,
    derive_run_identities,
)
from sme_sim.simulation.event_queue import GlobalEventQueue
from sme_sim.simulation.handoff import ValidatedSimulationHandoff
from sme_sim.simulation.handoff import BoundPriceSensitivity
from sme_sim.simulation.opportunity_scheduler import OpportunityScheduler
from sme_sim.simulation.reporting import WeeklyAccumulator
from sme_sim.simulation.results import (
    SimulationDiagnostics,
    SimulationResult,
    ValidationAgentRecord,
)
from sme_sim.simulation.runtime_state import AgentStore, InitializedPopulation
from sme_sim.simulation.semantics import EventPriorities, EventType
from sme_sim.simulation.state import CustomerState
from sme_sim.simulation.trace import TraceCollector, TraceRecord


class EngineContractError(RuntimeError):
    """Raised when a prepared run would escape its protected regime."""


@dataclass(frozen=True)
class DeliveryReferenceRecord:
    source_order_id: str
    estimated_duration_days: float
    signed_deviation_days: float
    actual_duration_days: float


@dataclass(frozen=True)
class PreparedSimulationRun:
    config: SimulationEngineConfig
    handoff: ValidatedSimulationHandoff
    initialization: InitializedPopulation
    initial_states: tuple[CustomerState, ...]
    delivery_reference: tuple[DeliveryReferenceRecord, ...]
    scenario: ScenarioInputs
    master_seed: int
    identities: RunIdentities
    priorities: EventPriorities
    trace_collector: TraceCollector
    maximum_resampling_attempts: int
    emit_final_states: bool
    validation_horizon_days: float | None


def prepare_simulation_run(
    *,
    config: SimulationEngineConfig,
    handoff: ValidatedSimulationHandoff,
    initialization: InitializedPopulation,
    delivery_reference: pd.DataFrame,
    scenario: ScenarioInputs,
    master_seed: int,
    emit_final_states: bool = True,
    trace_level: TraceLevel | None = None,
    debug_agent_ids: tuple[str, ...] = (),
    approved_price_sensitivity: BoundPriceSensitivity | None = None,
    validation_horizon_days: float | None = None,
) -> PreparedSimulationRun:
    """Validate and freeze all inputs before any event is scheduled."""

    if initialization.population_count != len(initialization.agents):
        raise EngineContractError("initialization population is internally inconsistent")
    if initialization.population_count != handoff.population_count:
        raise EngineContractError("initialization population differs from the bound handoff")
    if initialization.cohort_identity_hash != handoff.cohort_identity_hash:
        raise EngineContractError("initialization cohort differs from the bound handoff")
    if initialization.t0 != handoff.t0:
        raise EngineContractError("initialization T0 differs from the bound handoff")
    if (
        initialization.opportunity_registry_id != handoff.opportunity_regime.member_id
        or initialization.regime_id != handoff.opportunity_regime.regime_id
    ):
        raise EngineContractError("initialization opportunity regime differs from handoff")
    expected_price = approved_price_sensitivity or handoff.price_sensitivity
    if scenario.price_sensitivity != expected_price:
        message = (
            "price sensitivity differs from the approved price sensitivity"
            if approved_price_sensitivity is not None
            else "price sensitivity differs from the protected handoff"
        )
        raise EngineContractError(message)
    if scenario.delivery_sensitivity != handoff.delivery_sensitivity:
        raise EngineContractError("delivery sensitivity differs from the protected handoff")
    if scenario.price_sensitivity.theta_price != 0.0 and approved_price_sensitivity is None:
        raise EngineContractError("nonzero production price sensitivity is not approved")
    if not scenario.price_sensitivity.provenance.strip():
        raise EngineContractError("price sensitivity provenance is missing")
    approved_delivery_provenance = {
        "central_refit", "clustered_ci_lower", "clustered_ci_upper",
        "T10", "T15", "T20", "T25", "zero_effect",
    }
    if scenario.delivery_sensitivity.provenance not in approved_delivery_provenance:
        raise EngineContractError("delivery sensitivity provenance is unsupported")
    if handoff.delivery_refit_intercept_simulator_consumable:
        raise EngineContractError("delivery nuisance intercept cannot enter the simulator")
    if handoff.opportunity_regime.member_id not in config.approved_opportunity_registry_ids:
        raise EngineContractError("opportunity member is not in the approved registry")
    if isinstance(master_seed, bool) or not isinstance(master_seed, int) or master_seed < 0:
        raise EngineContractError("master_seed must be a non-negative integer")
    if validation_horizon_days is not None and not (
        0.0 < float(validation_horizon_days) <= float(config.clock.horizon_days)
    ):
        raise EngineContractError("validation horizon must be positive and within the engine horizon")
    required_reference = {
        "source_order_id", "estimated_duration_days", "signed_deviation_days",
        "actual_duration_days",
    }
    if delivery_reference.empty or not required_reference.issubset(delivery_reference.columns):
        raise EngineContractError("delivery reference is empty or incomplete")

    behavioural = {
        "engine_schema_version": config.schema_version,
        "protected_hashes": dict(handoff.protected_hashes),
        "cohort_identity_hash": handoff.cohort_identity_hash,
        "opportunity_registry_id": handoff.opportunity_regime.member_id,
        "regime_id": handoff.opportunity_regime.regime_id,
        "alpha": handoff.opportunity_regime.alpha,
        "price_provenance": scenario.price_sensitivity.provenance,
        "theta_price": scenario.price_sensitivity.theta_price,
        "price_adjustment": scenario.price_adjustment,
        "delivery_provenance": scenario.delivery_sensitivity.provenance,
        "theta_delivery": scenario.delivery_sensitivity.theta_delivery,
        "delivery_shift_days": scenario.delivery_shift_days,
        "horizon_days": config.clock.horizon_days,
        "endpoint": config.clock.endpoint,
        "master_seed": master_seed,
        "rng_version": "sha256_seedsequence_v1",
    }
    pairing = {
        "engine_schema_version": config.schema_version,
        "cohort_identity_hash": handoff.cohort_identity_hash,
        "opportunity_registry_id": handoff.opportunity_regime.member_id,
        "regime_id": handoff.opportunity_regime.regime_id,
        "master_seed": master_seed,
        "rng_version": "sha256_seedsequence_v1",
    }
    identities = derive_run_identities(
        behavioural_inputs=behavioural,
        pairing_inputs=pairing,
        observability_inputs={"trace_level": (trace_level or config.trace.default_level).value},
    )
    level = trace_level or config.trace.default_level
    collector = TraceCollector(
        level=level,
        full_trace_max_records=config.trace.full_trace_max_records,
        debug_agent_ids=debug_agent_ids,
    )
    states = tuple(state for _, state in sorted(initialization.agents.items()))
    records = tuple(
        DeliveryReferenceRecord(
            source_order_id=str(row.source_order_id),
            estimated_duration_days=float(row.estimated_duration_days),
            signed_deviation_days=float(row.signed_deviation_days),
            actual_duration_days=float(row.actual_duration_days),
        )
        for row in delivery_reference.sort_values("source_order_id", kind="mergesort").itertuples(index=False)
    )
    protected_handoff = replace(
        handoff,
        protected_hashes=MappingProxyType(dict(handoff.protected_hashes)),
    )
    return PreparedSimulationRun(
        config=config,
        handoff=protected_handoff,
        initialization=initialization,
        initial_states=states,
        delivery_reference=records,
        scenario=scenario,
        master_seed=master_seed,
        identities=identities,
        priorities=EventPriorities(10, 20, 30),
        trace_collector=collector,
        maximum_resampling_attempts=100,
        emit_final_states=emit_final_states,
        validation_horizon_days=(
            None if validation_horizon_days is None else float(validation_horizon_days)
        ),
    )


def run_simulation(prepared: PreparedSimulationRun) -> SimulationResult:
    """Execute one immutable production run with dynamic delivery experience."""

    return _execute_simulation(
        prepared,
        update_behavioural_delivery_experience=True,
    )


def run_delivery_state_ablation(prepared: PreparedSimulationRun) -> SimulationResult:
    """Execute the evaluation-only field-specific delivery-state ablation."""

    return _execute_simulation(
        prepared,
        update_behavioural_delivery_experience=False,
    )


def _apply_delivery_state_policy(
    *,
    prior: CustomerState,
    candidate: CustomerState,
    update_behavioural_delivery_experience: bool,
) -> CustomerState:
    if update_behavioural_delivery_experience:
        return candidate
    return replace(
        candidate,
        lagged_delivery_difference_days=prior.lagged_delivery_difference_days,
        has_lagged_delivery_experience=prior.has_lagged_delivery_experience,
    )


def _execute_simulation(
    prepared: PreparedSimulationRun,
    *,
    update_behavioural_delivery_experience: bool,
) -> SimulationResult:
    """Execute the shared event loop under one explicit delivery-state policy."""

    states = AgentStore({state.agent_id: state for state in prepared.initial_states})
    queue = GlobalEventQueue()
    pending = PendingDeliveryRegistry()
    reporting = WeeklyAccumulator(initial_customer_count=len(states))
    trace = TraceCollector(
        level=prepared.trace_collector.level,
        full_trace_max_records=prepared.trace_collector.full_trace_max_records,
        debug_agent_ids=prepared.trace_collector.debug_agent_ids,
    )
    random = EngineRandomService(
        master_seed=prepared.master_seed,
        pairing_identity=prepared.identities.pairing_identity,
    )
    scheduler = OpportunityScheduler(
        prepared.handoff.opportunity_regime,
        prepared.priorities,
        prepared.handoff.t0,
        master_seed=prepared.master_seed,
        run_id=int(prepared.identities.pairing_identity[:16], 16),
        scenario_scope=prepared.identities.pairing_identity,
    )
    delivery = DeliveryScheduler(
        pd.DataFrame(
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
        prepared.priorities,
        prepared.identities.pairing_identity,
        pending,
        maximum_resampling_attempts=prepared.maximum_resampling_attempts,
    )

    for _, state in states.items():
        queue.schedule_opportunity(scheduler.schedule_initial(state))
    maximum_queue_size = len(queue)
    processed = 0
    previous_sort_key: tuple[float, int, str, int, str] | None = None
    validation = (
        {
            state.agent_id: [state.history_state.value, None, 0]
            for state in prepared.initial_states
        }
        if prepared.validation_horizon_days is not None
        else None
    )

    while queue.peek() is not None and queue.peek().event_time < prepared.config.clock.horizon_days:
        event = queue.pop()
        if previous_sort_key is not None and event.sort_key < previous_sort_key:
            raise EngineContractError("global event processing order regressed")
        previous_sort_key = event.sort_key
        processed += 1
        state = states.get(event.agent_id)
        if event.event_type is EventType.DELIVERY_REALIZATION:
            candidate = realize_delivery_event(event, state, pending)
            updated = _apply_delivery_state_policy(
                prior=state,
                candidate=candidate,
                update_behavioural_delivery_experience=(
                    update_behavioural_delivery_experience
                ),
            )
            states.replace(updated)
            reporting.record_delivery(
                event.event_time,
                signed_delivery_difference_days=float(
                    event.payload["signed_delivery_difference_days"]
                ),
            )
            trace.record(_trace_record(event, (
                ("realized", True),
                ("originating_purchase_id", event.originating_purchase_id),
                ("originating_purchase_time", event.originating_purchase_time),
                ("signed_delivery_difference_days", event.payload["signed_delivery_difference_days"]),
                ("estimated_duration_days", event.payload["estimated_duration_days"]),
                ("actual_duration_days", event.payload["actual_duration_days"]),
            )))
        elif event.event_type is EventType.PURCHASE_OPPORTUNITY:
            queue.clear_live_opportunity(event)
            outcome = process_opportunity_event(
                event,
                state,
                regime=prepared.handoff.opportunity_regime,
                scenario=prepared.scenario,
                run_identity=prepared.identities.trajectory_identity,
                expected_live_event_id=event.event_id,
                draw_uniform=lambda _key, e=event: random.uniform(
                    RandomDomain.PURCHASE_BERNOULLI, e.agent_id, e.event_sequence
                ),
            )
            states.replace(outcome.state)
            reporting.record_opportunity(event.agent_id, event.event_time, outcome.purchased)
            if outcome.purchase is not None:
                if (
                    validation is not None
                    and 0.0 < float(outcome.purchase.purchase_time)
                    <= float(prepared.validation_horizon_days)
                ):
                    record = validation[event.agent_id]
                    if record[1] is None:
                        record[1] = float(outcome.purchase.purchase_time)
                    record[2] = int(record[2]) + 1
                queue.schedule_delivery(
                    delivery.schedule(
                        outcome.purchase,
                        signed_day_shift=prepared.scenario.delivery_shift_days,
                    )
                )
                successor = scheduler.schedule_after_purchase(outcome.state, event.event_time)
            else:
                successor = scheduler.schedule_after_no_purchase(outcome.state, event.event_time)
            queue.schedule_opportunity(successor)
            trace.record(
                _trace_record(
                    event,
                    (
                        ("alpha", prepared.handoff.opportunity_regime.alpha),
                        ("theta_price", prepared.scenario.price_sensitivity.theta_price),
                        ("theta_delivery", prepared.scenario.delivery_sensitivity.theta_delivery),
                        ("price_exposure", outcome.decision.inputs.price_exposure),
                        ("delivery_state_days", outcome.decision.inputs.delivery_state_days),
                        ("delivery_state_available", outcome.decision.inputs.delivery_state_available),
                        ("utility", outcome.decision.utility),
                        ("probability", outcome.decision.probability),
                        ("uniform_draw", outcome.uniform_draw),
                        ("purchased", outcome.purchased),
                        ("purchase_id", None if outcome.purchase is None else outcome.purchase.purchase_id),
                        ("purchase_time", None if outcome.purchase is None else outcome.purchase.purchase_time),
                    ),
                )
            )
        else:  # pragma: no cover - queue rejects other production event types
            raise EngineContractError("unapproved event type reached production dispatch")
        maximum_queue_size = max(maximum_queue_size, len(queue))

    weeks, run_metrics = reporting.finalize(pending_delivery_count_at_end=pending.count)
    final_states = tuple(state for _, state in sorted(states.items())) if prepared.emit_final_states else None
    diagnostics = SimulationDiagnostics(
        processed_event_count=processed,
        maximum_queue_size=maximum_queue_size,
        rejected_delivery_draw_count=delivery.rejected_draw_count,
        invariant_checks=(
            "closed_population_conserved",
            "weekly_and_run_totals_reconcile",
            "one_live_opportunity_per_agent",
            "pending_deliveries_reconciled",
            "half_open_horizon_enforced",
        ),
        warnings=(),
    )
    validation_records = (
        tuple(
            ValidationAgentRecord(
                agent_id=agent_id,
                initial_history_state=str(values[0]),
                first_repeat_day=(None if values[1] is None else float(values[1])),
                repeat_count=int(values[2]),
            )
            for agent_id, values in sorted(validation.items())
        )
        if validation is not None
        else None
    )
    return SimulationResult(
        run_identity=prepared.identities.run_identity,
        trajectory_identity=prepared.identities.trajectory_identity,
        pairing_identity=prepared.identities.pairing_identity,
        regime_id=prepared.handoff.opportunity_regime.regime_id,
        cohort_identity_hash=prepared.handoff.cohort_identity_hash,
        artifact_hashes=tuple(sorted(prepared.handoff.protected_hashes.items())),
        seed=prepared.master_seed,
        horizon_days=float(prepared.config.clock.horizon_days),
        endpoint_convention=prepared.config.clock.endpoint,
        weekly_metrics=weeks,
        run_metrics=run_metrics,
        diagnostics=diagnostics,
        final_states=final_states,
        trace_records=trace.records(),
        validation_records=validation_records,
    )


def _trace_record(event: object, details: tuple[tuple[str, object], ...]) -> TraceRecord:
    return TraceRecord(
        event_time=float(event.event_time),
        event_type=event.event_type.value,
        agent_id=event.agent_id,
        event_id=event.event_id,
        details=details,
    )
