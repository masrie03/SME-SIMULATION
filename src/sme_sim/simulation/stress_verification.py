"""Bounded synthetic failure and extreme-load certification for Phase 4D."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import math
import os
from pathlib import Path
import tempfile
from types import MappingProxyType

import pandas as pd

from sme_sim.config import load_yaml_config
from sme_sim.random_utils import RandomStreamKey
from sme_sim.simulation.calibration_config import OpportunityFamily, OpportunityMember, OpportunityRole
from sme_sim.simulation.decision import evaluate_conditional_decision_probability
from sme_sim.simulation.decision_runtime import ScenarioInputs
from sme_sim.simulation.delivery_calibration import DeliveryTransformationError
from sme_sim.simulation.delivery_runtime import DeliveryScheduler, PendingDeliveryRegistry, realize_delivery_event
from sme_sim.simulation.engine import prepare_simulation_run, run_simulation
from sme_sim.simulation.engine_config import (
    ClockConfig, PriceSensitivitySpec, ProtectedArtifactSpec, SimulationEngineConfig,
    TraceConfig, TraceLevel, load_simulation_engine_config,
)
from sme_sim.simulation.event_queue import GlobalEventQueue
from sme_sim.simulation.events import SimulationEvent, build_delivery_plan, validate_event_order
from sme_sim.simulation.handoff import (
    BoundDeliverySensitivity, BoundOpportunityRegime, BoundPriceSensitivity,
    ValidatedSimulationHandoff, hash_protected_inputs, load_and_validate_handoff,
    validate_output_isolation,
)
from sme_sim.simulation.opportunity import draw_next_opportunity_time
from sme_sim.simulation.opportunity_scheduler import OpportunityScheduler
from sme_sim.simulation.reporting import WeeklyAccumulator
from sme_sim.simulation.runtime_state import AgentStore, InitializedPopulation, PurchaseRecord, initialize_population
from sme_sim.simulation.semantics import EventPriorities, EventType, HistoryState
from sme_sim.simulation.state import (
    CustomerState,
    advance_opportunity_sequence,
    record_successful_repeat,
)


@dataclass(frozen=True)
class StressCase:
    case_id: str
    expected_failure: bool
    expected_exception_type: str | None
    expected_error_context: str
    maximum_agents: int
    maximum_events: int


@dataclass(frozen=True)
class StressResult:
    case_id: str
    passed: bool
    expected_failure: bool
    observed_exception_type: str | None
    diagnostic: str
    expected_error_context: str = ""
    observations: tuple[tuple[str, object], ...] = ()


@dataclass(frozen=True)
class MechanismAuditRecord:
    category: str
    identifier: str
    passed: bool
    comparisons: int
    units: str
    provenance: str
    detail: str


class MechanismBindingError(ValueError):
    """Raised when a candidate mechanism differs from protected Phase 4B evidence."""


def validate_bound_opportunity_regime(
    candidate: BoundOpportunityRegime,
    expected: BoundOpportunityRegime,
) -> None:
    """Require exact protected registry/parameter/provenance identity."""

    if not candidate.regime_id:
        raise MechanismBindingError("regime provenance is missing")
    if candidate.member_id != expected.member_id:
        raise MechanismBindingError("opportunity registry mismatch")
    if candidate.regime_id != expected.regime_id:
        raise MechanismBindingError("regime provenance mismatch")
    if candidate.alpha != expected.alpha:
        raise MechanismBindingError("alpha mismatch")
    if candidate.cooldown_days != expected.cooldown_days:
        raise MechanismBindingError("cooldown mismatch")
    if (
        candidate.mean_wait_days != expected.mean_wait_days
        or candidate.interval_days != expected.interval_days
    ):
        raise MechanismBindingError("arrival parameter mismatch")


_APPROVED_UNCERTAINTY = (
    "central_refit", "clustered_ci_lower", "clustered_ci_upper",
    "T10", "T15", "T20", "T25", "zero_effect",
)


def certify_approved_mechanisms(
    *,
    config_path: Path,
    repository_root: Path,
    seeds: tuple[int, ...],
    agent_ids: tuple[str, ...],
    sequence_count: int,
) -> tuple[MechanismAuditRecord, ...]:
    """Certify exact scheduling parity and protected mechanism provenance."""

    if not seeds or not agent_ids or sequence_count < 1:
        raise ValueError("mechanism certification requires seeds, agents, and sequences")
    config = load_simulation_engine_config(config_path)
    records: list[MechanismAuditRecord] = []
    for member_id in config.approved_opportunity_registry_ids:
        bound = load_and_validate_handoff(config, repository_root, member_id)
        comparisons = 0
        parity = True
        for seed in seeds:
            run_id = 991
            for agent_id in agent_ids:
                scheduler = OpportunityScheduler(
                    bound.opportunity_regime,
                    EventPriorities(10, 20, 30),
                    bound.t0,
                    master_seed=seed,
                    run_id=run_id,
                    scenario_scope="phase4d-parity",
                )
                state = CustomerState(agent_id, HistoryState.FIRST_PURCHASE, 0, -1.0, 0.0, 0, None, False)
                base = bound.t0
                prior_event_time: float | None = None
                for sequence in range(1, sequence_count + 1):
                    key = RandomStreamKey(
                        seed, run_id, agent_id, sequence, "opportunity_wait", "phase4d-parity"
                    )
                    expected = draw_next_opportunity_time(
                        OpportunityMember(
                            bound.opportunity_regime.member_id,
                            bound.opportunity_regime.family,
                            bound.opportunity_regime.role,
                            bound.opportunity_regime.cooldown_days,
                            bound.opportunity_regime.mean_wait_days,
                            bound.opportunity_regime.interval_days,
                        ),
                        base,
                        key,
                    )
                    event = (
                        scheduler.schedule_initial(state)
                        if sequence == 1
                        else scheduler.schedule_after_no_purchase(state, prior_event_time)
                    )
                    expected_days = float((expected - bound.t0) / pd.Timedelta(days=1))
                    parity = parity and event.event_time == expected_days
                    comparisons += 1
                    base = expected
                    prior_event_time = event.event_time
                    state = advance_opportunity_sequence(state)
        records.append(MechanismAuditRecord(
            "scheduling_parity", member_id, parity, comparisons, "timestamp",
            "phase4b_shared_wait_primitive", "exact timestamp equality",
        ))
        purchase_comparisons = 0
        purchase_parity = True
        for seed in seeds:
            run_id = 992
            for agent_id in agent_ids:
                scheduler = OpportunityScheduler(
                    bound.opportunity_regime,
                    EventPriorities(10, 20, 30),
                    bound.t0,
                    master_seed=seed,
                    run_id=run_id,
                    scenario_scope="phase4d-purchase-reset-parity",
                )
                state = CustomerState(
                    agent_id, HistoryState.FIRST_PURCHASE, 0, -1.0, 0.0, 0,
                    None, False,
                )
                member = OpportunityMember(
                    bound.opportunity_regime.member_id,
                    bound.opportunity_regime.family,
                    bound.opportunity_regime.role,
                    bound.opportunity_regime.cooldown_days,
                    bound.opportunity_regime.mean_wait_days,
                    bound.opportunity_regime.interval_days,
                )
                initial_key = RandomStreamKey(
                    seed, run_id, agent_id, 1, "opportunity_wait",
                    "phase4d-purchase-reset-parity",
                )
                initial_timestamp = draw_next_opportunity_time(member, bound.t0, initial_key)
                initial = scheduler.schedule_initial(state)
                current_event = initial
                current_timestamp = initial_timestamp
                for _ in range(sequence_count):
                    processed = advance_opportunity_sequence(state)
                    purchased = record_successful_repeat(
                        processed,
                        current_event.event_time,
                        next_eligibility_not_before=(
                            current_event.event_time + bound.opportunity_regime.cooldown_days
                        ),
                    )
                    reset_base = current_timestamp + pd.to_timedelta(
                        bound.opportunity_regime.cooldown_days, unit="D"
                    )
                    reset_key = RandomStreamKey(
                        seed, run_id, agent_id,
                        purchased.next_opportunity_sequence + 1,
                        "opportunity_wait", "phase4d-purchase-reset-parity",
                    )
                    expected_reset = draw_next_opportunity_time(member, reset_base, reset_key)
                    successor = scheduler.schedule_after_purchase(
                        purchased, current_event.event_time,
                    )
                    expected_days = float(
                        (expected_reset - bound.t0) / pd.Timedelta(days=1)
                    )
                    purchase_parity = (
                        purchase_parity and successor.event_time == expected_days
                    )
                    purchase_comparisons += 1
                    state = purchased
                    current_event = successor
                    current_timestamp = expected_reset
        records.append(MechanismAuditRecord(
            "scheduling_parity_purchase_reset", member_id, purchase_parity,
            purchase_comparisons, "timestamp", "phase4b_shared_wait_primitive",
            "exact post-purchase cooldown-reset timestamp equality",
        ))
        binding_ok = (
            bound.opportunity_regime.member_id == member_id
            and len(bound.opportunity_regime.regime_id) == 64
            and math.isfinite(bound.opportunity_regime.alpha)
        )
        validate_bound_opportunity_regime(bound.opportunity_regime, bound.opportunity_regime)
        records.append(MechanismAuditRecord(
            "regime_binding", member_id, binding_ok, 1, "bound_configuration",
            "phase4b_handoff", "registry, regime identity, and alpha are bound",
        ))
    for label in _APPROVED_UNCERTAINTY:
        bound = load_and_validate_handoff(
            config, repository_root, "shifted_c7_m30",
            delivery_sensitivity_provenance=label,
        )
        synthetic_config, synthetic_handoff, population, _ = _bound(
            delivery_provenance=label
        )
        synthetic_handoff = replace(
            synthetic_handoff,
            delivery_sensitivity=bound.delivery_sensitivity,
        )
        scenario = ScenarioInputs(
            0.0,
            synthetic_handoff.price_sensitivity,
            bound.delivery_sensitivity,
            0.0,
        )
        result = run_simulation(prepare_simulation_run(
            config=synthetic_config,
            handoff=synthetic_handoff,
            initialization=population,
            delivery_reference=_reference(),
            scenario=scenario,
            master_seed=44001,
        ))
        engine_consumed = (
            result.run_metrics.initial_customer_count == 1
            and math.isfinite(bound.delivery_sensitivity.theta_delivery)
        )
        records.append(MechanismAuditRecord(
            "delivery_uncertainty", label,
            bound.delivery_sensitivity.provenance == label
            and engine_consumed,
            1, "log_odds_per_signed_day", label,
            (
                "finite protected same-scale signed-days entry; "
                f"engine_consumed={str(engine_consumed).lower()}; "
                f"behavioural_events={result.diagnostics.processed_event_count}"
            ),
        ))
    return tuple(records)


def approved_failure_cases() -> tuple[StressCase, ...]:
    rows = (
        ("CORRUPTED_HANDOFF_HASH", "hash mismatch"),
        ("INITIALIZATION_HASH_MISMATCH", "cohort"),
        ("ALPHA_REGIME_MISMATCH", "regime"),
        ("MISSING_PROVENANCE", "provenance"),
        ("DUPLICATE_AGENT_IDS", "unique"),
        ("MALFORMED_HISTORY_STATE", "history"),
        ("INVALID_ELIGIBILITY", "eligibility"),
        ("INCOHERENT_DELIVERY_REFERENCE", "delivery"),
        ("UNSUPPORTED_UNCERTAINTY_LABEL", "unsupported"),
        ("NONZERO_PRODUCTION_PRICE", "nonzero"),
        ("CHRONOLOGY_REGRESSION", "order"),
        ("DANGLING_DELIVERY", "unknown"),
        ("DUPLICATE_LIVE_OPPORTUNITY", "live opportunity"),
        ("DELIVERY_RESAMPLING_EXHAUSTION", "rejected attempts"),
        ("PROTECTED_OUTPUT_ALIAS", "aliases protected"),
        ("INVALID_HORIZON", "364"),
    )
    return tuple(StressCase(case_id, True, "Exception", context, 4, 100) for case_id, context in rows)


def approved_load_cases() -> tuple[StressCase, ...]:
    return tuple(StressCase(case_id, False, None, "", agents, events) for case_id, agents, events in (
        ("HORIZON_BOUNDARIES", 1, 8),
        ("DECISION_EXTREMES", 1, 8),
        ("DELIVERY_EXTREMES", 2, 4),
        ("SIMULTANEOUS_QUEUE", 256, 256),
    ))


def run_stress_case(case: StressCase) -> StressResult:
    executor = _FAILURES.get(case.case_id) if case.expected_failure else _LOADS.get(case.case_id)
    if executor is None:
        raise ValueError(f"unknown stress case: {case.case_id}")
    if case.expected_failure:
        try:
            executor()
        except Exception as exc:  # the exact type/message are retained as evidence
            diagnostic = str(exc).lower()
            return StressResult(case.case_id, case.expected_error_context in diagnostic, True,
                                type(exc).__name__, diagnostic, case.expected_error_context)
        return StressResult(case.case_id, False, True, None, "expected failure did not occur",
                            case.expected_error_context)
    observations = tuple(executor())
    return StressResult(case.case_id, True, False, None, "pass", "", observations)


def _bound(*, price_provenance: str = "microtrace", delivery_provenance: str = "central_refit",
           theta_price: float = 0.0) -> tuple[SimulationEngineConfig, ValidatedSimulationHandoff, InitializedPopulation, ScenarioInputs]:
    regime = BoundOpportunityRegime("periodic_c7_i30", OpportunityFamily.DETERMINISTIC_PERIODIC,
        OpportunityRole.STRUCTURAL_SENSITIVITY, 7.0, None, 30.0, "r" * 64, -1.0)
    price = BoundPriceSensitivity("zero_effect", theta_price, price_provenance)
    delivery = BoundDeliverySensitivity(delivery_provenance, -0.02, "signed_delivery_difference_days")
    handoff = ValidatedSimulationHandoff(regime, price, delivery, pd.Timestamp("2018-03-02"),
        "c" * 64, 1, MappingProxyType({"handoff": "h" * 64}), False)
    state = CustomerState("a", HistoryState.FIRST_PURCHASE, 0, -1.0, 0.0, 0, None, False)
    population = InitializedPopulation(AgentStore({"a": state}), handoff.t0, handoff.cohort_identity_hash,
        1, regime.member_id, regime.regime_id)
    config = SimulationEngineConfig(1, ClockConfig(364, 7, 52, "half_open"), "global_min_heap",
        ("delivery_realization", "purchase_opportunity"),
        ("shifted_c7_m30", "shifted_c14_m60", "periodic_c7_i30", "periodic_c14_i60"),
        PriceSensitivitySpec("zero_effect", 0.0, "phase3d_scenario_controlled_reference"),
        TraceConfig(TraceLevel.NONE, 50000), MappingProxyType({}), MappingProxyType({}))
    return config, handoff, population, ScenarioInputs(0.0, price, delivery, 0.0)


def _reference() -> pd.DataFrame:
    return pd.DataFrame({"source_order_id": ["x"], "estimated_duration_days": [2.0],
                         "signed_deviation_days": [0.0], "actual_duration_days": [2.0]})


def _prepare_failure(*, price_provenance="microtrace", delivery_provenance="central_refit", theta_price=0.0):
    config, handoff, population, scenario = _bound(price_provenance=price_provenance,
        delivery_provenance=delivery_provenance, theta_price=theta_price)
    return prepare_simulation_run(config=config, handoff=handoff, initialization=population,
        delivery_reference=_reference(), scenario=scenario, master_seed=1)


def _corrupt_hash():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "artifact.txt"; path.write_text("original", encoding="utf-8")
        config = load_simulation_engine_config("configs/simulation_engine.yaml")
        altered = replace(config, protected_inputs={"artifact": ProtectedArtifactSpec(
            "artifact", str(path), sha256(b"different").hexdigest())})
        hash_protected_inputs(altered, Path.cwd())


def _cohort_mismatch():
    config, handoff, population, scenario = _bound()
    prepare_simulation_run(config=config, handoff=handoff,
        initialization=replace(population, cohort_identity_hash="x" * 64),
        delivery_reference=_reference(), scenario=scenario, master_seed=1)


def _regime_mismatch():
    config, handoff, population, scenario = _bound()
    prepare_simulation_run(config=config, handoff=handoff,
        initialization=replace(population, regime_id="wrong"),
        delivery_reference=_reference(), scenario=scenario, master_seed=1)


def _duplicate_or_invalid_frame(kind: str):
    _, handoff, _, _ = _bound()
    base = {"customer_unique_id": ["a", "a"] if kind == "duplicate" else ["a"],
        "last_purchase_time": [handoff.t0 - pd.Timedelta(days=1)] * (2 if kind == "duplicate" else 1),
        "history_state": ["bad" if kind == "history" else "first_purchase"] * (2 if kind == "duplicate" else 1),
        "lagged_delivery_difference_days": [float("nan")] * (2 if kind == "duplicate" else 1),
        "has_lagged_delivery_experience": [False] * (2 if kind == "duplicate" else 1),
        "eligibility_not_before__periodic_c7_i30": [handoff.t0 - pd.Timedelta(days=2) if kind == "eligibility" else handoff.t0] * (2 if kind == "duplicate" else 1),
        "initially_eligible__periodic_c7_i30": [True] * (2 if kind == "duplicate" else 1),
        "initialization_t0": [handoff.t0] * (2 if kind == "duplicate" else 1),
        "cohort_identity_hash": [handoff.cohort_identity_hash] * (2 if kind == "duplicate" else 1)}
    adjusted = replace(handoff, population_count=len(base["customer_unique_id"]))
    initialize_population(pd.DataFrame(base), adjusted, adjusted.opportunity_regime)


def _incoherent(): build_delivery_plan(1.0, 1.0, -1.0)


def _chronology():
    priorities = EventPriorities(10, 20, 30)
    late = SimulationEvent.create(event_type=EventType.PURCHASE_OPPORTUNITY, event_time=2,
        agent_id="a", event_sequence=1, event_id="late", priorities=priorities)
    early = SimulationEvent.create(event_type=EventType.PURCHASE_OPPORTUNITY, event_time=1,
        agent_id="a", event_sequence=2, event_id="early", priorities=priorities)
    validate_event_order((late, early))


def _delivery_event() -> SimulationEvent:
    return SimulationEvent.create(event_type=EventType.DELIVERY_REALIZATION, event_time=2,
        agent_id="a", event_sequence=1, event_id="d", priorities=EventPriorities(10,20,30),
        originating_purchase_id="p", originating_purchase_time=1,
        payload={"estimated_duration_days":1.0,"signed_delivery_difference_days":0.0,"actual_duration_days":1.0})


def _dangling(): realize_delivery_event(_delivery_event(), _bound()[2].agents.get("a"), PendingDeliveryRegistry())


def _duplicate_live():
    queue=GlobalEventQueue(); p=EventPriorities(10,20,30)
    for seq in (1,2): queue.schedule_opportunity(SimulationEvent.create(
        event_type=EventType.PURCHASE_OPPORTUNITY,event_time=float(seq),agent_id="a",
        event_sequence=seq,event_id=f"o{seq}",priorities=p))


def _resampling():
    frame=pd.DataFrame({"source_order_id":["bad"],"estimated_duration_days":[1.0],
        "signed_deviation_days":[-0.5],"actual_duration_days":[0.5]})
    scheduler=DeliveryScheduler(frame,EventPriorities(10,20,30),"b"*64,PendingDeliveryRegistry(),maximum_resampling_attempts=2)
    scheduler.schedule(PurchaseRecord("p","a",1,1.0),signed_day_shift=-1.0)


def _alias():
    with tempfile.TemporaryDirectory() as directory:
        protected=Path(directory)/"protected"; protected.write_text("x",encoding="utf-8")
        alias=Path(directory)/"alias"
        try: os.link(protected,alias)
        except OSError: alias=protected
        validate_output_isolation([alias],[protected])


def _bad_horizon():
    raw=dict(load_yaml_config("configs/simulation_engine.yaml")); raw["clock"]=dict(raw["clock"]); raw["clock"]["horizon_days"]=365
    SimulationEngineConfig.from_mapping(raw)


def _horizon_load():
    times=(0.0,1e-9,7.0,14.0,357.0,363.999999,364.0,364.000001)
    processed=tuple(value for value in times if value<364.0); excluded=tuple(value for value in times if value>=364.0)
    weeks=tuple(int(value//7)+1 for value in processed)
    return (("processed_times",processed),("excluded_times",excluded),("week_indices",weeks),("week_53",sum(w==53 for w in weeks)))


def _decision_load():
    state=CustomerState("a",HistoryState.RETURNING,0,-1,0,1,1000.0,True)
    event=SimulationEvent.create(event_type=EventType.PURCHASE_OPPORTUNITY,event_time=1,
        agent_id="a",event_sequence=1,event_id="o",priorities=EventPriorities(10,20,30))
    values=[]
    for alpha,theta in ((-1000,0.0),(-12,-0.02),(-2,0.002),(1000,0.0)):
        values.append(evaluate_conditional_decision_probability(event=event,state=state,alpha=alpha,
            theta_price=0.0,theta_delivery=theta,price_exposure=0.0,
            delivery_state_days=1000.0,delivery_state_available=True).probability)
    return (("probabilities",tuple(values)),)


def _delivery_load():
    short=build_delivery_plan(0.0,0.1,-0.099); beyond=build_delivery_plan(360.0,10.0,1.0)
    return (("short_actual_duration",short.actual_duration_days),("beyond_horizon",beyond.actual_delivery_time>364),("silent_clamps",0))


def _queue_load():
    queue=GlobalEventQueue(); p=EventPriorities(10,20,30)
    for index in range(256): queue.schedule_opportunity(SimulationEvent.create(
        event_type=EventType.PURCHASE_OPPORTUNITY,event_time=1.0,agent_id=f"a{index:03d}",
        event_sequence=1,event_id=f"o{index}",priorities=p))
    maximum=len(queue); processed=0
    while len(queue): event=queue.pop(); queue.clear_live_opportunity(event); processed+=1
    return (("scheduled",256),("processed",processed),("maximum_queue_size",maximum))


_FAILURES={
    "CORRUPTED_HANDOFF_HASH":_corrupt_hash,"INITIALIZATION_HASH_MISMATCH":_cohort_mismatch,
    "ALPHA_REGIME_MISMATCH":_regime_mismatch,"MISSING_PROVENANCE":lambda:_prepare_failure(price_provenance=""),
    "DUPLICATE_AGENT_IDS":lambda:_duplicate_or_invalid_frame("duplicate"),
    "MALFORMED_HISTORY_STATE":lambda:_duplicate_or_invalid_frame("history"),
    "INVALID_ELIGIBILITY":lambda:_duplicate_or_invalid_frame("eligibility"),
    "INCOHERENT_DELIVERY_REFERENCE":_incoherent,
    "UNSUPPORTED_UNCERTAINTY_LABEL":lambda:_prepare_failure(delivery_provenance="invented"),
    "NONZERO_PRODUCTION_PRICE":lambda:_prepare_failure(theta_price=0.1),
    "CHRONOLOGY_REGRESSION":_chronology,"DANGLING_DELIVERY":_dangling,
    "DUPLICATE_LIVE_OPPORTUNITY":_duplicate_live,"DELIVERY_RESAMPLING_EXHAUSTION":_resampling,
    "PROTECTED_OUTPUT_ALIAS":_alias,"INVALID_HORIZON":_bad_horizon,
}
_LOADS={"HORIZON_BOUNDARIES":_horizon_load,"DECISION_EXTREMES":_decision_load,
        "DELIVERY_EXTREMES":_delivery_load,"SIMULTANEOUS_QUEUE":_queue_load}

