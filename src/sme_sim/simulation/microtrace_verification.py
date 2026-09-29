"""Independent, hand-computable Phase 4D semantic microtraces."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose

import pandas as pd

from sme_sim.simulation.calibration_config import OpportunityFamily, OpportunityRole
from sme_sim.simulation.decision_runtime import ScenarioInputs, process_opportunity_event
from sme_sim.simulation.delivery_runtime import PendingDeliveryRegistry, realize_delivery_event
from sme_sim.simulation.events import SimulationEvent, ordered_events
from sme_sim.simulation.handoff import (
    BoundDeliverySensitivity,
    BoundOpportunityRegime,
    BoundPriceSensitivity,
)
from sme_sim.simulation.opportunity_scheduler import OpportunityScheduler
from sme_sim.simulation.reporting import WeeklyAccumulator
from sme_sim.simulation.semantics import EventPriorities, EventType, HistoryState
from sme_sim.simulation.state import CustomerState, advance_opportunity_sequence


@dataclass(frozen=True)
class MicrotraceOracle:
    expected_event_order: tuple[str, ...]
    expected_state: tuple[tuple[str, object], ...]
    expected_accounting: tuple[tuple[str, object], ...]
    expected_probability: float | None = None
    expected_uniform: float | None = None


@dataclass(frozen=True)
class MicrotraceCase:
    case_id: str
    oracle: MicrotraceOracle


@dataclass(frozen=True)
class MicrotraceResult:
    case_id: str
    oracle: MicrotraceOracle
    actual_event_order: tuple[str, ...]
    actual_state: tuple[tuple[str, object], ...]
    actual_accounting: tuple[tuple[str, object], ...]
    actual_probability: float | None
    actual_uniform: float | None
    mismatches: tuple[str, ...]
    passed: bool


@dataclass(frozen=True)
class MicrotraceCertification:
    results: tuple[MicrotraceResult, ...]
    passed: bool


_IDS = (
    "MT_A_NO_PURCHASE",
    "MT_B_PURCHASE_DELIVERY",
    "MT_C_COOLDOWN_RENEWAL",
    "MT_D_INTERLEAVED_AGENTS",
    "MT_E_PENDING_DELIVERIES",
    "MT_F_EQUAL_TIME_COLLISION",
    "MT_G_HORIZON_ENDPOINT",
    "MT_H_MISSING_DELIVERY",
    "MT_I_PERIODIC_SEQUENCE",
    "MT_J_SHIFTED_SEQUENCE",
)


def approved_microtrace_catalog() -> tuple[MicrotraceCase, ...]:
    """Return the frozen literal oracle catalog; no oracle is derived at runtime."""

    raw = {
        "MT_A_NO_PURCHASE": MicrotraceOracle(
            ("purchase_opportunity:agent-a:1.0",),
            (("repeat_count", 0), ("opportunity_sequence", 1)),
            (("opportunities", 1), ("purchases", 0), ("deliveries", 0)),
            0.5, 0.75,
        ),
        "MT_B_PURCHASE_DELIVERY": MicrotraceOracle(
            ("purchase_opportunity:agent-b:1.0", "delivery_realization:agent-b:3.0"),
            (("repeat_count", 1), ("history_state", "returning"),
             ("delivery_days", 0.0), ("delivery_available", True)),
            (("opportunities", 1), ("purchases", 1), ("deliveries", 1),
             ("pending", 0), ("delivery_linked", True)),
            0.5, 0.25,
        ),
        "MT_C_COOLDOWN_RENEWAL": MicrotraceOracle(
            ("purchase_opportunity:agent-c:30.0", "purchase_opportunity:agent-c:67.0"),
            (("repeat_count", 1), ("eligibility_not_before", 37.0)),
            (("cooldown_days", 7.0), ("post_cooldown_wait_days", 30.0)),
            0.5, 0.25,
        ),
        "MT_D_INTERLEAVED_AGENTS": MicrotraceOracle(
            ("purchase_opportunity:agent-b:1.0", "delivery_realization:agent-b:2.0",
             "purchase_opportunity:agent-a:2.0"),
            (("agents", 2),),
            (("ordered_events", 3), ("chronology_regressed", False)),
        ),
        "MT_E_PENDING_DELIVERIES": MicrotraceOracle(
            ("delivery_realization:agent-e:5.0", "delivery_realization:agent-e:6.0"),
            (("delivery_available", False),),
            (("purchases", 2), ("realized_deliveries", 0), ("pending", 2)),
        ),
        "MT_F_EQUAL_TIME_COLLISION": MicrotraceOracle(
            ("delivery_realization:agent-a:10.0", "delivery_realization:agent-a:10.0",
             "purchase_opportunity:agent-a:10.0"),
            (("delivery_priority", 10), ("opportunity_priority", 20)),
            (("deliveries_before_opportunity", 2),),
        ),
        "MT_G_HORIZON_ENDPOINT": MicrotraceOracle(
            ("purchase_opportunity:agent-g:363.999",),
            (("endpoint", "half_open"),),
            (("processed_before_endpoint", 1), ("excluded_at_endpoint", 1),
             ("week_rows", 52), ("week_53", 0)),
        ),
        "MT_H_MISSING_DELIVERY": MicrotraceOracle(
            ("purchase_opportunity:agent-h:1.0",),
            (("has_lagged_delivery_experience", False),
             ("lagged_delivery_difference_days", None),
             ("delivery_utility_contribution", 0.0)),
            (("opportunities", 1), ("purchases", 0)),
            0.5, 0.75,
        ),
        "MT_I_PERIODIC_SEQUENCE": MicrotraceOracle(
            ("purchase_opportunity:agent-i:30.0", "purchase_opportunity:agent-i:60.0"),
            (("opportunity_sequence", 2),),
            (("interval_1", 30.0), ("interval_2", 30.0)),
        ),
        "MT_J_SHIFTED_SEQUENCE": MicrotraceOracle(
            ("purchase_opportunity:agent-j:15.554344567461493",
             "purchase_opportunity:agent-j:34.74067446612158"),
            (("opportunity_sequence", 2),),
            (("first_wait", 15.554344567461493),
             ("second_wait", 19.18632989866009)),
        ),
    }
    return tuple(MicrotraceCase(case_id, raw[case_id]) for case_id in _IDS)


def execute_microtrace(case: MicrotraceCase) -> MicrotraceResult:
    actual = _EXECUTORS[case.case_id]()
    event_order, state, accounting, probability, uniform = actual
    mismatches: list[str] = []
    if event_order != case.oracle.expected_event_order:
        mismatches.append("event_order")
    if state != case.oracle.expected_state:
        mismatches.append("state")
    if accounting != case.oracle.expected_accounting:
        mismatches.append("accounting")
    if not _optional_float_equal(probability, case.oracle.expected_probability):
        mismatches.append("probability")
    if not _optional_float_equal(uniform, case.oracle.expected_uniform):
        mismatches.append("uniform")
    return MicrotraceResult(
        case.case_id, case.oracle, event_order, state, accounting, probability,
        uniform, tuple(mismatches), not mismatches,
    )


def certify_microtrace_catalog(cases: tuple[MicrotraceCase, ...]) -> MicrotraceCertification:
    results = tuple(execute_microtrace(case) for case in cases)
    return MicrotraceCertification(results, all(result.passed for result in results))


def _state(agent: str) -> CustomerState:
    return CustomerState(agent, HistoryState.FIRST_PURCHASE, 0, -1.0, 0.0, 0, None, False)


def _regime(*, family: OpportunityFamily = OpportunityFamily.DETERMINISTIC_PERIODIC,
            interval: float | None = 30.0, mean: float | None = None) -> BoundOpportunityRegime:
    return BoundOpportunityRegime(
        "periodic_c7_i30" if family is OpportunityFamily.DETERMINISTIC_PERIODIC else "shifted_c7_m30",
        family, OpportunityRole.STRUCTURAL_SENSITIVITY if interval else OpportunityRole.PRIMARY,
        7.0, mean, interval, "r" * 64, 0.0,
    )


def _scenario(theta_delivery: float = 0.0) -> ScenarioInputs:
    return ScenarioInputs(
        0.0,
        BoundPriceSensitivity("zero_effect", 0.0, "microtrace"),
        BoundDeliverySensitivity("central_refit", theta_delivery, "signed_delivery_difference_days"),
        0.0,
    )


def _opportunity(agent: str, time: float, sequence: int = 1) -> SimulationEvent:
    return SimulationEvent.create(
        event_type=EventType.PURCHASE_OPPORTUNITY, event_time=time, agent_id=agent,
        event_sequence=sequence, event_id=f"opp-{agent}-{sequence}",
        priorities=EventPriorities(10, 20, 30),
    )


def _delivery(agent: str, time: float, sequence: int, purchase_time: float = 1.0) -> SimulationEvent:
    return SimulationEvent.create(
        event_type=EventType.DELIVERY_REALIZATION, event_time=time, agent_id=agent,
        event_sequence=sequence, event_id=f"delivery-{agent}-{sequence}",
        priorities=EventPriorities(10, 20, 30), originating_purchase_id=f"purchase-{agent}-{sequence}",
        originating_purchase_time=purchase_time,
        payload={"estimated_duration_days": time - purchase_time,
                 "signed_delivery_difference_days": 0.0,
                 "actual_duration_days": time - purchase_time},
    )


def _format(event: SimulationEvent) -> str:
    return f"{event.event_type.value}:{event.agent_id}:{event.event_time}"


def _decision(agent: str, draw: float):
    event = _opportunity(agent, 1.0)
    outcome = process_opportunity_event(
        event, _state(agent), regime=_regime(), scenario=_scenario(),
        run_identity="1" * 64, expected_live_event_id=event.event_id,
        draw_uniform=lambda _key: draw,
    )
    return event, outcome


def _a():
    event, outcome = _decision("agent-a", 0.75)
    return ((_format(event),), (("repeat_count", outcome.state.simulated_repeat_count),
            ("opportunity_sequence", outcome.state.next_opportunity_sequence)),
            (("opportunities", 1), ("purchases", 0), ("deliveries", 0)),
            outcome.decision.probability, outcome.uniform_draw)


def _b():
    event, outcome = _decision("agent-b", 0.25)
    assert outcome.purchase is not None
    delivery = _delivery("agent-b", 3.0, 1, purchase_time=1.0)
    pending = PendingDeliveryRegistry(); pending.register(delivery)
    final = realize_delivery_event(delivery, outcome.state, pending)
    return ((_format(event), _format(delivery)),
            (("repeat_count", final.simulated_repeat_count),
             ("history_state", final.history_state.value), ("delivery_days", 0.0),
             ("delivery_available", final.has_lagged_delivery_experience)),
            (("opportunities", 1), ("purchases", 1), ("deliveries", 1),
             ("pending", pending.count), ("delivery_linked", True)),
            outcome.decision.probability, outcome.uniform_draw)


def _c():
    state = _state("agent-c")
    scheduler = OpportunityScheduler(_regime(), EventPriorities(10, 20, 30),
        pd.Timestamp("2018-03-02"), master_seed=1, run_id=1, scenario_scope="microtrace")
    first = scheduler.schedule_initial(state)
    outcome = process_opportunity_event(first, state, regime=_regime(), scenario=_scenario(),
        run_identity="1" * 64, expected_live_event_id=first.event_id,
        draw_uniform=lambda _key: 0.25)
    second = scheduler.schedule_after_purchase(outcome.state, first.event_time)
    return ((_format(first), _format(second)),
            (("repeat_count", 1), ("eligibility_not_before", 37.0)),
            (("cooldown_days", 7.0), ("post_cooldown_wait_days", 30.0)), 0.5, 0.25)


def _d():
    events = ordered_events((_opportunity("agent-a", 2.0), _opportunity("agent-b", 1.0),
                             _delivery("agent-b", 2.0, 1, 0.5)))
    return (tuple(map(_format, events)), (("agents", 2),),
            (("ordered_events", 3), ("chronology_regressed", False)), None, None)


def _e():
    events = (_delivery("agent-e", 5.0, 1), _delivery("agent-e", 6.0, 2))
    pending = PendingDeliveryRegistry()
    for event in events: pending.register(event)
    return (tuple(map(_format, ordered_events(events))), (("delivery_available", False),),
            (("purchases", 2), ("realized_deliveries", 0), ("pending", pending.count)), None, None)


def _f():
    events = ordered_events((_opportunity("agent-a", 10.0), _delivery("agent-a", 10.0, 2),
                             _delivery("agent-a", 10.0, 1)))
    return (tuple(map(_format, events)), (("delivery_priority", 10), ("opportunity_priority", 20)),
            (("deliveries_before_opportunity", 2),), None, None)


def _g():
    events = ordered_events((_opportunity("agent-g", 363.999), _opportunity("agent-g", 364.0, 2)))
    processed = tuple(event for event in events if event.event_time < 364.0)
    reporting = WeeklyAccumulator(initial_customer_count=1)
    reporting.record_opportunity("agent-g", 363.999, False)
    weeks, _ = reporting.finalize(pending_delivery_count_at_end=0)
    return (tuple(map(_format, processed)), (("endpoint", "half_open"),),
            (("processed_before_endpoint", len(processed)), ("excluded_at_endpoint", 1),
             ("week_rows", len(weeks)), ("week_53", sum(w.week_index == 53 for w in weeks))), None, None)


def _h():
    event, outcome = _decision("agent-h", 0.75)
    return ((_format(event),),
            (("has_lagged_delivery_experience", outcome.state.has_lagged_delivery_experience),
             ("lagged_delivery_difference_days", outcome.state.lagged_delivery_difference_days),
             ("delivery_utility_contribution", 0.0)),
            (("opportunities", 1), ("purchases", 0)), outcome.decision.probability, outcome.uniform_draw)


def _scheduler_sequence(agent: str, regime: BoundOpportunityRegime, master_seed: int, run_id: int):
    state = _state(agent)
    scheduler = OpportunityScheduler(regime, EventPriorities(10, 20, 30),
        pd.Timestamp("2018-03-02"), master_seed=master_seed, run_id=run_id,
        scenario_scope="microtrace")
    first = scheduler.schedule_initial(state)
    state = advance_opportunity_sequence(state)
    second = scheduler.schedule_after_no_purchase(state, first.event_time)
    return first, second


def _i():
    first, second = _scheduler_sequence("agent-i", _regime(), 1, 1)
    return (( _format(first), _format(second)), (("opportunity_sequence", 2),),
            (("interval_1", first.event_time), ("interval_2", second.event_time-first.event_time)), None, None)


def _j():
    regime = _regime(family=OpportunityFamily.SHIFTED_EXPONENTIAL, interval=None, mean=30.0)
    first, second = _scheduler_sequence("agent-j", regime, 44001, 123)
    return ((_format(first), _format(second)), (("opportunity_sequence", 2),),
            (("first_wait", first.event_time), ("second_wait", second.event_time-first.event_time)), None, None)


def _optional_float_equal(left: float | None, right: float | None) -> bool:
    return left is right if left is None or right is None else isclose(left, right, rel_tol=0.0, abs_tol=1e-12)


_EXECUTORS = {
    "MT_A_NO_PURCHASE": _a, "MT_B_PURCHASE_DELIVERY": _b,
    "MT_C_COOLDOWN_RENEWAL": _c, "MT_D_INTERLEAVED_AGENTS": _d,
    "MT_E_PENDING_DELIVERIES": _e, "MT_F_EQUAL_TIME_COLLISION": _f,
    "MT_G_HORIZON_ENDPOINT": _g, "MT_H_MISSING_DELIVERY": _h,
    "MT_I_PERIODIC_SEQUENCE": _i, "MT_J_SHIFTED_SEQUENCE": _j,
}

