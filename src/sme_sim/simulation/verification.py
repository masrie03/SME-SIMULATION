"""Read-only invariant verification for synthetic Phase 4A traces."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable

from sme_sim.simulation.events import SimulationEvent
from sme_sim.simulation.semantics import EventType


class TraceInvariantError(ValueError):
    """Raised when trace evidence violates the frozen simulation semantics."""


@dataclass(frozen=True)
class OpportunityTrace:
    """One already-realised opportunity and its decision audit record."""

    agent_id: str
    opportunity_index: int
    opportunity_time: float | None
    eligible: bool
    probability_evaluated: bool
    draw_count: int
    purchase_made: bool
    purchase_time: float | None
    created_delivery_id: str | None
    delivery_state_source_time: float | None
    repeat_count_before: int
    repeat_count_after: int


@dataclass(frozen=True)
class TraceSummary:
    """Distinct, reconciled in-horizon measures over a fixed population."""

    baseline_customer_count: int
    opportunity_count: int
    repeat_purchase_count: int
    retained_customer_count: int
    churn_proxy_customer_count: int
    delivery_scheduled_count: int
    delivery_realised_count: int
    pending_delivery_count: int
    customer_retention_rate: float
    operational_churn_proxy_rate: float
    opportunity_conversion_rate: float
    opportunity_rate_per_customer: float


def validate_opportunity_trace(trace: OpportunityTrace) -> None:
    """Validate one trace without creating events or changing customer state."""

    if not isinstance(trace, OpportunityTrace):
        raise TraceInvariantError("trace must be an OpportunityTrace.")
    if not isinstance(trace.agent_id, str) or not trace.agent_id.strip():
        raise TraceInvariantError("agent_id must identify a baseline customer.")
    _non_negative_integer(trace.opportunity_index, "opportunity_index")
    if trace.opportunity_time is None:
        raise TraceInvariantError("A decision cannot exist without an opportunity time.")
    opportunity_time = _finite(trace.opportunity_time, "opportunity_time")
    if trace.eligible is not True:
        raise TraceInvariantError("An ineligible opportunity cannot receive a decision.")
    if trace.probability_evaluated is not True:
        raise TraceInvariantError("Each opportunity requires one probability evaluation.")
    if trace.draw_count != 1:
        raise TraceInvariantError("Each opportunity requires exactly one draw.")
    if not isinstance(trace.purchase_made, bool):
        raise TraceInvariantError("purchase_made must be boolean.")
    _non_negative_integer(trace.repeat_count_before, "repeat_count_before")
    _non_negative_integer(trace.repeat_count_after, "repeat_count_after")

    if trace.delivery_state_source_time is not None:
        source_time = _finite(
            trace.delivery_state_source_time, "delivery_state_source_time"
        )
        if source_time > opportunity_time:
            raise TraceInvariantError(
                "Delivery state must be realised before the opportunity."
            )

    if trace.purchase_made:
        if trace.purchase_time is None or _finite(
            trace.purchase_time, "purchase_time"
        ) != opportunity_time:
            raise TraceInvariantError(
                "A successful decision's purchase time must equal opportunity time."
            )
        if not isinstance(trace.created_delivery_id, str) or not trace.created_delivery_id:
            raise TraceInvariantError("A purchase must create one delivery identifier.")
        if trace.repeat_count_after != trace.repeat_count_before + 1:
            raise TraceInvariantError("A purchase must increment repeat count exactly one.")
    else:
        if trace.purchase_time is not None or trace.created_delivery_id is not None:
            raise TraceInvariantError(
                "A non-purchase cannot have a purchase time or delivery."
            )
        if trace.repeat_count_after != trace.repeat_count_before:
            raise TraceInvariantError("A non-purchase cannot change repeat count.")


def summarize_trace(
    baseline_agent_ids: set[str] | frozenset[str],
    horizon: float,
    opportunity_traces: Iterable[OpportunityTrace],
    delivery_events: Iterable[SimulationEvent],
) -> TraceSummary:
    """Validate and summarize supplied evidence; never execute a simulation."""

    agents = frozenset(baseline_agent_ids)
    if not agents or any(not isinstance(value, str) or not value for value in agents):
        raise TraceInvariantError("A non-empty closed baseline population is required.")
    horizon_value = _finite(horizon, "horizon")
    traces = tuple(opportunity_traces)
    deliveries = tuple(delivery_events)

    identities: set[tuple[str, int]] = set()
    last_time: dict[str, float] = {}
    last_repeat_count: dict[str, int] = {}
    for item in traces:
        validate_opportunity_trace(item)
        if item.agent_id not in agents:
            raise TraceInvariantError("Trace agent is outside the closed baseline population.")
        identity = (item.agent_id, item.opportunity_index)
        if identity in identities:
            raise TraceInvariantError("duplicate opportunity identity")
        identities.add(identity)
        assert item.opportunity_time is not None
        if item.agent_id in last_time and item.opportunity_time < last_time[item.agent_id]:
            raise TraceInvariantError("Agent opportunities must be chronological.")
        if (
            item.agent_id in last_repeat_count
            and item.repeat_count_before != last_repeat_count[item.agent_id]
        ):
            raise TraceInvariantError("Agent repeat count must reconcile across traces.")
        last_time[item.agent_id] = item.opportunity_time
        last_repeat_count[item.agent_id] = item.repeat_count_after

    delivery_ids: set[str] = set()
    for event in deliveries:
        if event.event_type is not EventType.DELIVERY_REALIZATION:
            raise TraceInvariantError("Only delivery realization events may be summarized.")
        if event.agent_id not in agents:
            raise TraceInvariantError("Delivery agent is outside the closed baseline population.")
        if event.event_id in delivery_ids:
            raise TraceInvariantError("duplicate delivery realization")
        delivery_ids.add(event.event_id)

    in_horizon = tuple(
        item for item in traces if item.opportunity_time is not None and item.opportunity_time <= horizon_value
    )
    scheduled = {
        item.created_delivery_id: (item.agent_id, item.purchase_time)
        for item in in_horizon
        if item.purchase_made and item.created_delivery_id is not None
    }
    realised_events = tuple(
        event for event in deliveries if event.event_time <= horizon_value
    )
    realised = {event.event_id for event in realised_events}
    unknown_realised = realised - scheduled.keys()
    if unknown_realised:
        raise TraceInvariantError(
            "A realised delivery must correspond to a scheduled in-horizon purchase."
        )
    for event in realised_events:
        purchase_agent, purchase_time = scheduled[event.event_id]
        if event.agent_id != purchase_agent:
            raise TraceInvariantError(
                "A delivery must belong to the same purchasing agent."
            )
        if (
            event.originating_purchase_time != purchase_time
            or purchase_time is None
            or event.event_time <= purchase_time
        ):
            raise TraceInvariantError(
                "A delivery must match its purchase time and realize strictly later."
            )
    if len(scheduled) != sum(item.purchase_made for item in in_horizon):
        raise TraceInvariantError("Each purchase must schedule a unique delivery.")

    repeat_purchase_count = sum(item.purchase_made for item in in_horizon)
    retained = {item.agent_id for item in in_horizon if item.purchase_made}
    opportunity_count = len(in_horizon)
    baseline_count = len(agents)
    retained_count = len(retained)
    churn_count = baseline_count - retained_count
    return TraceSummary(
        baseline_customer_count=baseline_count,
        opportunity_count=opportunity_count,
        repeat_purchase_count=repeat_purchase_count,
        retained_customer_count=retained_count,
        churn_proxy_customer_count=churn_count,
        delivery_scheduled_count=len(scheduled),
        delivery_realised_count=len(realised),
        pending_delivery_count=len(scheduled.keys() - realised),
        customer_retention_rate=retained_count / baseline_count,
        operational_churn_proxy_rate=churn_count / baseline_count,
        opportunity_conversion_rate=(
            repeat_purchase_count / opportunity_count if opportunity_count else 0.0
        ),
        opportunity_rate_per_customer=opportunity_count / baseline_count,
    )


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TraceInvariantError(f"{name} must be numeric and finite.")
    parsed = float(value)
    if not isfinite(parsed):
        raise TraceInvariantError(f"{name} must be finite.")
    return parsed


def _non_negative_integer(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TraceInvariantError(f"{name} must be a non-negative integer.")
