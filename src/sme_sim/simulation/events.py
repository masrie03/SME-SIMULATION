"""Immutable Phase 4A event and delivery-coherence contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isclose, isfinite
from types import MappingProxyType
from typing import Iterable, Mapping

from sme_sim.simulation.semantics import EventPriorities, EventType


class EventContractError(ValueError):
    """Raised when an event violates ordering or identity semantics."""


class DeliveryCoherenceError(ValueError):
    """Raised when E, D, A, or delivery timestamps are inconsistent."""


@dataclass(frozen=True)
class DeliveryPlan:
    """One coherent delivery pair with A = E + D."""

    purchase_time: float
    estimated_duration_days: float
    signed_deviation_days: float
    actual_duration_days: float
    estimated_delivery_time: float
    actual_delivery_time: float

    def __post_init__(self) -> None:
        for name in (
            "purchase_time",
            "estimated_duration_days",
            "signed_deviation_days",
            "actual_duration_days",
            "estimated_delivery_time",
            "actual_delivery_time",
        ):
            _require_finite(getattr(self, name), name, DeliveryCoherenceError)
        if self.estimated_duration_days <= 0:
            raise DeliveryCoherenceError(
                "estimated_duration_days must be strictly positive."
            )
        if self.actual_duration_days <= 0:
            raise DeliveryCoherenceError(
                "actual delivery duration must be strictly positive."
            )
        computed_actual_duration = (
            self.estimated_duration_days + self.signed_deviation_days
        )
        if computed_actual_duration <= 0:
            raise DeliveryCoherenceError(
                "E + D must produce a strictly positive actual delivery duration."
            )
        if not isclose(
            self.actual_duration_days,
            computed_actual_duration,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise DeliveryCoherenceError("Delivery plan must preserve A = E + D.")
        if not isclose(
            self.estimated_delivery_time,
            self.purchase_time + self.estimated_duration_days,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise DeliveryCoherenceError(
                "estimated_delivery_time is inconsistent with purchase_time + E."
            )
        if not isclose(
            self.actual_delivery_time,
            self.purchase_time + self.actual_duration_days,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise DeliveryCoherenceError(
                "actual_delivery_time is inconsistent with purchase_time + A."
            )
        if self.actual_delivery_time <= self.purchase_time:
            raise DeliveryCoherenceError(
                "actual_delivery_time must be strictly later than purchase_time."
            )


def build_delivery_plan(
    purchase_time: float,
    estimated_duration_days: float,
    signed_deviation_days: float,
) -> DeliveryPlan:
    """Build, but never sample or clamp, one coherent delivery plan."""

    for name, value in (
        ("purchase_time", purchase_time),
        ("estimated_duration_days", estimated_duration_days),
        ("signed_deviation_days", signed_deviation_days),
    ):
        _require_finite(value, name, DeliveryCoherenceError)
    purchase_time = float(purchase_time)
    estimated_duration_days = float(estimated_duration_days)
    signed_deviation_days = float(signed_deviation_days)
    if estimated_duration_days <= 0:
        raise DeliveryCoherenceError(
            "estimated_duration_days must be strictly positive."
        )
    actual_duration_days = estimated_duration_days + signed_deviation_days
    if actual_duration_days <= 0:
        raise DeliveryCoherenceError(
            "actual delivery duration must be strictly positive; silent clamping is prohibited."
        )
    return DeliveryPlan(
        purchase_time=purchase_time,
        estimated_duration_days=estimated_duration_days,
        signed_deviation_days=signed_deviation_days,
        actual_duration_days=actual_duration_days,
        estimated_delivery_time=purchase_time + estimated_duration_days,
        actual_delivery_time=purchase_time + actual_duration_days,
    )


@dataclass(frozen=True, order=True)
class SimulationEvent:
    """Sortable event record; this type does not implement an event loop."""

    sort_key: tuple[float, int, str, int, str] = field(init=False, repr=False)
    event_time: float = field(compare=False)
    priority: int = field(compare=False)
    agent_id: str = field(compare=False)
    event_sequence: int = field(compare=False)
    event_id: str = field(compare=False)
    event_type: EventType = field(compare=False)
    expected_priority: int = field(compare=False, repr=False)
    originating_purchase_id: str | None = field(default=None, compare=False)
    originating_purchase_time: float | None = field(default=None, compare=False)
    payload: Mapping[str, object] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        _require_finite(self.event_time, "event_time", EventContractError)
        if isinstance(self.priority, bool) or not isinstance(self.priority, int):
            raise EventContractError("priority must be an integer.")
        if self.priority != self.expected_priority:
            raise EventContractError(
                "event priority does not match the configured event type priority."
            )
        if not isinstance(self.agent_id, str) or not self.agent_id.strip():
            raise EventContractError("agent_id must be a non-empty string.")
        if (
            isinstance(self.event_sequence, bool)
            or not isinstance(self.event_sequence, int)
            or self.event_sequence < 0
        ):
            raise EventContractError("event_sequence must be a non-negative integer.")
        if not isinstance(self.event_id, str) or not self.event_id.strip():
            raise EventContractError("event_id must be a non-empty string.")
        if not isinstance(self.event_type, EventType):
            raise EventContractError("event_type must be an EventType value.")

        if self.event_type is EventType.DELIVERY_REALIZATION:
            if (
                not isinstance(self.originating_purchase_id, str)
                or not self.originating_purchase_id.strip()
                or self.originating_purchase_time is None
            ):
                raise EventContractError(
                    "A delivery realization requires an originating purchase."
                )
            _require_finite(
                self.originating_purchase_time,
                "originating_purchase_time",
                EventContractError,
            )
            if float(self.originating_purchase_time) >= float(self.event_time):
                raise EventContractError(
                    "A delivery realization must reference a strictly earlier purchase."
                )
        elif (
            self.originating_purchase_id is not None
            or self.originating_purchase_time is not None
        ):
            raise EventContractError(
                "Only delivery realizations may reference an originating purchase."
            )

        object.__setattr__(self, "payload", MappingProxyType(dict(self.payload)))
        object.__setattr__(
            self,
            "sort_key",
            (
                float(self.event_time),
                self.priority,
                self.agent_id,
                self.event_sequence,
                self.event_id,
            ),
        )

    @classmethod
    def create(
        cls,
        *,
        event_type: EventType,
        event_time: float,
        agent_id: str,
        event_sequence: int,
        event_id: str,
        priorities: EventPriorities,
        originating_purchase_id: str | None = None,
        originating_purchase_time: float | None = None,
        payload: Mapping[str, object] | None = None,
    ) -> "SimulationEvent":
        """Create an event using the configured type-specific priority."""

        if not isinstance(event_type, EventType):
            raise EventContractError("event_type must be an EventType value.")
        priority = priorities.for_type(event_type)
        return cls(
            event_time=event_time,
            priority=priority,
            agent_id=agent_id,
            event_sequence=event_sequence,
            event_id=event_id,
            event_type=event_type,
            expected_priority=priority,
            originating_purchase_id=originating_purchase_id,
            originating_purchase_time=originating_purchase_time,
            payload={} if payload is None else payload,
        )


def ordered_events(events: Iterable[SimulationEvent]) -> tuple[SimulationEvent, ...]:
    """Return deterministic event order without processing any event."""

    return tuple(sorted(events))


def validate_new_event_after_trigger(
    event: SimulationEvent, triggering_time: float
) -> None:
    """Require newly scheduled agent events to be strictly future-dated."""

    _require_finite(triggering_time, "triggering_time", EventContractError)
    if event.event_time <= float(triggering_time):
        raise EventContractError(
            "A newly scheduled event must be strictly later than its trigger."
        )


def validate_event_order(events: Iterable[SimulationEvent]) -> None:
    """Validate an already ordered event sequence and unique identities."""

    sequence = tuple(events)
    event_ids: set[str] = set()
    opportunity_ids: set[tuple[str, int]] = set()
    previous_key: tuple[float, int, str, int, str] | None = None
    for event in sequence:
        if event.event_id in event_ids:
            raise EventContractError(f"duplicate event_id: {event.event_id}")
        event_ids.add(event.event_id)
        if previous_key is not None and event.sort_key < previous_key:
            raise EventContractError("Event processing order must be non-decreasing.")
        previous_key = event.sort_key
        if event.event_type is EventType.PURCHASE_OPPORTUNITY:
            identity = (event.agent_id, event.event_sequence)
            if identity in opportunity_ids:
                raise EventContractError(
                    "duplicate opportunity sequence for one agent."
                )
            opportunity_ids.add(identity)


def _require_finite(
    value: object,
    name: str,
    error_type: type[ValueError],
) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise error_type(f"{name} must be numeric and finite.")
    if not isfinite(float(value)):
        raise error_type(f"{name} must be finite.")
