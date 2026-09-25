"""Tests for deterministic events and coherent delivery plans."""

from __future__ import annotations

import math

import pytest

from sme_sim.simulation.events import (
    DeliveryCoherenceError,
    DeliveryPlan,
    EventContractError,
    SimulationEvent,
    build_delivery_plan,
    ordered_events,
    validate_event_order,
    validate_new_event_after_trigger,
)
from sme_sim.simulation.semantics import EventType, load_simulation_semantics


@pytest.fixture
def priorities():
    return load_simulation_semantics(
        "configs/simulation_semantics.yaml"
    ).event_priorities


def event(
    priorities,
    event_type: EventType,
    *,
    event_time: float,
    agent_id: str = "A",
    sequence: int = 1,
    event_id: str | None = None,
    purchase_id: str | None = None,
    purchase_time: float | None = None,
    payload: dict[str, object] | None = None,
) -> SimulationEvent:
    return SimulationEvent.create(
        event_type=event_type,
        event_time=event_time,
        agent_id=agent_id,
        event_sequence=sequence,
        event_id=event_id or f"{event_type.value}-{agent_id}-{sequence}",
        priorities=priorities,
        originating_purchase_id=purchase_id,
        originating_purchase_time=purchase_time,
        payload=payload or {},
    )


def test_delivery_plan_preserves_joint_identity() -> None:
    plan = build_delivery_plan(
        purchase_time=100.0,
        estimated_duration_days=8.0,
        signed_deviation_days=-2.0,
    )

    assert plan.actual_duration_days == 6.0
    assert plan.estimated_delivery_time == 108.0
    assert plan.actual_delivery_time == 106.0


@pytest.mark.parametrize(("estimated", "deviation"), [(2.0, -2.0), (2.0, -3.0)])
def test_nonpositive_actual_duration_is_rejected_without_clamping(
    estimated: float, deviation: float
) -> None:
    with pytest.raises(DeliveryCoherenceError, match="strictly positive"):
        build_delivery_plan(100.0, estimated, deviation)


@pytest.mark.parametrize(
    ("purchase", "estimated", "deviation"),
    [
        (math.nan, 2.0, 0.0),
        (0.0, math.inf, 0.0),
        (0.0, 2.0, math.nan),
        (0.0, 0.0, 1.0),
        (0.0, -1.0, 2.0),
    ],
)
def test_delivery_plan_rejects_nonfinite_or_nonpositive_components(
    purchase: float, estimated: float, deviation: float
) -> None:
    with pytest.raises(DeliveryCoherenceError):
        build_delivery_plan(purchase, estimated, deviation)


def test_delivery_plan_rejects_manually_inconsistent_identity() -> None:
    with pytest.raises(DeliveryCoherenceError, match=r"A = E \+ D"):
        DeliveryPlan(
            purchase_time=10.0,
            estimated_duration_days=5.0,
            signed_deviation_days=-1.0,
            actual_duration_days=9.0,
            estimated_delivery_time=15.0,
            actual_delivery_time=19.0,
        )


def test_delivery_plan_rejects_zero_computed_duration_despite_tolerance() -> None:
    with pytest.raises(DeliveryCoherenceError, match="strictly positive"):
        DeliveryPlan(
            purchase_time=0.0,
            estimated_duration_days=1.0,
            signed_deviation_days=-1.0,
            actual_duration_days=5e-13,
            estimated_delivery_time=1.0,
            actual_delivery_time=5e-13,
        )


def test_delivery_builder_does_not_mutate_signed_deviation() -> None:
    deviation = -1.25
    plan = build_delivery_plan(3.0, 4.0, deviation)
    assert plan.signed_deviation_days == deviation


def test_same_time_priority_is_delivery_then_opportunity_then_reporting(priorities) -> None:
    events = [
        event(priorities, EventType.REPORTING_BOUNDARY, event_time=10.0),
        event(priorities, EventType.PURCHASE_OPPORTUNITY, event_time=10.0),
        event(
            priorities,
            EventType.DELIVERY_REALIZATION,
            event_time=10.0,
            purchase_id="purchase-1",
            purchase_time=5.0,
        ),
    ]

    assert [item.event_type for item in ordered_events(events)] == [
        EventType.DELIVERY_REALIZATION,
        EventType.PURCHASE_OPPORTUNITY,
        EventType.REPORTING_BOUNDARY,
    ]


def test_event_order_is_independent_of_insertion_order(priorities) -> None:
    events = [
        event(priorities, EventType.PURCHASE_OPPORTUNITY, event_time=4.0, agent_id="B"),
        event(priorities, EventType.PURCHASE_OPPORTUNITY, event_time=4.0, agent_id="A"),
        event(priorities, EventType.REPORTING_BOUNDARY, event_time=7.0),
    ]
    assert ordered_events(events) == ordered_events(reversed(events))


def test_total_order_uses_agent_sequence_and_event_id(priorities) -> None:
    events = [
        event(priorities, EventType.PURCHASE_OPPORTUNITY, event_time=4.0, sequence=2, event_id="z"),
        event(priorities, EventType.PURCHASE_OPPORTUNITY, event_time=4.0, sequence=1, event_id="b"),
        event(priorities, EventType.PURCHASE_OPPORTUNITY, event_time=4.0, sequence=1, event_id="a"),
    ]
    assert [item.event_id for item in ordered_events(events)] == ["a", "b", "z"]


def test_event_priority_must_match_configured_type(priorities) -> None:
    with pytest.raises(EventContractError, match="priority"):
        SimulationEvent(
            event_time=1.0,
            priority=priorities.reporting_boundary,
            agent_id="A",
            event_sequence=1,
            event_id="wrong-priority",
            event_type=EventType.PURCHASE_OPPORTUNITY,
            expected_priority=priorities.purchase_opportunity,
        )


def test_delivery_event_requires_strictly_earlier_purchase(priorities) -> None:
    with pytest.raises(EventContractError, match="earlier purchase"):
        event(
            priorities,
            EventType.DELIVERY_REALIZATION,
            event_time=5.0,
            purchase_id="purchase-1",
            purchase_time=5.0,
        )

    with pytest.raises(EventContractError, match="originating purchase"):
        event(priorities, EventType.DELIVERY_REALIZATION, event_time=5.0)


def test_multiple_pending_deliveries_are_representable(priorities) -> None:
    deliveries = ordered_events(
        [
            event(
                priorities,
                EventType.DELIVERY_REALIZATION,
                event_time=8.0,
                sequence=2,
                event_id="delivery-2",
                purchase_id="purchase-2",
                purchase_time=3.0,
            ),
            event(
                priorities,
                EventType.DELIVERY_REALIZATION,
                event_time=7.0,
                sequence=1,
                event_id="delivery-1",
                purchase_id="purchase-1",
                purchase_time=2.0,
            ),
        ]
    )
    assert [item.originating_purchase_id for item in deliveries] == [
        "purchase-1",
        "purchase-2",
    ]


def test_event_payload_is_immutable(priorities) -> None:
    payload = {"signed_delivery_difference_days": -2.0}
    created = event(
        priorities,
        EventType.DELIVERY_REALIZATION,
        event_time=5.0,
        purchase_id="purchase-1",
        purchase_time=1.0,
        payload=payload,
    )
    payload["signed_delivery_difference_days"] = 99.0
    assert created.payload["signed_delivery_difference_days"] == -2.0
    with pytest.raises(TypeError):
        created.payload["new"] = 1  # type: ignore[index]


def test_new_event_must_be_strictly_after_trigger(priorities) -> None:
    created = event(priorities, EventType.PURCHASE_OPPORTUNITY, event_time=5.0)
    with pytest.raises(EventContractError, match="strictly later"):
        validate_new_event_after_trigger(created, triggering_time=5.0)


def test_validate_event_order_rejects_decreasing_and_duplicate_events(priorities) -> None:
    first = event(priorities, EventType.PURCHASE_OPPORTUNITY, event_time=1.0, event_id="one")
    second = event(priorities, EventType.PURCHASE_OPPORTUNITY, event_time=2.0, sequence=2, event_id="two")
    with pytest.raises(EventContractError, match="non-decreasing"):
        validate_event_order((second, first))
    with pytest.raises(EventContractError, match="duplicate event_id"):
        validate_event_order((first, first))


def test_duplicate_opportunity_sequence_for_agent_is_rejected(priorities) -> None:
    first = event(priorities, EventType.PURCHASE_OPPORTUNITY, event_time=1.0, event_id="one")
    duplicate = event(priorities, EventType.PURCHASE_OPPORTUNITY, event_time=2.0, event_id="two")
    with pytest.raises(EventContractError, match="duplicate opportunity"):
        validate_event_order(ordered_events((first, duplicate)))
