from __future__ import annotations

from itertools import permutations

import pytest

import sme_sim.simulation as simulation
from sme_sim.simulation.event_queue import GlobalEventQueue, LiveOpportunityError
from sme_sim.simulation.events import SimulationEvent
from sme_sim.simulation.semantics import EventType, load_simulation_semantics


PRIORITIES = load_simulation_semantics("configs/simulation_semantics.yaml").event_priorities


def opportunity(agent: str, sequence: int, time: float, event_id: str | None = None) -> SimulationEvent:
    return SimulationEvent.create(
        event_type=EventType.PURCHASE_OPPORTUNITY, event_time=time, agent_id=agent,
        event_sequence=sequence, event_id=event_id or f"o-{agent}-{sequence}", priorities=PRIORITIES,
    )


def delivery(sequence: int, purchase_id: str, time: float = 10.0) -> SimulationEvent:
    return SimulationEvent.create(
        event_type=EventType.DELIVERY_REALIZATION, event_time=time, agent_id="A",
        event_sequence=sequence, event_id=f"d-{purchase_id}", priorities=PRIORITIES,
        originating_purchase_id=purchase_id, originating_purchase_time=1.0,
    )


def test_queue_uses_frozen_total_order_independent_of_insertion() -> None:
    values = [opportunity("B", 1, 10.0), opportunity("A", 2, 10.0), delivery(2, "p-2"), delivery(1, "p-1")]
    expected = ["d-p-1", "d-p-2", "o-A-2", "o-B-1"]
    for ordering in permutations(values):
        queue = GlobalEventQueue()
        for event in ordering:
            (queue.schedule_delivery if event.event_type is EventType.DELIVERY_REALIZATION else queue.schedule_opportunity)(event)
        assert [queue.pop().event_id for _ in range(len(values))] == expected
    assert simulation.GlobalEventQueue is GlobalEventQueue


def test_queue_rejects_reporting_events_and_duplicate_ids() -> None:
    queue = GlobalEventQueue()
    reporting = SimulationEvent.create(
        event_type=EventType.REPORTING_BOUNDARY, event_time=7.0, agent_id="A",
        event_sequence=1, event_id="report", priorities=PRIORITIES,
    )
    with pytest.raises(LiveOpportunityError, match="production event"):
        queue.schedule_delivery(reporting)
    first = delivery(1, "p-1")
    queue.schedule_delivery(first)
    with pytest.raises(LiveOpportunityError, match="event_id"):
        queue.schedule_delivery(first)


def test_one_live_opportunity_stream_requires_clear_before_successor() -> None:
    queue = GlobalEventQueue()
    first = opportunity("A", 1, 2.0)
    queue.schedule_opportunity(first)
    with pytest.raises(LiveOpportunityError, match="live opportunity"):
        queue.schedule_opportunity(opportunity("A", 2, 3.0))
    popped = queue.pop()
    with pytest.raises(LiveOpportunityError, match="clear"):
        queue.schedule_opportunity(opportunity("A", 2, 3.0))
    queue.clear_live_opportunity(popped)
    queue.schedule_opportunity(opportunity("A", 2, 3.0))
    assert queue.live_opportunity_count == 1


def test_stale_or_wrong_opportunity_cannot_clear_live_identity() -> None:
    queue = GlobalEventQueue()
    current = opportunity("A", 1, 2.0)
    queue.schedule_opportunity(current)
    with pytest.raises(LiveOpportunityError, match="stale"):
        queue.clear_live_opportunity(opportunity("A", 1, 2.0, "wrong"))
    assert queue.peek() == current
