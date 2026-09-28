"""Deterministic global production event queue for Phase 4C."""

from __future__ import annotations

import heapq

from sme_sim.simulation.events import SimulationEvent
from sme_sim.simulation.semantics import EventType


class LiveOpportunityError(RuntimeError):
    """Raised when queue identity or one-live-stream invariants fail."""


class GlobalEventQueue:
    def __init__(self) -> None:
        self._heap: list[SimulationEvent] = []
        self._event_ids: set[str] = set()
        self._live_opportunities: dict[str, str] = {}

    @property
    def live_opportunity_count(self) -> int:
        return len(self._live_opportunities)

    def schedule_opportunity(self, event: SimulationEvent) -> None:
        if event.event_type is not EventType.PURCHASE_OPPORTUNITY:
            raise LiveOpportunityError("only a purchase opportunity is a production opportunity event")
        if event.agent_id in self._live_opportunities:
            raise LiveOpportunityError(
                f"must clear the existing live opportunity before scheduling another: {event.agent_id}"
            )
        self._push(event)
        self._live_opportunities[event.agent_id] = event.event_id

    def schedule_delivery(self, event: SimulationEvent) -> None:
        if event.event_type is not EventType.DELIVERY_REALIZATION:
            raise LiveOpportunityError("event is not an approved production event")
        self._push(event)

    def _push(self, event: SimulationEvent) -> None:
        if event.event_id in self._event_ids:
            raise LiveOpportunityError(f"duplicate event_id: {event.event_id}")
        self._event_ids.add(event.event_id)
        heapq.heappush(self._heap, event)

    def peek(self) -> SimulationEvent | None:
        return self._heap[0] if self._heap else None

    def pop(self) -> SimulationEvent:
        if not self._heap:
            raise LiveOpportunityError("cannot pop an empty event queue")
        event = heapq.heappop(self._heap)
        if event.event_type is EventType.PURCHASE_OPPORTUNITY:
            if self._live_opportunities.get(event.agent_id) != event.event_id:
                raise LiveOpportunityError("stale opportunity reached the queue head")
        return event

    def clear_live_opportunity(self, event: SimulationEvent) -> None:
        if event.event_type is not EventType.PURCHASE_OPPORTUNITY:
            raise LiveOpportunityError("only an opportunity can clear a live opportunity")
        if self._live_opportunities.get(event.agent_id) != event.event_id:
            raise LiveOpportunityError("stale opportunity cannot clear the live identity")
        del self._live_opportunities[event.agent_id]

    def __len__(self) -> int:
        return len(self._heap)
