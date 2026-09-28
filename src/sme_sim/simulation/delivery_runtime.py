"""Runtime delivery generation, pending linkage, and realization."""

from __future__ import annotations

from hashlib import sha256
import json

import pandas as pd

from sme_sim.random_utils import RandomStreamKey
from sme_sim.simulation.delivery_calibration import sample_delivery_pair
from sme_sim.simulation.events import SimulationEvent, build_delivery_plan
from sme_sim.simulation.runtime_state import PurchaseRecord
from sme_sim.simulation.semantics import EventPriorities, EventType
from sme_sim.simulation.state import CustomerState, realize_delivery_state


class PendingDeliveryError(RuntimeError):
    """Raised when a delivery cannot reconcile to one simulated purchase."""


class PendingDeliveryRegistry:
    def __init__(self) -> None:
        self._by_purchase: dict[str, SimulationEvent] = {}

    @property
    def count(self) -> int:
        return len(self._by_purchase)

    def register(self, event: SimulationEvent) -> None:
        if event.event_type is not EventType.DELIVERY_REALIZATION:
            raise PendingDeliveryError("pending registry accepts only delivery events")
        purchase_id = str(event.originating_purchase_id)
        if purchase_id in self._by_purchase:
            raise PendingDeliveryError(f"duplicate pending delivery: {purchase_id}")
        _validate_delivery_payload(event)
        self._by_purchase[purchase_id] = event

    def consume(self, event: SimulationEvent) -> None:
        purchase_id = str(event.originating_purchase_id)
        expected = self._by_purchase.get(purchase_id)
        if expected is None or expected.event_id != event.event_id:
            raise PendingDeliveryError(f"unknown or duplicate delivery realization: {purchase_id}")
        del self._by_purchase[purchase_id]


class DeliveryScheduler:
    def __init__(
        self,
        reference_pairs: pd.DataFrame,
        priorities: EventPriorities,
        run_identity: str,
        pending: PendingDeliveryRegistry,
        *,
        maximum_resampling_attempts: int,
    ) -> None:
        self.reference_pairs = reference_pairs.copy(deep=True)
        self.priorities = priorities
        self.run_identity = run_identity
        self.pending = pending
        self.maximum_resampling_attempts = maximum_resampling_attempts
        self.rejected_draw_count = 0

    def schedule(
        self,
        purchase: PurchaseRecord,
        *,
        signed_day_shift: float = 0.0,
    ) -> SimulationEvent:
        if len(self.run_identity) != 64:
            raise PendingDeliveryError("run identity must be SHA-256")
        try:
            master_seed = int(self.run_identity[:16], 16)
        except ValueError as exc:
            raise PendingDeliveryError("run identity must be hexadecimal") from exc
        key = RandomStreamKey(
            master_seed,
            0,
            purchase.agent_id,
            purchase.repeat_sequence,
            f"delivery_pair:{purchase.agent_id}:{purchase.repeat_sequence}",
            "common",
        )
        pair = sample_delivery_pair(
            self.reference_pairs,
            key,
            signed_day_shift=signed_day_shift,
            max_attempts=self.maximum_resampling_attempts,
            on_rejection=self._record_rejection,
        )
        plan = build_delivery_plan(
            purchase.purchase_time,
            pair.estimated_duration_days,
            pair.signed_deviation_days,
        )
        event_id = sha256(f"delivery:{purchase.purchase_id}".encode()).hexdigest()
        event = SimulationEvent.create(
            event_type=EventType.DELIVERY_REALIZATION,
            event_time=plan.actual_delivery_time,
            agent_id=purchase.agent_id,
            event_sequence=purchase.repeat_sequence,
            event_id=event_id,
            priorities=self.priorities,
            originating_purchase_id=purchase.purchase_id,
            originating_purchase_time=purchase.purchase_time,
            payload={
                "source_order_id": pair.source_order_id,
                "estimated_duration_days": plan.estimated_duration_days,
                "signed_delivery_difference_days": plan.signed_deviation_days,
                "actual_duration_days": plan.actual_duration_days,
            },
        )
        self.pending.register(event)
        return event

    def _record_rejection(self) -> None:
        self.rejected_draw_count += 1


def schedule_delivery_for_purchase(
    scheduler: DeliveryScheduler,
    purchase: PurchaseRecord,
    *,
    signed_day_shift: float = 0.0,
) -> SimulationEvent:
    return scheduler.schedule(purchase, signed_day_shift=signed_day_shift)


def realize_delivery_event(
    event: SimulationEvent,
    state: CustomerState,
    pending: PendingDeliveryRegistry,
) -> CustomerState:
    if event.event_type is not EventType.DELIVERY_REALIZATION:
        raise PendingDeliveryError("only a delivery event can be realized")
    if event.agent_id != state.agent_id:
        raise PendingDeliveryError("delivery agent does not match state")
    _validate_delivery_payload(event)
    pending.consume(event)
    return realize_delivery_state(
        state, float(event.payload["signed_delivery_difference_days"])
    )


def _validate_delivery_payload(event: SimulationEvent) -> None:
    try:
        estimated = float(event.payload["estimated_duration_days"])
        signed = float(event.payload["signed_delivery_difference_days"])
        actual = float(event.payload["actual_duration_days"])
    except (KeyError, TypeError, ValueError) as exc:
        raise PendingDeliveryError("delivery payload is incomplete") from exc
    plan = build_delivery_plan(float(event.originating_purchase_time), estimated, signed)
    if abs(plan.actual_duration_days - actual) > 1e-12 or abs(plan.actual_delivery_time - event.event_time) > 1e-12:
        raise PendingDeliveryError("delivery payload is incoherent with event time")
