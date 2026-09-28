from __future__ import annotations

from itertools import permutations

import pandas as pd
import pytest

from sme_sim.simulation.delivery_calibration import DeliveryTransformationError
from sme_sim.simulation.delivery_runtime import (
    DeliveryScheduler,
    PendingDeliveryError,
    PendingDeliveryRegistry,
    realize_delivery_event,
)
from sme_sim.simulation.event_queue import GlobalEventQueue
from sme_sim.simulation.events import SimulationEvent
from sme_sim.simulation.runtime_state import PurchaseRecord
from sme_sim.simulation.semantics import EventPriorities, EventType, HistoryState
from sme_sim.simulation.state import CustomerState


PRIORITIES = EventPriorities(10, 20, 30)


def pairs() -> pd.DataFrame:
    return pd.DataFrame({
        "source_order_id": ["a", "b"], "estimated_duration_days": [4.0, 8.0],
        "signed_deviation_days": [-1.0, 2.0], "actual_duration_days": [3.0, 10.0],
    })


def purchase(sequence: int, time: float = 10.0) -> PurchaseRecord:
    return PurchaseRecord(f"p-{sequence}", "A", sequence, time)


def state() -> CustomerState:
    return CustomerState("A", HistoryState.RETURNING, 2, 10.0, 17.0, 2, None, False)


def test_delivery_schedule_preserves_coherent_pair_and_purchase_link() -> None:
    pending = PendingDeliveryRegistry()
    scheduler = DeliveryScheduler(pairs(), PRIORITIES, "a" * 64, pending, maximum_resampling_attempts=100)
    event = scheduler.schedule(purchase(1), signed_day_shift=0.0)
    assert event.originating_purchase_id == "p-1"
    assert event.originating_purchase_time == 10.0
    assert event.event_sequence == 1
    assert event.event_time == pytest.approx(10.0 + event.payload["actual_duration_days"])
    assert event.payload["actual_duration_days"] == pytest.approx(event.payload["estimated_duration_days"] + event.payload["signed_delivery_difference_days"])
    assert pending.count == 1


def test_infeasible_delivery_resamples_then_fails_without_clamping() -> None:
    invalid = pd.DataFrame({"source_order_id": ["bad"], "estimated_duration_days": [1.0], "signed_deviation_days": [-0.5], "actual_duration_days": [0.5]})
    scheduler = DeliveryScheduler(invalid, PRIORITIES, "b" * 64, PendingDeliveryRegistry(), maximum_resampling_attempts=2)
    with pytest.raises(DeliveryTransformationError, match="2 rejected attempts"):
        scheduler.schedule(purchase(1), signed_day_shift=-1.0)
    assert scheduler.rejected_draw_count == 2


def test_multiple_pending_deliveries_do_not_leak_before_realization() -> None:
    pending = PendingDeliveryRegistry()
    scheduler = DeliveryScheduler(pairs(), PRIORITIES, "c" * 64, pending, maximum_resampling_attempts=100)
    first, second = scheduler.schedule(purchase(1)), scheduler.schedule(purchase(2, 11.0))
    initial = state()
    assert pending.count == 2
    assert initial.has_lagged_delivery_experience is False
    updated = realize_delivery_event(first, initial, pending)
    assert updated.has_lagged_delivery_experience is True
    assert updated.lagged_delivery_difference_days == first.payload["signed_delivery_difference_days"]
    assert pending.count == 1
    with pytest.raises(PendingDeliveryError, match="unknown|duplicate"):
        realize_delivery_event(first, updated, pending)
    assert second.originating_purchase_id == "p-2"


def test_same_time_deliveries_apply_purchase_order_before_opportunity() -> None:
    def colliding(sequence: int, difference: float) -> SimulationEvent:
        return SimulationEvent.create(
            event_type=EventType.DELIVERY_REALIZATION, event_time=20.0, agent_id="A",
            event_sequence=sequence, event_id=f"d-p-{sequence}", priorities=PRIORITIES,
            originating_purchase_id=f"p-{sequence}", originating_purchase_time=10.0,
            payload={"signed_delivery_difference_days": difference, "estimated_duration_days": 10.0 - difference, "actual_duration_days": 10.0},
        )
    first, second = colliding(1, -3.0), colliding(2, 4.0)
    for ordering in permutations((first, second)):
        queue = GlobalEventQueue()
        for item in ordering: queue.schedule_delivery(item)
        current = state()
        local = PendingDeliveryRegistry()
        local.register(first); local.register(second)
        current = realize_delivery_event(queue.pop(), current, local)
        current = realize_delivery_event(queue.pop(), current, local)
        assert current.lagged_delivery_difference_days == 4.0
