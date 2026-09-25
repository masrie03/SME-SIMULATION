"""Tests for deterministic Phase 4A trace verification scaffolding."""

from __future__ import annotations

from dataclasses import replace

import pytest

from sme_sim.simulation.events import SimulationEvent
from sme_sim.simulation.semantics import EventPriorities, EventType
from sme_sim.simulation.verification import (
    OpportunityTrace,
    TraceInvariantError,
    summarize_trace,
    validate_opportunity_trace,
)


PRIORITIES = EventPriorities(
    delivery_realization=10,
    purchase_opportunity=20,
    reporting_boundary=30,
)


def trace(**changes: object) -> OpportunityTrace:
    values: dict[str, object] = dict(
        agent_id="A",
        opportunity_index=0,
        opportunity_time=5.0,
        eligible=True,
        probability_evaluated=True,
        draw_count=1,
        purchase_made=True,
        purchase_time=5.0,
        created_delivery_id="delivery-A-0",
        delivery_state_source_time=2.0,
        repeat_count_before=0,
        repeat_count_after=1,
    )
    values.update(changes)
    return OpportunityTrace(**values)


def delivery(
    *,
    event_id: str = "delivery-A-0",
    event_time: float = 8.0,
    agent_id: str = "A",
    originating_purchase_time: float = 5.0,
) -> SimulationEvent:
    return SimulationEvent.create(
        event_type=EventType.DELIVERY_REALIZATION,
        event_time=event_time,
        agent_id=agent_id,
        event_sequence=0,
        event_id=event_id,
        priorities=PRIORITIES,
        originating_purchase_id="purchase-A-0",
        originating_purchase_time=originating_purchase_time,
    )


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"probability_evaluated": False, "draw_count": 1}, "probability"),
        ({"draw_count": 0}, "one draw"),
        ({"draw_count": 2}, "one draw"),
        ({"eligible": False}, "ineligible"),
        ({"purchase_time": 6.0}, "purchase time"),
        ({"purchase_made": False, "purchase_time": 5.0}, "non-purchase"),
        ({"purchase_made": False, "created_delivery_id": "d"}, "non-purchase"),
        ({"purchase_made": True, "created_delivery_id": None}, "delivery"),
        ({"repeat_count_after": 2}, "exactly one"),
        ({"delivery_state_source_time": 6.0}, "before the opportunity"),
    ],
)
def test_trace_invariants_are_enforced(
    changes: dict[str, object], match: str
) -> None:
    candidate = replace(trace(), **changes)
    with pytest.raises(TraceInvariantError, match=match):
        validate_opportunity_trace(candidate)


def test_no_decision_without_opportunity_record() -> None:
    with pytest.raises(TraceInvariantError, match="opportunity"):
        validate_opportunity_trace(
            OpportunityTrace(
                agent_id="A",
                opportunity_index=0,
                opportunity_time=None,
                eligible=True,
                probability_evaluated=True,
                draw_count=1,
                purchase_made=False,
                purchase_time=None,
                created_delivery_id=None,
                delivery_state_source_time=None,
                repeat_count_before=0,
                repeat_count_after=0,
            )
        )


def test_duplicate_opportunity_identity_is_rejected() -> None:
    with pytest.raises(TraceInvariantError, match="duplicate opportunity"):
        summarize_trace({"A"}, 10.0, [trace(), trace()], [])


def test_unknown_agent_is_rejected_for_closed_population() -> None:
    with pytest.raises(TraceInvariantError, match="closed baseline"):
        summarize_trace({"A"}, 10.0, [trace(agent_id="B")], [])


def test_events_and_repeat_counts_must_be_chronological() -> None:
    later = trace(
        opportunity_index=1,
        opportunity_time=6.0,
        purchase_time=None,
        purchase_made=False,
        created_delivery_id=None,
        repeat_count_before=1,
        repeat_count_after=1,
    )
    with pytest.raises(TraceInvariantError, match="chronological"):
        summarize_trace({"A"}, 10.0, [later, trace()], [])
    with pytest.raises(TraceInvariantError, match="repeat count"):
        summarize_trace({"A"}, 10.0, [trace(), replace(later, repeat_count_before=0)], [])


def test_pending_deliveries_reconcile_scheduled_minus_realised() -> None:
    pending = summarize_trace({"A"}, 7.0, [trace()], [delivery()])
    realised = summarize_trace({"A"}, 10.0, [trace()], [delivery()])
    assert pending.pending_delivery_count == 1
    assert realised.pending_delivery_count == 0
    assert realised.delivery_scheduled_count - realised.delivery_realised_count == 0


def test_unknown_or_duplicate_delivery_realisation_is_rejected() -> None:
    with pytest.raises(TraceInvariantError, match="scheduled"):
        summarize_trace({"A"}, 10.0, [trace()], [delivery(event_id="other")])
    with pytest.raises(TraceInvariantError, match="duplicate delivery"):
        summarize_trace({"A"}, 10.0, [trace()], [delivery(), delivery()])


def test_delivery_must_reconcile_to_same_agent_and_purchase_time() -> None:
    mismatched = delivery(
        agent_id="B",
        event_time=3.0,
        originating_purchase_time=1.0,
    )
    with pytest.raises(TraceInvariantError, match="purchasing agent|purchase time"):
        summarize_trace({"A", "B"}, 10.0, [trace()], [mismatched])


def test_summary_metrics_are_distinct_and_reconciled() -> None:
    no_purchase = trace(
        agent_id="B",
        opportunity_index=0,
        purchase_made=False,
        purchase_time=None,
        created_delivery_id=None,
        delivery_state_source_time=None,
        repeat_count_before=0,
        repeat_count_after=0,
    )
    summary = summarize_trace({"A", "B"}, 10.0, [trace(), no_purchase], [delivery()])
    assert summary.baseline_customer_count == 2
    assert summary.opportunity_count == 2
    assert summary.repeat_purchase_count == 1
    assert summary.retained_customer_count == 1
    assert summary.churn_proxy_customer_count == 1
    assert summary.customer_retention_rate == pytest.approx(0.5)
    assert summary.operational_churn_proxy_rate == pytest.approx(0.5)
    assert summary.opportunity_conversion_rate == pytest.approx(0.5)
    assert summary.opportunity_rate_per_customer == pytest.approx(1.0)


def test_retention_uses_purchase_time_and_future_events_do_not_change_summary() -> None:
    future_purchase = trace(opportunity_time=12.0, purchase_time=12.0)
    baseline = summarize_trace({"A"}, 10.0, [], [])
    with_future = summarize_trace(
        {"A"}, 10.0, [future_purchase], [delivery(event_time=15.0)]
    )
    assert with_future == baseline


def test_delivery_cannot_realise_before_its_purchase() -> None:
    with pytest.raises(ValueError, match="strictly earlier purchase"):
        delivery(event_time=4.0)
