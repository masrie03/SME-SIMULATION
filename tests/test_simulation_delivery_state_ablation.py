from __future__ import annotations

from dataclasses import fields, replace

import pytest

from sme_sim.simulation.delivery_runtime import (
    PendingDeliveryError,
    PendingDeliveryRegistry,
    realize_delivery_event,
)
from sme_sim.simulation.engine import (
    _apply_delivery_state_policy,
    run_delivery_state_ablation,
    run_simulation,
)
from sme_sim.simulation.events import SimulationEvent
from sme_sim.simulation.semantics import EventPriorities, EventType, HistoryState
from sme_sim.simulation.state import CustomerState
from test_simulation_engine import _prepared


DELIVERY_FIELDS = {
    "lagged_delivery_difference_days",
    "has_lagged_delivery_experience",
}


def _state() -> CustomerState:
    return CustomerState(
        agent_id="agent-a",
        history_state=HistoryState.RETURNING,
        simulated_repeat_count=3,
        last_purchase_time=12.0,
        eligibility_not_before=19.0,
        next_opportunity_sequence=4,
        lagged_delivery_difference_days=-2.0,
        has_lagged_delivery_experience=True,
    )


def _event() -> SimulationEvent:
    return SimulationEvent.create(
        event_type=EventType.DELIVERY_REALIZATION,
        event_time=25.0,
        agent_id="agent-a",
        event_sequence=3,
        event_id="delivery-3",
        priorities=EventPriorities(10, 20, 30),
        originating_purchase_id="purchase-3",
        originating_purchase_time=20.0,
        payload={
            "estimated_duration_days": 4.0,
            "signed_delivery_difference_days": 1.0,
            "actual_duration_days": 5.0,
        },
    )


def test_normal_delivery_realization_changes_only_behavioural_delivery_fields() -> None:
    prior = replace(
        _state(),
        lagged_delivery_difference_days=None,
        has_lagged_delivery_experience=False,
    )
    event = _event()
    pending = PendingDeliveryRegistry()
    pending.register(event)

    candidate = realize_delivery_event(event, prior, pending)

    changed = {
        field.name
        for field in fields(CustomerState)
        if getattr(candidate, field.name) != getattr(prior, field.name)
    }
    assert changed == DELIVERY_FIELDS
    assert pending.count == 0


def test_ablation_restores_only_behavioural_delivery_fields_from_prior_state() -> None:
    prior = _state()
    candidate = replace(
        prior,
        simulated_repeat_count=7,
        last_purchase_time=30.0,
        eligibility_not_before=37.0,
        next_opportunity_sequence=9,
        lagged_delivery_difference_days=5.0,
        has_lagged_delivery_experience=True,
    )

    actual = _apply_delivery_state_policy(
        prior=prior,
        candidate=candidate,
        update_behavioural_delivery_experience=False,
    )

    assert actual.lagged_delivery_difference_days == -2.0
    assert actual.has_lagged_delivery_experience is True
    for field in fields(CustomerState):
        if field.name not in DELIVERY_FIELDS:
            assert getattr(actual, field.name) == getattr(candidate, field.name)


def test_delivery_validation_and_pending_consumption_are_identical_before_policy() -> None:
    prepared = _prepared(seed=7)
    production = run_simulation(prepared)
    ablation = run_delivery_state_ablation(prepared)

    assert ablation.pairing_identity == production.pairing_identity
    assert ablation.run_identity == production.run_identity
    assert ablation.diagnostics.invariant_checks == production.diagnostics.invariant_checks
    assert ablation.run_metrics.realised_delivery_count > 0
    assert (
        ablation.run_metrics.realised_delivery_count
        + ablation.run_metrics.pending_delivery_count_at_end
        == ablation.run_metrics.repeat_purchase_count
    )
    delivery_trace = [row for row in ablation.trace_records if row.event_type == "delivery_realization"]
    assert len(delivery_trace) == ablation.run_metrics.realised_delivery_count


def test_corresponding_opportunities_reuse_exact_keyed_draws_without_padding() -> None:
    production = run_simulation(_prepared(seed=1))
    ablation = run_delivery_state_ablation(_prepared(seed=1))

    def draws(result):
        return {
            row.event_id: dict(row.details)["uniform_draw"]
            for row in result.trace_records
            if row.event_type == "purchase_opportunity"
        }

    expected = draws(production)
    actual = draws(ablation)
    common = set(expected) & set(actual)
    assert common
    assert {key: actual[key] for key in common} == {key: expected[key] for key in common}
    assert {row.event_id for row in production.trace_records} != {
        row.event_id for row in ablation.trace_records
    }
    assert production.pairing_identity == ablation.pairing_identity


def test_dangling_delivery_still_fails_before_ablation_policy() -> None:
    with pytest.raises(PendingDeliveryError, match="unknown|duplicate"):
        realize_delivery_event(_event(), _state(), PendingDeliveryRegistry())
