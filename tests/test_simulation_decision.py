"""Tests for the Phase 4A conditional-decision contract."""

from __future__ import annotations

import inspect
import math

import pytest

from sme_sim.simulation.decision import (
    DecisionContractError,
    evaluate_conditional_decision_probability,
    price_exposure_from_adjustment,
    validate_opportunity_for_decision,
)
from sme_sim.simulation.events import SimulationEvent
from sme_sim.simulation.semantics import EventPriorities, EventType, HistoryState
from sme_sim.simulation.state import CustomerState


PRIORITIES = EventPriorities(
    delivery_realization=10,
    purchase_opportunity=20,
    reporting_boundary=30,
)


def make_state(
    *,
    history_state: HistoryState = HistoryState.FIRST_PURCHASE,
    eligibility_not_before: float = 9.0,
    next_opportunity_sequence: int = 3,
    delivery_days: float | None = 2.0,
) -> CustomerState:
    return CustomerState(
        agent_id="agent-1",
        history_state=history_state,
        simulated_repeat_count=0,
        last_purchase_time=0.0,
        eligibility_not_before=eligibility_not_before,
        next_opportunity_sequence=next_opportunity_sequence,
        lagged_delivery_difference_days=delivery_days,
        has_lagged_delivery_experience=delivery_days is not None,
    )


def opportunity_event(*, time: float = 10.0, sequence: int = 3) -> SimulationEvent:
    return SimulationEvent.create(
        event_type=EventType.PURCHASE_OPPORTUNITY,
        event_time=time,
        agent_id="agent-1",
        event_sequence=sequence,
        event_id=f"opp-{sequence}-{time}",
        priorities=PRIORITIES,
    )


def test_probability_is_conditional_on_realised_eligible_opportunity() -> None:
    decision = evaluate_conditional_decision_probability(
        event=opportunity_event(),
        state=make_state(),
        alpha=0.0,
        theta_price=-0.5,
        theta_delivery=-0.1,
        price_exposure=math.log1p(0.10),
        delivery_state_days=2.0,
        delivery_state_available=True,
    )
    expected_utility = -0.5 * math.log1p(0.10) - 0.2
    assert decision.inputs.opportunity_index == 3
    assert decision.utility == pytest.approx(expected_utility)
    assert decision.probability == pytest.approx(
        1.0 / (1.0 + math.exp(-expected_utility))
    )


def test_ineligible_opportunity_cannot_invoke_equation() -> None:
    with pytest.raises(DecisionContractError, match="ineligible"):
        evaluate_conditional_decision_probability(
            event=opportunity_event(time=8.0),
            state=make_state(eligibility_not_before=9.0),
            alpha=0.0,
            theta_price=0.0,
            theta_delivery=0.0,
            price_exposure=0.0,
            delivery_state_days=0.0,
            delivery_state_available=False,
        )


@pytest.mark.parametrize(
    "event_type",
    [EventType.DELIVERY_REALIZATION, EventType.REPORTING_BOUNDARY],
)
def test_non_opportunity_event_cannot_invoke_equation(event_type: EventType) -> None:
    kwargs = {}
    if event_type is EventType.DELIVERY_REALIZATION:
        kwargs = {"originating_purchase_id": "p-1", "originating_purchase_time": 1.0}
    event = SimulationEvent.create(
        event_type=event_type,
        event_time=10.0,
        agent_id="agent-1",
        event_sequence=3,
        event_id=f"wrong-{event_type.value}",
        priorities=PRIORITIES,
        **kwargs,
    )
    with pytest.raises(DecisionContractError, match="purchase opportunity"):
        validate_opportunity_for_decision(event, make_state())


@pytest.mark.parametrize("sequence", [2, 4])
def test_stale_or_future_opportunity_sequence_is_rejected(sequence: int) -> None:
    with pytest.raises(DecisionContractError, match="sequence"):
        validate_opportunity_for_decision(opportunity_event(sequence=sequence), make_state())


def test_opportunity_agent_must_match_state() -> None:
    event = SimulationEvent.create(
        event_type=EventType.PURCHASE_OPPORTUNITY,
        event_time=10.0,
        agent_id="other-agent",
        event_sequence=3,
        event_id="opp-other",
        priorities=PRIORITIES,
    )
    with pytest.raises(DecisionContractError, match="agent"):
        validate_opportunity_for_decision(event, make_state())


@pytest.mark.parametrize(
    "field,value",
    [
        ("alpha", math.nan),
        ("theta_price", math.inf),
        ("theta_delivery", -math.inf),
        ("price_exposure", math.nan),
        ("delivery_state_days", math.inf),
    ],
)
def test_non_finite_equation_inputs_are_rejected(field: str, value: float) -> None:
    kwargs = dict(
        alpha=0.0,
        theta_price=0.0,
        theta_delivery=0.0,
        price_exposure=0.0,
        delivery_state_days=0.0,
        delivery_state_available=True,
    )
    kwargs[field] = value
    with pytest.raises(DecisionContractError, match="finite"):
        evaluate_conditional_decision_probability(
            event=opportunity_event(), state=make_state(), **kwargs
        )


@pytest.mark.parametrize("alpha,expected", [(1000.0, 1.0), (-1000.0, 0.0)])
def test_logistic_is_stable_at_extreme_finite_utility(
    alpha: float, expected: float
) -> None:
    result = evaluate_conditional_decision_probability(
        event=opportunity_event(),
        state=make_state(delivery_days=None),
        alpha=alpha,
        theta_price=0.0,
        theta_delivery=0.0,
        price_exposure=0.0,
        delivery_state_days=0.0,
        delivery_state_available=False,
    )
    assert result.probability == expected


@pytest.mark.parametrize("adjustment", [-1.0, -1.01, math.nan, math.inf])
def test_invalid_price_adjustment_is_rejected(adjustment: float) -> None:
    with pytest.raises(DecisionContractError):
        price_exposure_from_adjustment(adjustment)


def test_price_adjustment_uses_log_relative_exposure() -> None:
    assert price_exposure_from_adjustment(0.10) == pytest.approx(math.log1p(0.10))


def test_missing_delivery_is_explicit_and_neutral() -> None:
    result = evaluate_conditional_decision_probability(
        event=opportunity_event(),
        state=make_state(delivery_days=None),
        alpha=-2.0,
        theta_price=0.0,
        theta_delivery=999.0,
        price_exposure=0.0,
        delivery_state_days=0.0,
        delivery_state_available=False,
    )
    assert result.inputs.delivery_state_available is False
    assert result.inputs.delivery_state_days == 0.0
    assert result.utility == -2.0


def test_delivery_availability_must_match_state_and_neutral_convention() -> None:
    with pytest.raises(DecisionContractError, match="availability"):
        evaluate_conditional_decision_probability(
            event=opportunity_event(),
            state=make_state(delivery_days=None),
            alpha=0.0,
            theta_price=0.0,
            theta_delivery=0.0,
            price_exposure=0.0,
            delivery_state_days=0.0,
            delivery_state_available=True,
        )
    with pytest.raises(DecisionContractError, match="neutral zero"):
        evaluate_conditional_decision_probability(
            event=opportunity_event(),
            state=make_state(delivery_days=None),
            alpha=0.0,
            theta_price=0.0,
            theta_delivery=0.0,
            price_exposure=0.0,
            delivery_state_days=2.0,
            delivery_state_available=False,
        )


def test_primary_equation_has_no_history_state_argument() -> None:
    parameters = inspect.signature(evaluate_conditional_decision_probability).parameters
    assert "history_state" not in parameters
    assert "history_state_returning" not in parameters


def test_history_state_does_not_change_primary_equation() -> None:
    kwargs = dict(
        event=opportunity_event(),
        alpha=-1.0,
        theta_price=-0.2,
        theta_delivery=-0.1,
        price_exposure=0.1,
        delivery_state_days=2.0,
        delivery_state_available=True,
    )
    first = evaluate_conditional_decision_probability(
        state=make_state(history_state=HistoryState.FIRST_PURCHASE), **kwargs
    )
    returning = evaluate_conditional_decision_probability(
        state=make_state(history_state=HistoryState.RETURNING), **kwargs
    )
    assert first == returning


def test_decision_function_requires_explicit_coefficients() -> None:
    signature = inspect.signature(evaluate_conditional_decision_probability)
    for name in ("alpha", "theta_price", "theta_delivery"):
        assert signature.parameters[name].default is inspect.Parameter.empty
