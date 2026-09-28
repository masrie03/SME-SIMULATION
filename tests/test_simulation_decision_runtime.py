from __future__ import annotations

from dataclasses import replace
import math

import pytest

from sme_sim.simulation.decision import DecisionContractError
from sme_sim.simulation.decision_runtime import ScenarioInputs, process_opportunity_event
from sme_sim.simulation.events import SimulationEvent
from sme_sim.simulation.handoff import BoundDeliverySensitivity, BoundOpportunityRegime, BoundPriceSensitivity
from sme_sim.simulation.calibration_config import OpportunityFamily, OpportunityRole
from sme_sim.simulation.semantics import EventPriorities, EventType, HistoryState
from sme_sim.simulation.state import CustomerState


PRIORITIES = EventPriorities(10, 20, 30)
REGIME = BoundOpportunityRegime("r", OpportunityFamily.DETERMINISTIC_PERIODIC, OpportunityRole.PRIMARY, 7.0, None, 30.0, "regime", 0.0)
SCENARIO = ScenarioInputs(0.0, BoundPriceSensitivity("zero", 0.0, "approved"), BoundDeliverySensitivity("central", -0.1, "signed_delivery_difference_days"), 0.0)


def state(delivery: float | None = None) -> CustomerState:
    return CustomerState("A", HistoryState.FIRST_PURCHASE, 0, -5.0, 2.0, 0, delivery, delivery is not None)


def event(time: float = 3.0, sequence: int = 1, agent: str = "A") -> SimulationEvent:
    return SimulationEvent.create(event_type=EventType.PURCHASE_OPPORTUNITY, event_time=time, agent_id=agent, event_sequence=sequence, event_id=f"e-{agent}-{sequence}-{time}", priorities=PRIORITIES)


class CountingDraw:
    def __init__(self, value: float): self.value, self.calls = value, 0
    def __call__(self, key): self.calls += 1; return self.value


@pytest.mark.parametrize("bad_event", [event(time=1.0), event(sequence=2), event(agent="B"), event(time=364.0)])
def test_invalid_or_ineligible_opportunity_never_draws(bad_event: SimulationEvent) -> None:
    draw = CountingDraw(0.0)
    with pytest.raises(DecisionContractError):
        process_opportunity_event(bad_event, state(), regime=REGIME, scenario=SCENARIO, run_identity="a" * 64, expected_live_event_id=bad_event.event_id, draw_uniform=draw)
    assert draw.calls == 0


def test_wrong_live_identity_never_draws() -> None:
    draw = CountingDraw(0.0)
    with pytest.raises(DecisionContractError, match="live"):
        process_opportunity_event(event(), state(), regime=REGIME, scenario=SCENARIO, run_identity="a" * 64, expected_live_event_id="wrong", draw_uniform=draw)
    assert draw.calls == 0


def test_success_uses_one_draw_and_transitions_history_without_imputing_delivery() -> None:
    draw = CountingDraw(0.49)
    outcome = process_opportunity_event(event(), state(), regime=REGIME, scenario=SCENARIO, run_identity="a" * 64, expected_live_event_id=event().event_id, draw_uniform=draw)
    assert draw.calls == 1
    assert outcome.purchased is True
    assert outcome.state.history_state is HistoryState.RETURNING
    assert outcome.state.simulated_repeat_count == 1
    assert outcome.state.next_opportunity_sequence == 1
    assert outcome.state.eligibility_not_before == 10.0
    assert outcome.state.has_lagged_delivery_experience is False
    assert outcome.purchase is not None and outcome.purchase.purchase_time == 3.0
    assert outcome.decision.inputs.delivery_state_available is False
    assert outcome.decision.inputs.delivery_state_days == 0.0


def test_failure_uses_one_draw_and_only_advances_opportunity_sequence() -> None:
    draw = CountingDraw(0.51)
    initial = state(2.0)
    outcome = process_opportunity_event(event(), initial, regime=REGIME, scenario=SCENARIO, run_identity="b" * 64, expected_live_event_id=event().event_id, draw_uniform=draw)
    assert draw.calls == 1
    assert outcome.purchased is False and outcome.purchase is None
    assert outcome.state.next_opportunity_sequence == 1
    assert outcome.state.simulated_repeat_count == 0
    assert outcome.state.history_state is HistoryState.FIRST_PURCHASE
    assert outcome.state.last_purchase_time == initial.last_purchase_time
    assert outcome.state.eligibility_not_before == initial.eligibility_not_before


def test_synthetic_nonzero_price_arithmetic_is_supported_without_production_approval() -> None:
    scenario = ScenarioInputs(0.10, BoundPriceSensitivity("synthetic", -0.5, "synthetic_fixture"), SCENARIO.delivery_sensitivity, 0.0)
    draw = CountingDraw(0.99)
    outcome = process_opportunity_event(event(), state(), regime=REGIME, scenario=scenario, run_identity="c" * 64, expected_live_event_id=event().event_id, draw_uniform=draw)
    assert outcome.decision.utility == pytest.approx(-0.5 * math.log1p(0.10))
