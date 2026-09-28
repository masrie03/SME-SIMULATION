"""Runtime processing of one realised, eligible purchase opportunity."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Callable

from sme_sim.random_utils import RandomStreamKey, create_keyed_rng
from sme_sim.simulation.decision import (
    ConditionalDecision,
    DecisionContractError,
    evaluate_conditional_decision_probability,
    price_exposure_from_adjustment,
)
from sme_sim.simulation.events import SimulationEvent
from sme_sim.simulation.handoff import (
    BoundDeliverySensitivity,
    BoundOpportunityRegime,
    BoundPriceSensitivity,
)
from sme_sim.simulation.runtime_state import PurchaseRecord, make_purchase_id
from sme_sim.simulation.semantics import EventType
from sme_sim.simulation.state import CustomerState, advance_opportunity_sequence, record_successful_repeat


@dataclass(frozen=True)
class ScenarioInputs:
    price_adjustment: float
    price_sensitivity: BoundPriceSensitivity
    delivery_sensitivity: BoundDeliverySensitivity
    delivery_shift_days: float

    def __post_init__(self) -> None:
        price_exposure_from_adjustment(self.price_adjustment)
        if not isfinite(float(self.delivery_shift_days)):
            raise DecisionContractError("delivery_shift_days must be finite")

    @property
    def price_exposure(self) -> float:
        return price_exposure_from_adjustment(self.price_adjustment)


@dataclass(frozen=True)
class OpportunityOutcome:
    state: CustomerState
    decision: ConditionalDecision
    purchased: bool
    purchase: PurchaseRecord | None
    uniform_draw: float


UniformDraw = Callable[[RandomStreamKey], float]


def process_opportunity_event(
    event: SimulationEvent,
    state: CustomerState,
    *,
    regime: BoundOpportunityRegime,
    scenario: ScenarioInputs,
    run_identity: str,
    expected_live_event_id: str,
    draw_uniform: UniformDraw | None = None,
) -> OpportunityOutcome:
    """Validate, draw exactly once, and apply one conditional opportunity."""

    if event.event_type is not EventType.PURCHASE_OPPORTUNITY:
        raise DecisionContractError("runtime decision requires a purchase opportunity")
    if event.event_id != expected_live_event_id:
        raise DecisionContractError("opportunity does not match the live event identity")
    if event.agent_id != state.agent_id:
        raise DecisionContractError("opportunity agent does not match state")
    if event.event_sequence != state.next_opportunity_sequence + 1:
        raise DecisionContractError("opportunity sequence is stale or not next")
    if event.event_time < state.eligibility_not_before:
        raise DecisionContractError("ineligible opportunity cannot be processed")
    if not 0.0 <= event.event_time < 364.0:
        raise DecisionContractError("opportunity lies outside the half-open behavioural horizon")
    if len(run_identity) != 64:
        raise DecisionContractError("run_identity must be a SHA-256 identity")
    try:
        run_seed = int(run_identity[:16], 16)
    except ValueError as exc:
        raise DecisionContractError("run_identity must be hexadecimal") from exc

    advanced = advance_opportunity_sequence(state)
    delivery_days = (
        float(advanced.lagged_delivery_difference_days)
        if advanced.has_lagged_delivery_experience
        else 0.0
    )
    decision = evaluate_conditional_decision_probability(
        event=event,
        state=advanced,
        alpha=regime.alpha,
        theta_price=scenario.price_sensitivity.theta_price,
        theta_delivery=scenario.delivery_sensitivity.theta_delivery,
        price_exposure=scenario.price_exposure,
        delivery_state_days=delivery_days,
        delivery_state_available=advanced.has_lagged_delivery_experience,
    )
    key = RandomStreamKey(
        run_seed,
        0,
        state.agent_id,
        event.event_sequence,
        "purchase_uniform",
        "common",
    )
    uniform = float((draw_uniform or _default_uniform)(key))
    if not isfinite(uniform) or not 0.0 <= uniform < 1.0:
        raise DecisionContractError("purchase uniform must lie in [0,1)")
    purchased = uniform < decision.probability
    if not purchased:
        return OpportunityOutcome(advanced, decision, False, None, uniform)
    updated = record_successful_repeat(
        advanced,
        event.event_time,
        next_eligibility_not_before=event.event_time + regime.cooldown_days,
    )
    purchase = PurchaseRecord(
        purchase_id=make_purchase_id(run_identity, state.agent_id, updated.simulated_repeat_count),
        agent_id=state.agent_id,
        repeat_sequence=updated.simulated_repeat_count,
        purchase_time=event.event_time,
    )
    return OpportunityOutcome(updated, decision, True, purchase, uniform)


def _default_uniform(key: RandomStreamKey) -> float:
    return float(create_keyed_rng(key).random())
