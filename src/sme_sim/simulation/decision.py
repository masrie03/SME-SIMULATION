"""Pure conditional purchase-decision semantics for a realised opportunity."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, log1p
from numbers import Real

from sme_sim.simulation.events import SimulationEvent
from sme_sim.simulation.semantics import EventType
from sme_sim.simulation.state import CustomerState


class DecisionContractError(ValueError):
    """Raised when the conditional decision boundary is violated."""


@dataclass(frozen=True)
class DecisionInputs:
    """Observable inputs at one realised, eligible opportunity."""

    opportunity_index: int
    opportunity_time: float
    price_exposure: float
    delivery_state_days: float
    delivery_state_available: bool


@dataclass(frozen=True)
class ConditionalDecision:
    """Deterministic probability calculation; no random draw is performed."""

    inputs: DecisionInputs
    utility: float
    probability: float


def price_exposure_from_adjustment(price_adjustment: float) -> float:
    """Translate a relative price adjustment into log-relative exposure."""

    value = _finite_float(price_adjustment, "price_adjustment")
    if value <= -1.0:
        raise DecisionContractError("price_adjustment must be greater than -1.")
    exposure = log1p(value)
    if not isfinite(exposure):
        raise DecisionContractError("price exposure must be finite.")
    return exposure


def validate_opportunity_for_decision(
    event: SimulationEvent,
    state: CustomerState,
) -> None:
    """Verify that an event is the state's current realised eligible opportunity."""

    if not isinstance(event, SimulationEvent):
        raise DecisionContractError("event must be a SimulationEvent.")
    if not isinstance(state, CustomerState):
        raise DecisionContractError("state must be a CustomerState.")
    if event.event_type is not EventType.PURCHASE_OPPORTUNITY:
        raise DecisionContractError(
            "The conditional equation requires a purchase opportunity event."
        )
    if event.agent_id != state.agent_id:
        raise DecisionContractError("Opportunity agent does not match customer state.")
    if event.event_sequence != state.next_opportunity_sequence:
        raise DecisionContractError(
            "Opportunity sequence is stale or does not match the expected sequence."
        )
    if event.event_time < state.eligibility_not_before:
        raise DecisionContractError(
            "An ineligible opportunity cannot invoke the conditional equation."
        )


def evaluate_conditional_decision_probability(
    *,
    event: SimulationEvent,
    state: CustomerState,
    alpha: float,
    theta_price: float,
    theta_delivery: float,
    price_exposure: float,
    delivery_state_days: float,
    delivery_state_available: bool,
) -> ConditionalDecision:
    """Evaluate the frozen equation without fitting, drawing, or mutating state."""

    validate_opportunity_for_decision(event, state)
    alpha_value = _finite_float(alpha, "alpha")
    price_coefficient = _finite_float(theta_price, "theta_price")
    delivery_coefficient = _finite_float(theta_delivery, "theta_delivery")
    price_value = _finite_float(price_exposure, "price_exposure")
    delivery_value = _finite_float(delivery_state_days, "delivery_state_days")
    if not isinstance(delivery_state_available, bool):
        raise DecisionContractError("delivery_state_available must be boolean.")
    if delivery_state_available != state.has_lagged_delivery_experience:
        raise DecisionContractError(
            "Delivery availability must match the persisted customer state."
        )
    if not delivery_state_available:
        if delivery_value != 0.0:
            raise DecisionContractError(
                "Unavailable delivery experience requires a neutral zero contribution."
            )
        effective_delivery = 0.0
    else:
        if state.lagged_delivery_difference_days != delivery_value:
            raise DecisionContractError(
                "Delivery-state value must match the latest realised customer state."
            )
        effective_delivery = delivery_value

    utility = (
        alpha_value
        + price_coefficient * price_value
        + delivery_coefficient * effective_delivery
    )
    if not isfinite(utility):
        raise DecisionContractError("Calculated utility must be finite.")
    probability = _stable_logistic(utility)
    if not isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise DecisionContractError("Calculated probability must be finite and bounded.")

    inputs = DecisionInputs(
        opportunity_index=event.event_sequence,
        opportunity_time=float(event.event_time),
        price_exposure=price_value,
        delivery_state_days=delivery_value,
        delivery_state_available=delivery_state_available,
    )
    return ConditionalDecision(inputs=inputs, utility=utility, probability=probability)


def _stable_logistic(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + exp(-value))
    exponential = exp(value)
    return exponential / (1.0 + exponential)


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise DecisionContractError(f"{name} must be numeric and finite.")
    parsed = float(value)
    if not isfinite(parsed):
        raise DecisionContractError(f"{name} must be finite.")
    return parsed
