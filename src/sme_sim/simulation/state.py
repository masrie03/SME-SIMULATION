"""Immutable structural customer state for the Phase 4A contract."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from numbers import Real

import pandas as pd

from sme_sim.simulation.semantics import HistoryState


class StateTransitionError(ValueError):
    """Raised when customer state or a proposed transition is invalid."""


@dataclass(frozen=True)
class CustomerState:
    """Minimal persisted state; pending events and provenance live elsewhere."""

    agent_id: str
    history_state: HistoryState
    simulated_repeat_count: int
    last_purchase_time: float
    eligibility_not_before: float
    next_opportunity_sequence: int
    lagged_delivery_difference_days: float | None
    has_lagged_delivery_experience: bool

    def __post_init__(self) -> None:
        if not isinstance(self.agent_id, str) or not self.agent_id.strip():
            raise StateTransitionError("agent_id must be a non-empty string.")
        if not isinstance(self.history_state, HistoryState):
            raise StateTransitionError("history_state must be a HistoryState value.")
        if (
            isinstance(self.simulated_repeat_count, bool)
            or not isinstance(self.simulated_repeat_count, int)
            or self.simulated_repeat_count < 0
        ):
            raise StateTransitionError("simulated_repeat_count must be non-negative.")
        _require_finite(self.last_purchase_time, "last_purchase_time")
        _require_finite(self.eligibility_not_before, "eligibility_not_before")
        if self.eligibility_not_before < self.last_purchase_time:
            raise StateTransitionError(
                "eligibility_not_before cannot precede last_purchase_time."
            )
        if (
            isinstance(self.next_opportunity_sequence, bool)
            or not isinstance(self.next_opportunity_sequence, int)
            or self.next_opportunity_sequence < 0
        ):
            raise StateTransitionError(
                "next_opportunity_sequence must be a non-negative integer."
            )
        if not isinstance(self.has_lagged_delivery_experience, bool):
            raise StateTransitionError(
                "has_lagged_delivery_experience must be boolean."
            )
        if self.has_lagged_delivery_experience:
            if self.lagged_delivery_difference_days is None:
                raise StateTransitionError(
                    "Observed delivery experience requires a delivery-difference value."
                )
            _require_finite(
                self.lagged_delivery_difference_days,
                "lagged_delivery_difference_days",
            )
        elif self.lagged_delivery_difference_days is not None:
            raise StateTransitionError(
                "Unavailable delivery experience must retain a missing value."
            )


def state_from_initialization_row(
    row: pd.Series,
    *,
    agent_id: str,
    last_purchase_time: float,
    eligibility_not_before: float,
) -> CustomerState:
    """Construct state from approved historical fields and explicit clock values."""

    if "prior_episode_count" not in row:
        raise StateTransitionError(
            "Initialization row is missing prior_episode_count."
        )
    prior_count = row["prior_episode_count"]
    if (
        isinstance(prior_count, bool)
        or not isinstance(prior_count, Real)
        or pd.isna(prior_count)
        or float(prior_count) < 0
        or not float(prior_count).is_integer()
    ):
        raise StateTransitionError("prior_episode_count must be a non-negative integer.")

    history_state = (
        HistoryState.FIRST_PURCHASE
        if int(prior_count) == 0
        else HistoryState.RETURNING
    )
    delivery_value = row.get("index_episode_max_delivery_difference_days")
    has_delivery = delivery_value is not None and not pd.isna(delivery_value)
    parsed_delivery = float(delivery_value) if has_delivery else None

    return CustomerState(
        agent_id=agent_id,
        history_state=history_state,
        simulated_repeat_count=0,
        last_purchase_time=float(last_purchase_time),
        eligibility_not_before=float(eligibility_not_before),
        next_opportunity_sequence=0,
        lagged_delivery_difference_days=parsed_delivery,
        has_lagged_delivery_experience=has_delivery,
    )


def transition_history_state(
    state: CustomerState, target: HistoryState
) -> CustomerState:
    """Apply the sole irreversible structural history-state transition."""

    if not isinstance(target, HistoryState):
        raise StateTransitionError("target must be a HistoryState value.")
    if target is state.history_state:
        return state
    if (
        state.history_state is HistoryState.FIRST_PURCHASE
        and target is HistoryState.RETURNING
    ):
        return replace(state, history_state=HistoryState.RETURNING)
    raise StateTransitionError(
        f"history_state cannot transition from {state.history_state.value} "
        f"to {target.value}."
    )


def record_successful_repeat(
    state: CustomerState,
    purchase_time: float,
    *,
    next_eligibility_not_before: float,
) -> CustomerState:
    """Record a repeat using a caller-supplied next eligibility boundary."""

    _require_finite(purchase_time, "purchase_time")
    _require_finite(next_eligibility_not_before, "next_eligibility_not_before")
    purchase_time = float(purchase_time)
    if purchase_time <= state.last_purchase_time:
        raise StateTransitionError(
            "A successful repeat cannot occur at or earlier than last_purchase_time."
        )
    if purchase_time < state.eligibility_not_before:
        raise StateTransitionError(
            "A successful repeat cannot occur before eligibility_not_before."
        )
    next_eligibility_not_before = float(next_eligibility_not_before)
    if next_eligibility_not_before < purchase_time:
        raise StateTransitionError(
            "The next eligibility boundary cannot precede the successful purchase."
        )
    transitioned = transition_history_state(state, HistoryState.RETURNING)
    return replace(
        transitioned,
        simulated_repeat_count=state.simulated_repeat_count + 1,
        last_purchase_time=purchase_time,
        eligibility_not_before=next_eligibility_not_before,
    )


def advance_opportunity_sequence(state: CustomerState) -> CustomerState:
    """Advance the per-agent opportunity identity without scheduling an event."""

    return replace(
        state,
        next_opportunity_sequence=state.next_opportunity_sequence + 1,
    )


def realize_delivery_state(
    state: CustomerState, signed_delivery_difference_days: float
) -> CustomerState:
    """Expose a realised signed delivery difference to later decisions."""

    _require_finite(
        signed_delivery_difference_days,
        "signed_delivery_difference_days",
    )
    return replace(
        state,
        lagged_delivery_difference_days=float(signed_delivery_difference_days),
        has_lagged_delivery_experience=True,
    )


def _require_finite(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StateTransitionError(f"{name} must be numeric and finite.")
    if not isfinite(float(value)):
        raise StateTransitionError(f"{name} must be finite.")
