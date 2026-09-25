"""Tests for immutable structural customer state."""

from __future__ import annotations

import dataclasses
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pandas as pd
import pytest

from sme_sim.simulation.semantics import HistoryState
from sme_sim.simulation.state import (
    CustomerState,
    StateTransitionError,
    advance_opportunity_sequence,
    realize_delivery_state,
    record_successful_repeat,
    state_from_initialization_row,
    transition_history_state,
)


def make_state(
    *,
    history_state: HistoryState = HistoryState.FIRST_PURCHASE,
    repeat_count: int = 0,
    last_purchase_time: float = 0.0,
    eligibility_not_before: float = 1.0,
    next_opportunity_sequence: int = 1,
    delivery_difference: float | None = None,
    has_delivery: bool = False,
) -> CustomerState:
    return CustomerState(
        agent_id="agent-A",
        history_state=history_state,
        simulated_repeat_count=repeat_count,
        last_purchase_time=last_purchase_time,
        eligibility_not_before=eligibility_not_before,
        next_opportunity_sequence=next_opportunity_sequence,
        lagged_delivery_difference_days=delivery_difference,
        has_lagged_delivery_experience=has_delivery,
    )


def test_initialization_accepts_numpy_integer_prior_count() -> None:
    row = pd.Series(
        {
            "prior_episode_count": np.int64(0),
            "index_episode_max_delivery_difference_days": 0.0,
        },
        dtype=object,
    )
    state = state_from_initialization_row(
        row,
        agent_id="agent-A",
        last_purchase_time=0.0,
        eligibility_not_before=0.0,
    )
    assert state.history_state is HistoryState.FIRST_PURCHASE


def test_first_successful_repeat_transitions_to_returning() -> None:
    initial = make_state()
    updated = record_successful_repeat(
        initial,
        purchase_time=10.0,
        next_eligibility_not_before=10.0,
    )

    assert updated.history_state is HistoryState.RETURNING
    assert updated.simulated_repeat_count == 1
    assert updated.last_purchase_time == 10.0
    assert initial.history_state is HistoryState.FIRST_PURCHASE


def test_returning_state_is_irreversible() -> None:
    state = make_state(history_state=HistoryState.RETURNING, repeat_count=2)
    assert (
        record_successful_repeat(
            state,
            12.0,
            next_eligibility_not_before=12.0,
        ).history_state
        is HistoryState.RETURNING
    )

    with pytest.raises(StateTransitionError, match="cannot transition"):
        transition_history_state(state, HistoryState.FIRST_PURCHASE)


def test_state_is_immutable() -> None:
    state = make_state()
    with pytest.raises(FrozenInstanceError):
        state.simulated_repeat_count = 2  # type: ignore[misc]


def test_purchase_time_must_be_monotonic_and_eligible() -> None:
    state = make_state(last_purchase_time=5.0, eligibility_not_before=8.0)
    with pytest.raises(StateTransitionError, match="eligibility"):
        record_successful_repeat(
            state,
            7.0,
            next_eligibility_not_before=8.0,
        )
    with pytest.raises(StateTransitionError, match="earlier"):
        record_successful_repeat(
            make_state(last_purchase_time=5.0, eligibility_not_before=5.0),
            4.5,
            next_eligibility_not_before=5.0,
        )
    with pytest.raises(StateTransitionError, match="next eligibility"):
        record_successful_repeat(
            state,
            9.0,
            next_eligibility_not_before=8.5,
        )


def test_opportunity_sequence_increases_exactly_once() -> None:
    state = make_state(next_opportunity_sequence=3)
    updated = advance_opportunity_sequence(state)
    assert updated.next_opportunity_sequence == 4
    assert state.next_opportunity_sequence == 3


def test_missing_delivery_is_distinct_from_observed_zero() -> None:
    missing = make_state()
    observed = realize_delivery_state(missing, 0.0)

    assert missing.has_lagged_delivery_experience is False
    assert missing.lagged_delivery_difference_days is None
    assert observed.has_lagged_delivery_experience is True
    assert observed.lagged_delivery_difference_days == 0.0


def test_delivery_state_rejects_non_finite_value() -> None:
    with pytest.raises(StateTransitionError, match="finite"):
        realize_delivery_state(make_state(), float("nan"))


@pytest.mark.parametrize(("prior_count", "expected"), [(0, HistoryState.FIRST_PURCHASE), (1, HistoryState.RETURNING), (5, HistoryState.RETURNING)])
def test_initialization_derives_history_state_from_prior_count(
    prior_count: int, expected: HistoryState
) -> None:
    row = pd.Series(
        {
            "prior_episode_count": prior_count,
            "index_episode_max_delivery_difference_days": -2.0,
        }
    )
    state = state_from_initialization_row(
        row,
        agent_id="agent-1",
        last_purchase_time=-4.0,
        eligibility_not_before=0.0,
    )

    assert state.history_state is expected
    assert state.has_lagged_delivery_experience is True
    assert state.lagged_delivery_difference_days == -2.0


def test_initialization_preserves_missing_delivery() -> None:
    row = pd.Series(
        {
            "prior_episode_count": 0,
            "index_episode_max_delivery_difference_days": float("nan"),
        }
    )
    state = state_from_initialization_row(
        row,
        agent_id="agent-1",
        last_purchase_time=-4.0,
        eligibility_not_before=0.0,
    )
    assert state.lagged_delivery_difference_days is None
    assert state.has_lagged_delivery_experience is False


def test_scenario_state_copies_do_not_mutate_each_other() -> None:
    baseline = make_state()
    scenario_a = replace(baseline)
    scenario_b = replace(baseline)
    updated_a = record_successful_repeat(
        scenario_a,
        10.0,
        next_eligibility_not_before=10.0,
    )

    assert updated_a.simulated_repeat_count == 1
    assert scenario_b.simulated_repeat_count == 0
    assert baseline.simulated_repeat_count == 0


def test_customer_state_contains_only_approved_persisted_fields() -> None:
    names = {field.name for field in dataclasses.fields(CustomerState)}
    assert names == {
        "agent_id",
        "history_state",
        "simulated_repeat_count",
        "last_purchase_time",
        "eligibility_not_before",
        "next_opportunity_sequence",
        "lagged_delivery_difference_days",
        "has_lagged_delivery_experience",
    }
    assert names.isdisjoint(
        {
            "alpha",
            "theta_price",
            "theta_delivery",
            "opportunity_rate",
            "purchase_probability",
            "pending_deliveries",
            "source_customer_unique_id",
        }
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"agent_id": ""},
        {"simulated_repeat_count": -1},
        {"last_purchase_time": float("inf")},
        {"eligibility_not_before": float("nan")},
        {"next_opportunity_sequence": -1},
        {"lagged_delivery_difference_days": 0.0, "has_lagged_delivery_experience": False},
        {"lagged_delivery_difference_days": None, "has_lagged_delivery_experience": True},
    ],
)
def test_invalid_state_is_rejected(changes: dict[str, object]) -> None:
    values = dataclasses.asdict(make_state())
    values.update(changes)
    with pytest.raises((ValueError, StateTransitionError)):
        CustomerState(**values)
