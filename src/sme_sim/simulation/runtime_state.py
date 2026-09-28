"""Compact runtime state initialized only from the approved Phase 4B cohort."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Iterator

import pandas as pd

from sme_sim.simulation.handoff import BoundOpportunityRegime, ValidatedSimulationHandoff
from sme_sim.simulation.semantics import HistoryState
from sme_sim.simulation.state import CustomerState


class RuntimeInitializationError(ValueError):
    """Raised when initialization would change or leak the approved cohort."""


@dataclass(frozen=True)
class PurchaseRecord:
    purchase_id: str
    agent_id: str
    repeat_sequence: int
    purchase_time: float


class AgentStore:
    """Closed-population mapping with explicit immutable state replacement."""

    def __init__(self, states: dict[str, CustomerState]) -> None:
        self._states = dict(states)

    def get(self, agent_id: str) -> CustomerState:
        try:
            return self._states[agent_id]
        except KeyError as exc:
            raise RuntimeInitializationError(f"unknown closed-population agent: {agent_id}") from exc

    def replace(self, state: CustomerState) -> None:
        if state.agent_id not in self._states:
            raise RuntimeInitializationError("cannot add an agent to the closed population")
        self._states[state.agent_id] = state

    def items(self) -> Iterator[tuple[str, CustomerState]]:
        return iter(self._states.items())

    def __len__(self) -> int:
        return len(self._states)


@dataclass(frozen=True)
class InitializedPopulation:
    agents: AgentStore
    t0: pd.Timestamp
    cohort_identity_hash: str
    population_count: int
    opportunity_registry_id: str
    regime_id: str


def initialize_population(
    frame: pd.DataFrame,
    handoff: ValidatedSimulationHandoff,
    regime: BoundOpportunityRegime,
) -> InitializedPopulation:
    if regime != handoff.opportunity_regime:
        raise RuntimeInitializationError("initialization regime differs from handoff")
    eligibility = f"eligibility_not_before__{regime.member_id}"
    initially_eligible = f"initially_eligible__{regime.member_id}"
    required = {
        "customer_unique_id", "last_purchase_time", "history_state",
        "lagged_delivery_difference_days", "has_lagged_delivery_experience",
        eligibility, initially_eligible, "initialization_t0", "cohort_identity_hash",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise RuntimeInitializationError("initialization missing fields: " + ", ".join(missing))
    leaking = sorted(column for column in frame.columns if column.startswith("repeat_within_"))
    if leaking:
        raise RuntimeInitializationError("outcome fields are prohibited in runtime initialization")
    if len(frame) != handoff.population_count:
        raise RuntimeInitializationError("initialization population count differs from handoff")
    if frame["customer_unique_id"].astype(str).duplicated().any():
        raise RuntimeInitializationError("customer_unique_id must be unique")
    t0_values = pd.to_datetime(frame["initialization_t0"], errors="coerce")
    if t0_values.isna().any() or not t0_values.eq(handoff.t0).all():
        raise RuntimeInitializationError("initialization T0 differs from handoff")
    if not frame["cohort_identity_hash"].astype(str).eq(handoff.cohort_identity_hash).all():
        raise RuntimeInitializationError("initialization cohort identity differs from handoff")

    states: dict[str, CustomerState] = {}
    for row in frame.itertuples(index=False):
        agent_id = str(getattr(row, "customer_unique_id"))
        last_timestamp = pd.Timestamp(getattr(row, "last_purchase_time"))
        eligibility_timestamp = pd.Timestamp(getattr(row, eligibility))
        if pd.isna(last_timestamp) or last_timestamp > handoff.t0:
            raise RuntimeInitializationError("last_purchase_time cannot be missing or after T0")
        if pd.isna(eligibility_timestamp) or eligibility_timestamp < last_timestamp:
            raise RuntimeInitializationError("eligibility boundary is invalid")
        raw_initially_eligible = getattr(row, initially_eligible)
        if not isinstance(raw_initially_eligible, bool):
            raise RuntimeInitializationError("initially_eligible must be boolean")
        if raw_initially_eligible != bool(eligibility_timestamp <= handoff.t0):
            raise RuntimeInitializationError("initially_eligible disagrees with T0 boundary")
        try:
            history = HistoryState(str(getattr(row, "history_state")))
        except ValueError as exc:
            raise RuntimeInitializationError("history_state is invalid") from exc
        has_delivery = getattr(row, "has_lagged_delivery_experience")
        if not isinstance(has_delivery, bool):
            raise RuntimeInitializationError("has_lagged_delivery_experience must be boolean")
        raw_delivery = getattr(row, "lagged_delivery_difference_days")
        delivery_missing = pd.isna(raw_delivery)
        if has_delivery == delivery_missing:
            raise RuntimeInitializationError("delivery availability and missing value disagree")
        states[agent_id] = CustomerState(
            agent_id=agent_id,
            history_state=history,
            simulated_repeat_count=0,
            last_purchase_time=float((last_timestamp - handoff.t0) / pd.Timedelta(days=1)),
            eligibility_not_before=float((eligibility_timestamp - handoff.t0) / pd.Timedelta(days=1)),
            next_opportunity_sequence=0,
            lagged_delivery_difference_days=None if delivery_missing else float(raw_delivery),
            has_lagged_delivery_experience=has_delivery,
        )
    return InitializedPopulation(
        AgentStore(states), handoff.t0, handoff.cohort_identity_hash, len(states),
        regime.member_id, regime.regime_id,
    )


def make_purchase_id(run_identity: str, agent_id: str, repeat_sequence: int) -> str:
    if not run_identity or not agent_id or isinstance(repeat_sequence, bool) or repeat_sequence < 1:
        raise ValueError("purchase identity requires run, agent, and positive repeat sequence")
    payload = json.dumps(
        {"run_identity": run_identity, "agent_id": agent_id, "repeat_sequence": repeat_sequence},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256(payload).hexdigest()
