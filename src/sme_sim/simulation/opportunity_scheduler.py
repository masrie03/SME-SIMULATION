"""Production opportunity scheduler over the shared Phase 4B wait primitive."""

from __future__ import annotations

from hashlib import sha256
import json

import pandas as pd

from sme_sim.random_utils import RandomStreamKey
from sme_sim.simulation.calibration_config import OpportunityMember
from sme_sim.simulation.events import SimulationEvent
from sme_sim.simulation.handoff import BoundOpportunityRegime
from sme_sim.simulation.opportunity import draw_next_opportunity_time
from sme_sim.simulation.semantics import EventPriorities, EventType
from sme_sim.simulation.state import CustomerState


class OpportunitySchedulingError(ValueError):
    """Raised when a renewal event would violate calibrated semantics."""


class OpportunityScheduler:
    def __init__(
        self,
        regime: BoundOpportunityRegime,
        priorities: EventPriorities,
        t0: pd.Timestamp,
        *,
        master_seed: int,
        run_id: int,
        scenario_scope: str = "common",
    ) -> None:
        self.regime = regime
        self.priorities = priorities
        self.t0 = pd.Timestamp(t0)
        self.master_seed = master_seed
        self.run_id = run_id
        self.scenario_scope = scenario_scope
        self._member = OpportunityMember(
            regime.member_id, regime.family, regime.role, regime.cooldown_days,
            regime.mean_wait_days, regime.interval_days,
        )
        self._scheduled_timestamp: dict[str, tuple[int, pd.Timestamp]] = {}

    def schedule_initial(self, state: CustomerState) -> SimulationEvent:
        base_days = max(0.0, state.eligibility_not_before)
        return self._schedule(
            state,
            base_days,
            self.t0 + pd.to_timedelta(base_days, unit="D"),
        )

    def schedule_after_no_purchase(
        self, state: CustomerState, event_time: float
    ) -> SimulationEvent:
        if event_time < state.eligibility_not_before:
            raise OpportunitySchedulingError("failed opportunity cannot precede eligibility")
        return self._schedule(state, float(event_time), self._prior_timestamp(state, event_time))

    def schedule_after_purchase(
        self, state: CustomerState, purchase_time: float
    ) -> SimulationEvent:
        expected = float(purchase_time) + self.regime.cooldown_days
        if abs(state.eligibility_not_before - expected) > 1e-12:
            raise OpportunitySchedulingError("post-purchase eligibility must equal purchase time plus cooldown")
        prior = self._prior_timestamp(state, purchase_time)
        base_timestamp = prior + pd.to_timedelta(self.regime.cooldown_days, unit="D")
        return self._schedule(state, state.eligibility_not_before, base_timestamp)

    def _prior_timestamp(self, state: CustomerState, event_time: float) -> pd.Timestamp:
        prior = self._scheduled_timestamp.get(state.agent_id)
        if prior is None or prior[0] != state.next_opportunity_sequence:
            raise OpportunitySchedulingError("prior opportunity timestamp is unavailable or stale")
        observed_days = float((prior[1] - self.t0) / pd.Timedelta(days=1))
        if observed_days != float(event_time):
            raise OpportunitySchedulingError("renewal base does not match the processed opportunity")
        return prior[1]

    def _schedule(
        self, state: CustomerState, base_days: float, base_timestamp: pd.Timestamp
    ) -> SimulationEvent:
        sequence = state.next_opportunity_sequence + 1
        key = RandomStreamKey(
            self.master_seed,
            self.run_id,
            state.agent_id,
            sequence,
            "opportunity_wait",
            self.scenario_scope,
        )
        timestamp = draw_next_opportunity_time(self._member, base_timestamp, key)
        event_time = float((timestamp - self.t0) / pd.Timedelta(days=1))
        if event_time <= base_days or event_time <= state.eligibility_not_before:
            raise OpportunitySchedulingError("opportunity must be strictly after its renewal and eligibility bases")
        event_id = sha256(json.dumps(
            {"regime": self.regime.regime_id, "agent": state.agent_id, "sequence": sequence, "time": event_time},
            sort_keys=True, separators=(",", ":"),
        ).encode()).hexdigest()
        event = SimulationEvent.create(
            event_type=EventType.PURCHASE_OPPORTUNITY,
            event_time=event_time,
            agent_id=state.agent_id,
            event_sequence=sequence,
            event_id=event_id,
            priorities=self.priorities,
        )
        self._scheduled_timestamp[state.agent_id] = (sequence, timestamp)
        return event
