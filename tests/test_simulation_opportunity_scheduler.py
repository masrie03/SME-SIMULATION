from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pandas as pd
import pytest

from sme_sim.random_utils import RandomStreamKey, create_keyed_rng
from sme_sim.simulation.calibration_config import OpportunityFamily, OpportunityMember, OpportunityRole
from sme_sim.simulation.handoff import BoundOpportunityRegime
from sme_sim.simulation.opportunity import draw_next_opportunity_time, draw_opportunity_wait_days
from sme_sim.simulation.opportunity_scheduler import OpportunityScheduler
from sme_sim.simulation.semantics import HistoryState, load_simulation_semantics
from sme_sim.simulation.state import CustomerState, advance_opportunity_sequence


T0 = pd.Timestamp("2018-03-02 15:00:37")
PRIORITIES = load_simulation_semantics("configs/simulation_semantics.yaml").event_priorities


def state(eligibility: float = -3.0, sequence: int = 0) -> CustomerState:
    return CustomerState("A", HistoryState.FIRST_PURCHASE, 0, -10.0, eligibility, sequence, None, False)


def member(registry_id: str):
    values = {
        "shifted_c7_m30": (OpportunityFamily.SHIFTED_EXPONENTIAL, OpportunityRole.PRIMARY, 7.0, 30.0, None),
        "shifted_c14_m60": (OpportunityFamily.SHIFTED_EXPONENTIAL, OpportunityRole.OPPORTUNITY_SENSITIVITY, 14.0, 60.0, None),
        "periodic_c7_i30": (OpportunityFamily.DETERMINISTIC_PERIODIC, OpportunityRole.STRUCTURAL_SENSITIVITY, 7.0, None, 30.0),
        "periodic_c14_i60": (OpportunityFamily.DETERMINISTIC_PERIODIC, OpportunityRole.STRUCTURAL_SENSITIVITY, 14.0, None, 60.0),
    }
    family, role, cooldown, mean, interval = values[registry_id]
    return BoundOpportunityRegime(
        registry_id, family, role, cooldown, mean, interval, "r" * 64, -6.0
    )


def test_shared_wait_primitive_preserves_phase4b_formula() -> None:
    phase4b_member = OpportunityMember("x", OpportunityFamily.SHIFTED_EXPONENTIAL, OpportunityRole.PRIMARY, 7.0, 30.0, None)
    key = RandomStreamKey(41, 0, "A", 1, "opportunity_wait")
    uniform = float(create_keyed_rng(key).random())
    expected = max(-30.0 * math.log1p(-uniform), np.finfo(float).eps)
    assert draw_opportunity_wait_days(phase4b_member, key) == expected
    assert draw_next_opportunity_time(phase4b_member, T0, key) == T0 + pd.to_timedelta(expected, unit="D")


def test_initial_failed_and_successful_renewal_bases_are_exact() -> None:
    failed_scheduler = OpportunityScheduler(member("periodic_c7_i30"), PRIORITIES, T0, master_seed=17, run_id=0)
    first = failed_scheduler.schedule_initial(state())
    assert first.event_time == 30.0
    processed = advance_opportunity_sequence(state())
    failed = failed_scheduler.schedule_after_no_purchase(processed, first.event_time)
    assert failed.event_time == 60.0

    purchased_scheduler = OpportunityScheduler(member("periodic_c7_i30"), PRIORITIES, T0, master_seed=17, run_id=0)
    purchased_first = purchased_scheduler.schedule_initial(state())
    purchased = replace(processed, eligibility_not_before=first.event_time + 7.0)
    successor = purchased_scheduler.schedule_after_purchase(purchased, purchased_first.event_time)
    assert successor.event_time == 67.0
    assert successor.event_time > purchased.eligibility_not_before


@pytest.mark.parametrize("registry_id", ["shifted_c7_m30", "shifted_c14_m60", "periodic_c7_i30", "periodic_c14_i60"])
def test_phase4b_reference_and_phase4c_scheduler_have_exact_sequence_parity(registry_id: str) -> None:
    regime = member(registry_id)
    scheduler = OpportunityScheduler(regime, PRIORITIES, T0, master_seed=77, run_id=0)
    current_state = state(eligibility=4.0)
    base = 4.0
    reference_base_timestamp = T0 + pd.to_timedelta(base, unit="D")
    for expected_sequence in range(1, 6):
        event = scheduler.schedule_initial(current_state) if expected_sequence == 1 else scheduler.schedule_after_no_purchase(current_state, base)
        phase4b_member = OpportunityMember(regime.member_id, regime.family, regime.role, regime.cooldown_days, regime.mean_wait_days, regime.interval_days)
        key = RandomStreamKey(77, 0, "A", expected_sequence, "opportunity_wait")
        expected_timestamp = draw_next_opportunity_time(phase4b_member, reference_base_timestamp, key)
        expected_days = float((expected_timestamp - T0) / pd.Timedelta(days=1))
        assert event.event_time == expected_days
        assert event.event_sequence == expected_sequence
        current_state = advance_opportunity_sequence(current_state)
        base = event.event_time
        reference_base_timestamp = expected_timestamp


def test_scheduler_never_schedules_at_or_before_eligibility() -> None:
    scheduler = OpportunityScheduler(member("shifted_c7_m30"), PRIORITIES, T0, master_seed=0, run_id=0)
    created = scheduler.schedule_initial(state(eligibility=10.0))
    assert created.event_time > 10.0
