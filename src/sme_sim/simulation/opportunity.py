"""Bounded opportunity-process tools for Phase 4B calibration audits.

This module does not infer latent opportunities from successful purchases and
does not implement the production simulation event loop.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from sme_sim.random_utils import RandomStreamKey, create_keyed_rng
from sme_sim.simulation.calibration_config import OpportunityFamily, OpportunityMember


class OpportunityContractError(ValueError):
    """Raised when an opportunity assumption violates the frozen contract."""


@dataclass(frozen=True)
class OpportunityPlausibilitySummary:
    population_count: int
    opportunity_count: int
    zero_opportunity_customers: int
    mean_opportunities_per_customer: float
    median_time_to_first_repeat_days: float
    repeat_proportion_90d: float
    repeat_proportion_180d: float
    repeat_proportion_270d: float
    successful_interval_p25: float
    successful_interval_median: float
    successful_interval_p75: float
    short_successful_interval_count: int
    historical_intervals_are_opportunity_waits: bool = False


def draw_next_opportunity_time(
    member: OpportunityMember,
    eligibility_time: pd.Timestamp,
    key: RandomStreamKey,
) -> pd.Timestamp:
    """Draw one next eligible opportunity under an approved family."""

    eligible = pd.Timestamp(eligibility_time)
    if pd.isna(eligible):
        raise OpportunityContractError("eligibility_time must be valid.")
    return eligible + pd.to_timedelta(draw_opportunity_wait_days(member, key), unit="D")


def draw_opportunity_wait_days(
    member: OpportunityMember,
    key: RandomStreamKey,
) -> float:
    """Draw the shared strictly-positive wait used by calibration and simulation."""

    if member.family is OpportunityFamily.SHIFTED_EXPONENTIAL:
        if member.mean_wait_days is None or member.mean_wait_days <= 0:
            raise OpportunityContractError("shifted_exponential requires mean_wait_days.")
        uniform = float(create_keyed_rng(key).random())
        return max(
            -float(member.mean_wait_days) * math.log1p(-uniform),
            np.finfo(float).eps,
        )
    if member.family is OpportunityFamily.DETERMINISTIC_PERIODIC:
        if member.interval_days is None or member.interval_days <= 0:
            raise OpportunityContractError("deterministic_periodic requires interval_days.")
        return float(member.interval_days)
    raise OpportunityContractError(f"Opportunity family is not approved: {member.family!r}")


def generate_first_repeat_opportunities(
    agents: pd.DataFrame,
    member: OpportunityMember,
    *,
    horizon_end: pd.Timestamp,
    master_seed: int,
    run_id: int,
) -> pd.DataFrame:
    """Generate at most the first calibration opportunity for every agent."""

    required = {"customer_unique_id", "eligibility_not_before"}
    missing = sorted(required - set(agents.columns))
    if missing:
        raise OpportunityContractError("Agents missing fields: " + ", ".join(missing))
    end = pd.Timestamp(horizon_end)
    output: list[dict[str, object]] = []
    for row in agents.sort_values("customer_unique_id", kind="mergesort").itertuples(index=False):
        customer = str(row.customer_unique_id)
        key = RandomStreamKey(
            master_seed=master_seed,
            run_id=run_id,
            agent_id=customer,
            opportunity_index=1,
            draw_type="opportunity_wait",
        )
        opportunity = draw_next_opportunity_time(
            member, pd.Timestamp(row.eligibility_not_before), key
        )
        if opportunity <= end:
            output.append(
                {
                    "customer_unique_id": customer,
                    "opportunity_index": 1,
                    "opportunity_time": opportunity,
                    "member_id": member.member_id,
                }
            )
    return pd.DataFrame(
        output,
        columns=["customer_unique_id", "opportunity_index", "opportunity_time", "member_id"],
    )


def summarize_opportunity_plausibility(
    cohort: pd.DataFrame,
    opportunities: pd.DataFrame,
    first_repeats: pd.DataFrame,
    successful_intervals: pd.Series,
) -> OpportunityPlausibilitySummary:
    """Compare candidate opportunity implications with purchase timing descriptively."""

    population = int(cohort["customer_unique_id"].nunique())
    counts = opportunities.groupby("customer_unique_id").size() if not opportunities.empty else pd.Series(dtype=int)
    repeat_days = pd.to_numeric(first_repeats["first_repeat_days"], errors="coerce").dropna()
    intervals = pd.to_numeric(successful_intervals, errors="coerce").dropna()

    def proportion(days: float) -> float:
        return float(repeat_days.le(days).sum() / population) if population else float("nan")

    return OpportunityPlausibilitySummary(
        population_count=population,
        opportunity_count=int(len(opportunities)),
        zero_opportunity_customers=max(population - int(counts.size), 0),
        mean_opportunities_per_customer=float(len(opportunities) / population) if population else float("nan"),
        median_time_to_first_repeat_days=float(repeat_days.median()) if len(repeat_days) else float("nan"),
        repeat_proportion_90d=proportion(90),
        repeat_proportion_180d=proportion(180),
        repeat_proportion_270d=proportion(270),
        successful_interval_p25=float(intervals.quantile(0.25)) if len(intervals) else float("nan"),
        successful_interval_median=float(intervals.median()) if len(intervals) else float("nan"),
        successful_interval_p75=float(intervals.quantile(0.75)) if len(intervals) else float("nan"),
        short_successful_interval_count=int(intervals.lt(5.0).sum()),
    )


def validate_candidate_assumption_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate a small, unapproved researcher-candidate registry."""

    selection_fields = {
        "score", "rank", "winner", "selected", "selected_model",
        "recommended_model", "probability", "weight",
    }
    present = sorted(selection_fields & set(frame.columns))
    if present:
        raise OpportunityContractError("Candidate table contains prohibited selection field: " + ", ".join(present))
    required = {
        "member_id", "family", "role", "cooldown_days", "mean_wait_days",
        "interval_days", "assumption_not_empirically_identified", "provenance",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise OpportunityContractError("Candidate table missing fields: " + ", ".join(missing))
    if not frame["assumption_not_empirically_identified"].map(lambda value: value is True or isinstance(value, np.bool_) and bool(value)).all():
        raise OpportunityContractError("Every candidate must be labelled as an assumption, not empirical identification.")
    approved = {item.value for item in OpportunityFamily}
    if not set(frame["family"]).issubset(approved):
        raise OpportunityContractError("Candidate table contains an unapproved opportunity family.")
    if frame["member_id"].duplicated().any():
        raise OpportunityContractError("Candidate member_id values must be unique.")
    checked = frame.copy(deep=True)
    for row in checked.itertuples(index=False):
        if row.family == OpportunityFamily.SHIFTED_EXPONENTIAL.value:
            if pd.isna(row.mean_wait_days) or not pd.isna(row.interval_days):
                raise OpportunityContractError("Shifted-exponential candidates require only mean_wait_days.")
        elif pd.isna(row.interval_days) or not pd.isna(row.mean_wait_days):
            raise OpportunityContractError("Periodic candidates require only interval_days.")
    return checked
