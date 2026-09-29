"""Frozen seed and analysis contracts for Phase 5A (no experiment execution)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from sme_sim.simulation.experiment_config import Phase5ExperimentConfig


class Phase5AnalysisContractError(ValueError):
    """Raised when the approved Phase 5A analysis metadata is altered."""


@dataclass(frozen=True)
class SeedContract:
    candidate_registry: tuple[int, ...]
    stability_checkpoints: tuple[int, ...]
    minimum_final_count: int
    final_count: int | None
    final_decision_phase: str
    common_random_numbers: bool
    scenario_seed_assignment: str


@dataclass(frozen=True)
class OutcomeContract:
    primary_name: str
    primary_definition: str
    horizon_weeks: int
    secondary: tuple[str, ...]
    paired_differences: tuple[str, ...]
    scenario_summary_statistics: tuple[str, ...]
    paired_summary_statistics: tuple[str, ...]
    classical_p_values_primary: bool


@dataclass(frozen=True)
class EvidenceTierContract:
    tier_1_primary: str
    tier_2_opportunity_robustness: str
    tier_3_parameter_uncertainty: str
    cartesian_product_permitted: bool


@dataclass(frozen=True)
class Phase5AnalysisContract:
    seeds: SeedContract
    outcomes: OutcomeContract
    evidence_tiers: EvidenceTierContract


def build_phase5_analysis_contract(config: Phase5ExperimentConfig) -> Phase5AnalysisContract:
    raw = config.raw
    seeds_raw = _mapping(raw.get("seeds"), "seeds")
    outcomes_raw = _mapping(raw.get("outcomes"), "outcomes")
    primary_raw = _mapping(outcomes_raw.get("primary"), "outcomes.primary")
    tiers_raw = _mapping(raw.get("evidence_tiers"), "evidence_tiers")

    seeds = SeedContract(
        candidate_registry=_integers(seeds_raw.get("candidate_registry"), "candidate_registry"),
        stability_checkpoints=_integers(seeds_raw.get("stability_checkpoints"), "stability_checkpoints"),
        minimum_final_count=_integer(seeds_raw.get("minimum_final_count"), "minimum_final_count"),
        final_count=_optional_integer(seeds_raw.get("final_count"), "final_count"),
        final_decision_phase=_string(seeds_raw.get("final_decision_phase"), "final_decision_phase"),
        common_random_numbers=_boolean(seeds_raw.get("common_random_numbers"), "common_random_numbers"),
        scenario_seed_assignment=_string(seeds_raw.get("scenario_seed_assignment"), "scenario_seed_assignment"),
    )
    outcomes = OutcomeContract(
        primary_name=_string(primary_raw.get("name"), "outcomes.primary.name"),
        primary_definition=_string(primary_raw.get("definition"), "outcomes.primary.definition"),
        horizon_weeks=_integer(primary_raw.get("horizon_weeks"), "outcomes.primary.horizon_weeks"),
        secondary=_strings(outcomes_raw.get("secondary"), "outcomes.secondary"),
        paired_differences=_strings(outcomes_raw.get("paired_differences"), "outcomes.paired_differences"),
        scenario_summary_statistics=_strings(
            outcomes_raw.get("scenario_summary_statistics"), "outcomes.scenario_summary_statistics"
        ),
        paired_summary_statistics=_strings(
            outcomes_raw.get("paired_summary_statistics"), "outcomes.paired_summary_statistics"
        ),
        classical_p_values_primary=_boolean(
            outcomes_raw.get("classical_p_values_primary"), "outcomes.classical_p_values_primary"
        ),
    )
    tiers = EvidenceTierContract(
        tier_1_primary=_string(tiers_raw.get("tier_1_primary"), "evidence_tiers.tier_1_primary"),
        tier_2_opportunity_robustness=_string(
            tiers_raw.get("tier_2_opportunity_robustness"), "evidence_tiers.tier_2_opportunity_robustness"
        ),
        tier_3_parameter_uncertainty=_string(
            tiers_raw.get("tier_3_parameter_uncertainty"), "evidence_tiers.tier_3_parameter_uncertainty"
        ),
        cartesian_product_permitted=_boolean(
            tiers_raw.get("cartesian_product_permitted"), "evidence_tiers.cartesian_product_permitted"
        ),
    )
    contract = Phase5AnalysisContract(seeds=seeds, outcomes=outcomes, evidence_tiers=tiers)
    _validate(contract)
    return contract


def _validate(contract: Phase5AnalysisContract) -> None:
    expected_seeds = SeedContract(
        tuple(range(51_001, 51_041)), (5, 10, 20, 30, 40), 30, None,
        "PHASE_5C", True, "same_seed_across_scenarios",
    )
    if contract.seeds != expected_seeds:
        raise Phase5AnalysisContractError("Phase 5A seed contract differs from the frozen design")
    expected_outcomes = OutcomeContract(
        "retention_rate_52w",
        "initial_customers_with_at_least_one_qualifying_simulated_repeat_divided_by_initial_customers",
        52,
        (
            "total_repeat_purchases", "purchases_per_customer",
            "opportunity_to_purchase_conversion_rate",
            "mean_repeat_purchases_among_retained_customers",
            "weekly_repeat_purchase_count", "weekly_cumulative_retained_customers",
            "opportunity_count_per_customer", "delivery_experience_summaries",
        ),
        ("delta_retention", "delta_purchases_per_customer", "delta_conversion"),
        ("mean", "median", "standard_deviation", "minimum", "maximum", "percentile_2_5", "percentile_97_5"),
        ("mean_paired_difference", "median_paired_difference", "percentile_2_5", "percentile_97_5"),
        False,
    )
    if contract.outcomes != expected_outcomes:
        raise Phase5AnalysisContractError("Phase 5A outcome contract differs from the frozen design")
    expected_tiers = EvidenceTierContract(
        "primary_13_scenarios", "targeted_3_contexts_x_4_regimes",
        "targeted_delivery_and_locked_future_price", False,
    )
    if contract.evidence_tiers != expected_tiers:
        raise Phase5AnalysisContractError("Phase 5A evidence tiers differ from the frozen design")


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise Phase5AnalysisContractError(f"{name} must be a mapping")
    return value


def _string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise Phase5AnalysisContractError(f"{name} must be a non-empty string")
    return value


def _strings(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise Phase5AnalysisContractError(f"{name} must be a list")
    return tuple(_string(item, name) for item in value)


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise Phase5AnalysisContractError(f"{name} must be an integer")
    return value


def _optional_integer(value: object, name: str) -> int | None:
    return None if value is None else _integer(value, name)


def _integers(value: object, name: str) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise Phase5AnalysisContractError(f"{name} must be a list")
    return tuple(_integer(item, name) for item in value)


def _boolean(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise Phase5AnalysisContractError(f"{name} must be boolean")
    return value
