from __future__ import annotations

from pathlib import Path

import pytest

from sme_sim.simulation.experiment_analysis import (
    Phase5AnalysisContractError,
    build_phase5_analysis_contract,
)
from sme_sim.simulation.experiment_config import load_phase5_experiment_config


ROOT = Path(__file__).resolve().parents[1]


def _contract():
    config = load_phase5_experiment_config(ROOT / "configs" / "phase5_experiment.yaml")
    return build_phase5_analysis_contract(config)


def test_seed_registry_and_stability_checkpoints_are_frozen() -> None:
    contract = _contract()
    assert contract.seeds.candidate_registry == tuple(range(51_001, 51_041))
    assert contract.seeds.stability_checkpoints == (5, 10, 20, 30, 40)
    assert contract.seeds.minimum_final_count == 30
    assert contract.seeds.final_count is None
    assert contract.seeds.final_decision_phase == "PHASE_5C"


def test_common_random_number_assignment_is_explicit() -> None:
    seeds = _contract().seeds
    assert seeds.common_random_numbers is True
    assert seeds.scenario_seed_assignment == "same_seed_across_scenarios"


def test_primary_and_secondary_outcomes_are_frozen() -> None:
    outcomes = _contract().outcomes
    assert outcomes.primary_name == "retention_rate_52w"
    assert outcomes.primary_definition == (
        "initial_customers_with_at_least_one_qualifying_simulated_repeat_divided_by_initial_customers"
    )
    assert outcomes.horizon_weeks == 52
    assert outcomes.secondary == (
        "total_repeat_purchases",
        "purchases_per_customer",
        "opportunity_to_purchase_conversion_rate",
        "mean_repeat_purchases_among_retained_customers",
        "weekly_repeat_purchase_count",
        "weekly_cumulative_retained_customers",
        "opportunity_count_per_customer",
        "delivery_experience_summaries",
    )


def test_paired_and_summary_statistics_are_frozen_without_primary_p_values() -> None:
    outcomes = _contract().outcomes
    assert outcomes.paired_differences == (
        "delta_retention",
        "delta_purchases_per_customer",
        "delta_conversion",
    )
    assert outcomes.scenario_summary_statistics == (
        "mean", "median", "standard_deviation", "minimum", "maximum",
        "percentile_2_5", "percentile_97_5",
    )
    assert outcomes.paired_summary_statistics == (
        "mean_paired_difference", "median_paired_difference",
        "percentile_2_5", "percentile_97_5",
    )
    assert outcomes.classical_p_values_primary is False


def test_evidence_tiers_are_targeted_and_not_cartesian() -> None:
    tiers = _contract().evidence_tiers
    assert tiers.tier_1_primary == "primary_13_scenarios"
    assert tiers.tier_2_opportunity_robustness == "targeted_3_contexts_x_4_regimes"
    assert tiers.tier_3_parameter_uncertainty == "targeted_delivery_and_locked_future_price"
    assert tiers.cartesian_product_permitted is False


def test_mutated_seed_contract_is_rejected() -> None:
    config = load_phase5_experiment_config(ROOT / "configs" / "phase5_experiment.yaml")
    config.raw["seeds"]["minimum_final_count"] = 29  # type: ignore[index]
    with pytest.raises(Phase5AnalysisContractError, match="seed contract"):
        build_phase5_analysis_contract(config)
