"""Tests for the frozen Phase 4A simulation-semantics contract."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from sme_sim.config import ConfigError, ExperimentConfig
from sme_sim.simulation.semantics import (
    BaselinePolicyClass,
    EventType,
    HistoryState,
    OpportunityProcessClass,
    SimulationSemantics,
    load_simulation_semantics,
    validate_semantics_with_experiment,
)


def semantic_mapping() -> dict[str, object]:
    return {
        "semantics_version": 1,
        "evidence_boundary": {
            "empirical_context": "brazilian_olist_proxy",
            "target_context": "malaysian_ecommerce_sme_exploratory_decision_support",
            "causal_claims": "prohibited",
            "malaysian_parameter_claims": "prohibited",
        },
        "clock": {
            "event_time_unit": "day",
            "reporting_interval_days": 7,
            "reporting_creates_decision": False,
        },
        "opportunity": {
            "classification": "SCENARIO_CONTROLLED_EMPIRICALLY_BOUNDED",
            "stages": ["eligibility", "opportunity", "conditional_purchase_decision"],
            "observed_interpurchase_is_opportunity_wait": False,
            "latent_fit_from_transactions_permitted": False,
            "replaceable_process": True,
        },
        "baseline": {
            "classification": "SIMULATION_CALIBRATED_CONDITIONAL_BASELINE",
            "population_scope": "population_wide",
            "calibration_target": "repeat_within_180d",
            "calibration_horizon_days": 180,
            "direct_time_conversion_permitted": False,
            "recalibrate_after_material_opportunity_change": True,
            "numerical_value_present": False,
        },
        "initialization": {
            "persistent_identity": "customer_unique_id",
            "index_timestamp_field": "index_timestamp",
            "eligibility_field": "primary_index_eligible",
            "cutoff_symbol": "T0",
            "selection_rule": "latest_eligible_at_or_before_cutoff",
            "one_agent_per_customer": True,
            "random_row_selection": False,
            "post_cutoff_information_permitted": False,
        },
        "history_state": {
            "values": ["first_purchase", "returning"],
            "transition": "first_successful_simulated_repeat",
            "returning_is_absorbing": True,
            "enters_primary_utility": False,
            "alters_primary_opportunity_process": False,
        },
        "delivery": {
            "estimated_duration_symbol": "E",
            "signed_deviation_symbol": "D",
            "actual_duration_symbol": "A",
            "identity": "A=E+D",
            "actual_duration_strictly_positive": True,
            "independent_incoherent_sampling_permitted": False,
            "silent_clamping_permitted": False,
        },
        "decision": {
            "opportunity_index_symbol": "k",
            "reporting_time_symbol": "t",
            "conditional_on_realised_eligible_opportunity": True,
            "predictors": ["price_exposure", "delivery_state"],
            "history_state_predictor": False,
        },
        "event_priorities": {
            "delivery_realization": 10,
            "purchase_opportunity": 20,
            "reporting_boundary": 30,
        },
    }


def test_frozen_classifications_are_exact() -> None:
    semantics = SimulationSemantics.from_mapping(semantic_mapping())

    assert (
        semantics.opportunity.classification
        is OpportunityProcessClass.SCENARIO_CONTROLLED_EMPIRICALLY_BOUNDED
    )
    assert (
        semantics.baseline.classification
        is BaselinePolicyClass.SIMULATION_CALIBRATED_CONDITIONAL_BASELINE
    )
    assert semantics.baseline.calibration_horizon_days == 180
    assert semantics.clock.event_time_unit == "day"
    assert semantics.clock.reporting_interval_days == 7
    assert semantics.clock.reporting_creates_decision is False


def test_history_and_event_enums_are_exact() -> None:
    assert {state.value for state in HistoryState} == {"first_purchase", "returning"}
    assert {event.value for event in EventType} == {
        "delivery_realization",
        "purchase_opportunity",
        "reporting_boundary",
    }


def test_unknown_nested_key_is_rejected() -> None:
    values = deepcopy(semantic_mapping())
    values["delivery"]["unexpected"] = "value"  # type: ignore[index]

    with pytest.raises(ConfigError, match="unknown"):
        SimulationSemantics.from_mapping(values)


@pytest.mark.parametrize(
    "field",
    [
        "coefficient",
        "beta",
        "intercept",
        "opportunity_rate",
        "cooldown_days",
        "delivery_distribution",
        "calibrated_probability",
    ],
)
def test_phase4b_numerical_choices_are_rejected_recursively(field: str) -> None:
    values = deepcopy(semantic_mapping())
    values["metadata"] = {field: 1.0}

    with pytest.raises(ConfigError, match="prohibited"):
        SimulationSemantics.from_mapping(values)


def test_string_boolean_is_rejected() -> None:
    values = deepcopy(semantic_mapping())
    values["clock"]["reporting_creates_decision"] = "false"  # type: ignore[index]

    with pytest.raises(ConfigError, match="boolean"):
        SimulationSemantics.from_mapping(values)


@pytest.mark.parametrize(
    ("section", "field"),
    [
        ("history_state", "enters_primary_utility"),
        ("history_state", "alters_primary_opportunity_process"),
        ("clock", "reporting_creates_decision"),
        ("opportunity", "latent_fit_from_transactions_permitted"),
        ("baseline", "direct_time_conversion_permitted"),
        ("initialization", "random_row_selection"),
        ("initialization", "post_cutoff_information_permitted"),
        ("delivery", "silent_clamping_permitted"),
    ],
)
def test_prohibited_semantic_flags_cannot_be_enabled(section: str, field: str) -> None:
    values = deepcopy(semantic_mapping())
    values[section][field] = True  # type: ignore[index]

    with pytest.raises(ConfigError, match=field):
        SimulationSemantics.from_mapping(values)


def test_opportunity_stages_are_exact_and_ordered() -> None:
    values = deepcopy(semantic_mapping())
    values["opportunity"]["stages"] = [  # type: ignore[index]
        "eligibility",
        "conditional_purchase_decision",
        "opportunity",
    ]

    with pytest.raises(ConfigError, match="stages"):
        SimulationSemantics.from_mapping(values)


def test_event_priorities_must_be_unique_and_ordered() -> None:
    duplicate = deepcopy(semantic_mapping())
    duplicate["event_priorities"]["purchase_opportunity"] = 10  # type: ignore[index]
    with pytest.raises(ConfigError, match="priorit"):
        SimulationSemantics.from_mapping(duplicate)

    reversed_order = deepcopy(semantic_mapping())
    reversed_order["event_priorities"]["delivery_realization"] = 40  # type: ignore[index]
    with pytest.raises(ConfigError, match="delivery"):
        SimulationSemantics.from_mapping(reversed_order)


def test_experiment_period_count_is_validated_without_duplication() -> None:
    semantics = SimulationSemantics.from_mapping(semantic_mapping())
    valid = ExperimentConfig(population_size=10_000, periods=52, num_seeds=30, master_seed=42)
    validate_semantics_with_experiment(semantics, valid)

    invalid = ExperimentConfig(population_size=10_000, periods=51, num_seeds=30, master_seed=42)
    with pytest.raises(ConfigError, match="52"):
        validate_semantics_with_experiment(semantics, invalid)


def test_repository_semantic_configuration_loads() -> None:
    semantics = load_simulation_semantics(Path("configs/simulation_semantics.yaml"))
    assert semantics.initialization.persistent_identity == "customer_unique_id"
    assert semantics.decision.opportunity_index_symbol == "k"
    assert semantics.decision.reporting_time_symbol == "t"
def test_repository_documentation_records_phase4a_semantic_infrastructure() -> None:
    readme = Path("README.md").read_text(encoding="utf-8")
    assumptions = Path("docs/assumptions.md").read_text(encoding="utf-8")
    assert "Phase 4A — formal simulation semantics infrastructure implemented" in readme
    assert "SCENARIO_CONTROLLED_EMPIRICALLY_BOUNDED" in assumptions
    assert "SIMULATION_CALIBRATED_CONDITIONAL_BASELINE" in assumptions
    assert "latest eligible" in assumptions
    assert "A = E + D > 0" in assumptions
    assert "No opportunity process or conditional baseline has been calibrated" in assumptions
