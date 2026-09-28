from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest

from sme_sim.config import ConfigError
from sme_sim.simulation.calibration_config import (
    CalibrationApprovalError,
    CalibrationStage,
    OpportunityFamily,
    SimulationCalibrationConfig,
    build_calibration_regime_id,
    load_simulation_calibration_config,
    require_stage_c_approval,
)


CONFIG_PATH = Path("configs/simulation_calibration.yaml")


def audit_only_mapping() -> dict[str, object]:
    return {
        "schema_version": 1,
        "stage": "AUDIT_ONLY",
        "t0": {
            "rule": "latest_instant_at_or_before_observation_end_minus_horizon",
            "horizon_days": 180,
        },
        "population": {
            "primary_scope": "full_eligible_t0_cohort",
            "subset_requires_researcher_review": True,
            "unresolved_latest_purchase_policy": "exclude_without_backtracking",
        },
        "permitted_opportunity_families": [
            "shifted_exponential",
            "deterministic_periodic",
        ],
        "opportunity_registry": [],
        "researcher_approval": None,
        "solver_controls": None,
        "reference_conditions": {
            "price_exposure": "baseline_no_scenario_shift",
            "delivery_process": "empirical_coherent_pair",
            "delivery_sensitivity": "central_signed_days_proxy_pending",
            "horizon_days": 180,
            "missing_delivery_contribution": "zero_with_missing_indicator",
        },
        "delivery": {
            "pair_rule": "max_signed_deviation_constituent",
            "scenario_transform": "additive_signed_days_reject_resample",
            "refit_formula": "repeat_within_180d ~ intercept + signed_delivery_difference_days",
            "refit_intercept_simulator_consumable": False,
            "uncertainty_representation": "finite_named_signed_days_set",
        },
        "price": {
            "behavioural_status": "SCENARIO_CONTROLLED",
            "reference_sensitivity": "zero_effect",
            "input_transformation": "log1p_proportional_change",
            "empirical_refit_permitted": False,
        },
        "protected_inputs": {
            "temporal_index": "data/processed/olist_temporal_index.csv",
            "historical_features": "data/processed/olist_historical_feature_foundation.csv",
            "phase3c_temporal": "outputs/calibration/phase3c_temporal_robustness.csv",
            "phase3d_policy": "configs/behavioural_parameter_policy.yaml",
            "phase4a_semantics": "configs/simulation_semantics.yaml",
        },
        "outputs": {
            "t0_audit": "outputs/calibration/phase4b_t0_audit.csv",
            "opportunity_candidates": "outputs/calibration/phase4b_opportunity_candidates.csv",
            "draft_report": "outputs/reports/olist_phase4b_simulation_calibration.md",
            "baseline_calibration": "outputs/calibration/phase4b_baseline_calibration.csv",
            "delivery_refit": "outputs/calibration/phase4b_delivery_refit.csv",
            "delivery_uncertainty": "outputs/calibration/phase4b_delivery_uncertainty.csv",
            "handoff_manifest": "outputs/calibration/phase4b_handoff_manifest.json",
        },
    }


def shifted_member() -> dict[str, object]:
    return {
        "member_id": "primary_shifted",
        "family": "shifted_exponential",
        "role": "primary",
        "cooldown_days": 7.0,
        "mean_wait_days": 30.0,
        "interval_days": None,
    }


def approved_mapping() -> dict[str, object]:
    values = audit_only_mapping()
    values["stage"] = "CALIBRATION_APPROVED"
    values["opportunity_registry"] = [
        shifted_member(),
        {
            "member_id": "periodic_sensitivity",
            "family": "deterministic_periodic",
            "role": "sensitivity",
            "cooldown_days": 7.0,
            "mean_wait_days": None,
            "interval_days": 45.0,
        },
    ]
    values["researcher_approval"] = {
        "approval_id": "phase4b-review-1",
        "approval_date": "2026-10-01",
    }
    values["solver_controls"] = {
        "alpha_lower": -12.0,
        "alpha_upper": 2.0,
        "rate_tolerance": 0.0001,
        "alpha_tolerance": 0.0001,
        "verification_tolerance": 0.0002,
        "maximum_iterations": 100,
        "stability_tolerance": 0.0002,
        "calibration_seeds": [1, 2],
        "verification_seeds": [3, 4],
    }
    return values


def test_repository_config_is_audit_only_with_empty_registry() -> None:
    config = load_simulation_calibration_config(CONFIG_PATH)
    assert config.stage is CalibrationStage.AUDIT_ONLY
    assert config.opportunity_registry == ()
    assert config.researcher_approval is None
    assert config.solver_controls is None


def test_audit_only_config_rejects_numerical_opportunity_values() -> None:
    values = audit_only_mapping()
    values["opportunity_registry"] = [shifted_member()]
    with pytest.raises(ConfigError, match="AUDIT_ONLY.*empty"):
        SimulationCalibrationConfig.from_mapping(values)


def test_stage_c_requires_explicit_approval_and_complete_controls() -> None:
    config = SimulationCalibrationConfig.from_mapping(audit_only_mapping())
    with pytest.raises(CalibrationApprovalError, match="researcher approval"):
        require_stage_c_approval(config)


def test_approved_config_accepts_only_two_frozen_families() -> None:
    config = SimulationCalibrationConfig.from_mapping(approved_mapping())
    assert tuple(item.family for item in config.opportunity_registry) == (
        OpportunityFamily.SHIFTED_EXPONENTIAL,
        OpportunityFamily.DETERMINISTIC_PERIODIC,
    )
    require_stage_c_approval(config)


@pytest.mark.parametrize(
    "family", ["empirical_interpurchase", "weibull", "weekly_probability"]
)
def test_unapproved_opportunity_family_is_rejected(family: str) -> None:
    values = approved_mapping()
    values["opportunity_registry"][0]["family"] = family  # type: ignore[index]
    with pytest.raises(ConfigError, match="family"):
        SimulationCalibrationConfig.from_mapping(values)


def test_family_specific_parameters_must_be_positive_and_exclusive() -> None:
    values = approved_mapping()
    values["opportunity_registry"][0]["mean_wait_days"] = 0.0  # type: ignore[index]
    with pytest.raises(ConfigError, match="mean_wait_days"):
        SimulationCalibrationConfig.from_mapping(values)

    values = approved_mapping()
    values["opportunity_registry"][0]["interval_days"] = 10.0  # type: ignore[index]
    with pytest.raises(ConfigError, match="interval_days"):
        SimulationCalibrationConfig.from_mapping(values)


def test_calibration_and_verification_seeds_must_be_disjoint() -> None:
    values = approved_mapping()
    values["solver_controls"]["verification_seeds"] = [2, 3]  # type: ignore[index]
    with pytest.raises(ConfigError, match="disjoint"):
        SimulationCalibrationConfig.from_mapping(values)


@pytest.mark.parametrize(
    "field", ["alpha", "coefficient", "beta", "fitted_value", "price_beta"]
)
def test_fitted_values_are_rejected_recursively(field: str) -> None:
    values = audit_only_mapping()
    values["price"] = {**values["price"], field: 1.0}  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="prohibited"):
        SimulationCalibrationConfig.from_mapping(values)


def test_unknown_top_level_key_and_string_boolean_are_rejected() -> None:
    values = audit_only_mapping()
    values["unexpected"] = True
    with pytest.raises(ConfigError, match="unknown"):
        SimulationCalibrationConfig.from_mapping(values)

    values = audit_only_mapping()
    values["population"]["subset_requires_researcher_review"] = "true"  # type: ignore[index]
    with pytest.raises(ConfigError, match="boolean"):
        SimulationCalibrationConfig.from_mapping(values)


def test_regime_identity_tracks_reference_regime_not_sweep_values() -> None:
    config = SimulationCalibrationConfig.from_mapping(approved_mapping())
    member = config.opportunity_registry[0]
    first = build_calibration_regime_id(
        config=config,
        t0=pd.Timestamp("2018-03-02 15:00:37"),
        cohort_identity_hash="cohort-a",
        opportunity_member=member,
        reference_conditions=config.reference_conditions,
    )
    second = build_calibration_regime_id(
        config=config,
        t0=pd.Timestamp("2018-03-02 15:00:37"),
        cohort_identity_hash="cohort-a",
        opportunity_member=member,
        reference_conditions=config.reference_conditions,
    )
    assert first == second
    assert len(first) == 64

