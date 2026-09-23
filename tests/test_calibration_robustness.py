"""Deterministic tests for Phase 3C robustness analysis."""

from dataclasses import replace

import pytest

from sme_sim.data.calibration_robustness import (
    APPROVED_OUTPUT_COLUMNS,
    RobustnessDesign,
    build_specification_registry,
    validate_one_at_a_time,
)


def design_mapping() -> dict:
    return {
        "anchor": {
            "specification_id": "M1_A0_B0_C180_T20",
            "price_feature": "category_log_relative_price",
            "delivery_feature": "signed_delivery_difference_days",
            "outcome": "repeat_within_180d",
            "outcome_horizon_days": 180,
            "holdout_fraction": 0.20,
        },
        "price_alternatives": {
            "A0": "category_log_relative_price",
            "A1": "log_index_episode_item_price_total",
            "A2": "log_index_episode_total_paid_proxy",
        },
        "delivery_alternatives": {
            "B0": "signed_delivery_difference_days",
            "B1": "delivery_late_only_days",
            "B2": "delivery_binary_late",
        },
        "outcome_horizons": {"C90": 90, "C180": 180, "C270": 270},
        "horizon_cohorts": ["native", "common_270_observable"],
        "temporal_holdout_fractions": [0.10, 0.15, 0.20, 0.25],
        "cluster_variable": "customer_unique_id",
        "estimator": "ordinary_mle_logit",
        "class_rebalancing": "none",
        "standardization": "none",
        "random_split": False,
        "threshold_tuning": "none",
        "interactions": "none",
        "full_data_refit": False,
        "automatic_selection": False,
        "numerics": {
            "log_loss_epsilon": 1e-15,
            "calibration_logit_epsilon": 1e-12,
            "anchor_rtol": 1e-9,
            "anchor_atol": 1e-12,
        },
        "protected_inputs": {
            "calibration_dataset": "data/processed/olist_calibration_dataset.csv",
            "calibration_design": "configs/calibration_design.yaml",
            "calibration_model": "configs/calibration_model.yaml",
            "historical_feature_foundation": "data/processed/olist_historical_feature_foundation.csv",
            "temporal_index": "data/processed/olist_temporal_index.csv",
            "order_items": "data/raw/olist_order_items_dataset.csv",
            "products": "data/raw/olist_products_dataset.csv",
            "phase3b_coefficients": "outputs/calibration/phase3b_coefficients.csv",
            "phase3b_metrics": "outputs/calibration/phase3b_metrics.csv",
            "phase3b_holdout_calibration": "outputs/calibration/phase3b_holdout_calibration.csv",
            "phase3b_report": "outputs/reports/olist_phase3b_logistic_calibration.md",
        },
    }


def test_registry_is_exact_and_one_at_a_time() -> None:
    design = RobustnessDesign.from_mapping(design_mapping())
    registry = build_specification_registry(design)

    assert [spec.specification_id for spec in registry["price"]] == ["A0", "A1", "A2"]
    assert [spec.specification_id for spec in registry["delivery"]] == ["B0", "B1", "B2"]
    assert [(spec.specification_id, spec.cohort_type) for spec in registry["horizon"]] == [
        ("C90", "native"),
        ("C180", "native"),
        ("C270", "native"),
        ("C90", "common_270_observable"),
        ("C180", "common_270_observable"),
        ("C270", "common_270_observable"),
    ]
    assert [spec.holdout_fraction for spec in registry["temporal"]] == [0.10, 0.15, 0.20, 0.25]
    assert all(
        validate_one_at_a_time(spec, design.anchor)
        for specifications in registry.values()
        for spec in specifications
    )


def test_registry_rejects_two_changed_dimensions() -> None:
    design = RobustnessDesign.from_mapping(design_mapping())
    invalid = replace(
        design.anchor,
        specification_id="INVALID",
        price_feature="log_index_episode_item_price_total",
        delivery_feature="delivery_binary_late",
    )

    with pytest.raises(ValueError, match="exactly one robustness dimension"):
        validate_one_at_a_time(invalid, design.anchor)


@pytest.mark.parametrize(
    "forbidden",
    ["selected_model", "winner", "rank", "score", "recommended_model"],
)
def test_configuration_and_schema_names_exclude_selection_concepts(forbidden: str) -> None:
    assert forbidden not in APPROVED_OUTPUT_COLUMNS
    assert forbidden not in RobustnessDesign.__dataclass_fields__


def test_design_rejects_prohibited_strategy_and_unknown_keys() -> None:
    values = design_mapping()
    values["random_split"] = True
    values["unexpected"] = "not allowed"

    with pytest.raises(ValueError, match="random_split|unknown keys"):
        RobustnessDesign.from_mapping(values)


def test_design_rejects_relaxed_anchor_tolerances() -> None:
    values = design_mapping()
    values["numerics"]["anchor_rtol"] = 1e-6

    with pytest.raises(ValueError, match="anchor_rtol"):
        RobustnessDesign.from_mapping(values)
