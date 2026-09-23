"""Deterministic tests for Phase 3C robustness analysis."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from sme_sim.data.calibration_robustness import (
    APPROVED_OUTPUT_COLUMNS,
    AnchorReproductionError,
    RobustnessDesign,
    build_common_horizon_cohorts,
    build_horizon_foundation,
    build_native_horizon_cohort,
    build_specification_registry,
    validate_one_at_a_time,
    verify_native_180_reproduction,
)
from sme_sim.data.calibration_dataset import CalibrationDesign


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


@pytest.fixture
def horizon_features() -> pd.DataFrame:
    starts = pd.date_range("2019-01-01", periods=14, freq="40D")
    full_270 = [True] * 9 + [False] * 5
    full_180 = [True] * 11 + [False] * 3
    return pd.DataFrame(
        {
            "customer_unique_id": [f"u{i}" for i in range(13)] + ["ninety_only"],
            "episode_index": [1] * 14,
            "index_timestamp": starts + pd.Timedelta(days=10),
            "primary_index_eligible": True,
            "primary_outcome_observable": full_180,
            "full_followup_90d": True,
            "full_followup_180d": full_180,
            "full_followup_270d": full_270,
            "repeat_within_90d": pd.array([i % 5 == 0 for i in range(14)], dtype="Int64"),
            "repeat_within_180d": pd.array(
                [int(i % 4 == 0) if full_180[i] else pd.NA for i in range(14)],
                dtype="Int64",
            ),
            "repeat_within_270d": pd.array(
                [int(i % 3 == 0) if full_270[i] else pd.NA for i in range(14)],
                dtype="Int64",
            ),
            "prior_episode_count": [0] * 10 + [1] * 4,
            "index_episode_item_price_total": [float(10 + i) for i in range(14)],
            "index_episode_freight_total": [2.0] * 14,
            "previous_episode_item_price_total": [pd.NA] * 10 + [15.0] * 4,
            "prior_cumulative_item_price_total": [0.0] * 10 + [15.0] * 4,
            "index_episode_actual_delivery_days": [8.0] * 14,
            "index_episode_max_delivery_difference_days": [float(i % 5 - 2) for i in range(14)],
        }
    )


@pytest.fixture
def horizon_items(horizon_features: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_unique_id": horizon_features["customer_unique_id"],
            "episode_index": horizon_features["episode_index"],
            "episode_start_timestamp": horizon_features["index_timestamp"] - pd.Timedelta(days=10),
            "product_category_name": ["category_a"] * 12 + ["category_b", "category_a"],
            "item_price": [float(10 + i) for i in range(14)],
        }
    )


@pytest.fixture
def calibration_design() -> CalibrationDesign:
    return CalibrationDesign.from_yaml("configs/calibration_design.yaml")


def test_historical_category_reference_precedes_every_horizon_filter(
    horizon_features: pd.DataFrame,
    horizon_items: pd.DataFrame,
    calibration_design: CalibrationDesign,
) -> None:
    foundation = build_horizon_foundation(
        horizon_features, horizon_items, calibration_design
    )
    native_90 = build_native_horizon_cohort(foundation, 90)
    native_270 = build_native_horizon_cohort(foundation, 270)
    shared = native_90.assigned.merge(
        native_270.assigned,
        on=["customer_unique_id", "episode_index"],
        suffixes=("_90", "_270"),
    )

    assert len(shared) > 0
    assert np.allclose(
        shared["category_log_relative_price_90"],
        shared["category_log_relative_price_270"],
        rtol=0,
        atol=0,
    )


def test_native_90_is_not_conditioned_on_180_day_observability(
    horizon_features: pd.DataFrame,
    horizon_items: pd.DataFrame,
    calibration_design: CalibrationDesign,
) -> None:
    foundation = build_horizon_foundation(
        horizon_features, horizon_items, calibration_design
    )
    cohort = build_native_horizon_cohort(foundation, 90)

    assert "ninety_only" in set(cohort.assigned["customer_unique_id"])


def test_common_cohort_reuses_exact_rows_and_270_day_purge(
    horizon_features: pd.DataFrame,
    horizon_items: pd.DataFrame,
    calibration_design: CalibrationDesign,
) -> None:
    foundation = build_horizon_foundation(
        horizon_features, horizon_items, calibration_design
    )
    cohorts = build_common_horizon_cohorts(foundation)
    identities = [
        set(
            zip(
                cohort.assigned.customer_unique_id,
                cohort.assigned.episode_index,
                cohort.assigned.temporal_split,
            )
        )
        for cohort in cohorts.values()
    ]

    assert identities[0] == identities[1] == identities[2]
    assert all(cohort.purge_horizon_days == 270 for cohort in cohorts.values())


def test_horizon_foundation_preserves_phase1b_outcomes(
    horizon_features: pd.DataFrame,
    horizon_items: pd.DataFrame,
    calibration_design: CalibrationDesign,
) -> None:
    result = build_horizon_foundation(
        horizon_features, horizon_items, calibration_design
    )
    keys = ["customer_unique_id", "episode_index"]
    expected = horizon_features.set_index(keys)[
        ["repeat_within_90d", "repeat_within_180d", "repeat_within_270d"]
    ].sort_index()
    actual = result.set_index(keys)[expected.columns].sort_index()

    pd.testing.assert_frame_equal(actual, expected)


def test_native_180_reproduction_requires_exact_identity_split_and_features(
    horizon_features: pd.DataFrame,
    horizon_items: pd.DataFrame,
    calibration_design: CalibrationDesign,
) -> None:
    foundation = build_horizon_foundation(
        horizon_features, horizon_items, calibration_design
    )
    native = build_native_horizon_cohort(foundation, 180)
    production = native.assigned.copy(deep=True)
    verify_native_180_reproduction(native, production)
    production.loc[production.index[0], "signed_delivery_difference_days"] += 1

    with pytest.raises(AnchorReproductionError, match="signed_delivery_difference_days"):
        verify_native_180_reproduction(native, production)
