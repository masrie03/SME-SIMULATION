"""Deterministic tests for Phase 3C robustness analysis."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import sme_sim.data.calibration_robustness as robustness

from sme_sim.data.calibration_robustness import (
    APPROVED_OUTPUT_COLUMNS,
    AnchorReproductionError,
    Phase3BAnchorSnapshot,
    Phase3CRobustnessResult,
    RobustnessDesign,
    SensitivitySpecification,
    analyze_robustness,
    build_common_horizon_cohorts,
    build_frozen_split_cohort,
    build_horizon_foundation,
    build_native_horizon_cohort,
    build_specification_registry,
    build_stability_row,
    build_temporal_cutoff_cohort,
    evaluate_sensitivity_fit,
    fit_sensitivity_specification,
    hash_protected_paths,
    make_phase3b_adapter,
    render_phase3c_report,
    run_phase3c_robustness,
    validate_one_at_a_time,
    verify_anchor_reproduction,
    verify_native_180_reproduction,
    verify_t20_reproduction,
    warning_signature,
    write_phase3c_artifacts,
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


@pytest.fixture
def sensitivity_frame() -> pd.DataFrame:
    timestamps = pd.Series(
        [pd.Timestamp("2017-01-01") + pd.Timedelta(days=60 * index) for index in range(20)]
    )
    return pd.DataFrame(
        {
            "customer_unique_id": [f"u{index % 10}" for index in range(20)],
            "episode_index": [1] * 10 + [2] * 10,
            "index_timestamp": timestamps,
            "history_state": [
                "returning" if index % 2 else "first_purchase" for index in range(20)
            ],
            "history_state_returning": [index % 2 for index in range(20)],
            "category_log_relative_price": [float(index) / 10 for index in range(20)],
            "log_index_episode_item_price_total": [2.0 + index / 20 for index in range(20)],
            "log_index_episode_total_paid_proxy": [2.1 + index / 20 for index in range(20)],
            "signed_delivery_difference_days": [float(index % 7 - 3) for index in range(20)],
            "delivery_late_only_days": [float(max(index % 7 - 3, 0)) for index in range(20)],
            "delivery_binary_late": [int(index % 7 - 3 > 0) for index in range(20)],
            "repeat_within_180d": [int(index % 3 == 1) for index in range(20)],
            "temporal_split": ["train"] * 14 + ["purged"] * 2 + ["holdout"] * 4,
        }
    )


def _registry_spec(dimension: str, specification_id: str) -> SensitivitySpecification:
    registry = build_specification_registry(RobustnessDesign.from_mapping(design_mapping()))
    return next(
        spec
        for spec in registry[dimension]
        if spec.specification_id == specification_id
    )


def test_price_substitution_keeps_production_split_and_changes_only_price(
    sensitivity_frame: pd.DataFrame,
) -> None:
    spec = _registry_spec("price", "A1")
    cohort = build_frozen_split_cohort(sensitivity_frame, spec)

    assert cohort.assigned["temporal_split"].equals(
        sensitivity_frame["temporal_split"]
    )
    assert cohort.outcome == "repeat_within_180d"
    assert spec.delivery_feature == "signed_delivery_difference_days"


def test_alternative_feature_missingness_drops_rows_without_imputation(
    sensitivity_frame: pd.DataFrame,
) -> None:
    spec = _registry_spec("price", "A1")
    sensitivity_frame.loc[3, "log_index_episode_item_price_total"] = np.nan
    cohort = build_frozen_split_cohort(sensitivity_frame, spec)

    assert 3 not in cohort.assigned.index
    assert cohort.safeguards["no_imputation"]


def test_alternative_missingness_at_first_holdout_row_preserves_frozen_boundary(
    sensitivity_frame: pd.DataFrame,
) -> None:
    spec = _registry_spec("price", "A1")
    original_boundary = pd.to_datetime(
        sensitivity_frame.loc[
            sensitivity_frame["temporal_split"].eq("holdout"), "index_timestamp"
        ]
    ).min()
    sensitivity_frame.loc[16, "log_index_episode_item_price_total"] = np.nan
    cohort = build_frozen_split_cohort(sensitivity_frame, spec)

    assert cohort.holdout_start_timestamp == original_boundary
    assert 16 not in cohort.assigned.index
    assert cohort.assigned["temporal_split"].equals(
        sensitivity_frame.loc[cohort.assigned.index, "temporal_split"]
    )


def test_exclusion_audit_tracks_split_class_and_feature_missingness(
    sensitivity_frame: pd.DataFrame,
) -> None:
    spec = _registry_spec("price", "A1")
    sensitivity_frame.loc[1, "log_index_episode_item_price_total"] = np.nan
    sensitivity_frame.loc[14, "log_index_episode_item_price_total"] = np.nan
    sensitivity_frame.loc[16, "log_index_episode_item_price_total"] = np.nan
    cohort = build_frozen_split_cohort(sensitivity_frame, spec)
    row = build_stability_row(
        evaluate_sensitivity_fit(
            fit_sensitivity_specification(cohort, spec, RobustnessDesign.from_mapping(design_mapping())),
            cohort,
            spec,
            RobustnessDesign.from_mapping(design_mapping()),
        ),
        cohort,
        spec,
    )

    assert row["source_rows"] == 20
    assert row["excluded_train_rows"] == 1
    assert row["excluded_purged_rows"] == 1
    assert row["excluded_holdout_rows"] == 1
    assert row["excluded_price_feature_rows"] == 3
    assert row["excluded_train_positives"] == int(sensitivity_frame.loc[1, "repeat_within_180d"])


@pytest.fixture
def frame_with_ties(sensitivity_frame: pd.DataFrame) -> pd.DataFrame:
    frame = sensitivity_frame.copy(deep=True)
    frame["index_timestamp"] = [
        pd.Timestamp("2017-01-01") + pd.Timedelta(days=120 * (index // 2))
        for index in range(20)
    ]
    return frame


@pytest.mark.parametrize("fraction", [0.10, 0.15, 0.20, 0.25])
def test_temporal_cutoff_keeps_timestamp_ties_and_preserves_source(
    frame_with_ties: pd.DataFrame,
    fraction: float,
) -> None:
    original = frame_with_ties.copy(deep=True)
    spec = next(
        item
        for item in build_specification_registry(
            RobustnessDesign.from_mapping(design_mapping())
        )["temporal"]
        if item.holdout_fraction == fraction
    )
    cohort = build_temporal_cutoff_cohort(frame_with_ties, spec)
    cutoff_rows = cohort.assigned["index_timestamp"].eq(
        cohort.holdout_start_timestamp
    )

    assert cohort.assigned.loc[cutoff_rows, "temporal_split"].eq("holdout").all()
    assert (
        cohort.train["index_timestamp"] + pd.Timedelta(days=180)
        <= cohort.holdout_start_timestamp
    ).all()
    pd.testing.assert_frame_equal(frame_with_ties, original)


def test_temporal_cutoff_is_independent_of_outcome_values(
    sensitivity_frame: pd.DataFrame,
) -> None:
    spec = _registry_spec("temporal", "T15")
    first = build_temporal_cutoff_cohort(sensitivity_frame, spec)
    mutated = sensitivity_frame.copy(deep=True)
    mutated["repeat_within_180d"] = 1 - mutated["repeat_within_180d"]
    second = build_temporal_cutoff_cohort(mutated, spec)

    assert first.holdout_start_timestamp == second.holdout_start_timestamp
    assert first.assigned["temporal_split"].equals(second.assigned["temporal_split"])


def test_t20_reproduction_requires_exact_identity_and_split(
    sensitivity_frame: pd.DataFrame,
) -> None:
    spec = _registry_spec("temporal", "T20")
    diagnostic = build_temporal_cutoff_cohort(sensitivity_frame, spec)
    verify_t20_reproduction(diagnostic, sensitivity_frame)
    changed = sensitivity_frame.copy(deep=True)
    changed.loc[changed.index[0], "temporal_split"] = "purged"

    with pytest.raises(AnchorReproductionError, match="T20"):
        verify_t20_reproduction(diagnostic, changed)


@pytest.fixture
def fit_frame() -> pd.DataFrame:
    rows = []
    for index in range(360):
        price = ((index * 17) % 101 - 50) / 25
        delivery = float((index * 11) % 19 - 9)
        outcome = int((index * 7) % 29 < 5)
        split = "train" if index < 221 else "purged" if index < 280 else "holdout"
        rows.append(
            {
                "customer_unique_id": f"fit_{index % 80}",
                "episode_index": index // 80 + 1,
                "index_timestamp": pd.Timestamp("2017-01-01") + pd.Timedelta(days=3 * index),
                "history_state": "returning" if index % 5 == 0 else "first_purchase",
                "history_state_returning": int(index % 5 == 0),
                "category_log_relative_price": price,
                "log_index_episode_item_price_total": price + 3,
                "log_index_episode_total_paid_proxy": price + 3.2,
                "signed_delivery_difference_days": delivery,
                "delivery_late_only_days": max(delivery, 0),
                "delivery_binary_late": int(delivery > 0),
                "repeat_within_180d": outcome,
                "temporal_split": split,
            }
        )
    return pd.DataFrame(rows)


def test_sensitivity_fit_uses_ordinary_mle_and_clustered_inference(
    fit_frame: pd.DataFrame,
) -> None:
    design = RobustnessDesign.from_mapping(design_mapping())
    spec = _registry_spec("price", "A0")
    cohort = build_frozen_split_cohort(fit_frame, spec)
    result = fit_sensitivity_specification(cohort, spec, design)

    assert result.fit_succeeded
    assert result.estimator == "ordinary_mle_logit"
    assert result.used_fallback_estimator is False
    assert result.coefficients[spec.price_feature].clustered_se is not None
    assert result.fit_row_ids == tuple(cohort.train.index)


def test_phase3b_adapter_is_in_memory_and_keeps_frozen_estimator() -> None:
    design = RobustnessDesign.from_mapping(design_mapping())
    spec = _registry_spec("delivery", "B1")
    adapter = make_phase3b_adapter(spec, design)

    assert adapter.primary_model == "B1"
    assert adapter.models["B1"].features == (
        "category_log_relative_price",
        "delivery_late_only_days",
    )
    assert adapter.estimator == "ordinary_mle_logit"
    assert adapter.class_rebalancing == "none"


def test_singular_fit_is_surfaced_without_fallback_and_other_fit_can_continue(
    fit_frame: pd.DataFrame,
) -> None:
    design = RobustnessDesign.from_mapping(design_mapping())
    spec = _registry_spec("price", "A0")
    singular = fit_frame.copy(deep=True)
    singular["signed_delivery_difference_days"] = 0.0
    failed = fit_sensitivity_specification(
        build_frozen_split_cohort(singular, spec), spec, design
    )
    passed = fit_sensitivity_specification(
        build_frozen_split_cohort(fit_frame, spec), spec, design
    )

    assert failed.fit_succeeded is False
    assert any("singular" in warning.lower() for warning in failed.warnings)
    assert failed.used_fallback_estimator is False
    assert passed.fit_succeeded is True


def test_separation_is_surfaced_without_estimator_substitution(
    fit_frame: pd.DataFrame,
) -> None:
    design = RobustnessDesign.from_mapping(design_mapping())
    spec = _registry_spec("price", "A0")
    separated = fit_frame.copy(deep=True)
    train = separated["temporal_split"].eq("train")
    separated.loc[train, "repeat_within_180d"] = (
        separated.loc[train, "category_log_relative_price"] > 0
    ).astype(int)
    result = fit_sensitivity_specification(
        build_frozen_split_cohort(separated, spec), spec, design
    )

    assert result.used_fallback_estimator is False
    assert result.estimator == "ordinary_mle_logit"
    assert result.fit_succeeded is False or result.warnings


def test_fitting_rejects_non_train_rows(fit_frame: pd.DataFrame) -> None:
    design = RobustnessDesign.from_mapping(design_mapping())
    spec = _registry_spec("price", "A0")
    cohort = build_frozen_split_cohort(fit_frame, spec)
    contaminated = replace(
        cohort,
        train=pd.concat([cohort.train, cohort.holdout.iloc[[0]]]),
    )

    with pytest.raises(ValueError, match="train rows only"):
        fit_sensitivity_specification(contaminated, spec, design)


def test_metrics_keep_ap_and_calibration_quantities_distinct(
    fit_frame: pd.DataFrame,
) -> None:
    design = RobustnessDesign.from_mapping(design_mapping())
    spec = _registry_spec("price", "A0")
    cohort = build_frozen_split_cohort(fit_frame, spec)
    fitted = fit_sensitivity_specification(cohort, spec, design)
    evaluated = evaluate_sensitivity_fit(fitted, cohort, spec, design)

    assert evaluated.holdout_metrics.metric_labels["average_precision"] == "Average Precision (AP)"
    assert evaluated.holdout_metrics.clipping_epsilon == 1e-15
    assert evaluated.calibration_in_the_large.clipping_epsilon == 1e-12
    assert evaluated.calibration_in_the_large.slope_fixed_at == 1.0
    assert evaluated.calibration_slope.slope_fixed_at is None
    assert evaluated.calibration_in_the_large.did_recalibrate_predictions is False


def _anchor_snapshot(**changes: object) -> Phase3BAnchorSnapshot:
    values = {
        "row_ids": (("u1", 1), ("u2", 1)),
        "coefficient_terms": ("const", "category_log_relative_price", "signed_delivery_difference_days"),
        "output_schema": APPROVED_OUTPUT_COLUMNS,
        "fit_succeeded": True,
        "converged": True,
        "warnings": ("A: one", "B: two"),
        "calibration_in_the_large_succeeded": True,
        "calibration_slope_succeeded": True,
        "price_coefficient": 0.1,
        "delivery_coefficient": -0.02,
        "roc_auc": 0.51,
        "average_precision": 0.03,
        "brier_score": 0.02,
        "log_loss": 0.1,
        "calibration_difference": 0.001,
        "calibration_intercept": -0.2,
        "calibration_slope": 0.8,
        "coefficient_records": (
            ("const", -4.0, 0.1, -40.0, 0.0, -4.2, -3.8, 0.018, 0.015, 0.022),
            (
                "category_log_relative_price",
                0.1,
                0.05,
                2.0,
                0.04,
                0.002,
                0.198,
                1.105,
                1.002,
                1.219,
            ),
            (
                "signed_delivery_difference_days",
                -0.02,
                0.01,
                -2.0,
                0.04,
                -0.04,
                -0.001,
                0.98,
                0.961,
                0.999,
            ),
        ),
    }
    values.update(changes)
    return Phase3BAnchorSnapshot(**values)


def test_anchor_reproduction_uses_fixed_tolerances_and_exact_semantics() -> None:
    expected = _anchor_snapshot()
    verify_anchor_reproduction(expected, expected, rtol=1e-9, atol=1e-12)
    changed = replace(expected, price_coefficient=expected.price_coefficient + 2e-9)

    with pytest.raises(AnchorReproductionError, match="numerical"):
        verify_anchor_reproduction(changed, expected, rtol=1e-9, atol=1e-12)
    with pytest.raises(ValueError, match="frozen"):
        verify_anchor_reproduction(expected, expected, rtol=1e-8, atol=1e-12)


def test_anchor_reproduction_rejects_clustered_inference_and_schema_changes() -> None:
    expected = _anchor_snapshot()
    changed_records = list(expected.coefficient_records)
    changed = list(changed_records[1])
    changed[2] = 999.0
    changed_records[1] = tuple(changed)

    with pytest.raises(AnchorReproductionError):
        verify_anchor_reproduction(
            replace(expected, coefficient_records=tuple(changed_records)),
            expected,
            rtol=1e-9,
            atol=1e-12,
        )
    with pytest.raises(AnchorReproductionError, match="output_schema"):
        verify_anchor_reproduction(
            replace(expected, output_schema=expected.output_schema[:-1]),
            expected,
            rtol=1e-9,
            atol=1e-12,
        )


def test_anchor_warning_semantics_are_order_independent_but_content_exact() -> None:
    assert warning_signature(["A: one", "B: two"]) == warning_signature(["B: two", "A: one"])
    assert warning_signature(["A: changed"]) != warning_signature(["A: one"])
    verify_anchor_reproduction(
        _anchor_snapshot(warnings=("B: two", "A: one")),
        _anchor_snapshot(),
        rtol=1e-9,
        atol=1e-12,
    )


def test_stability_row_uses_approved_schema_without_selection_fields(
    fit_frame: pd.DataFrame,
) -> None:
    design = RobustnessDesign.from_mapping(design_mapping())
    spec = _registry_spec("price", "A0")
    cohort = build_frozen_split_cohort(fit_frame, spec)
    evaluated = evaluate_sensitivity_fit(
        fit_sensitivity_specification(cohort, spec, design), cohort, spec, design
    )
    row = build_stability_row(evaluated, cohort, spec)

    assert tuple(row) == APPROVED_OUTPUT_COLUMNS
    assert row["holdout_average_precision"] == evaluated.holdout_metrics.average_precision
    assert row["is_anchor"] is True
    assert not any(name.startswith("selected_") for name in row)


def test_prediction_numerical_failure_is_retained_and_next_fit_continues(
    fit_frame: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    design = RobustnessDesign.from_mapping(design_mapping())
    first = _registry_spec("price", "A0")
    second = _registry_spec("price", "A1")
    jobs = [
        (build_frozen_split_cohort(fit_frame, first), first),
        (build_frozen_split_cohort(fit_frame, second), second),
    ]
    original = robustness.predict_probabilities

    def bad_first_holdout(fitted: object, frame: pd.DataFrame, split: str, config: object) -> object:
        result = original(fitted, frame, split, config)
        if fitted.model_name == "A0" and split == "holdout":
            return replace(
                result,
                values=pd.Series(np.nan, index=frame.index),
                minimum=None,
                maximum=None,
                non_finite_count=len(frame),
                warnings=("non-finite prediction fixture",),
            )
        return result

    monkeypatch.setattr(robustness, "predict_probabilities", bad_first_holdout)
    evaluated = analyze_robustness(jobs, design)

    assert evaluated[0].fit.fit_succeeded is False
    assert any("non-finite" in warning for warning in evaluated[0].warnings)
    assert evaluated[1].fit.fit_succeeded is True


@pytest.fixture
def robustness_result(fit_frame: pd.DataFrame) -> Phase3CRobustnessResult:
    design = RobustnessDesign.from_mapping(design_mapping())
    spec = _registry_spec("price", "A0")
    cohort = build_frozen_split_cohort(fit_frame, spec)
    evaluated = evaluate_sensitivity_fit(
        fit_sensitivity_specification(cohort, spec, design), cohort, spec, design
    )
    base = build_stability_row(evaluated, cohort, spec)
    tables = {}
    for dimension in ("price", "delivery", "horizon", "temporal"):
        row = dict(base)
        row["dimension"] = dimension
        tables[dimension] = pd.DataFrame([row], columns=APPROVED_OUTPUT_COLUMNS)
    return Phase3CRobustnessResult(
        tables=tables,
        input_integrity={},
        protected_hashes_before={},
        protected_hashes_after={},
        anchor_reproduced=True,
        native_c180_reproduced=True,
        t20_reproduced=True,
        log_loss_epsilon=1e-15,
        calibration_logit_epsilon=1e-12,
        warnings=("synthetic warning retained",),
    )


def test_writers_create_only_approved_phase3c_artifacts(
    tmp_path: object,
    robustness_result: Phase3CRobustnessResult,
) -> None:
    output_dir = tmp_path / "calibration"
    report_path = tmp_path / "report.md"
    write_phase3c_artifacts(robustness_result, output_dir, report_path)

    assert sorted(path.name for path in output_dir.iterdir()) == [
        "phase3c_delivery_robustness.csv",
        "phase3c_horizon_robustness.csv",
        "phase3c_price_robustness.csv",
        "phase3c_temporal_robustness.csv",
    ]
    for path in output_dir.glob("*.csv"):
        assert tuple(pd.read_csv(path).columns) == APPROVED_OUTPUT_COLUMNS
    assert report_path.exists()


def test_report_preserves_conflicting_results_without_recommendation(
    robustness_result: Phase3CRobustnessResult,
) -> None:
    report = render_phase3c_report(robustness_result)

    assert "Average Precision (AP)" in report
    assert "No alternative is ranked or selected" in report
    assert "native horizon" in report.lower()
    assert "common 270-day-observable" in report.lower()
    assert "synthetic warning retained" in report
    assert "1e-15" in report and "1e-12" in report
    assert not any(term in report.lower() for term in ["recommended_model", "winner"])


def test_runner_hash_verifies_every_protected_input_before_and_after(
    tmp_path: object,
    robustness_result: Phase3CRobustnessResult,
) -> None:
    protected_a = tmp_path / "input.csv"
    protected_b = tmp_path / "config.yaml"
    protected_a.write_text("a", encoding="utf-8")
    protected_b.write_text("b", encoding="utf-8")
    design = replace(
        RobustnessDesign.from_mapping(design_mapping()),
        protected_inputs={"input": str(protected_a), "config": str(protected_b)},
    )
    result = run_phase3c_robustness(
        design=design,
        output_dir=tmp_path / "out",
        report_path=tmp_path / "report.md",
        analysis_factory=lambda: robustness_result,
    )

    assert all(result.input_integrity.values())
    assert result.protected_hashes_before == result.protected_hashes_after


def test_runner_hard_stops_if_protected_input_changes(
    tmp_path: object,
    robustness_result: Phase3CRobustnessResult,
) -> None:
    protected = tmp_path / "input.csv"
    protected.write_text("before", encoding="utf-8")
    design = replace(
        RobustnessDesign.from_mapping(design_mapping()),
        protected_inputs={"input": str(protected)},
    )

    def mutate() -> Phase3CRobustnessResult:
        protected.write_text("after", encoding="utf-8")
        return robustness_result

    with pytest.raises(RuntimeError, match="Protected input changed"):
        run_phase3c_robustness(
            design=design,
            output_dir=tmp_path / "out",
            report_path=tmp_path / "report.md",
            analysis_factory=mutate,
        )


def test_runner_rejects_output_path_aliasing_protected_input(
    tmp_path: object,
    robustness_result: Phase3CRobustnessResult,
) -> None:
    protected = tmp_path / "report.md"
    protected.write_text("protected", encoding="utf-8")
    design = replace(
        RobustnessDesign.from_mapping(design_mapping()),
        protected_inputs={"report": str(protected)},
    )

    with pytest.raises(ValueError, match="aliases protected"):
        run_phase3c_robustness(
            design=design,
            output_dir=tmp_path / "out",
            report_path=protected,
            analysis_factory=lambda: robustness_result,
        )


def test_hash_protected_paths_rejects_missing_input(tmp_path: object) -> None:
    with pytest.raises(FileNotFoundError):
        hash_protected_paths({"missing": tmp_path / "missing.csv"})


@pytest.mark.parametrize(
    "missing_key",
    [
        "phase3b_coefficients",
        "phase3b_metrics",
        "phase3b_holdout_calibration",
        "phase3b_report",
    ],
)
def test_design_requires_every_mandatory_protected_input(missing_key: str) -> None:
    mapping = design_mapping()
    mapping["protected_inputs"].pop(missing_key)

    with pytest.raises(ValueError, match="protected_inputs missing required keys"):
        RobustnessDesign.from_mapping(mapping)


def test_phase3c_documentation_records_verified_boundaries() -> None:
    readme = open("README.md", encoding="utf-8").read()
    assumptions = open("docs/assumptions.md", encoding="utf-8").read()
    dictionary = open("docs/data_dictionary.md", encoding="utf-8").read()
    combined = readme + assumptions + dictionary

    assert "Phase 3C" in readme
    assert "one-at-a-time" in readme
    assert "Average Precision (AP)" in assumptions
    assert "1e-15" in assumptions
    assert "1e-12" in assumptions
    assert "phase3c_price_robustness.csv" in dictionary
    assert "negative = early" in dictionary
    assert "mean predicted probability minus observed positive rate" in dictionary
    for forbidden in ("selected_model", "winner", "recommended_model"):
        assert forbidden not in combined
