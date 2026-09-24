"""Phase 3C pre-specified robustness and coefficient-stability analysis."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from sme_sim.config import load_yaml_config
from sme_sim.data.calibration_dataset import (
    CalibrationDesign,
    assign_temporal_split,
    build_calibration_candidates,
    build_production_category_features,
    derive_holdout_start,
    validate_temporal_split,
)
from sme_sim.data.behavioural_feature_design import build_real_category_item_frame
from sme_sim.data.logistic_calibration import (
    CalibrationRegressionResult,
    CalibrationModelConfig,
    CoefficientResult,
    MetricResult,
    PredictionDiagnostics,
    FittedCalibrationModel,
    LogisticCalibrationResult,
    ModelDefinition,
    ModelFitError,
    analyze_logistic_calibration,
    evaluate_probabilities,
    fit_calibration_in_the_large,
    fit_calibration_slope,
    fit_model,
    predict_probabilities,
    load_calibration_model_config,
)


PRICE_ALTERNATIVES = {
    "A0": "category_log_relative_price",
    "A1": "log_index_episode_item_price_total",
    "A2": "log_index_episode_total_paid_proxy",
}
DELIVERY_ALTERNATIVES = {
    "B0": "signed_delivery_difference_days",
    "B1": "delivery_late_only_days",
    "B2": "delivery_binary_late",
}
OUTCOME_HORIZONS = {"C90": 90, "C180": 180, "C270": 270}
HORIZON_COHORTS = ("native", "common_270_observable")
TEMPORAL_FRACTIONS = (0.10, 0.15, 0.20, 0.25)
REQUIRED_PROTECTED_INPUT_KEYS = {
    "calibration_dataset",
    "calibration_design",
    "calibration_model",
    "historical_feature_foundation",
    "temporal_index",
    "order_items",
    "products",
    "phase3b_coefficients",
    "phase3b_metrics",
    "phase3b_holdout_calibration",
    "phase3b_report",
}
APPROVED_OUTPUT_COLUMNS = (
    "dimension",
    "specification_id",
    "is_anchor",
    "cohort_type",
    "outcome",
    "outcome_horizon_days",
    "price_feature",
    "delivery_feature",
    "holdout_fraction",
    "holdout_start_timestamp",
    "train_rows",
    "train_positives",
    "purged_rows",
    "purged_positives",
    "holdout_rows",
    "holdout_positives",
    "train_returning_rows",
    "train_returning_positives",
    "holdout_returning_rows",
    "holdout_returning_positives",
    "source_rows",
    "retained_rows",
    "excluded_rows",
    "excluded_price_feature_rows",
    "excluded_delivery_feature_rows",
    "excluded_outcome_rows",
    "excluded_train_rows",
    "excluded_train_positives",
    "excluded_train_negatives",
    "excluded_purged_rows",
    "excluded_purged_positives",
    "excluded_purged_negatives",
    "excluded_holdout_rows",
    "excluded_holdout_positives",
    "excluded_holdout_negatives",
    "price_coefficient",
    "price_clustered_se",
    "price_ci_lower",
    "price_ci_upper",
    "price_odds_ratio",
    "delivery_coefficient",
    "delivery_clustered_se",
    "delivery_ci_lower",
    "delivery_ci_upper",
    "delivery_odds_ratio",
    "holdout_roc_auc",
    "holdout_average_precision",
    "holdout_brier_score",
    "holdout_log_loss",
    "holdout_positive_rate",
    "holdout_mean_predicted_probability",
    "calibration_difference",
    "calibration_intercept",
    "calibration_intercept_succeeded",
    "calibration_slope",
    "calibration_slope_succeeded",
    "fit_succeeded",
    "converged",
    "warning_count",
    "warnings",
    "same_price_sign_as_anchor",
    "same_delivery_sign_as_anchor",
    "price_confidence_interval_includes_zero",
    "delivery_confidence_interval_includes_zero",
)


@dataclass(frozen=True)
class SensitivitySpecification:
    dimension: str
    specification_id: str
    cohort_type: str
    price_feature: str
    delivery_feature: str
    outcome: str
    outcome_horizon_days: int
    holdout_fraction: float
    is_anchor: bool = False


class AnchorReproductionError(RuntimeError):
    """A frozen upstream population or result was not reproduced exactly."""


@dataclass(frozen=True)
class RobustnessCohort:
    specification_id: str
    cohort_type: str
    outcome: str
    outcome_horizon_days: int
    purge_horizon_days: int
    holdout_fraction: float
    holdout_start_timestamp: pd.Timestamp
    assigned: pd.DataFrame
    train: pd.DataFrame
    purged: pd.DataFrame
    holdout: pd.DataFrame
    safeguards: dict[str, bool]
    exclusion_audit: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class SensitivityFitResult:
    specification_id: str
    feature_names: tuple[str, ...]
    fit_succeeded: bool
    fitted_model: FittedCalibrationModel | None
    coefficients: dict[str, CoefficientResult]
    fit_row_ids: tuple[Any, ...]
    converged: bool | None
    warnings: tuple[str, ...]
    failure_message: str | None
    estimator: str = "ordinary_mle_logit"
    used_fallback_estimator: bool = False


@dataclass(frozen=True)
class EvaluatedSensitivityResult:
    fit: SensitivityFitResult
    train_prediction: PredictionDiagnostics | None
    holdout_prediction: PredictionDiagnostics | None
    train_metrics: MetricResult | None
    holdout_metrics: MetricResult | None
    calibration_in_the_large: CalibrationRegressionResult | None
    calibration_slope: CalibrationRegressionResult | None
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class Phase3BAnchorSnapshot:
    row_ids: tuple[Any, ...]
    coefficient_terms: tuple[str, ...]
    output_schema: tuple[str, ...]
    fit_succeeded: bool
    converged: bool | None
    warnings: tuple[str, ...]
    calibration_in_the_large_succeeded: bool
    calibration_slope_succeeded: bool
    price_coefficient: float
    delivery_coefficient: float
    roc_auc: float
    average_precision: float
    brier_score: float
    log_loss: float
    calibration_difference: float
    calibration_intercept: float
    calibration_slope: float
    coefficient_records: tuple[tuple[Any, ...], ...] = ()


@dataclass(frozen=True)
class Phase3CRobustnessResult:
    tables: dict[str, pd.DataFrame]
    input_integrity: dict[str, bool]
    protected_hashes_before: dict[str, str]
    protected_hashes_after: dict[str, str]
    anchor_reproduced: bool
    native_c180_reproduced: bool
    t20_reproduced: bool
    log_loss_epsilon: float
    calibration_logit_epsilon: float
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class RobustnessDesign:
    anchor: SensitivitySpecification
    price_alternatives: dict[str, str]
    delivery_alternatives: dict[str, str]
    outcome_horizons: dict[str, int]
    horizon_cohorts: tuple[str, ...]
    temporal_holdout_fractions: tuple[float, ...]
    cluster_variable: str
    estimator: str
    class_rebalancing: str
    standardization: str
    random_split: bool
    threshold_tuning: str
    interactions: str
    full_data_refit: bool
    automatic_selection: bool
    log_loss_epsilon: float
    calibration_logit_epsilon: float
    anchor_rtol: float
    anchor_atol: float
    protected_inputs: dict[str, str]

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "RobustnessDesign":
        expected = {
            "anchor",
            "price_alternatives",
            "delivery_alternatives",
            "outcome_horizons",
            "horizon_cohorts",
            "temporal_holdout_fractions",
            "cluster_variable",
            "estimator",
            "class_rebalancing",
            "standardization",
            "random_split",
            "threshold_tuning",
            "interactions",
            "full_data_refit",
            "automatic_selection",
            "numerics",
            "protected_inputs",
        }
        errors: list[str] = []
        missing = sorted(expected - set(values))
        unknown = sorted(set(values) - expected)
        if missing:
            errors.append(f"missing keys: {missing}")
        if unknown:
            errors.append(f"unknown keys: {unknown}")
        if errors:
            raise ValueError("Invalid robustness design: " + "; ".join(errors))

        anchor_values = values["anchor"]
        anchor_expected = {
            "specification_id": "M1_A0_B0_C180_T20",
            "price_feature": PRICE_ALTERNATIVES["A0"],
            "delivery_feature": DELIVERY_ALTERNATIVES["B0"],
            "outcome": "repeat_within_180d",
            "outcome_horizon_days": 180,
            "holdout_fraction": 0.20,
        }
        if not isinstance(anchor_values, Mapping):
            raise ValueError("Invalid robustness design: anchor must be a mapping")
        if dict(anchor_values) != anchor_expected:
            errors.append("anchor must equal the frozen M1 A0/B0/C180/T20 specification")

        frozen = {
            "price_alternatives": PRICE_ALTERNATIVES,
            "delivery_alternatives": DELIVERY_ALTERNATIVES,
            "outcome_horizons": OUTCOME_HORIZONS,
            "horizon_cohorts": list(HORIZON_COHORTS),
            "temporal_holdout_fractions": list(TEMPORAL_FRACTIONS),
            "cluster_variable": "customer_unique_id",
            "estimator": "ordinary_mle_logit",
            "class_rebalancing": "none",
            "standardization": "none",
            "random_split": False,
            "threshold_tuning": "none",
            "interactions": "none",
            "full_data_refit": False,
            "automatic_selection": False,
        }
        for field, expected_value in frozen.items():
            if values[field] != expected_value:
                errors.append(f"{field} must be {expected_value!r}")

        numerics = values["numerics"]
        expected_numerics = {
            "log_loss_epsilon": 1e-15,
            "calibration_logit_epsilon": 1e-12,
            "anchor_rtol": 1e-9,
            "anchor_atol": 1e-12,
        }
        if not isinstance(numerics, Mapping):
            errors.append("numerics must be a mapping")
            numerics = {}
        else:
            if set(numerics) != set(expected_numerics):
                errors.append("numerics must contain exactly the approved fields")
            for field, expected_value in expected_numerics.items():
                if numerics.get(field) != expected_value:
                    errors.append(f"{field} must be {expected_value!r}")
        protected = values["protected_inputs"]
        if not isinstance(protected, Mapping) or not protected or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in protected.items()
        ):
            errors.append("protected_inputs must be a non-empty string mapping")
        elif missing_protected := sorted(
            REQUIRED_PROTECTED_INPUT_KEYS - set(protected)
        ):
            errors.append(
                f"protected_inputs missing required keys: {missing_protected}"
            )
        if errors:
            raise ValueError("Invalid robustness design: " + "; ".join(errors))

        anchor = SensitivitySpecification(
            dimension="anchor",
            cohort_type="frozen_phase3b",
            is_anchor=True,
            **anchor_expected,
        )
        return cls(
            anchor=anchor,
            price_alternatives=dict(values["price_alternatives"]),
            delivery_alternatives=dict(values["delivery_alternatives"]),
            outcome_horizons=dict(values["outcome_horizons"]),
            horizon_cohorts=tuple(values["horizon_cohorts"]),
            temporal_holdout_fractions=tuple(
                float(value) for value in values["temporal_holdout_fractions"]
            ),
            cluster_variable=values["cluster_variable"],
            estimator=values["estimator"],
            class_rebalancing=values["class_rebalancing"],
            standardization=values["standardization"],
            random_split=values["random_split"],
            threshold_tuning=values["threshold_tuning"],
            interactions=values["interactions"],
            full_data_refit=values["full_data_refit"],
            automatic_selection=values["automatic_selection"],
            log_loss_epsilon=float(numerics["log_loss_epsilon"]),
            calibration_logit_epsilon=float(numerics["calibration_logit_epsilon"]),
            anchor_rtol=float(numerics["anchor_rtol"]),
            anchor_atol=float(numerics["anchor_atol"]),
            protected_inputs=dict(protected),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RobustnessDesign":
        return cls.from_mapping(load_yaml_config(path))


def load_robustness_design(path: str | Path) -> RobustnessDesign:
    return RobustnessDesign.from_yaml(path)


def _spec(
    design: RobustnessDesign,
    *,
    dimension: str,
    specification_id: str,
    cohort_type: str = "frozen_phase3b",
    price_feature: str | None = None,
    delivery_feature: str | None = None,
    outcome_horizon_days: int | None = None,
    holdout_fraction: float | None = None,
    is_anchor: bool = False,
) -> SensitivitySpecification:
    horizon = outcome_horizon_days or design.anchor.outcome_horizon_days
    return SensitivitySpecification(
        dimension=dimension,
        specification_id=specification_id,
        cohort_type=cohort_type,
        price_feature=price_feature or design.anchor.price_feature,
        delivery_feature=delivery_feature or design.anchor.delivery_feature,
        outcome=f"repeat_within_{horizon}d",
        outcome_horizon_days=horizon,
        holdout_fraction=(
            design.anchor.holdout_fraction
            if holdout_fraction is None
            else float(holdout_fraction)
        ),
        is_anchor=is_anchor,
    )


def build_specification_registry(
    design: RobustnessDesign,
) -> dict[str, tuple[SensitivitySpecification, ...]]:
    price = tuple(
        _spec(
            design,
            dimension="price",
            specification_id=name,
            price_feature=feature,
            is_anchor=name == "A0",
        )
        for name, feature in design.price_alternatives.items()
    )
    delivery = tuple(
        _spec(
            design,
            dimension="delivery",
            specification_id=name,
            delivery_feature=feature,
            is_anchor=name == "B0",
        )
        for name, feature in design.delivery_alternatives.items()
    )
    horizon = (
        _spec(design, dimension="horizon", specification_id="C90", cohort_type="native", outcome_horizon_days=90),
        _spec(design, dimension="horizon", specification_id="C180", cohort_type="native", outcome_horizon_days=180, is_anchor=True),
        _spec(design, dimension="horizon", specification_id="C270", cohort_type="native", outcome_horizon_days=270),
        _spec(design, dimension="horizon", specification_id="C90", cohort_type="common_270_observable", outcome_horizon_days=90),
        _spec(design, dimension="horizon", specification_id="C180", cohort_type="common_270_observable", outcome_horizon_days=180),
        _spec(design, dimension="horizon", specification_id="C270", cohort_type="common_270_observable", outcome_horizon_days=270),
    )
    temporal = tuple(
        _spec(
            design,
            dimension="temporal",
            specification_id=f"T{int(fraction * 100)}",
            holdout_fraction=fraction,
            is_anchor=fraction == 0.20,
        )
        for fraction in design.temporal_holdout_fractions
    )
    registry = {
        "price": price,
        "delivery": delivery,
        "horizon": horizon,
        "temporal": temporal,
    }
    for specifications in registry.values():
        for specification in specifications:
            validate_one_at_a_time(specification, design.anchor)
    return registry


def validate_one_at_a_time(
    specification: SensitivitySpecification,
    anchor: SensitivitySpecification,
) -> bool:
    changed = [
        specification.price_feature != anchor.price_feature,
        specification.delivery_feature != anchor.delivery_feature,
        (
            specification.outcome_horizon_days,
            specification.cohort_type if specification.dimension == "horizon" else anchor.cohort_type,
        )
        != (anchor.outcome_horizon_days, anchor.cohort_type),
        specification.holdout_fraction != anchor.holdout_fraction,
    ]
    count = sum(changed)
    if count == 0 and specification.is_anchor:
        return True
    if count == 1:
        return True
    raise ValueError(
        f"{specification.specification_id} must change exactly one robustness dimension"
    )


def build_horizon_foundation(
    historical_features: pd.DataFrame,
    category_items: pd.DataFrame,
    design: CalibrationDesign,
) -> pd.DataFrame:
    """Build production features before applying any outcome-horizon filter."""
    outcomes = (
        "repeat_within_90d",
        "repeat_within_180d",
        "repeat_within_270d",
    )
    keys = ["customer_unique_id", "episode_index"]
    missing = sorted(set([*keys, *outcomes]) - set(historical_features.columns))
    if missing:
        raise ValueError(f"Historical feature foundation missing columns: {missing}")
    _, episode_features = build_production_category_features(
        category_items,
        minimum_prior=design.category_reference.minimum_prior_observations,
    )
    candidates = build_calibration_candidates(
        historical_features,
        episode_features,
        minimum_prior=design.category_reference.minimum_prior_observations,
    )
    expected = historical_features.set_index(keys)[list(outcomes)].sort_index()
    actual = candidates.set_index(keys)[list(outcomes)].sort_index()
    try:
        pd.testing.assert_frame_equal(actual, expected)
    except AssertionError as error:
        raise AnchorReproductionError(
            "Phase 1B outcome fields changed during horizon-foundation construction"
        ) from error
    return candidates


def _cohort_from_assigned(
    assigned: pd.DataFrame,
    *,
    specification_id: str,
    cohort_type: str,
    outcome: str,
    outcome_horizon_days: int,
    purge_horizon_days: int,
    holdout_fraction: float,
    holdout_start: pd.Timestamp,
    safeguards: dict[str, bool],
    exclusion_audit: dict[str, int] | None = None,
) -> RobustnessCohort:
    labels = pd.to_numeric(assigned[outcome], errors="raise")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError(f"{outcome} must be non-missing and binary after cohort selection")
    output = assigned.copy(deep=True)
    output[outcome] = labels.astype(int)
    return RobustnessCohort(
        specification_id=specification_id,
        cohort_type=cohort_type,
        outcome=outcome,
        outcome_horizon_days=outcome_horizon_days,
        purge_horizon_days=purge_horizon_days,
        holdout_fraction=holdout_fraction,
        holdout_start_timestamp=pd.Timestamp(holdout_start),
        assigned=output,
        train=output.loc[output["temporal_split"].eq("train")].copy(),
        purged=output.loc[output["temporal_split"].eq("purged")].copy(),
        holdout=output.loc[output["temporal_split"].eq("holdout")].copy(),
        safeguards=dict(safeguards),
        exclusion_audit=dict(exclusion_audit or {}),
    )


def build_native_horizon_cohort(
    foundation: pd.DataFrame,
    horizon_days: int,
    holdout_fraction: float = 0.20,
) -> RobustnessCohort:
    if horizon_days not in (90, 180, 270):
        raise ValueError("Native horizon must be one of 90, 180, or 270 days")
    followup = f"full_followup_{horizon_days}d"
    outcome = f"repeat_within_{horizon_days}d"
    required = {
        "primary_index_eligible",
        followup,
        outcome,
        "index_timestamp",
        "category_log_relative_price",
        "signed_delivery_difference_days",
    }
    missing = sorted(required - set(foundation.columns))
    if missing:
        raise ValueError(f"Horizon foundation missing columns: {missing}")
    eligible = (
        foundation["primary_index_eligible"].eq(True)  # noqa: E712
        & foundation[followup].eq(True)  # noqa: E712
        & foundation[
            ["category_log_relative_price", "signed_delivery_difference_days"]
        ].notna().all(axis=1)
    )
    complete = foundation.loc[eligible].copy()
    if complete.empty:
        raise ValueError(f"Native {horizon_days}-day complete-case cohort is empty")
    holdout_start = derive_holdout_start(complete["index_timestamp"], holdout_fraction)
    assigned = assign_temporal_split(complete, holdout_start, horizon_days)
    safeguards = validate_temporal_split(assigned, holdout_start, horizon_days)
    return _cohort_from_assigned(
        assigned,
        specification_id=f"C{horizon_days}",
        cohort_type="native",
        outcome=outcome,
        outcome_horizon_days=horizon_days,
        purge_horizon_days=horizon_days,
        holdout_fraction=holdout_fraction,
        holdout_start=holdout_start,
        safeguards=safeguards,
    )


def build_common_horizon_cohorts(
    foundation: pd.DataFrame,
    holdout_fraction: float = 0.20,
) -> dict[int, RobustnessCohort]:
    outcomes = [f"repeat_within_{horizon}d" for horizon in (90, 180, 270)]
    required = {
        "primary_index_eligible",
        "full_followup_270d",
        "index_timestamp",
        "category_log_relative_price",
        "signed_delivery_difference_days",
        *outcomes,
    }
    missing = sorted(required - set(foundation.columns))
    if missing:
        raise ValueError(f"Horizon foundation missing columns: {missing}")
    eligible = (
        foundation["primary_index_eligible"].eq(True)  # noqa: E712
        & foundation["full_followup_270d"].eq(True)  # noqa: E712
        & foundation[
            ["category_log_relative_price", "signed_delivery_difference_days"]
        ].notna().all(axis=1)
    )
    complete = foundation.loc[eligible].copy()
    if complete.empty:
        raise ValueError("Common 270-day-observable complete-case cohort is empty")
    if complete[outcomes].isna().any().any():
        raise ValueError("Common cohort requires non-missing 90/180/270-day labels")
    holdout_start = derive_holdout_start(complete["index_timestamp"], holdout_fraction)
    assigned = assign_temporal_split(complete, holdout_start, 270)
    safeguards = validate_temporal_split(assigned, holdout_start, 270)
    return {
        horizon: _cohort_from_assigned(
            assigned,
            specification_id=f"C{horizon}",
            cohort_type="common_270_observable",
            outcome=f"repeat_within_{horizon}d",
            outcome_horizon_days=horizon,
            purge_horizon_days=270,
            holdout_fraction=holdout_fraction,
            holdout_start=holdout_start,
            safeguards=safeguards,
        )
        for horizon in (90, 180, 270)
    }


def verify_native_180_reproduction(
    native: RobustnessCohort,
    production: pd.DataFrame,
) -> None:
    if native.outcome_horizon_days != 180 or native.cohort_type != "native":
        raise ValueError("Native C180 reproduction requires the native 180-day cohort")
    identity = [
        "customer_unique_id",
        "episode_index",
        "index_timestamp",
        "temporal_split",
    ]
    features = [
        "category_log_relative_price",
        "signed_delivery_difference_days",
    ]
    expected = native.assigned[identity + features].copy()
    actual = production[identity + features].copy()
    for frame in (expected, actual):
        frame["index_timestamp"] = pd.to_datetime(
            frame["index_timestamp"], errors="raise", format="mixed"
        )
    expected = expected.sort_values(identity, kind="mergesort").reset_index(drop=True)
    actual = actual.sort_values(identity, kind="mergesort").reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(actual[identity], expected[identity])
    except AssertionError as error:
        raise AnchorReproductionError(
            "Native C180 identity or temporal_split differs from Phase 3A production"
        ) from error
    for feature in features:
        try:
            np.testing.assert_allclose(
                actual[feature].to_numpy(dtype=float),
                expected[feature].to_numpy(dtype=float),
                rtol=1e-9,
                atol=1e-12,
            )
        except AssertionError as error:
            raise AnchorReproductionError(
                f"Native C180 {feature} differs from Phase 3A production"
            ) from error


def _complete_case_for_specification(
    frame: pd.DataFrame,
    specification: SensitivitySpecification,
) -> pd.DataFrame:
    complete, _ = _complete_case_with_audit(frame, specification)
    return complete


def _complete_case_with_audit(
    frame: pd.DataFrame,
    specification: SensitivitySpecification,
) -> tuple[pd.DataFrame, dict[str, int]]:
    required = {
        "customer_unique_id",
        "episode_index",
        "index_timestamp",
        specification.price_feature,
        specification.delivery_feature,
        specification.outcome,
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Sensitivity input missing columns: {missing}")
    output = frame.copy(deep=True)
    output["index_timestamp"] = pd.to_datetime(
        output["index_timestamp"], errors="raise", format="mixed"
    )
    price = pd.to_numeric(output[specification.price_feature], errors="coerce")
    delivery = pd.to_numeric(output[specification.delivery_feature], errors="coerce")
    outcome = pd.to_numeric(output[specification.outcome], errors="coerce")
    price_valid = pd.Series(np.isfinite(price.to_numpy(dtype=float)), index=output.index)
    delivery_valid = pd.Series(
        np.isfinite(delivery.to_numpy(dtype=float)), index=output.index
    )
    outcome_finite = pd.Series(
        np.isfinite(outcome.to_numpy(dtype=float)), index=output.index
    )
    invalid_binary = outcome_finite & ~outcome.isin([0, 1])
    if invalid_binary.any():
        raise ValueError(f"{specification.outcome} must be binary")
    retained = price_valid & delivery_valid & outcome_finite
    excluded = ~retained
    audit: dict[str, int] = {
        "source_rows": int(len(output)),
        "retained_rows": int(retained.sum()),
        "excluded_rows": int(excluded.sum()),
        "excluded_price_feature_rows": int((~price_valid).sum()),
        "excluded_delivery_feature_rows": int((~delivery_valid).sum()),
        "excluded_outcome_rows": int((~outcome_finite).sum()),
    }
    splits = (
        output["temporal_split"].astype("string")
        if "temporal_split" in output.columns
        else pd.Series("unassigned", index=output.index, dtype="string")
    )
    for split in ("train", "purged", "holdout"):
        mask = excluded & splits.eq(split)
        audit[f"excluded_{split}_rows"] = int(mask.sum())
        audit[f"excluded_{split}_positives"] = int((mask & outcome.eq(1)).sum())
        audit[f"excluded_{split}_negatives"] = int((mask & outcome.eq(0)).sum())
    complete = output.loc[retained].copy()
    complete[specification.price_feature] = price.loc[retained]
    complete[specification.delivery_feature] = delivery.loc[retained]
    complete[specification.outcome] = outcome.loc[retained].astype(int)
    return complete, audit


def build_frozen_split_cohort(
    frame: pd.DataFrame,
    specification: SensitivitySpecification,
) -> RobustnessCohort:
    """Apply one feature substitution while preserving the frozen T20 split."""
    if specification.dimension not in {"price", "delivery", "anchor"}:
        raise ValueError("Frozen-split cohorts are limited to price/delivery/anchor")
    if "temporal_split" not in frame.columns:
        raise ValueError("Frozen sensitivity input requires temporal_split")
    source = frame.copy(deep=True)
    source["index_timestamp"] = pd.to_datetime(
        source["index_timestamp"], errors="raise", format="mixed"
    )
    labels = set(source["temporal_split"].dropna().unique())
    if not labels.issubset({"train", "purged", "holdout"}):
        raise ValueError(f"Unexpected temporal_split values: {sorted(labels)}")
    if not source["temporal_split"].eq("holdout").any():
        raise ValueError("Frozen sensitivity cohort has no holdout rows")
    holdout_start = source.loc[
        source["temporal_split"].eq("holdout"), "index_timestamp"
    ].min()
    validate_temporal_split(source, holdout_start, 180)
    complete, exclusion_audit = _complete_case_with_audit(source, specification)
    safeguards = validate_temporal_split(complete, holdout_start, 180)
    safeguards.update({"no_imputation": True, "production_split_preserved": True})
    return _cohort_from_assigned(
        complete,
        specification_id=specification.specification_id,
        cohort_type=specification.cohort_type,
        outcome=specification.outcome,
        outcome_horizon_days=specification.outcome_horizon_days,
        purge_horizon_days=180,
        holdout_fraction=specification.holdout_fraction,
        holdout_start=holdout_start,
        safeguards=safeguards,
        exclusion_audit=exclusion_audit,
    )


def build_temporal_cutoff_cohort(
    frame: pd.DataFrame,
    specification: SensitivitySpecification,
) -> RobustnessCohort:
    """Derive an in-memory chronological split without mutating the source."""
    if specification.dimension != "temporal":
        raise ValueError("Temporal cutoff construction requires a temporal specification")
    complete, exclusion_audit = _complete_case_with_audit(frame, specification)
    holdout_start = derive_holdout_start(
        complete["index_timestamp"], specification.holdout_fraction
    )
    assigned = assign_temporal_split(complete, holdout_start, 180)
    safeguards = validate_temporal_split(assigned, holdout_start, 180)
    safeguards.update(
        {
            "no_imputation": True,
            "source_temporal_split_not_mutated": True,
            "cutoff_uses_timestamps_only": True,
        }
    )
    return _cohort_from_assigned(
        assigned,
        specification_id=specification.specification_id,
        cohort_type=specification.cohort_type,
        outcome=specification.outcome,
        outcome_horizon_days=specification.outcome_horizon_days,
        purge_horizon_days=180,
        holdout_fraction=specification.holdout_fraction,
        holdout_start=holdout_start,
        safeguards=safeguards,
        exclusion_audit=exclusion_audit,
    )


def verify_t20_reproduction(
    diagnostic: RobustnessCohort,
    production: pd.DataFrame,
) -> None:
    """Require exact row identities and split labels for the T20 anchor."""
    if diagnostic.specification_id != "T20" or diagnostic.holdout_fraction != 0.20:
        raise ValueError("T20 reproduction requires the 20% temporal specification")
    identity = [
        "customer_unique_id",
        "episode_index",
        "index_timestamp",
        "temporal_split",
    ]
    missing = sorted(set(identity) - set(production.columns))
    if missing:
        raise AnchorReproductionError(f"T20 production input missing columns: {missing}")
    expected = diagnostic.assigned[identity].copy()
    actual = production[identity].copy()
    for item in (expected, actual):
        item["index_timestamp"] = pd.to_datetime(
            item["index_timestamp"], errors="raise", format="mixed"
        )
    expected = expected.sort_values(identity, kind="mergesort").reset_index(drop=True)
    actual = actual.sort_values(identity, kind="mergesort").reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(actual, expected)
    except AssertionError as error:
        raise AnchorReproductionError(
            "T20 identity or temporal_split differs from Phase 3A production"
        ) from error


def make_phase3b_adapter(
    specification: SensitivitySpecification,
    design: RobustnessDesign,
) -> CalibrationModelConfig:
    """Create a Phase 3B-compatible in-memory configuration for one fit."""
    return CalibrationModelConfig(
        primary_model=specification.specification_id,
        models={
            specification.specification_id: ModelDefinition(
                (specification.price_feature, specification.delivery_feature)
            )
        },
        outcome=specification.outcome,
        training_split="train",
        evaluation_split="holdout",
        cluster_variable=design.cluster_variable,
        estimator="ordinary_mle_logit",
        class_rebalancing="none",
        standardization="none",
        random_split=False,
        threshold_tuning="none",
        interactions="none",
        full_data_refit=False,
    )


def fit_sensitivity_specification(
    cohort: RobustnessCohort,
    specification: SensitivitySpecification,
    design: RobustnessDesign,
) -> SensitivityFitResult:
    """Fit one pre-specified train-only ordinary-MLE sensitivity model."""
    if not cohort.train["temporal_split"].eq("train").all():
        raise ValueError("Model fitting accepts train rows only")
    adapter = make_phase3b_adapter(specification, design)
    try:
        fitted = fit_model(
            cohort.train,
            specification.specification_id,
            adapter,
        )
    except ModelFitError as error:
        diagnostics = tuple([str(error), *error.diagnostics])
        return SensitivityFitResult(
            specification_id=specification.specification_id,
            feature_names=(
                specification.price_feature,
                specification.delivery_feature,
            ),
            fit_succeeded=False,
            fitted_model=None,
            coefficients={},
            fit_row_ids=tuple(cohort.train.index),
            converged=False,
            warnings=diagnostics,
            failure_message=str(error),
        )
    return SensitivityFitResult(
        specification_id=specification.specification_id,
        feature_names=fitted.feature_names,
        fit_succeeded=True,
        fitted_model=fitted,
        coefficients=dict(fitted.coefficients),
        fit_row_ids=tuple(fitted.fit_index),
        converged=fitted.converged,
        warnings=tuple(fitted.warnings),
        failure_message=None,
    )


def evaluate_sensitivity_fit(
    fitted: SensitivityFitResult,
    cohort: RobustnessCohort,
    specification: SensitivitySpecification,
    design: RobustnessDesign,
) -> EvaluatedSensitivityResult:
    """Evaluate one successful train-only fit on train and holdout rows."""
    if not fitted.fit_succeeded:
        return EvaluatedSensitivityResult(
            fit=fitted,
            train_prediction=None,
            holdout_prediction=None,
            train_metrics=None,
            holdout_metrics=None,
            calibration_in_the_large=None,
            calibration_slope=None,
            warnings=fitted.warnings,
        )
    if fitted.fitted_model is None:
        raise ValueError("Successful sensitivity result must retain its fitted model")
    adapter = make_phase3b_adapter(specification, design)
    train_prediction = predict_probabilities(
        fitted.fitted_model, cohort.train, "train", adapter
    )
    holdout_prediction = predict_probabilities(
        fitted.fitted_model, cohort.holdout, "holdout", adapter
    )
    prediction_failures: list[str] = []
    for prediction in (train_prediction, holdout_prediction):
        if prediction.non_finite_count:
            prediction_failures.append(
                f"{prediction.split} prediction has {prediction.non_finite_count} non-finite values"
            )
        if prediction.minimum is not None and prediction.minimum < 0:
            prediction_failures.append(
                f"{prediction.split} prediction minimum is below zero"
            )
        if prediction.maximum is not None and prediction.maximum > 1:
            prediction_failures.append(
                f"{prediction.split} prediction maximum is above one"
            )
    if prediction_failures:
        failure_warnings = tuple(
            [
                *fitted.warnings,
                *train_prediction.warnings,
                *holdout_prediction.warnings,
                *prediction_failures,
            ]
        )
        failed_fit = replace(
            fitted,
            fit_succeeded=False,
            warnings=failure_warnings,
            failure_message="Predicted probabilities are numerically unusable",
        )
        return EvaluatedSensitivityResult(
            fit=failed_fit,
            train_prediction=train_prediction,
            holdout_prediction=holdout_prediction,
            train_metrics=None,
            holdout_metrics=None,
            calibration_in_the_large=None,
            calibration_slope=None,
            warnings=failure_warnings,
        )
    train_metrics = evaluate_probabilities(
        cohort.train[specification.outcome],
        train_prediction.values,
        epsilon=design.log_loss_epsilon,
    )
    holdout_metrics = evaluate_probabilities(
        cohort.holdout[specification.outcome],
        holdout_prediction.values,
        epsilon=design.log_loss_epsilon,
    )
    calibration_in_the_large = fit_calibration_in_the_large(
        cohort.holdout[specification.outcome],
        holdout_prediction.values,
        epsilon=design.calibration_logit_epsilon,
    )
    calibration_slope = fit_calibration_slope(
        cohort.holdout[specification.outcome],
        holdout_prediction.values,
        epsilon=design.calibration_logit_epsilon,
    )
    warnings = tuple(
        [
            *fitted.warnings,
            *train_prediction.warnings,
            *holdout_prediction.warnings,
            *train_metrics.warnings,
            *holdout_metrics.warnings,
            *calibration_in_the_large.warnings,
            *calibration_slope.warnings,
        ]
    )
    return EvaluatedSensitivityResult(
        fit=fitted,
        train_prediction=train_prediction,
        holdout_prediction=holdout_prediction,
        train_metrics=train_metrics,
        holdout_metrics=holdout_metrics,
        calibration_in_the_large=calibration_in_the_large,
        calibration_slope=calibration_slope,
        warnings=warnings,
    )


def warning_signature(warnings: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """Normalize warning order while retaining exact semantic content."""
    return tuple(sorted(str(warning).strip() for warning in warnings))


def _coefficient_record(coefficient: CoefficientResult) -> tuple[Any, ...]:
    return (
        coefficient.term,
        coefficient.coefficient,
        coefficient.clustered_se,
        coefficient.z,
        coefficient.p_value,
        coefficient.ci_lower,
        coefficient.ci_upper,
        coefficient.odds_ratio,
        coefficient.odds_ratio_ci_lower,
        coefficient.odds_ratio_ci_upper,
    )


def verify_anchor_reproduction(
    actual: Phase3BAnchorSnapshot,
    expected: Phase3BAnchorSnapshot,
    *,
    rtol: float,
    atol: float,
) -> None:
    """Enforce exact anchor semantics and frozen numerical tolerances."""
    if rtol != 1e-9 or atol != 1e-12:
        raise ValueError("Anchor reproduction tolerances are frozen at rtol=1e-9, atol=1e-12")
    semantic_fields = (
        "row_ids",
        "coefficient_terms",
        "output_schema",
        "fit_succeeded",
        "converged",
        "calibration_in_the_large_succeeded",
        "calibration_slope_succeeded",
    )
    mismatches = [
        field
        for field in semantic_fields
        if getattr(actual, field) != getattr(expected, field)
    ]
    if warning_signature(actual.warnings) != warning_signature(expected.warnings):
        mismatches.append("warnings")
    if mismatches:
        raise AnchorReproductionError(
            "Phase 3B anchor semantic mismatch: " + ", ".join(mismatches)
        )
    if len(actual.coefficient_records) != len(expected.coefficient_records):
        raise AnchorReproductionError(
            "Phase 3B anchor coefficient record count differs"
        )
    for actual_record, expected_record in zip(
        actual.coefficient_records, expected.coefficient_records, strict=True
    ):
        if actual_record[0] != expected_record[0]:
            raise AnchorReproductionError(
                "Phase 3B anchor coefficient record term schema differs"
            )
        actual_values = actual_record[1:]
        expected_values = expected_record[1:]
        if tuple(value is None for value in actual_values) != tuple(
            value is None for value in expected_values
        ):
            raise AnchorReproductionError(
                f"Phase 3B anchor missing-value state differs for {actual_record[0]}"
            )
        comparable_actual = [value for value in actual_values if value is not None]
        comparable_expected = [value for value in expected_values if value is not None]
        try:
            np.testing.assert_allclose(
                comparable_actual,
                comparable_expected,
                rtol=rtol,
                atol=atol,
            )
        except AssertionError as error:
            raise AnchorReproductionError(
                f"Phase 3B anchor coefficient inference differs for {actual_record[0]}"
            ) from error
    numeric_fields = (
        "price_coefficient",
        "delivery_coefficient",
        "roc_auc",
        "average_precision",
        "brier_score",
        "log_loss",
        "calibration_difference",
        "calibration_intercept",
        "calibration_slope",
    )
    try:
        np.testing.assert_allclose(
            [getattr(actual, field) for field in numeric_fields],
            [getattr(expected, field) for field in numeric_fields],
            rtol=rtol,
            atol=atol,
        )
    except AssertionError as error:
        raise AnchorReproductionError(
            "Phase 3B anchor numerical values differ at frozen tolerances"
        ) from error


def _coefficient_fields(
    coefficient: CoefficientResult | None,
) -> tuple[float | None, float | None, float | None, float | None, float | None]:
    if coefficient is None:
        return (None, None, None, None, None)
    return (
        coefficient.coefficient,
        coefficient.clustered_se,
        coefficient.ci_lower,
        coefficient.ci_upper,
        coefficient.odds_ratio,
    )


def _returning_support(frame: pd.DataFrame, outcome: str) -> tuple[int, int]:
    if "history_state_returning" not in frame.columns:
        return (0, 0)
    returning = frame.loc[frame["history_state_returning"].eq(1)]
    return (len(returning), int(returning[outcome].sum()))


def build_stability_row(
    evaluated: EvaluatedSensitivityResult,
    cohort: RobustnessCohort,
    specification: SensitivitySpecification,
    *,
    anchor_price_sign: float | None = None,
    anchor_delivery_sign: float | None = None,
) -> dict[str, Any]:
    """Build one long-form robustness row without selection metadata."""
    price = evaluated.fit.coefficients.get(specification.price_feature)
    delivery = evaluated.fit.coefficients.get(specification.delivery_feature)
    price_fields = _coefficient_fields(price)
    delivery_fields = _coefficient_fields(delivery)
    train_returning = _returning_support(cohort.train, specification.outcome)
    holdout_returning = _returning_support(cohort.holdout, specification.outcome)
    metrics = evaluated.holdout_metrics
    calibration_intercept = evaluated.calibration_in_the_large
    calibration_slope = evaluated.calibration_slope
    warning_text = " | ".join(evaluated.warnings)
    audit = {
        "source_rows": len(cohort.assigned),
        "retained_rows": len(cohort.assigned),
        "excluded_rows": 0,
        "excluded_price_feature_rows": 0,
        "excluded_delivery_feature_rows": 0,
        "excluded_outcome_rows": 0,
        "excluded_train_rows": 0,
        "excluded_train_positives": 0,
        "excluded_train_negatives": 0,
        "excluded_purged_rows": 0,
        "excluded_purged_positives": 0,
        "excluded_purged_negatives": 0,
        "excluded_holdout_rows": 0,
        "excluded_holdout_positives": 0,
        "excluded_holdout_negatives": 0,
        **cohort.exclusion_audit,
    }
    row = {
        "dimension": specification.dimension,
        "specification_id": specification.specification_id,
        "is_anchor": specification.is_anchor,
        "cohort_type": specification.cohort_type,
        "outcome": specification.outcome,
        "outcome_horizon_days": specification.outcome_horizon_days,
        "price_feature": specification.price_feature,
        "delivery_feature": specification.delivery_feature,
        "holdout_fraction": specification.holdout_fraction,
        "holdout_start_timestamp": cohort.holdout_start_timestamp,
        "train_rows": len(cohort.train),
        "train_positives": int(cohort.train[specification.outcome].sum()),
        "purged_rows": len(cohort.purged),
        "purged_positives": int(cohort.purged[specification.outcome].sum()),
        "holdout_rows": len(cohort.holdout),
        "holdout_positives": int(cohort.holdout[specification.outcome].sum()),
        "train_returning_rows": train_returning[0],
        "train_returning_positives": train_returning[1],
        "holdout_returning_rows": holdout_returning[0],
        "holdout_returning_positives": holdout_returning[1],
        **audit,
        "price_coefficient": price_fields[0],
        "price_clustered_se": price_fields[1],
        "price_ci_lower": price_fields[2],
        "price_ci_upper": price_fields[3],
        "price_odds_ratio": price_fields[4],
        "delivery_coefficient": delivery_fields[0],
        "delivery_clustered_se": delivery_fields[1],
        "delivery_ci_lower": delivery_fields[2],
        "delivery_ci_upper": delivery_fields[3],
        "delivery_odds_ratio": delivery_fields[4],
        "holdout_roc_auc": metrics.roc_auc if metrics else None,
        "holdout_average_precision": metrics.average_precision if metrics else None,
        "holdout_brier_score": metrics.brier_score if metrics else None,
        "holdout_log_loss": metrics.log_loss if metrics else None,
        "holdout_positive_rate": metrics.positive_rate if metrics else None,
        "holdout_mean_predicted_probability": (
            metrics.mean_predicted_probability if metrics else None
        ),
        "calibration_difference": metrics.calibration_difference if metrics else None,
        "calibration_intercept": (
            calibration_intercept.intercept if calibration_intercept else None
        ),
        "calibration_intercept_succeeded": (
            calibration_intercept.succeeded if calibration_intercept else False
        ),
        "calibration_slope": calibration_slope.slope if calibration_slope else None,
        "calibration_slope_succeeded": (
            calibration_slope.succeeded if calibration_slope else False
        ),
        "fit_succeeded": evaluated.fit.fit_succeeded,
        "converged": evaluated.fit.converged,
        "warning_count": len(evaluated.warnings),
        "warnings": warning_text,
        "same_price_sign_as_anchor": (
            None
            if price is None or anchor_price_sign is None
            else bool(np.sign(price.coefficient) == np.sign(anchor_price_sign))
        ),
        "same_delivery_sign_as_anchor": (
            None
            if delivery is None or anchor_delivery_sign is None
            else bool(np.sign(delivery.coefficient) == np.sign(anchor_delivery_sign))
        ),
        "price_confidence_interval_includes_zero": (
            None
            if price is None or price.ci_lower is None or price.ci_upper is None
            else bool(price.ci_lower <= 0 <= price.ci_upper)
        ),
        "delivery_confidence_interval_includes_zero": (
            None
            if delivery is None or delivery.ci_lower is None or delivery.ci_upper is None
            else bool(delivery.ci_lower <= 0 <= delivery.ci_upper)
        ),
    }
    if tuple(row) != APPROVED_OUTPUT_COLUMNS:
        raise AssertionError("Stability row does not match approved output schema")
    return row


def analyze_robustness(
    jobs: list[tuple[RobustnessCohort, SensitivitySpecification]],
    design: RobustnessDesign,
) -> tuple[EvaluatedSensitivityResult, ...]:
    """Fit and evaluate only the explicitly supplied pre-specified jobs."""
    return tuple(
        evaluate_sensitivity_fit(
            fit_sensitivity_specification(cohort, specification, design),
            cohort,
            specification,
            design,
        )
        for cohort, specification in jobs
    )


PHASE3C_FILENAMES = {
    "price": "phase3c_price_robustness.csv",
    "delivery": "phase3c_delivery_robustness.csv",
    "horizon": "phase3c_horizon_robustness.csv",
    "temporal": "phase3c_temporal_robustness.csv",
}


def hash_protected_paths(paths: Mapping[str, str | Path]) -> dict[str, str]:
    """Return SHA-256 digests for every protected Phase 3A/3B input."""
    output: dict[str, str] = {}
    for name, raw_path in paths.items():
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Protected input not found: {path}")
        digest = sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        output[name] = digest.hexdigest()
    return output


def validate_output_paths(
    output_dir: str | Path,
    report_path: str | Path,
    protected_paths: Mapping[str, str | Path],
) -> None:
    protected = {Path(path).resolve() for path in protected_paths.values()}
    outputs = {
        Path(output_dir).resolve() / filename
        for filename in PHASE3C_FILENAMES.values()
    }
    outputs.add(Path(report_path).resolve())
    aliases = outputs & protected
    if aliases:
        raise ValueError(
            "Phase 3C output aliases protected input: "
            + ", ".join(str(path) for path in sorted(aliases))
        )


def _markdown_table(frame: pd.DataFrame, columns: list[str]) -> list[str]:
    if frame.empty:
        return ["No pre-specified rows were available."]
    selected = frame.loc[:, [column for column in columns if column in frame.columns]]
    headers = list(selected.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in selected.itertuples(index=False, name=None):
        values = []
        for value in row:
            if pd.isna(value):
                values.append("NA")
            elif isinstance(value, float):
                values.append(f"{value:.6g}")
            else:
                values.append(str(value).replace("|", ";"))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def render_phase3c_report(result: Phase3CRobustnessResult) -> str:
    """Render the bounded Phase 3C robustness evidence without selection."""
    summary_columns = [
        "specification_id",
        "cohort_type",
        "is_anchor",
        "source_rows",
        "retained_rows",
        "excluded_rows",
        "excluded_price_feature_rows",
        "excluded_delivery_feature_rows",
        "excluded_outcome_rows",
        "train_rows",
        "train_positives",
        "holdout_rows",
        "holdout_positives",
        "price_coefficient",
        "price_ci_lower",
        "price_ci_upper",
        "delivery_coefficient",
        "delivery_ci_lower",
        "delivery_ci_upper",
        "holdout_roc_auc",
        "holdout_average_precision",
        "calibration_intercept",
        "calibration_slope",
        "fit_succeeded",
    ]
    lines = [
        "# Olist Phase 3C robustness and coefficient-stability analysis",
        "",
        "## 1. Purpose and evidence boundary",
        "",
        "M1 remains the frozen Phase 3B anchor; no alternative is ranked or selected.",
        "The Brazilian Olist dataset does not establish Malaysian behavioural coefficients.",
        "",
        "## 2. Frozen anchor and one-at-a-time design",
        "",
        f"Anchor reproduced: {result.anchor_reproduced}. Sensitivities change exactly one approved dimension.",
        "",
        "## 3. Protected evidence and integrity",
        "",
        f"Native C180 reproduced: {result.native_c180_reproduced}; T20 reproduced: {result.t20_reproduced}; protected inputs unchanged: {all(result.input_integrity.values()) if result.input_integrity else 'pending runner verification'}.",
        "",
        "## 4. Price-representation robustness",
        "",
        *_markdown_table(result.tables.get("price", pd.DataFrame()), summary_columns),
        "",
        "## 5. Delivery-representation robustness",
        "",
        *_markdown_table(result.tables.get("delivery", pd.DataFrame()), summary_columns),
        "",
        "## 6. Native horizon robustness",
        "",
        "Native horizon cohorts use their own correct 90/180/270-day observability populations.",
        *_markdown_table(
            result.tables.get("horizon", pd.DataFrame()).loc[
                lambda frame: frame.get("cohort_type", pd.Series(dtype=str)).eq("native")
            ] if not result.tables.get("horizon", pd.DataFrame()).empty else pd.DataFrame(),
            summary_columns,
        ),
        "",
        "## 7. Common 270-day-observable horizon robustness",
        "",
        "The common 270-day-observable cohort reuses identical rows and a conservative 270-day purge for all outcomes.",
        *_markdown_table(
            result.tables.get("horizon", pd.DataFrame()).loc[
                lambda frame: frame.get("cohort_type", pd.Series(dtype=str)).eq("common_270_observable")
            ] if not result.tables.get("horizon", pd.DataFrame()).empty else pd.DataFrame(),
            summary_columns,
        ),
        "",
        "## 8. Temporal-cutoff robustness",
        "",
        *_markdown_table(result.tables.get("temporal", pd.DataFrame()), summary_columns),
        "",
        "## 9. Event support and history state",
        "",
        "Returning-state row and positive-event counts are retained in every table. M2 remains limited context because its frozen training population contains only nine returning positives.",
        "",
        "## 10. Coefficient sign, magnitude, and uncertainty",
        "",
        "Signs, confidence intervals, and natural feature units are reported directly; incompatible coefficient units are not averaged.",
        "",
        "## 11. Temporal holdout discrimination",
        "",
        "ROC-AUC and Average Precision (AP) are descriptive temporal-holdout ranking diagnostics. Average Precision (AP) is reported from sklearn.metrics.average_precision_score and is not literal trapezoidal PR-AUC.",
        "",
        "## 12. Calibration diagnostics",
        "",
        "Calibration difference is mean prediction minus observed prevalence. Calibration-in-the-large fixes the prediction-logit slope at 1; calibration slope comes from the joint intercept+slope diagnostic regression. Calibration diagnostics do not alter or recalibrate predictions.",
        "",
        "## 13. Numerical and estimation warnings",
        "",
        *(list(result.warnings) if result.warnings else ["No surfaced numerical warnings."]),
        "",
        "## 14. Numerical constants and sign conventions",
        "",
        f"Log-loss clipping epsilon: `{result.log_loss_epsilon:.0e}`. Calibration-logit clipping epsilon: `{result.calibration_logit_epsilon:.0e}`. Negative signed delivery difference means early; positive means late. Positive calibration difference means mean prediction exceeds prevalence. Anchor tolerance is rtol=1e-9 and atol=1e-12.",
        "",
        "## 15. Methodological limitations",
        "",
        "The analysis uses ordinary unpenalized MLE, customer-clustered inference, natural units, no class balancing, no estimator fallback, and no specification search. Conflicting or weak evidence is preserved.",
        "",
        "## 16. Decisions deliberately deferred",
        "",
        "No final full-data refit or simulator coefficient selection is performed in Phase 3C. No alternative is ranked or selected. The later researcher review may consider empirical proxy, uncertainty-bounded, scenario-controlled, or excluded effects.",
        "",
    ]
    return "\n".join(lines)


def write_phase3c_artifacts(
    result: Phase3CRobustnessResult,
    output_dir: str | Path,
    report_path: str | Path,
) -> dict[str, Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for dimension, filename in PHASE3C_FILENAMES.items():
        table = result.tables.get(dimension)
        if table is None:
            raise ValueError(f"Missing Phase 3C {dimension} table")
        if tuple(table.columns) != APPROVED_OUTPUT_COLUMNS:
            raise ValueError(f"Phase 3C {dimension} table has an unapproved schema")
        path = directory / filename
        table.to_csv(path, index=False)
        written[dimension] = path
    report = Path(report_path)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render_phase3c_report(result), encoding="utf-8")
    written["report"] = report
    return written


def run_phase3c_robustness(
    *,
    design: RobustnessDesign,
    output_dir: str | Path,
    report_path: str | Path,
    analysis_factory: Callable[[], Phase3CRobustnessResult] | None = None,
) -> Phase3CRobustnessResult:
    """Hash-protect inputs, execute the analysis, and write approved outputs."""
    validate_output_paths(output_dir, report_path, design.protected_inputs)
    before = hash_protected_paths(design.protected_inputs)
    result: Phase3CRobustnessResult | None = None
    caught: BaseException | None = None
    try:
        if analysis_factory is None:
            result = execute_phase3c_analysis(design)
        else:
            result = analysis_factory()
        write_phase3c_artifacts(result, output_dir, report_path)
    except BaseException as error:
        caught = error
    finally:
        after = hash_protected_paths(design.protected_inputs)
    changed = [name for name in before if before[name] != after[name]]
    if changed:
        raise RuntimeError(
            "Protected input changed during Phase 3C: " + ", ".join(changed)
        ) from caught
    if caught is not None:
        raise caught
    if result is None:
        raise AssertionError("Phase 3C analysis did not return a result")
    integrity = {name: before[name] == after[name] for name in before}
    final = replace(
        result,
        input_integrity=integrity,
        protected_hashes_before=before,
        protected_hashes_after=after,
    )
    # Rewrite the report with the verified integrity state; CSV evidence is unchanged.
    Path(report_path).write_text(render_phase3c_report(final), encoding="utf-8")
    return final


def _row_identity(frame: pd.DataFrame) -> tuple[tuple[Any, ...], ...]:
    keys = ["customer_unique_id", "episode_index", "index_timestamp"]
    identity = frame[keys].copy()
    identity["index_timestamp"] = pd.to_datetime(
        identity["index_timestamp"], errors="raise", format="mixed"
    )
    identity = identity.sort_values(keys, kind="mergesort")
    return tuple(identity.itertuples(index=False, name=None))


def _snapshot_from_evaluated(
    evaluated: EvaluatedSensitivityResult,
    cohort: RobustnessCohort,
    specification: SensitivitySpecification,
) -> Phase3BAnchorSnapshot:
    if not evaluated.fit.fit_succeeded or evaluated.fit.fitted_model is None:
        raise AnchorReproductionError("Phase 3C anchor fit did not succeed")
    metrics = evaluated.holdout_metrics
    calibration_intercept = evaluated.calibration_in_the_large
    calibration_slope = evaluated.calibration_slope
    if metrics is None or calibration_intercept is None or calibration_slope is None:
        raise AnchorReproductionError("Phase 3C anchor evaluation is incomplete")
    price = evaluated.fit.coefficients[specification.price_feature]
    delivery = evaluated.fit.coefficients[specification.delivery_feature]
    numeric = (
        metrics.roc_auc,
        metrics.average_precision,
        calibration_intercept.intercept,
        calibration_slope.slope,
    )
    if any(value is None for value in numeric):
        raise AnchorReproductionError("Phase 3C anchor diagnostics are undefined")
    return Phase3BAnchorSnapshot(
        row_ids=_row_identity(cohort.train),
        coefficient_terms=tuple(evaluated.fit.coefficients),
        output_schema=tuple(
            build_stability_row(evaluated, cohort, specification)
        ),
        fit_succeeded=True,
        converged=evaluated.fit.converged,
        warnings=evaluated.warnings,
        calibration_in_the_large_succeeded=calibration_intercept.succeeded,
        calibration_slope_succeeded=calibration_slope.succeeded,
        price_coefficient=price.coefficient,
        delivery_coefficient=delivery.coefficient,
        roc_auc=float(metrics.roc_auc),
        average_precision=float(metrics.average_precision),
        brier_score=metrics.brier_score,
        log_loss=metrics.log_loss,
        calibration_difference=metrics.calibration_difference,
        calibration_intercept=float(calibration_intercept.intercept),
        calibration_slope=float(calibration_slope.slope),
        coefficient_records=tuple(
            _coefficient_record(coefficient)
            for coefficient in evaluated.fit.coefficients.values()
        ),
    )


def _snapshot_from_phase3b(
    result: LogisticCalibrationResult,
    calibration_frame: pd.DataFrame,
) -> Phase3BAnchorSnapshot:
    model = result.models["M1"]
    metrics = result.metrics[("M1", "holdout")]
    calibration_intercept = result.calibration_regressions["M1"][
        "calibration_in_the_large"
    ]
    calibration_slope = result.calibration_regressions["M1"]["calibration_slope"]
    warnings = tuple(
        [
            *model.warnings,
            *result.predictions[("M1", "train")].warnings,
            *result.predictions[("M1", "holdout")].warnings,
            *result.metrics[("M1", "train")].warnings,
            *metrics.warnings,
            *calibration_intercept.warnings,
            *calibration_slope.warnings,
        ]
    )
    if (
        metrics.roc_auc is None
        or metrics.average_precision is None
        or calibration_intercept.intercept is None
        or calibration_slope.slope is None
    ):
        raise AnchorReproductionError("Frozen Phase 3B anchor diagnostics are undefined")
    train = calibration_frame.loc[calibration_frame["temporal_split"].eq("train")]
    return Phase3BAnchorSnapshot(
        row_ids=_row_identity(train),
        coefficient_terms=tuple(model.coefficients),
        output_schema=APPROVED_OUTPUT_COLUMNS,
        fit_succeeded=True,
        converged=model.converged,
        warnings=warnings,
        calibration_in_the_large_succeeded=calibration_intercept.succeeded,
        calibration_slope_succeeded=calibration_slope.succeeded,
        price_coefficient=model.coefficients["category_log_relative_price"].coefficient,
        delivery_coefficient=model.coefficients[
            "signed_delivery_difference_days"
        ].coefficient,
        roc_auc=metrics.roc_auc,
        average_precision=metrics.average_precision,
        brier_score=metrics.brier_score,
        log_loss=metrics.log_loss,
        calibration_difference=metrics.calibration_difference,
        calibration_intercept=calibration_intercept.intercept,
        calibration_slope=calibration_slope.slope,
        coefficient_records=tuple(
            _coefficient_record(coefficient)
            for coefficient in model.coefficients.values()
        ),
    )


def _evaluate_table(
    jobs: list[tuple[RobustnessCohort, SensitivitySpecification]],
    design: RobustnessDesign,
    *,
    anchor_price: float,
    anchor_delivery: float,
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    for cohort, specification in jobs:
        evaluated = evaluate_sensitivity_fit(
            fit_sensitivity_specification(cohort, specification, design),
            cohort,
            specification,
            design,
        )
        rows.append(
            build_stability_row(
                evaluated,
                cohort,
                specification,
                anchor_price_sign=anchor_price,
                anchor_delivery_sign=anchor_delivery,
            )
        )
        warnings.extend(
            f"{specification.specification_id}/{specification.cohort_type}: {warning}"
            for warning in evaluated.warnings
        )
    return pd.DataFrame(rows, columns=APPROVED_OUTPUT_COLUMNS), tuple(warnings)


def execute_phase3c_analysis(design: RobustnessDesign) -> Phase3CRobustnessResult:
    """Execute the exact approved one-at-a-time Phase 3C registry."""
    paths = {name: Path(path) for name, path in design.protected_inputs.items()}
    calibration = pd.read_csv(paths["calibration_dataset"], low_memory=False)
    historical = pd.read_csv(paths["historical_feature_foundation"], low_memory=False)
    temporal = pd.read_csv(paths["temporal_index"], low_memory=False)
    order_items = pd.read_csv(paths["order_items"], low_memory=False)
    products = pd.read_csv(paths["products"], low_memory=False)
    category_items = build_real_category_item_frame(temporal, order_items, products)
    calibration_design = CalibrationDesign.from_yaml(paths["calibration_design"])
    foundation = build_horizon_foundation(
        historical, category_items, calibration_design
    )
    native = {
        horizon: build_native_horizon_cohort(foundation, horizon)
        for horizon in (90, 180, 270)
    }
    verify_native_180_reproduction(native[180], calibration)
    common = build_common_horizon_cohorts(foundation)
    registry = build_specification_registry(design)

    price_jobs = [
        (build_frozen_split_cohort(calibration, specification), specification)
        for specification in registry["price"]
    ]
    delivery_jobs = [
        (build_frozen_split_cohort(calibration, specification), specification)
        for specification in registry["delivery"]
    ]
    horizon_jobs: list[tuple[RobustnessCohort, SensitivitySpecification]] = []
    for specification in registry["horizon"]:
        source = native if specification.cohort_type == "native" else common
        horizon_jobs.append((source[specification.outcome_horizon_days], specification))
    temporal_jobs = [
        (build_temporal_cutoff_cohort(calibration, specification), specification)
        for specification in registry["temporal"]
    ]
    t20_cohort = next(
        cohort
        for cohort, specification in temporal_jobs
        if specification.specification_id == "T20"
    )
    verify_t20_reproduction(t20_cohort, calibration)

    anchor_spec = registry["price"][0]
    anchor_cohort = price_jobs[0][0]
    anchor_evaluated = evaluate_sensitivity_fit(
        fit_sensitivity_specification(anchor_cohort, anchor_spec, design),
        anchor_cohort,
        anchor_spec,
        design,
    )
    actual_snapshot = _snapshot_from_evaluated(
        anchor_evaluated, anchor_cohort, anchor_spec
    )
    phase3b_config = load_calibration_model_config(paths["calibration_model"])
    expected_phase3b = analyze_logistic_calibration(calibration, phase3b_config)
    expected_snapshot = _snapshot_from_phase3b(expected_phase3b, calibration)
    verify_anchor_reproduction(
        actual_snapshot,
        expected_snapshot,
        rtol=design.anchor_rtol,
        atol=design.anchor_atol,
    )

    anchor_price = actual_snapshot.price_coefficient
    anchor_delivery = actual_snapshot.delivery_coefficient
    tables: dict[str, pd.DataFrame] = {}
    warnings: list[str] = []
    for dimension, jobs in (
        ("price", price_jobs),
        ("delivery", delivery_jobs),
        ("horizon", horizon_jobs),
        ("temporal", temporal_jobs),
    ):
        table, dimension_warnings = _evaluate_table(
            jobs,
            design,
            anchor_price=anchor_price,
            anchor_delivery=anchor_delivery,
        )
        tables[dimension] = table
        warnings.extend(dimension_warnings)
    return Phase3CRobustnessResult(
        tables=tables,
        input_integrity={},
        protected_hashes_before={},
        protected_hashes_after={},
        anchor_reproduced=True,
        native_c180_reproduced=True,
        t20_reproduced=True,
        log_loss_epsilon=design.log_loss_epsilon,
        calibration_logit_epsilon=design.calibration_logit_epsilon,
        warnings=tuple(warnings),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/robustness_design.yaml"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/calibration"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("outputs/reports/olist_phase3c_robustness_analysis.md"),
    )
    arguments = parser.parse_args(argv)
    try:
        design = load_robustness_design(arguments.config)
        result = run_phase3c_robustness(
            design=design,
            output_dir=arguments.output_dir,
            report_path=arguments.report,
        )
    except (FileNotFoundError, ValueError, AssertionError, RuntimeError) as error:
        parser.exit(2, f"Phase 3C robustness analysis failed: {error}\n")
    print(
        "Phase 3C robustness outputs written; "
        f"protected inputs unchanged={all(result.input_integrity.values())}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
