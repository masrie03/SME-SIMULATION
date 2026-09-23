"""Phase 3C pre-specified robustness and coefficient-stability analysis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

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
from sme_sim.data.logistic_calibration import (
    CalibrationRegressionResult,
    CalibrationModelConfig,
    CoefficientResult,
    MetricResult,
    PredictionDiagnostics,
    FittedCalibrationModel,
    ModelDefinition,
    ModelFitError,
    evaluate_probabilities,
    fit_calibration_in_the_large,
    fit_calibration_slope,
    fit_model,
    predict_probabilities,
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
    numeric = [
        specification.price_feature,
        specification.delivery_feature,
        specification.outcome,
    ]
    converted = output[numeric].apply(pd.to_numeric, errors="coerce")
    finite = pd.Series(
        np.isfinite(converted.to_numpy(dtype=float)).all(axis=1),
        index=output.index,
    )
    output = output.loc[finite].copy()
    output[numeric] = converted.loc[finite]
    labels = output[specification.outcome]
    if not labels.isin([0, 1]).all():
        raise ValueError(f"{specification.outcome} must be binary")
    output[specification.outcome] = labels.astype(int)
    return output


def build_frozen_split_cohort(
    frame: pd.DataFrame,
    specification: SensitivitySpecification,
) -> RobustnessCohort:
    """Apply one feature substitution while preserving the frozen T20 split."""
    if specification.dimension not in {"price", "delivery", "anchor"}:
        raise ValueError("Frozen-split cohorts are limited to price/delivery/anchor")
    if "temporal_split" not in frame.columns:
        raise ValueError("Frozen sensitivity input requires temporal_split")
    complete = _complete_case_for_specification(frame, specification)
    labels = set(complete["temporal_split"].dropna().unique())
    if not labels.issubset({"train", "purged", "holdout"}):
        raise ValueError(f"Unexpected temporal_split values: {sorted(labels)}")
    if not complete["temporal_split"].eq("holdout").any():
        raise ValueError("Frozen sensitivity cohort has no holdout rows")
    holdout_start = complete.loc[
        complete["temporal_split"].eq("holdout"), "index_timestamp"
    ].min()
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
    )


def build_temporal_cutoff_cohort(
    frame: pd.DataFrame,
    specification: SensitivitySpecification,
) -> RobustnessCohort:
    """Derive an in-memory chronological split without mutating the source."""
    if specification.dimension != "temporal":
        raise ValueError("Temporal cutoff construction requires a temporal specification")
    complete = _complete_case_for_specification(frame, specification)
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
