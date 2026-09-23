"""Phase 3B temporal logistic proxy calibration and holdout evaluation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from hashlib import sha256
import math
from pathlib import Path
from typing import Any, Mapping
import warnings as py_warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import average_precision_score, roc_auc_score

from sme_sim.config import load_yaml_config


MODEL_FEATURES = {
    "M0": (),
    "M1": (
        "category_log_relative_price",
        "signed_delivery_difference_days",
    ),
    "M2": (
        "category_log_relative_price",
        "signed_delivery_difference_days",
        "history_state_returning",
    ),
}


@dataclass(frozen=True)
class ModelDefinition:
    features: tuple[str, ...]


@dataclass(frozen=True)
class CalibrationModelConfig:
    primary_model: str
    models: dict[str, ModelDefinition]
    outcome: str
    training_split: str
    evaluation_split: str
    cluster_variable: str
    estimator: str
    class_rebalancing: str
    standardization: str
    random_split: bool
    threshold_tuning: str
    interactions: str
    full_data_refit: bool

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "CalibrationModelConfig":
        expected_keys = {
            "primary_model",
            "models",
            "outcome",
            "training_split",
            "evaluation_split",
            "cluster_variable",
            "estimator",
            "class_rebalancing",
            "standardization",
            "random_split",
            "threshold_tuning",
            "interactions",
            "full_data_refit",
        }
        errors: list[str] = []
        missing = sorted(expected_keys - set(values))
        unknown = sorted(set(values) - expected_keys)
        if missing:
            errors.append(f"missing keys: {missing}")
        if unknown:
            errors.append(f"unknown keys: {unknown}")
        if errors:
            raise ValueError("Invalid calibration model configuration: " + "; ".join(errors))

        raw_models = values["models"]
        if not isinstance(raw_models, Mapping):
            raise ValueError("models must be a mapping")
        models: dict[str, ModelDefinition] = {}
        if set(raw_models) != set(MODEL_FEATURES):
            errors.append("models must contain exactly M0, M1, and M2")
        for name, expected_features in MODEL_FEATURES.items():
            raw = raw_models.get(name)
            if not isinstance(raw, Mapping) or set(raw) != {"features"}:
                errors.append(f"models.{name} must contain only features")
                continue
            features = raw["features"]
            if not isinstance(features, list) or not all(
                isinstance(item, str) for item in features
            ):
                errors.append(f"models.{name}.features must be a list of strings")
                continue
            models[name] = ModelDefinition(tuple(features))
            if tuple(features) != expected_features:
                errors.append(
                    f"models.{name}.features must be {list(expected_features)}"
                )

        frozen = {
            "primary_model": "M1",
            "outcome": "repeat_within_180d",
            "training_split": "train",
            "evaluation_split": "holdout",
            "cluster_variable": "customer_unique_id",
            "estimator": "ordinary_mle_logit",
            "class_rebalancing": "none",
            "standardization": "none",
            "random_split": False,
            "threshold_tuning": "none",
            "interactions": "none",
            "full_data_refit": False,
        }
        for field, expected in frozen.items():
            actual = values[field]
            if actual != expected or type(actual) is not type(expected):
                errors.append(f"{field} must be {expected!r}")
        if errors:
            raise ValueError("Invalid calibration model configuration: " + "; ".join(errors))
        return cls(models=models, **{field: values[field] for field in frozen})

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CalibrationModelConfig":
        return cls.from_mapping(load_yaml_config(path))


def load_calibration_model_config(path: str | Path) -> CalibrationModelConfig:
    return CalibrationModelConfig.from_yaml(path)


@dataclass(frozen=True)
class PopulationExpectations:
    train_rows: int
    train_positives: int
    holdout_rows: int
    holdout_positives: int
    returning_rows: int
    returning_positives: int


REAL_EXPECTATIONS = PopulationExpectations(13735, 271, 10377, 192, 171, 9)


@dataclass(frozen=True)
class CalibrationPopulations:
    train: pd.DataFrame
    purged: pd.DataFrame
    holdout: pd.DataFrame
    descriptive_counts: dict[str, dict[str, int | float]]


REQUIRED_COLUMNS = {
    "customer_unique_id",
    "category_log_relative_price",
    "signed_delivery_difference_days",
    "history_state_returning",
    "repeat_within_180d",
    "temporal_split",
}


def _population_summary(frame: pd.DataFrame) -> dict[str, int | float]:
    positives = int(frame["repeat_within_180d"].sum())
    return {
        "rows": int(len(frame)),
        "positives": positives,
        "negatives": int(len(frame) - positives),
        "positive_rate": float(positives / len(frame)) if len(frame) else 0.0,
    }


def select_calibration_populations(
    frame: pd.DataFrame,
    expectations: PopulationExpectations = REAL_EXPECTATIONS,
) -> CalibrationPopulations:
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Calibration dataset missing required columns: {missing}")
    actual_splits = set(frame["temporal_split"].dropna().unique())
    if actual_splits != {"train", "purged", "holdout"}:
        raise ValueError(
            "temporal_split must contain exactly train, purged, and holdout; "
            f"actual {sorted(actual_splits)}"
        )
    outcome = pd.to_numeric(frame["repeat_within_180d"], errors="raise")
    if outcome.isna().any() or not outcome.isin([0, 1]).all():
        raise ValueError("repeat_within_180d must be non-missing and binary")
    for feature in MODEL_FEATURES["M2"]:
        values = pd.to_numeric(frame[feature], errors="raise")
        if values.isna().any() or not np.isfinite(values).all():
            raise ValueError(f"{feature} must be finite and non-missing")

    copied = frame.copy(deep=True)
    copied["repeat_within_180d"] = outcome.astype(int)
    train = copied.loc[copied["temporal_split"].eq("train")].copy()
    purged = copied.loc[copied["temporal_split"].eq("purged")].copy()
    holdout = copied.loc[copied["temporal_split"].eq("holdout")].copy()
    returning = train.loc[train["history_state_returning"].eq(1)]
    checks = (
        ("train rows", expectations.train_rows, len(train)),
        (
            "train positives",
            expectations.train_positives,
            int(train["repeat_within_180d"].sum()),
        ),
        ("holdout rows", expectations.holdout_rows, len(holdout)),
        (
            "holdout positives",
            expectations.holdout_positives,
            int(holdout["repeat_within_180d"].sum()),
        ),
        ("returning train rows", expectations.returning_rows, len(returning)),
        (
            "returning train positives",
            expectations.returning_positives,
            int(returning["repeat_within_180d"].sum()),
        ),
    )
    mismatches = [
        f"{name} expected {expected}, actual {actual}"
        for name, expected, actual in checks
        if expected != actual
    ]
    if mismatches:
        raise ValueError("Calibration population invariant mismatch: " + "; ".join(mismatches))
    return CalibrationPopulations(
        train=train,
        purged=purged,
        holdout=holdout,
        descriptive_counts={
            "train": _population_summary(train),
            "purged": {**_population_summary(purged), "descriptive_only": True},
            "holdout": _population_summary(holdout),
        },
    )


def build_design_matrix(
    frame: pd.DataFrame,
    model_name: str,
    config: CalibrationModelConfig,
    *,
    for_fitting: bool = True,
) -> pd.DataFrame:
    if model_name not in config.models:
        raise ValueError(f"Unknown configured model: {model_name}")
    if for_fitting and not frame["temporal_split"].eq(config.training_split).all():
        raise ValueError("Model fitting accepts train rows only")
    features = config.models[model_name].features
    missing = sorted(set(features) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing configured predictors for {model_name}: {missing}")
    matrix = pd.DataFrame({"const": np.ones(len(frame), dtype=float)}, index=frame.index)
    for feature in features:
        values = pd.to_numeric(frame[feature], errors="raise").astype(float)
        if values.isna().any() or not np.isfinite(values).all():
            raise ValueError(f"{feature} must be finite and non-missing")
        matrix[feature] = values
    return matrix


class ModelFitError(RuntimeError):
    """Ordinary MLE could not produce a usable fitted model."""

    def __init__(self, message: str, diagnostics: list[str] | tuple[str, ...]):
        super().__init__(message)
        self.estimator = "ordinary_mle_logit"
        self.diagnostics = tuple(diagnostics)


@dataclass(frozen=True)
class CoefficientResult:
    term: str
    coefficient: float
    clustered_se: float | None
    z: float | None
    p_value: float | None
    ci_lower: float | None
    ci_upper: float | None
    odds_ratio: float
    odds_ratio_ci_lower: float | None
    odds_ratio_ci_upper: float | None


@dataclass
class FittedCalibrationModel:
    model_name: str
    feature_names: tuple[str, ...]
    result: Any
    coefficients: dict[str, CoefficientResult]
    n_observations: int
    positives: int
    n_clusters: int
    converged: bool
    iterations: int | None
    log_likelihood: float | None
    aic: float | None
    bic: float | None
    warnings: list[str]
    fit_index: pd.Index
    estimator: str = "ordinary_mle_logit"
    used_fallback_estimator: bool = False


def _finite_or_none(value: Any) -> float | None:
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def coefficient_to_odds_ratio(beta: float) -> float:
    return float(np.exp(beta))


def price_scenario_odds_multiplier(beta: float, adjustment: float) -> float:
    if adjustment <= -1:
        raise ValueError("price adjustment must be greater than -1")
    return float(np.exp(beta * np.log1p(adjustment)))


def delivery_scenario_odds_multiplier(beta: float, days: float) -> float:
    return float(np.exp(beta * days))


def _coefficient_results(result: Any) -> dict[str, CoefficientResult]:
    confidence = result.conf_int(alpha=0.05)
    output: dict[str, CoefficientResult] = {}
    for term in result.params.index:
        coefficient = float(result.params[term])
        lower = _finite_or_none(confidence.loc[term, 0])
        upper = _finite_or_none(confidence.loc[term, 1])
        output[term] = CoefficientResult(
            term=term,
            coefficient=coefficient,
            clustered_se=_finite_or_none(result.bse[term]),
            z=_finite_or_none(result.tvalues[term]),
            p_value=_finite_or_none(result.pvalues[term]),
            ci_lower=lower,
            ci_upper=upper,
            odds_ratio=coefficient_to_odds_ratio(coefficient),
            odds_ratio_ci_lower=(coefficient_to_odds_ratio(lower) if lower is not None else None),
            odds_ratio_ci_upper=(coefficient_to_odds_ratio(upper) if upper is not None else None),
        )
    return output


def _warning_messages(records: list[Any]) -> list[str]:
    return [f"{record.category.__name__}: {record.message}" for record in records]


def fit_model(
    train: pd.DataFrame,
    model_name: str,
    config: CalibrationModelConfig,
) -> FittedCalibrationModel:
    design = build_design_matrix(train, model_name, config, for_fitting=True)
    rank = int(np.linalg.matrix_rank(design.to_numpy()))
    if rank < design.shape[1]:
        raise ModelFitError(
            f"{model_name} design matrix is singular",
            [
                f"design rank {rank} is below {design.shape[1]} columns",
                "zero variance or collinear predictor structure prevents ordinary MLE inference",
            ],
        )
    outcome = pd.to_numeric(train[config.outcome], errors="raise").astype(int)
    captured: list[str] = []
    warning_records: list[Any] = []
    try:
        with py_warnings.catch_warnings(record=True) as warning_records:
            py_warnings.simplefilter("always")
            result = sm.Logit(outcome, design).fit(
                disp=False,
                cov_type="cluster",
                cov_kwds={"groups": train[config.cluster_variable]},
            )
        captured.extend(_warning_messages(warning_records))
    except Exception as error:
        captured.extend(_warning_messages(warning_records))
        captured.append(f"{type(error).__name__}: {error}")
        raise ModelFitError(
            f"{model_name} ordinary MLE fitting failed", captured
        ) from error

    converged = bool(result.mle_retvals.get("converged", False))
    if not converged:
        captured.append("ordinary MLE did not converge")
    parameters = np.asarray(result.params, dtype=float)
    standard_errors = np.asarray(result.bse, dtype=float)
    if not np.isfinite(parameters).all():
        captured.append("non-finite coefficient estimate detected")
    if not np.isfinite(standard_errors).all():
        captured.append("non-finite customer-clustered standard error detected")
    returning_positives = int(
        train.loc[train["history_state_returning"].eq(1), config.outcome].sum()
    )
    if model_name == "M2" and returning_positives < 20:
        captured.append(
            f"history_state_returning has only {returning_positives} returning positive events; coefficient may be unstable"
        )
    coefficients = _coefficient_results(result)
    iterations = result.mle_retvals.get("iterations")
    return FittedCalibrationModel(
        model_name=model_name,
        feature_names=config.models[model_name].features,
        result=result,
        coefficients=coefficients,
        n_observations=int(len(train)),
        positives=int(outcome.sum()),
        n_clusters=int(train[config.cluster_variable].nunique()),
        converged=converged,
        iterations=int(iterations) if iterations is not None else None,
        log_likelihood=_finite_or_none(result.llf),
        aic=_finite_or_none(result.aic),
        bic=_finite_or_none(result.bic),
        warnings=captured,
        fit_index=train.index.copy(),
    )


@dataclass(frozen=True)
class PredictionDiagnostics:
    model_name: str
    split: str
    values: pd.Series
    minimum: float | None
    maximum: float | None
    non_finite_count: int
    less_than_or_equal_zero_count: int
    greater_than_or_equal_one_count: int
    fit_rows_used: int
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class MetricResult:
    n: int
    positives: int
    positive_rate: float
    mean_predicted_probability: float
    calibration_difference: float
    brier_score: float
    log_loss: float
    roc_auc: float | None
    average_precision: float | None
    clipping_epsilon: float
    warnings: tuple[str, ...]
    metric_labels: dict[str, str]


@dataclass(frozen=True)
class CalibrationTableResult:
    requested_groups: int
    actual_groups: int
    ties_reduced_groups: bool
    rows: tuple[dict[str, int | float], ...]


@dataclass(frozen=True)
class CalibrationRegressionResult:
    kind: str
    succeeded: bool
    intercept: float | None
    intercept_se: float | None
    intercept_ci_lower: float | None
    intercept_ci_upper: float | None
    slope: float | None
    slope_se: float | None
    slope_ci_lower: float | None
    slope_ci_upper: float | None
    slope_fixed_at: float | None
    clipping_epsilon: float
    did_recalibrate_predictions: bool
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class LogisticCalibrationResult:
    primary_model: str
    extended_model: str
    selected_by_metrics: None
    populations: dict[str, dict[str, int | float | bool]]
    models: dict[str, FittedCalibrationModel]
    predictions: dict[tuple[str, str], PredictionDiagnostics]
    metrics: dict[tuple[str, str], MetricResult]
    calibration_tables: dict[str, CalibrationTableResult]
    calibration_regressions: dict[str, dict[str, CalibrationRegressionResult]]
    price_scenarios: dict[float, float]
    delivery_scenarios: dict[float, float]
    input_integrity: dict[str, bool | None]


def predict_probabilities(
    fitted: FittedCalibrationModel,
    frame: pd.DataFrame,
    split: str,
    config: CalibrationModelConfig,
) -> PredictionDiagnostics:
    if split == "purged":
        raise ValueError("purged rows are descriptive only")
    if split not in {config.training_split, config.evaluation_split}:
        raise ValueError(f"Unsupported prediction split: {split}")
    if not frame["temporal_split"].eq(split).all():
        raise ValueError(f"Prediction frame must contain only {split} rows")
    matrix = build_design_matrix(
        frame, fitted.model_name, config, for_fitting=False
    )
    if tuple(matrix.columns[1:]) != fitted.feature_names:
        raise ValueError("Prediction design does not match fitted feature schema")
    raw = np.asarray(fitted.result.predict(matrix), dtype=float)
    values = pd.Series(raw, index=frame.index, name="predicted_probability")
    non_finite = int((~np.isfinite(raw)).sum())
    below = int((raw <= 0).sum())
    above = int((raw >= 1).sum())
    warning_messages: list[str] = []
    if non_finite:
        warning_messages.append(f"{non_finite} predicted probabilities are non-finite")
    if ((raw < 0) | (raw > 1)).any():
        warning_messages.append("predicted probabilities fall outside [0, 1]")
    return PredictionDiagnostics(
        model_name=fitted.model_name,
        split=split,
        values=values,
        minimum=float(np.nanmin(raw)) if raw.size else None,
        maximum=float(np.nanmax(raw)) if raw.size else None,
        non_finite_count=non_finite,
        less_than_or_equal_zero_count=below,
        greater_than_or_equal_one_count=above,
        fit_rows_used=fitted.n_observations,
        warnings=tuple(warning_messages),
    )


def evaluate_probabilities(
    outcome: pd.Series,
    probability: pd.Series,
    *,
    epsilon: float = 1e-15,
) -> MetricResult:
    if not 0 < epsilon < 0.5:
        raise ValueError("epsilon must be between 0 and 0.5")
    labels = pd.to_numeric(outcome, errors="raise").astype(int)
    predictions = pd.to_numeric(probability, errors="raise").astype(float)
    if len(labels) != len(predictions):
        raise ValueError("outcome and probability lengths differ")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError("outcome must be non-missing and binary")
    if predictions.isna().any() or not np.isfinite(predictions).all():
        raise ValueError("probabilities must be finite and non-missing")
    if not predictions.between(0, 1).all():
        raise ValueError("probabilities must lie in [0, 1]")
    clipped = predictions.clip(epsilon, 1 - epsilon)
    brier = float(np.mean((labels - predictions) ** 2))
    log_loss = float(
        -np.mean(labels * np.log(clipped) + (1 - labels) * np.log(1 - clipped))
    )
    warning_messages: list[str] = []
    if labels.nunique() < 2:
        roc_auc = None
        average_precision = None
        warning_messages.append(
            "ROC-AUC and Average Precision (AP) are undefined for one outcome class"
        )
    else:
        roc_auc = float(roc_auc_score(labels, predictions))
        average_precision = float(average_precision_score(labels, predictions))
    positive_rate = float(labels.mean())
    mean_probability = float(predictions.mean())
    return MetricResult(
        n=int(len(labels)),
        positives=int(labels.sum()),
        positive_rate=positive_rate,
        mean_predicted_probability=mean_probability,
        calibration_difference=mean_probability - positive_rate,
        brier_score=brier,
        log_loss=log_loss,
        roc_auc=roc_auc,
        average_precision=average_precision,
        clipping_epsilon=epsilon,
        warnings=tuple(warning_messages),
        metric_labels={
            "roc_auc": "ROC-AUC",
            "average_precision": "Average Precision (AP)",
        },
    )


def build_calibration_table(
    outcome: pd.Series,
    probability: pd.Series,
    *,
    requested_groups: int = 10,
) -> CalibrationTableResult:
    if requested_groups < 1:
        raise ValueError("requested_groups must be positive")
    labels = pd.to_numeric(outcome, errors="raise").astype(int).reset_index(drop=True)
    predictions = pd.to_numeric(probability, errors="raise").astype(float).reset_index(
        drop=True
    )
    if len(labels) != len(predictions):
        raise ValueError("outcome and probability lengths differ")
    unique_count = int(predictions.nunique())
    target_groups = min(requested_groups, max(unique_count, 1))
    if target_groups == 1:
        groups = pd.Series(np.zeros(len(predictions), dtype=int))
    else:
        groups = pd.qcut(
            predictions, q=target_groups, labels=False, duplicates="drop"
        ).astype(int)
    audit = pd.DataFrame(
        {"outcome": labels, "probability": predictions, "group": groups}
    )
    rows: list[dict[str, int | float]] = []
    for group, subset in audit.groupby("group", sort=True):
        positives = int(subset["outcome"].sum())
        rows.append(
            {
                "group": int(group) + 1,
                "row_count": int(len(subset)),
                "predicted_probability_minimum": float(subset["probability"].min()),
                "predicted_probability_maximum": float(subset["probability"].max()),
                "mean_predicted_probability": float(subset["probability"].mean()),
                "observed_positive_count": positives,
                "observed_positive_rate": float(positives / len(subset)),
            }
        )
    actual_groups = len(rows)
    return CalibrationTableResult(
        requested_groups=requested_groups,
        actual_groups=actual_groups,
        ties_reduced_groups=actual_groups < requested_groups,
        rows=tuple(rows),
    )


def _failed_calibration(
    kind: str, epsilon: float, warning_messages: list[str], *, slope_fixed_at: float | None
) -> CalibrationRegressionResult:
    return CalibrationRegressionResult(
        kind=kind,
        succeeded=False,
        intercept=None,
        intercept_se=None,
        intercept_ci_lower=None,
        intercept_ci_upper=None,
        slope=None,
        slope_se=None,
        slope_ci_lower=None,
        slope_ci_upper=None,
        slope_fixed_at=slope_fixed_at,
        clipping_epsilon=epsilon,
        did_recalibrate_predictions=False,
        warnings=tuple(warning_messages),
    )


def _calibration_inputs(
    outcome: pd.Series, probability: pd.Series, epsilon: float
) -> tuple[pd.Series, pd.Series, np.ndarray]:
    labels = pd.to_numeric(outcome, errors="raise").astype(int).reset_index(drop=True)
    predictions = pd.to_numeric(probability, errors="raise").astype(float).reset_index(
        drop=True
    )
    if len(labels) != len(predictions):
        raise ValueError("outcome and probability lengths differ")
    clipped = predictions.clip(epsilon, 1 - epsilon)
    logits = np.log(clipped.to_numpy() / (1 - clipped.to_numpy()))
    return labels, predictions, logits


def fit_calibration_in_the_large(
    outcome: pd.Series,
    probability: pd.Series,
    *,
    epsilon: float = 1e-12,
) -> CalibrationRegressionResult:
    kind = "offset_calibration_in_the_large"
    labels, _, logits = _calibration_inputs(outcome, probability, epsilon)
    if labels.nunique() < 2:
        return _failed_calibration(
            kind,
            epsilon,
            ["Calibration-in-the-large is undefined for one outcome class"],
            slope_fixed_at=1.0,
        )
    warning_messages: list[str] = []
    warning_records: list[Any] = []
    try:
        with py_warnings.catch_warnings(record=True) as warning_records:
            py_warnings.simplefilter("always")
            exog = pd.DataFrame({"const": np.ones(len(labels))})
            result = sm.GLM(
                labels,
                exog,
                family=sm.families.Binomial(),
                offset=logits,
            ).fit()
        warning_messages.extend(_warning_messages(warning_records))
        if not bool(getattr(result, "converged", False)):
            warning_messages.append(
                "Calibration-in-the-large logistic regression did not converge"
            )
            return _failed_calibration(
                kind, epsilon, warning_messages, slope_fixed_at=1.0
            )
        if any(
            marker in " ".join(warning_messages).lower()
            for marker in ("perfect separation", "rank-deficient", "singular")
        ):
            return _failed_calibration(
                kind, epsilon, warning_messages, slope_fixed_at=1.0
            )
        confidence = result.conf_int().loc["const"]
        values = [result.params["const"], result.bse["const"], *confidence]
        if not np.isfinite(values).all():
            raise ValueError("non-finite calibration-in-the-large estimate")
    except Exception as error:
        warning_messages.extend(_warning_messages(warning_records))
        warning_messages.append(f"{type(error).__name__}: {error}")
        return _failed_calibration(
            kind, epsilon, warning_messages, slope_fixed_at=1.0
        )
    return CalibrationRegressionResult(
        kind=kind,
        succeeded=True,
        intercept=float(result.params["const"]),
        intercept_se=float(result.bse["const"]),
        intercept_ci_lower=float(confidence.iloc[0]),
        intercept_ci_upper=float(confidence.iloc[1]),
        slope=None,
        slope_se=None,
        slope_ci_lower=None,
        slope_ci_upper=None,
        slope_fixed_at=1.0,
        clipping_epsilon=epsilon,
        did_recalibrate_predictions=False,
        warnings=tuple(warning_messages),
    )


def fit_calibration_slope(
    outcome: pd.Series,
    probability: pd.Series,
    *,
    epsilon: float = 1e-12,
) -> CalibrationRegressionResult:
    kind = "joint_intercept_slope"
    labels, _, logits = _calibration_inputs(outcome, probability, epsilon)
    if labels.nunique() < 2:
        return _failed_calibration(
            kind,
            epsilon,
            ["Calibration slope is undefined for one outcome class"],
            slope_fixed_at=None,
        )
    warning_messages: list[str] = []
    exog = pd.DataFrame(
        {"const": np.ones(len(labels)), "prediction_logit": logits}
    )
    rank = int(np.linalg.matrix_rank(exog.to_numpy()))
    if rank < exog.shape[1]:
        return _failed_calibration(
            kind,
            epsilon,
            [
                f"Calibration slope design rank {rank} is below {exog.shape[1]} columns"
            ],
            slope_fixed_at=None,
        )
    warning_records: list[Any] = []
    try:
        with py_warnings.catch_warnings(record=True) as warning_records:
            py_warnings.simplefilter("always")
            result = sm.GLM(
                labels, exog, family=sm.families.Binomial()
            ).fit()
        warning_messages.extend(_warning_messages(warning_records))
        if not bool(getattr(result, "converged", False)):
            warning_messages.append(
                "Joint calibration intercept/slope logistic regression did not converge"
            )
            return _failed_calibration(
                kind, epsilon, warning_messages, slope_fixed_at=None
            )
        if any(
            marker in " ".join(warning_messages).lower()
            for marker in ("perfect separation", "rank-deficient", "singular")
        ):
            return _failed_calibration(
                kind, epsilon, warning_messages, slope_fixed_at=None
            )
        confidence = result.conf_int()
        values = np.concatenate(
            [result.params.to_numpy(), result.bse.to_numpy(), confidence.to_numpy().ravel()]
        )
        if not np.isfinite(values).all():
            raise ValueError("non-finite calibration intercept/slope estimate")
    except Exception as error:
        warning_messages.extend(_warning_messages(warning_records))
        warning_messages.append(f"{type(error).__name__}: {error}")
        return _failed_calibration(
            kind, epsilon, warning_messages, slope_fixed_at=None
        )
    return CalibrationRegressionResult(
        kind=kind,
        succeeded=True,
        intercept=float(result.params["const"]),
        intercept_se=float(result.bse["const"]),
        intercept_ci_lower=float(confidence.loc["const", 0]),
        intercept_ci_upper=float(confidence.loc["const", 1]),
        slope=float(result.params["prediction_logit"]),
        slope_se=float(result.bse["prediction_logit"]),
        slope_ci_lower=float(confidence.loc["prediction_logit", 0]),
        slope_ci_upper=float(confidence.loc["prediction_logit", 1]),
        slope_fixed_at=None,
        clipping_epsilon=epsilon,
        did_recalibrate_predictions=False,
        warnings=tuple(warning_messages),
    )


def analyze_logistic_calibration(
    frame: pd.DataFrame,
    config: CalibrationModelConfig,
    expectations: PopulationExpectations = REAL_EXPECTATIONS,
) -> LogisticCalibrationResult:
    populations = select_calibration_populations(frame, expectations)
    models: dict[str, FittedCalibrationModel] = {}
    predictions: dict[tuple[str, str], PredictionDiagnostics] = {}
    metrics: dict[tuple[str, str], MetricResult] = {}
    for model_name in ("M0", "M1", "M2"):
        fitted = fit_model(populations.train, model_name, config)
        models[model_name] = fitted
        for split, subset in (
            (config.training_split, populations.train),
            (config.evaluation_split, populations.holdout),
        ):
            prediction = predict_probabilities(
                fitted, subset, split, config
            )
            predictions[(model_name, split)] = prediction
            metrics[(model_name, split)] = evaluate_probabilities(
                subset[config.outcome], prediction.values
            )

    calibration_tables: dict[str, CalibrationTableResult] = {}
    calibration_regressions: dict[str, dict[str, CalibrationRegressionResult]] = {}
    for model_name in ("M1", "M2"):
        holdout_prediction = predictions[(model_name, config.evaluation_split)].values
        holdout_outcome = populations.holdout[config.outcome]
        calibration_tables[model_name] = build_calibration_table(
            holdout_outcome, holdout_prediction
        )
        calibration_regressions[model_name] = {
            "calibration_in_the_large": fit_calibration_in_the_large(
                holdout_outcome, holdout_prediction
            ),
            "calibration_slope": fit_calibration_slope(
                holdout_outcome, holdout_prediction
            ),
        }

    price_beta = models["M1"].coefficients[
        "category_log_relative_price"
    ].coefficient
    delivery_beta = models["M1"].coefficients[
        "signed_delivery_difference_days"
    ].coefficient
    return LogisticCalibrationResult(
        primary_model="M1",
        extended_model="M2",
        selected_by_metrics=None,
        populations=populations.descriptive_counts,
        models=models,
        predictions=predictions,
        metrics=metrics,
        calibration_tables=calibration_tables,
        calibration_regressions=calibration_regressions,
        price_scenarios={
            adjustment: price_scenario_odds_multiplier(price_beta, adjustment)
            for adjustment in (-0.10, -0.05, 0.05, 0.10)
        },
        delivery_scenarios={
            days: delivery_scenario_odds_multiplier(delivery_beta, days)
            for days in (-5.0, 1.0, 5.0, 10.0)
        },
        input_integrity={
            "calibration_dataset_unchanged": None,
            "calibration_design_unchanged": None,
        },
    )


REQUIRED_REPORT_STATEMENTS = (
    "The models are estimated on the frozen temporally earlier training population and evaluated on the untouched later holdout population.",
    "No class rebalancing or random splitting is used.",
    "The price and delivery coefficients are associative proxy calibration parameters and are not causal effects.",
    "The Brazilian Olist dataset does not establish Malaysian behavioural coefficients.",
    "The history-state coefficient is interpreted cautiously because the training population contains only nine returning-state positive outcomes.",
    "No final full-data simulator coefficient refit is performed in Phase 3B.",
)


def _format_number(value: float | int | None, digits: int = 6) -> str:
    if value is None:
        return "NA"
    if isinstance(value, int):
        return f"{value:,}"
    return f"{value:.{digits}f}"


def render_logistic_calibration_report(result: LogisticCalibrationResult) -> str:
    lines = [
        "# Olist Phase 3B temporal logistic calibration",
        "",
        "## 1. Purpose and evidence boundary",
        "",
        *REQUIRED_REPORT_STATEMENTS,
        "",
        "M1 is the pre-specified primary behavioural model. M2 is an extended/sensitivity specification and no fit statistic automatically replaces M1.",
        "",
        "## 2. Frozen temporal design and populations",
        "",
        "| Split | Rows | Positives | Negatives | Positive rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for split in ("train", "purged", "holdout"):
        item = result.populations[split]
        lines.append(
            f"| {split} | {item['rows']:,} | {item['positives']:,} | {item['negatives']:,} | {item['positive_rate']:.6%} |"
        )
    lines.extend(
        [
            "",
            "Purged rows are descriptive only and are not used for fitting or primary evaluation.",
            "",
            "## 3. Pre-specified model hierarchy and estimation",
            "",
            "Ordinary unpenalized statsmodels maximum-likelihood logistic regression is used on natural predictor scales. Primary inference uses customer-clustered robust covariance by `customer_unique_id`.",
        ]
    )
    for model_name in ("M0", "M1", "M2"):
        model = result.models[model_name]
        lines.extend(
            [
                "",
                f"## {model_name} results",
                "",
                f"Observations: {model.n_observations:,}; positives: {model.positives:,}; clusters: {model.n_clusters:,}; converged: {model.converged}; iterations: {_format_number(model.iterations)}.",
                "",
                "| Term | Coefficient | Clustered SE | z | p-value | 95% CI | Odds ratio | OR 95% CI |",
                "|---|---:|---:|---:|---:|---|---:|---|",
            ]
        )
        for coefficient in model.coefficients.values():
            lines.append(
                "| {term} | {beta} | {se} | {z} | {p} | [{lo}, {hi}] | {odds} | [{olo}, {ohi}] |".format(
                    term=coefficient.term,
                    beta=_format_number(coefficient.coefficient),
                    se=_format_number(coefficient.clustered_se),
                    z=_format_number(coefficient.z),
                    p=_format_number(coefficient.p_value),
                    lo=_format_number(coefficient.ci_lower),
                    hi=_format_number(coefficient.ci_upper),
                    odds=_format_number(coefficient.odds_ratio),
                    olo=_format_number(coefficient.odds_ratio_ci_lower),
                    ohi=_format_number(coefficient.odds_ratio_ci_upper),
                )
            )
        if model.warnings:
            lines.extend(["", "Warnings:"])
            lines.extend(f"- {warning}" for warning in model.warnings)

    lines.extend(
        [
            "",
            "## Descriptive model comparison statistics",
            "",
            "These training-fit statistics are descriptive only and do not select or replace the pre-specified M1 primary model.",
            "",
            "| Model | Log-likelihood | AIC | BIC |",
            "|---|---:|---:|---:|",
        ]
    )
    for model_name in ("M0", "M1", "M2"):
        model = result.models[model_name]
        lines.append(
            f"| {model_name} | {_format_number(model.log_likelihood)} | {_format_number(model.aic)} | {_format_number(model.bic)} |"
        )

    lines.extend(
        [
            "",
            "## Price scenario odds interpretation from M1",
            "",
            "These are model-based associative odds multipliers, not causal price elasticity.",
        ]
    )
    for adjustment, multiplier in result.price_scenarios.items():
        lines.append(f"- {adjustment:+.0%}: {_format_number(multiplier)}")
    lines.extend(
        [
            "",
            "## Delivery-day odds interpretation from M1",
            "",
            "These are associative odds multipliers, not causal treatment effects.",
        ]
    )
    for days, multiplier in result.delivery_scenarios.items():
        lines.append(f"- {days:+g} days: {_format_number(multiplier)}")

    lines.extend(
        [
            "",
            "## Training and holdout metrics",
            "",
            "Average Precision (AP) is the primary precision-recall ranking metric for this imbalanced outcome. It is not labelled as trapezoidal precision-recall area.",
            "",
            "| Model | Split | n | Positives | Observed rate | Mean prediction | Prevalence difference | Brier | Log loss | ROC-AUC | Average Precision (AP) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for (model_name, split), metric in result.metrics.items():
        lines.append(
            f"| {model_name} | {split} | {metric.n:,} | {metric.positives:,} | {_format_number(metric.positive_rate)} | {_format_number(metric.mean_predicted_probability)} | {_format_number(metric.calibration_difference)} | {_format_number(metric.brier_score)} | {_format_number(metric.log_loss)} | {_format_number(metric.roc_auc)} | {_format_number(metric.average_precision)} |"
        )

    lines.extend(["", "## Holdout calibration diagnostics"])
    for model_name in ("M1", "M2"):
        table = result.calibration_tables[model_name]
        citl = result.calibration_regressions[model_name][
            "calibration_in_the_large"
        ]
        slope = result.calibration_regressions[model_name]["calibration_slope"]
        lines.extend(
            [
                "",
                f"### {model_name}",
                "",
                f"Requested calibration groups: {table.requested_groups}; actual groups: {table.actual_groups}; ties reduced groups: {table.ties_reduced_groups}.",
                "",
                f"Offset calibration-in-the-large intercept: {_format_number(citl.intercept)} (slope fixed at 1).",
                f"Joint diagnostic calibration intercept: {_format_number(slope.intercept)}; slope: {_format_number(slope.slope)}.",
                "These regressions are diagnostic only and do not alter or recalibrate the original predictions.",
                "",
                "| Group | Rows | Prediction min | Prediction max | Mean prediction | Positives | Observed rate |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in table.rows:
            lines.append(
                f"| {row['group']} | {row['row_count']} | {_format_number(row['predicted_probability_minimum'])} | {_format_number(row['predicted_probability_maximum'])} | {_format_number(row['mean_predicted_probability'])} | {row['observed_positive_count']} | {_format_number(row['observed_positive_rate'])} |"
            )
        for diagnostic in (citl, slope):
            lines.extend(f"- {warning}" for warning in diagnostic.warnings)

    lines.extend(
        [
            "",
            "## Numerical diagnostics and limitations",
            "",
        ]
    )
    for (model_name, split), prediction in result.predictions.items():
        lines.append(
            f"- {model_name} {split}: min={_format_number(prediction.minimum)}, max={_format_number(prediction.maximum)}, <=0={prediction.less_than_or_equal_zero_count}, >=1={prediction.greater_than_or_equal_one_count}, non-finite={prediction.non_finite_count}."
        )
    lines.extend(
        [
            "",
            "## Protected-input integrity",
            "",
            f"- Calibration dataset unchanged: {result.input_integrity['calibration_dataset_unchanged']}",
            f"- Calibration design unchanged: {result.input_integrity['calibration_design_unchanged']}",
            "",
            "## Decisions deferred to Phase 3C",
            "",
            "No model-selection replacement, final full-data refit, final simulator coefficient set, interaction, alternative outcome model, or Phase 3C functionality is implemented here.",
            "",
        ]
    )
    return "\n".join(lines)


def hash_protected_inputs(
    calibration_dataset_path: str | Path,
    calibration_design_path: str | Path,
) -> dict[str, str]:
    dataset = Path(calibration_dataset_path)
    design = Path(calibration_design_path)
    return {
        "calibration_dataset": sha256(dataset.read_bytes()).hexdigest(),
        "calibration_design": sha256(design.read_bytes()).hexdigest(),
    }


def validate_output_paths(
    output_paths: list[str | Path] | tuple[str | Path, ...],
    *,
    protected_paths: list[str | Path] | tuple[str | Path, ...],
) -> None:
    protected = {Path(path).resolve() for path in protected_paths}
    for output in output_paths:
        if Path(output).resolve() in protected:
            raise ValueError("Output path aliases a protected Phase 3A input")


def _coefficient_frame(result: LogisticCalibrationResult) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model_name, model in result.models.items():
        for coefficient in model.coefficients.values():
            rows.append(
                {
                    "model": model_name,
                    "term": coefficient.term,
                    "coefficient": coefficient.coefficient,
                    "clustered_se": coefficient.clustered_se,
                    "z": coefficient.z,
                    "p_value": coefficient.p_value,
                    "ci_lower": coefficient.ci_lower,
                    "ci_upper": coefficient.ci_upper,
                    "odds_ratio": coefficient.odds_ratio,
                    "odds_ratio_ci_lower": coefficient.odds_ratio_ci_lower,
                    "odds_ratio_ci_upper": coefficient.odds_ratio_ci_upper,
                }
            )
    return pd.DataFrame(rows)


def _metrics_frame(result: LogisticCalibrationResult) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (model_name, split), metric in result.metrics.items():
        rows.append(
            {
                "model": model_name,
                "split": split,
                "n": metric.n,
                "positives": metric.positives,
                "positive_rate": metric.positive_rate,
                "mean_predicted_probability": metric.mean_predicted_probability,
                "calibration_difference": metric.calibration_difference,
                "brier_score": metric.brier_score,
                "log_loss": metric.log_loss,
                "roc_auc": metric.roc_auc,
                "average_precision": metric.average_precision,
            }
        )
    return pd.DataFrame(rows)


def _calibration_frame(result: LogisticCalibrationResult) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model_name, table in result.calibration_tables.items():
        for row in table.rows:
            rows.append({"model": model_name, "split": "holdout", **row})
    return pd.DataFrame(rows)


def write_phase3b_artifacts(
    result: LogisticCalibrationResult,
    output_directory: str | Path,
    report_path: str | Path,
) -> None:
    output = Path(output_directory)
    report = Path(report_path)
    output.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    _coefficient_frame(result).to_csv(
        output / "phase3b_coefficients.csv", index=False
    )
    _metrics_frame(result).to_csv(output / "phase3b_metrics.csv", index=False)
    _calibration_frame(result).to_csv(
        output / "phase3b_holdout_calibration.csv", index=False
    )
    report.write_text(render_logistic_calibration_report(result), encoding="utf-8")


def run_logistic_calibration(
    calibration_dataset_path: str | Path,
    calibration_design_path: str | Path,
    model_config_path: str | Path,
    output_directory: str | Path,
    report_path: str | Path,
    *,
    expectations: PopulationExpectations = REAL_EXPECTATIONS,
) -> LogisticCalibrationResult:
    dataset_path = Path(calibration_dataset_path)
    design_path = Path(calibration_design_path)
    output = Path(output_directory)
    report = Path(report_path)
    output_paths = (
        output / "phase3b_coefficients.csv",
        output / "phase3b_metrics.csv",
        output / "phase3b_holdout_calibration.csv",
        report,
    )
    validate_output_paths(
        output_paths, protected_paths=(dataset_path, design_path)
    )
    before = hash_protected_inputs(dataset_path, design_path)
    result: LogisticCalibrationResult | None = None
    try:
        frame = pd.read_csv(dataset_path)
        config = CalibrationModelConfig.from_yaml(model_config_path)
        result = analyze_logistic_calibration(frame, config, expectations)
        write_phase3b_artifacts(result, output, report)
    finally:
        after = hash_protected_inputs(dataset_path, design_path)
        if before != after:
            raise RuntimeError("Protected Phase 3A artifact changed during Phase 3B")
    if result is None:
        raise RuntimeError("Phase 3B analysis did not produce a result")
    verified = replace(
        result,
        input_integrity={
            "calibration_dataset_unchanged": (
                before["calibration_dataset"] == after["calibration_dataset"]
            ),
            "calibration_design_unchanged": (
                before["calibration_design"] == after["calibration_design"]
            ),
        },
    )
    report.write_text(render_logistic_calibration_report(verified), encoding="utf-8")
    return verified


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--calibration-dataset",
        type=Path,
        default=root / "data" / "processed" / "olist_calibration_dataset.csv",
    )
    parser.add_argument(
        "--calibration-design",
        type=Path,
        default=root / "configs" / "calibration_design.yaml",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=root / "configs" / "calibration_model.yaml",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=root / "outputs" / "calibration",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=root / "outputs" / "reports" / "olist_phase3b_logistic_calibration.md",
    )
    args = parser.parse_args(argv)
    result = run_logistic_calibration(
        args.calibration_dataset,
        args.calibration_design,
        args.model_config,
        args.output_directory,
        args.report,
    )
    print(f"Phase 3B report written to {args.report}")
    print(
        f"Train: {result.populations['train']['rows']:,} rows / "
        f"{result.populations['train']['positives']:,} positives"
    )
    print(
        f"Holdout: {result.populations['holdout']['rows']:,} rows / "
        f"{result.populations['holdout']['positives']:,} positives"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
