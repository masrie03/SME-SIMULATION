"""Coherent historical delivery pairs for calibration and scenario audits."""

from __future__ import annotations

from dataclasses import dataclass, replace
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from sme_sim.random_utils import RandomStreamKey, create_keyed_rng
from sme_sim.simulation.events import DeliveryCoherenceError, build_delivery_plan


class DeliveryTransformationError(ValueError):
    """Raised when a delivery pair or scenario transformation is infeasible."""


@dataclass(frozen=True)
class DeliveryPair:
    source_customer_unique_id: object | None
    source_episode_index: object | None
    source_order_id: str
    estimated_duration_days: float
    signed_deviation_days: float
    actual_duration_days: float


@dataclass(frozen=True)
class DeliveryReferenceResult:
    pairs: pd.DataFrame
    exclusions: pd.DataFrame
    valid_count: int
    excluded_count: int


@dataclass(frozen=True)
class DeliveryRefitResult:
    """Delivery-only proxy refit; its intercept is never simulator alpha."""

    delivery_refit_intercept: float
    theta_delivery_signed_days: float
    theta_clustered_se: float | None
    theta_ci_lower: float | None
    theta_ci_upper: float | None
    term_names: tuple[str, ...]
    n_observations: int
    positives: int
    n_clusters: int
    converged: bool
    warnings: tuple[str, ...]
    estimator: str = "ordinary_mle_logit"
    cluster_variable: str = "customer_unique_id"
    used_fallback_estimator: bool = False
    delivery_refit_intercept_simulator_consumable: bool = False

    def to_record(self) -> dict[str, Any]:
        return {
            "delivery_refit_intercept": self.delivery_refit_intercept,
            "delivery_refit_intercept_simulator_consumable": False,
            "theta_delivery_signed_days": self.theta_delivery_signed_days,
            "theta_clustered_se": self.theta_clustered_se,
            "theta_ci_lower": self.theta_ci_lower,
            "theta_ci_upper": self.theta_ci_upper,
            "term_names": list(self.term_names),
            "n_observations": self.n_observations,
            "positives": self.positives,
            "n_clusters": self.n_clusters,
            "converged": self.converged,
            "warnings": list(self.warnings),
            "estimator": self.estimator,
            "cluster_variable": self.cluster_variable,
            "used_fallback_estimator": False,
        }


@dataclass(frozen=True)
class DeliveryUncertaintyEntry:
    """One finite sensitivity value plus all equivalent provenance labels."""

    value: float
    provenance: tuple[str, ...]
    parameterization: str = "signed_delivery_difference_days"


def build_delivery_pair_reference(
    episodes: pd.DataFrame,
    orders: pd.DataFrame,
) -> DeliveryReferenceResult:
    """Select one coherent maximum-lateness constituent per frozen episode."""

    episode_required = {"customer_unique_id", "episode_index", "order_ids"}
    order_required = {
        "order_id", "order_purchase_timestamp", "order_estimated_delivery_date",
        "order_delivered_customer_date",
    }
    _require(episodes, episode_required, "episodes")
    _require(orders, order_required, "orders")
    order_source = orders.copy(deep=True)
    for column in (
        "order_purchase_timestamp", "order_estimated_delivery_date",
        "order_delivered_customer_date",
    ):
        order_source[column] = pd.to_datetime(order_source[column], errors="coerce")
    if order_source["order_id"].duplicated().any():
        raise DeliveryTransformationError("order_id must be unique.")
    indexed = order_source.set_index("order_id", drop=False)
    pair_rows: list[dict[str, object]] = []
    exclusions: list[dict[str, object]] = []
    for episode in episodes.itertuples(index=False):
        order_ids = _order_ids(episode.order_ids)
        constituent: list[dict[str, object]] = []
        for order_id in order_ids:
            if order_id not in indexed.index:
                continue
            order = indexed.loc[order_id]
            timestamps = order[[
                "order_purchase_timestamp", "order_estimated_delivery_date",
                "order_delivered_customer_date",
            ]]
            if timestamps.isna().any():
                continue
            estimate = (
                order["order_estimated_delivery_date"] - order["order_purchase_timestamp"]
            ).total_seconds() / 86400.0
            actual = (
                order["order_delivered_customer_date"] - order["order_purchase_timestamp"]
            ).total_seconds() / 86400.0
            signed = (
                order["order_delivered_customer_date"] - order["order_estimated_delivery_date"]
            ).total_seconds() / 86400.0
            try:
                build_delivery_plan(0.0, float(estimate), float(signed))
            except DeliveryCoherenceError:
                continue
            constituent.append(
                {
                    "customer_unique_id": episode.customer_unique_id,
                    "episode_index": episode.episode_index,
                    "source_order_id": str(order_id),
                    "estimated_duration_days": float(estimate),
                    "signed_deviation_days": float(signed),
                    "actual_duration_days": float(actual),
                }
            )
        if not constituent:
            exclusions.append(
                {
                    "customer_unique_id": episode.customer_unique_id,
                    "episode_index": episode.episode_index,
                    "reason": "incomplete_delivery_triple",
                }
            )
            continue
        selected = sorted(
            constituent, key=lambda row: (-float(row["signed_deviation_days"]), str(row["source_order_id"]))
        )[0]
        pair_rows.append(selected)
    pairs = pd.DataFrame(pair_rows, columns=[
        "customer_unique_id", "episode_index", "source_order_id",
        "estimated_duration_days", "signed_deviation_days", "actual_duration_days",
    ])
    excluded = pd.DataFrame(exclusions, columns=["customer_unique_id", "episode_index", "reason"])
    return DeliveryReferenceResult(pairs, excluded, len(pairs), len(excluded))


def sample_delivery_pair(
    pairs: pd.DataFrame,
    key: RandomStreamKey,
    *,
    signed_day_shift: float = 0.0,
    max_attempts: int = 1,
    on_rejection: Callable[[], None] | None = None,
) -> DeliveryPair:
    """Sample whole historical pairs and deterministically resample if transformed invalid."""

    _require(pairs, {
        "source_order_id", "estimated_duration_days", "signed_deviation_days", "actual_duration_days"
    }, "delivery pairs")
    if pairs.empty:
        raise DeliveryTransformationError("Delivery-pair reference is empty.")
    if isinstance(max_attempts, bool) or max_attempts <= 0:
        raise DeliveryTransformationError("max_attempts must be positive.")
    ordered = pairs.sort_values("source_order_id", kind="mergesort").reset_index(drop=True)
    rejected = 0
    for attempt in range(max_attempts):
        attempt_key = replace(key, opportunity_index=key.opportunity_index + attempt)
        index = int(create_keyed_rng(attempt_key).integers(0, len(ordered)))
        row = ordered.iloc[index]
        pair = DeliveryPair(
            row.get("customer_unique_id"), row.get("episode_index"),
            str(row["source_order_id"]), float(row["estimated_duration_days"]),
            float(row["signed_deviation_days"]), float(row["actual_duration_days"]),
        )
        try:
            return transform_delivery_pair(pair, signed_day_shift=signed_day_shift)
        except DeliveryTransformationError:
            rejected += 1
            if on_rejection is not None:
                on_rejection()
    raise DeliveryTransformationError(
        f"Delivery transformation exhausted after {rejected} rejected attempts; no value was clamped."
    )


def transform_delivery_pair(
    pair: DeliveryPair,
    *,
    signed_day_shift: float,
) -> DeliveryPair:
    """Apply an additive signed-day shift while retaining the coherent pair."""

    if isinstance(signed_day_shift, bool) or not np.isfinite(signed_day_shift):
        raise DeliveryTransformationError("signed_day_shift must be finite.")
    signed = pair.signed_deviation_days + float(signed_day_shift)
    try:
        plan = build_delivery_plan(0.0, pair.estimated_duration_days, signed)
    except DeliveryCoherenceError as exc:
        raise DeliveryTransformationError(
            "Transformed actual delivery duration must remain strictly positive; silent clamping is prohibited."
        ) from exc
    return DeliveryPair(
        pair.source_customer_unique_id, pair.source_episode_index, pair.source_order_id,
        plan.estimated_duration_days, plan.signed_deviation_days, plan.actual_duration_days,
    )


def fit_central_delivery_proxy(frame: pd.DataFrame) -> DeliveryRefitResult:
    """Fit the permitted full-population delivery-only ordinary-MLE proxy."""

    from sme_sim.data.logistic_calibration import (  # lazy: optional estimator boundary
        CalibrationModelConfig,
        ModelDefinition,
        fit_model,
    )

    required = {
        "customer_unique_id", "primary_outcome_observable",
        "repeat_within_180d", "signed_delivery_difference_days",
    }
    _require(frame, required, "delivery refit population")
    outcome = pd.to_numeric(frame["repeat_within_180d"], errors="coerce")
    delivery = pd.to_numeric(frame["signed_delivery_difference_days"], errors="coerce")
    valid = (
        frame["primary_outcome_observable"].eq(True)  # noqa: E712
        & outcome.notna() & outcome.isin([0, 1])
        & delivery.notna() & np.isfinite(delivery)
    )
    refit = frame.loc[valid, [
        "customer_unique_id", "repeat_within_180d", "signed_delivery_difference_days"
    ]].copy()
    refit["repeat_within_180d"] = outcome.loc[valid].astype(int)
    refit["signed_delivery_difference_days"] = delivery.loc[valid].astype(float)
    # The reused Phase 3B fit primitive audits returning-event support even for
    # non-M2 model names.  Retain the source marker when present; otherwise a
    # neutral audit-only marker satisfies that interface and is not a predictor.
    if "history_state_returning" in frame.columns:
        refit["history_state_returning"] = pd.to_numeric(
            frame.loc[valid, "history_state_returning"], errors="raise"
        ).astype(int)
    else:
        refit["history_state_returning"] = 0
    refit["temporal_split"] = "full_refit"
    config = CalibrationModelConfig(
        primary_model="DELIVERY_REFIT",
        models={"DELIVERY_REFIT": ModelDefinition(("signed_delivery_difference_days",))},
        outcome="repeat_within_180d",
        training_split="full_refit",
        evaluation_split="not_applicable",
        cluster_variable="customer_unique_id",
        estimator="ordinary_mle_logit",
        class_rebalancing="none",
        standardization="none",
        random_split=False,
        threshold_tuning="none",
        interactions="none",
        full_data_refit=True,
    )
    fitted = fit_model(refit, "DELIVERY_REFIT", config)
    if tuple(fitted.coefficients) != ("const", "signed_delivery_difference_days"):
        raise DeliveryTransformationError("Delivery refit returned an unexpected coefficient schema.")
    intercept = fitted.coefficients["const"]
    theta = fitted.coefficients["signed_delivery_difference_days"]
    return DeliveryRefitResult(
        delivery_refit_intercept=intercept.coefficient,
        theta_delivery_signed_days=theta.coefficient,
        theta_clustered_se=theta.clustered_se,
        theta_ci_lower=theta.ci_lower,
        theta_ci_upper=theta.ci_upper,
        term_names=tuple(fitted.coefficients),
        n_observations=fitted.n_observations,
        positives=fitted.positives,
        n_clusters=fitted.n_clusters,
        converged=fitted.converged,
        warnings=tuple(fitted.warnings),
        estimator=fitted.estimator,
        used_fallback_estimator=fitted.used_fallback_estimator,
    )


def delivery_refit_intercept_as_alpha(result: DeliveryRefitResult) -> float:
    """Reject semantic misuse of the historical refit intercept."""

    raise DeliveryTransformationError(
        "The delivery-refit intercept is not simulator alpha; alpha requires opportunity-regime calibration."
    )


def build_delivery_uncertainty_set(
    refit: DeliveryRefitResult,
    temporal_robustness: pd.DataFrame,
) -> tuple[DeliveryUncertaintyEntry, ...]:
    """Build a finite, non-probabilistic same-scale signed-days sensitivity set."""

    required = {
        "specification_id", "delivery_feature", "delivery_coefficient", "fit_succeeded"
    }
    _require(temporal_robustness, required, "temporal robustness evidence")
    expected_ids = {"T10", "T15", "T20", "T25"}
    selected = temporal_robustness.loc[
        temporal_robustness["specification_id"].isin(expected_ids)
    ].copy()
    if set(selected["specification_id"]) != expected_ids:
        raise DeliveryTransformationError("Temporal evidence must contain T10/T15/T20/T25.")
    if not selected["delivery_feature"].eq("signed_delivery_difference_days").all():
        raise DeliveryTransformationError("Uncertainty evidence must use the same signed-days scale.")
    if not selected["fit_succeeded"].eq(True).all():  # noqa: E712
        raise DeliveryTransformationError("Temporal signed-days fit evidence must have succeeded.")
    raw: list[tuple[float | None, str]] = [
        (refit.theta_delivery_signed_days, "central_refit"),
        (refit.theta_ci_lower, "clustered_ci_lower"),
        (refit.theta_ci_upper, "clustered_ci_upper"),
    ]
    raw.extend(
        (float(row.delivery_coefficient), str(row.specification_id))
        for row in selected.sort_values("specification_id").itertuples(index=False)
    )
    raw.append((0.0, "zero_effect"))
    grouped: dict[float, list[str]] = {}
    for value, provenance in raw:
        if value is None or not np.isfinite(value):
            raise DeliveryTransformationError("Uncertainty entries must be finite.")
        grouped.setdefault(float(value), []).append(provenance)
    return tuple(
        DeliveryUncertaintyEntry(value=value, provenance=tuple(labels))
        for value, labels in grouped.items()
    )


def _order_ids(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        return tuple(part for part in value.split("|") if part)
    if isinstance(value, (list, tuple, set)):
        return tuple(str(item) for item in value)
    raise DeliveryTransformationError("order_ids must be pipe-delimited text or a sequence.")


def _require(frame: pd.DataFrame, required: set[str], label: str) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise DeliveryTransformationError(f"{label} missing fields: {', '.join(missing)}")
