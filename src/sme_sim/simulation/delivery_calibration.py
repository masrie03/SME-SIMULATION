"""Coherent historical delivery pairs for calibration and scenario audits."""

from __future__ import annotations

from dataclasses import dataclass, replace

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
