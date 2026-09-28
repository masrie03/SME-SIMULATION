"""Leakage-safe fixed-snapshot selection for future simulation initialization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sme_sim.simulation.semantics import SimulationSemantics


class InitializationError(ValueError):
    """Raised when a fixed-T0 initialization snapshot is invalid."""


@dataclass(frozen=True)
class InitializationProvenance:
    """Auditable facts about deterministic snapshot selection."""

    cutoff: pd.Timestamp
    identity_field: str
    timestamp_field: str
    eligibility_field: str
    source_row_count: int
    eligible_pre_cutoff_count: int
    selected_customer_count: int
    source_row_ids: tuple[object, ...]


@dataclass(frozen=True)
class InitializationSnapshot:
    """One selected historical row per persistent customer plus provenance."""

    rows: pd.DataFrame
    provenance: InitializationProvenance


@dataclass(frozen=True)
class InitializationExclusion:
    """Named exclusion reason for one customer's actual latest episode."""

    customer_unique_id: object
    episode_index: object
    reason: str


@dataclass(frozen=True)
class T0PopulationAudit:
    """Audited one-row-per-customer state available at a fixed snapshot."""

    cutoff: pd.Timestamp
    rows: pd.DataFrame
    exclusions: pd.DataFrame
    source_customer_count: int
    pre_t0_customer_count: int


@dataclass(frozen=True)
class SnapshotTarget:
    """Observed first-repeat target for the approved initialization cohort."""

    cutoff: pd.Timestamp
    horizon_days: int
    population_count: int
    repeat_customer_count: int
    repeat_rate: float


def derive_t0(observation_end: pd.Timestamp, horizon_days: int) -> pd.Timestamp:
    """Derive T0 solely by subtracting the declared follow-up horizon."""

    end = pd.Timestamp(observation_end)
    if pd.isna(end) or isinstance(horizon_days, bool) or int(horizon_days) <= 0:
        raise InitializationError("T0 requires a valid observation end and positive horizon.")
    return end - pd.Timedelta(days=int(horizon_days))


def audit_initialization_population(
    episodes: pd.DataFrame,
    features: pd.DataFrame,
    cutoff: pd.Timestamp,
    semantics: SimulationSemantics,
) -> T0PopulationAudit:
    """Audit the actual latest realised purchase at T0 without backtracking.

    The latest episode is chosen by purchase time before delivery observability is
    assessed.  Consequently, a later unresolved purchase excludes the customer
    instead of allowing an older delivered episode to stand in as their state.
    """

    cutoff = pd.Timestamp(cutoff)
    episode_required = {
        "customer_unique_id",
        "episode_index",
        "episode_start_timestamp",
        "episode_completion_timestamp",
    }
    feature_required = {
        "customer_unique_id",
        "episode_index",
        "index_timestamp",
        "primary_index_eligible",
        "prior_episode_count",
        "index_episode_max_delivery_difference_days",
    }
    _require_columns(episodes, episode_required, "episode stream")
    _require_columns(features, feature_required, "historical features")
    if pd.isna(cutoff):
        raise InitializationError("Initialization cutoff T0 must be valid.")

    stream = episodes.copy(deep=True)
    stream["episode_start_timestamp"] = pd.to_datetime(
        stream["episode_start_timestamp"], errors="raise"
    )
    stream["episode_completion_timestamp"] = pd.to_datetime(
        stream["episode_completion_timestamp"], errors="coerce"
    )
    if stream[["customer_unique_id", "episode_index", "episode_start_timestamp"]].isna().any().any():
        raise InitializationError("Episode identity and start timestamp must be complete.")
    if stream.duplicated(["customer_unique_id", "episode_index"]).any():
        raise InitializationError("Episode identity must be unique.")

    pre_t0 = stream.loc[stream["episode_start_timestamp"].le(cutoff)].copy()
    if pre_t0.empty:
        latest = pre_t0
    else:
        latest_time = pre_t0.groupby("customer_unique_id", sort=False)[
            "episode_start_timestamp"
        ].transform("max")
        latest = pre_t0.loc[pre_t0["episode_start_timestamp"].eq(latest_time)].copy()
        tied = latest["customer_unique_id"].duplicated(keep=False)
        if tied.any():
            customers = sorted(latest.loc[tied, "customer_unique_id"].astype(str).unique())
            raise InitializationError(
                "ambiguous latest purchase at T0 for customer_unique_id: "
                + ", ".join(customers)
            )

    unresolved = latest["episode_completion_timestamp"].isna() | latest[
        "episode_completion_timestamp"
    ].gt(cutoff)
    exclusions = latest.loc[
        unresolved,
        ["customer_unique_id", "episode_index", "episode_start_timestamp", "episode_completion_timestamp"],
    ].copy()
    exclusions["reason"] = "latest_pre_t0_delivery_unresolved"

    resolved = latest.loc[~unresolved].copy()
    feature_source = features.copy(deep=True)
    feature_source["index_timestamp"] = pd.to_datetime(
        feature_source["index_timestamp"], errors="coerce"
    )
    if feature_source.duplicated(["customer_unique_id", "episode_index"]).any():
        raise InitializationError("Historical feature episode identity must be unique.")
    keys = {"customer_unique_id", "episode_index"}
    # The temporal episode artifact carries audit fields that intentionally
    # overlap the Phase 2A feature artifact.  State validation must use the
    # parsed feature-side values selected after the actual latest episode.
    overlapping_feature_fields = (set(feature_source.columns) - keys) & set(resolved.columns)
    resolved = resolved.drop(columns=sorted(overlapping_feature_fields))
    joined = resolved.merge(
        feature_source,
        on=["customer_unique_id", "episode_index"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_feature"),
        indicator=True,
    )
    valid = (
        joined["_merge"].eq("both")
        & joined["index_timestamp"].notna()
        & joined["index_timestamp"].le(cutoff)
        & joined["primary_index_eligible"].eq(True)  # noqa: E712
    )
    missing_state = joined.loc[
        ~valid,
        ["customer_unique_id", "episode_index", "episode_start_timestamp", "episode_completion_timestamp"],
    ].copy()
    missing_state["reason"] = "latest_pre_t0_required_state_unavailable"
    exclusions = pd.concat([exclusions, missing_state], ignore_index=True)

    rows = joined.loc[valid].drop(columns="_merge").copy()
    rows = rows.sort_values(["customer_unique_id", "episode_index"], kind="mergesort").reset_index(drop=True)
    exclusions = exclusions.sort_values(
        ["customer_unique_id", "episode_index"], kind="mergesort"
    ).reset_index(drop=True)
    if rows["customer_unique_id"].duplicated().any():
        raise InitializationError("Phase 4B initialization must have one row per customer.")
    if not rows["index_timestamp"].le(cutoff).all():
        raise InitializationError("Initialization state contains post-T0 information.")
    return T0PopulationAudit(
        cutoff=cutoff,
        rows=rows,
        exclusions=exclusions,
        source_customer_count=int(stream["customer_unique_id"].nunique()),
        pre_t0_customer_count=int(pre_t0["customer_unique_id"].nunique()),
    )


def build_snapshot_repeat_target(
    audit: T0PopulationAudit,
    episodes: pd.DataFrame,
    horizon_days: int,
) -> SnapshotTarget:
    """Count initialized customers with a purchase in ``(T0, T0+H]``."""

    _require_columns(episodes, {"customer_unique_id", "episode_start_timestamp"}, "episode stream")
    starts = pd.to_datetime(episodes["episode_start_timestamp"], errors="raise")
    end = audit.cutoff + pd.Timedelta(days=int(horizon_days))
    population = set(audit.rows["customer_unique_id"].tolist())
    repeated = episodes.loc[
        episodes["customer_unique_id"].isin(population)
        & starts.gt(audit.cutoff)
        & starts.le(end),
        "customer_unique_id",
    ].nunique()
    count = len(population)
    return SnapshotTarget(
        cutoff=audit.cutoff,
        horizon_days=int(horizon_days),
        population_count=count,
        repeat_customer_count=int(repeated),
        repeat_rate=float(repeated / count) if count else float("nan"),
    )


def materialize_initialization_records(
    audit: T0PopulationAudit,
    *,
    cooldown_days: float,
) -> pd.DataFrame:
    """Materialize simulator-ready state only after cooldown approval."""

    if isinstance(cooldown_days, bool) or not np.isfinite(cooldown_days) or cooldown_days < 0:
        raise InitializationError("cooldown_days must be finite and non-negative.")
    rows = audit.rows.copy(deep=True)
    delivery = pd.to_numeric(
        rows["index_episode_max_delivery_difference_days"], errors="coerce"
    )
    rows["last_purchase_time"] = pd.to_datetime(rows["episode_start_timestamp"])
    rows["history_state"] = np.where(
        pd.to_numeric(rows["prior_episode_count"], errors="raise").ge(1),
        "returning",
        "first_purchase",
    )
    rows["lagged_delivery_difference_days"] = delivery
    rows["has_lagged_delivery_experience"] = delivery.notna()
    rows["delivery_utility_input"] = delivery.fillna(0.0)
    rows["eligibility_not_before"] = rows["last_purchase_time"] + pd.to_timedelta(
        float(cooldown_days), unit="D"
    )
    rows["initially_eligible"] = rows["eligibility_not_before"].le(audit.cutoff)
    return rows


def _require_columns(frame: pd.DataFrame, required: set[str], label: str) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise InitializationError(f"{label} must be a pandas DataFrame.")
    missing = sorted(required - set(frame.columns))
    if missing:
        raise InitializationError(f"{label} is missing required fields: {', '.join(missing)}")


def select_initialization_snapshot(
    frame: pd.DataFrame,
    cutoff: pd.Timestamp,
    semantics: SimulationSemantics,
) -> InitializationSnapshot:
    """Select the latest eligible row at or before ``cutoff`` per customer.

    Selection depends only on persistent identity, index timestamp, eligibility,
    and the caller-supplied cutoff. No outcome field or random operation is read.
    """

    if not isinstance(frame, pd.DataFrame):
        raise InitializationError("Initialization source must be a pandas DataFrame.")
    cutoff = pd.Timestamp(cutoff)
    if pd.isna(cutoff):
        raise InitializationError("Initialization cutoff T0 must be a valid timestamp.")

    config = semantics.initialization
    identity = config.persistent_identity
    timestamp = config.index_timestamp_field
    eligibility = config.eligibility_field
    required = {identity, timestamp, eligibility}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise InitializationError(
            "Initialization source is missing required fields: " + ", ".join(missing)
        )
    if not frame.index.is_unique:
        raise InitializationError("Initialization source index must be unique.")
    if frame[identity].isna().any() or (frame[identity].astype(str).str.len() == 0).any():
        raise InitializationError(f"{identity} must be non-missing and non-empty.")

    flags = frame[eligibility]
    if flags.isna().any() or not flags.map(
        lambda value: isinstance(value, (bool, np.bool_))
    ).all():
        raise InitializationError(f"{eligibility} must contain only boolean values.")

    try:
        parsed_timestamps = pd.to_datetime(frame[timestamp], errors="raise")
    except (TypeError, ValueError) as exc:
        raise InitializationError(f"{timestamp} contains invalid timestamps.") from exc
    if parsed_timestamps.isna().any():
        raise InitializationError(f"{timestamp} must be non-missing.")

    timestamp_timezone = parsed_timestamps.dt.tz
    cutoff_timezone = cutoff.tz
    if (timestamp_timezone is None) != (cutoff_timezone is None):
        raise InitializationError(
            "Initialization source timestamps and cutoff must use compatible timezones."
        )
    if timestamp_timezone is not None:
        cutoff = cutoff.tz_convert(timestamp_timezone)

    source = frame.copy(deep=True)
    source[timestamp] = parsed_timestamps
    source["_source_row_id"] = frame.index.to_numpy(copy=True)

    candidates = source.loc[flags.astype(bool) & parsed_timestamps.le(cutoff)].copy()
    if candidates.empty:
        selected = candidates.sort_values([identity, timestamp, "_source_row_id"])
    else:
        latest_timestamp = candidates.groupby(identity, sort=False)[timestamp].transform("max")
        latest_rows = candidates.loc[candidates[timestamp].eq(latest_timestamp)]
        ambiguous = latest_rows[identity].duplicated(keep=False)
        if ambiguous.any():
            customers = sorted(latest_rows.loc[ambiguous, identity].astype(str).unique())
            raise InitializationError(
                "ambiguous latest eligible row at T0 for customer_unique_id: "
                + ", ".join(customers)
            )
        selected = latest_rows.sort_values([identity, timestamp, "_source_row_id"])

    if selected[identity].duplicated().any():
        raise InitializationError("Initialization must contain exactly one row per customer.")
    selected = selected.reset_index(drop=True)
    provenance = InitializationProvenance(
        cutoff=cutoff,
        identity_field=identity,
        timestamp_field=timestamp,
        eligibility_field=eligibility,
        source_row_count=len(frame),
        eligible_pre_cutoff_count=len(candidates),
        selected_customer_count=len(selected),
        source_row_ids=tuple(selected["_source_row_id"].tolist()),
    )
    return InitializationSnapshot(rows=selected.copy(deep=True), provenance=provenance)
