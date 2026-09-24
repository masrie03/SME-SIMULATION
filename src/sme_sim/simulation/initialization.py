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
