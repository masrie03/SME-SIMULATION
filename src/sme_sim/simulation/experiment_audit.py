"""Composition and leakage audit for the Phase 5A research population."""

from __future__ import annotations

from dataclasses import dataclass
import re

import pandas as pd

from sme_sim.simulation.experiment_population import Phase5PopulationSelection


class Phase5PopulationAuditError(ValueError):
    """Raised when population audit invariants fail."""


@dataclass(frozen=True)
class Phase5PopulationAudit:
    table: pd.DataFrame
    duplicate_identity_count: int
    parent_membership_violation_count: int
    leakage_fields: tuple[str, ...]
    source_artifact_sha256: str
    source_identity_sha256: str
    research_population_sha256: str
    selection_namespace: str
    representativeness_claimed: bool = False


_LEAKAGE_PATTERN = re.compile(
    r"(^|_)(future|post_t0|outcome|repeat_within|prediction|price_response|delivery_response)(_|$)",
    re.IGNORECASE,
)


def build_phase5_population_audit(
    parent: pd.DataFrame,
    selection: Phase5PopulationSelection,
    *,
    source_artifact_sha256: str,
) -> Phase5PopulationAudit:
    """Compare approved parent and deterministic research population composition."""

    selected = selection.population
    required = {
        "customer_unique_id", "history_state", "has_lagged_delivery_experience",
        "lagged_delivery_difference_days",
    }
    for frame, label in ((parent, "parent"), (selected, "research")):
        missing = required.difference(frame.columns)
        if missing:
            raise Phase5PopulationAuditError(f"{label} population missing {sorted(missing)}")
        _validate_delivery_semantics(frame, label)
    if len(source_artifact_sha256) != 64:
        raise Phase5PopulationAuditError("source artifact SHA-256 is invalid")

    duplicates = int(selected["customer_unique_id"].duplicated().sum())
    parent_ids = set(parent["customer_unique_id"])
    nonparent = int((~selected["customer_unique_id"].isin(parent_ids)).sum())
    leakage = tuple(sorted({
        str(column)
        for frame in (parent, selected)
        for column in frame.columns
        if _LEAKAGE_PATTERN.search(str(column))
    }))
    failures: list[str] = []
    if duplicates:
        failures.append(f"duplicate identity count={duplicates}")
    if nonparent:
        failures.append(f"parent membership violations={nonparent}")
    if leakage:
        failures.append(f"leakage fields={list(leakage)}")
    if failures:
        raise Phase5PopulationAuditError("; ".join(failures))

    rows = [_row("total_population", len(parent), len(selected), len(parent), len(selected))]
    for state in ("first_purchase", "returning"):
        rows.append(_row(
            f"history_state:{state}",
            int((parent["history_state"] == state).sum()),
            int((selected["history_state"] == state).sum()),
            len(parent), len(selected),
        ))
    for available, label in ((True, "available"), (False, "missing")):
        rows.append(_row(
            f"lagged_delivery_experience:{label}",
            int((parent["has_lagged_delivery_experience"] == available).sum()),
            int((selected["has_lagged_delivery_experience"] == available).sum()),
            len(parent), len(selected),
        ))
    rows.extend([
        _row("duplicate_identity_count", duplicates, duplicates, len(parent), len(selected)),
        _row("parent_membership_violation_count", 0, nonparent, len(parent), len(selected)),
        _row("leakage_field_count", 0, len(leakage), len(parent), len(selected)),
    ])
    namespace_values = tuple(selected.get("selection_namespace", pd.Series(dtype=str)).dropna().unique())
    namespace = namespace_values[0] if len(namespace_values) == 1 else "unavailable"
    table = pd.DataFrame(rows)
    table["source_artifact_sha256"] = source_artifact_sha256
    table["source_identity_sha256"] = selection.source_identity_sha256
    table["research_population_sha256"] = selection.population_identity_sha256
    table["selection_namespace"] = namespace
    table["representativeness_claimed"] = False
    return Phase5PopulationAudit(
        table=table,
        duplicate_identity_count=duplicates,
        parent_membership_violation_count=nonparent,
        leakage_fields=leakage,
        source_artifact_sha256=source_artifact_sha256,
        source_identity_sha256=selection.source_identity_sha256,
        research_population_sha256=selection.population_identity_sha256,
        selection_namespace=namespace,
    )


def _validate_delivery_semantics(frame: pd.DataFrame, label: str) -> None:
    available = frame["has_lagged_delivery_experience"]
    if not available.map(lambda value: isinstance(value, bool)).all():
        raise Phase5PopulationAuditError(f"{label} delivery experience availability must be boolean")
    values = frame["lagged_delivery_difference_days"]
    inconsistent = ((~available) & values.notna()) | (available & values.isna())
    if inconsistent.any():
        raise Phase5PopulationAuditError(
            f"{label} delivery experience availability/value semantics are inconsistent"
        )


def _row(
    metric: str,
    parent_count: int,
    research_count: int,
    parent_total: int,
    research_total: int,
) -> dict[str, object]:
    parent_proportion = parent_count / parent_total if parent_total else float("nan")
    research_proportion = research_count / research_total if research_total else float("nan")
    return {
        "metric": metric,
        "parent_count": parent_count,
        "parent_proportion": parent_proportion,
        "research_count": research_count,
        "research_proportion": research_proportion,
        "proportion_difference": research_proportion - parent_proportion,
    }
