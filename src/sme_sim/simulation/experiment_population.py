"""Leakage-safe deterministic Phase 5 research-population construction."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math

import pandas as pd

from sme_sim.simulation.experiment_config import Phase5PopulationSpec


class Phase5PopulationError(ValueError):
    """Raised when the protected parent cohort cannot support Phase 5 selection."""


@dataclass(frozen=True)
class Phase5PopulationSelection:
    population: pd.DataFrame
    stratum_allocations: dict[str, int]
    population_identity_sha256: str
    source_identity_sha256: str


def phase5_selection_digest(namespace: str, history_state: str, identity: str) -> str:
    """Return the frozen namespace/stratum/persistent-identity SHA-256 rank."""

    for value, name in (
        (namespace, "namespace"), (history_state, "history_state"), (identity, "identity")
    ):
        if not isinstance(value, str) or not value:
            raise Phase5PopulationError(f"{name} must be a non-empty string")
    payload = (
        namespace.encode("utf-8") + b"\x00"
        + history_state.encode("utf-8") + b"\x00"
        + identity.encode("utf-8")
    )
    return sha256(payload).hexdigest()


def select_phase5_research_population(
    source: pd.DataFrame,
    spec: Phase5PopulationSpec,
) -> Phase5PopulationSelection:
    """Select the frozen 10k history-state-stratified research cohort."""

    required = {spec.identity_field, "history_state"}
    missing = required.difference(source.columns)
    if missing:
        raise Phase5PopulationError(f"parent population missing fields: {sorted(missing)}")
    if len(source) != spec.source_expected_count:
        raise Phase5PopulationError(
            f"parent population count differs: expected {spec.source_expected_count}, actual {len(source)}"
        )
    identities = source[spec.identity_field]
    if identities.isna().any() or not identities.map(
        lambda value: isinstance(value, str) and bool(value.strip())
    ).all():
        raise Phase5PopulationError("persistent customer identities must be non-empty strings")
    if identities.duplicated().any():
        raise Phase5PopulationError("persistent customer identities must be unique")
    observed_states = set(source["history_state"].dropna().unique())
    if observed_states != set(spec.strata) or source["history_state"].isna().any():
        raise Phase5PopulationError(
            f"history_state must contain exactly the approved strata: {spec.strata}"
        )
    if spec.size > len(source):
        raise Phase5PopulationError("research population size exceeds parent population")

    counts = source["history_state"].value_counts().to_dict()
    allocations = _largest_remainder_allocations(counts, spec.size, spec.strata)
    selected_parts: list[pd.DataFrame] = []
    for state in spec.strata:
        stratum = source.loc[source["history_state"] == state].copy(deep=True)
        stratum["selection_hash"] = stratum[spec.identity_field].map(
            lambda identity: phase5_selection_digest(spec.namespace, state, identity)
        )
        stratum = stratum.sort_values(
            ["selection_hash", spec.identity_field], kind="mergesort"
        ).head(allocations[state]).copy(deep=True)
        stratum["selection_stratum_rank"] = range(1, len(stratum) + 1)
        selected_parts.append(stratum)

    selected = pd.concat(selected_parts, ignore_index=True)
    selected["research_population_id"] = spec.population_id
    selected["selection_namespace"] = spec.namespace
    selected["selection_method"] = "history_state_stratified_sha256"
    selected["selection_identity_field"] = spec.identity_field
    ordered_ids = tuple(selected[spec.identity_field])
    source_ids = tuple(sorted(identities))
    return Phase5PopulationSelection(
        population=selected,
        stratum_allocations=allocations,
        population_identity_sha256=_identity_digest(ordered_ids),
        source_identity_sha256=_identity_digest(source_ids),
    )


def _largest_remainder_allocations(
    counts: dict[str, int], target: int, strata: tuple[str, ...]
) -> dict[str, int]:
    total = sum(counts.values())
    quotas = {state: counts[state] * target / total for state in strata}
    allocations = {state: math.floor(quotas[state]) for state in strata}
    remaining = target - sum(allocations.values())
    order = sorted(
        strata,
        key=lambda state: (-(quotas[state] - allocations[state]), strata.index(state)),
    )
    for state in order[:remaining]:
        allocations[state] += 1
    if any(allocations[state] > counts[state] for state in strata):
        raise Phase5PopulationError("stratum allocation exceeds available parent rows")
    return allocations


def _identity_digest(identities: tuple[str, ...]) -> str:
    return sha256(b"\x00".join(value.encode("utf-8") for value in identities)).hexdigest()
