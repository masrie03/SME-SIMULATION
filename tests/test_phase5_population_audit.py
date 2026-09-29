from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest


def _parent() -> pd.DataFrame:
    return pd.DataFrame({
        "customer_unique_id": [f"c-{index:05d}" for index in range(100)],
        "history_state": ["first_purchase"] * 80 + ["returning"] * 20,
        "has_lagged_delivery_experience": [True] * 60 + [False] * 40,
        "lagged_delivery_difference_days": [0.0] * 60 + [float("nan")] * 40,
    })


def _selection(parent: pd.DataFrame):
    from sme_sim.simulation.experiment_population import Phase5PopulationSelection

    selected = pd.concat([
        parent.loc[parent["history_state"] == "first_purchase"].head(8),
        parent.loc[parent["history_state"] == "returning"].head(2),
    ], ignore_index=True)
    selected["research_population_id"] = "phase5_research_population_v1"
    selected["selection_namespace"] = "phase5-research-population-v1"
    return Phase5PopulationSelection(
        population=selected,
        stratum_allocations={"first_purchase": 8, "returning": 2},
        population_identity_sha256="b" * 64,
        source_identity_sha256="c" * 64,
    )


def test_audit_compares_parent_and_research_composition_without_representativeness_claim() -> None:
    from sme_sim.simulation.experiment_audit import build_phase5_population_audit

    parent = _parent()
    audit = build_phase5_population_audit(
        parent, _selection(parent), source_artifact_sha256="a" * 64,
    )
    rows = audit.table.set_index("metric")
    assert rows.loc["total_population", "parent_count"] == 100
    assert rows.loc["total_population", "research_count"] == 10
    assert rows.loc["history_state:first_purchase", "parent_proportion"] == 0.8
    assert rows.loc["history_state:first_purchase", "research_proportion"] == 0.8
    assert rows.loc["history_state:returning", "research_count"] == 2
    assert rows.loc["lagged_delivery_experience:available", "parent_count"] == 60
    assert audit.duplicate_identity_count == 0
    assert audit.parent_membership_violation_count == 0
    assert audit.leakage_fields == ()
    assert audit.representativeness_claimed is False
    assert audit.source_artifact_sha256 == "a" * 64


def test_audit_detects_duplicate_nonparent_and_leakage_fields() -> None:
    from sme_sim.simulation.experiment_audit import (
        Phase5PopulationAuditError,
        build_phase5_population_audit,
    )

    parent = _parent()
    selection = _selection(parent)
    contaminated = selection.population.copy()
    contaminated.loc[1, "customer_unique_id"] = contaminated.loc[0, "customer_unique_id"]
    contaminated.loc[2, "customer_unique_id"] = "not-in-parent"
    contaminated["repeat_within_180d"] = 0
    with pytest.raises(Phase5PopulationAuditError, match="duplicate|parent|leakage"):
        build_phase5_population_audit(
            parent,
            replace(selection, population=contaminated),
            source_artifact_sha256="a" * 64,
        )


def test_audit_rejects_inconsistent_missing_delivery_semantics() -> None:
    from sme_sim.simulation.experiment_audit import (
        Phase5PopulationAuditError,
        build_phase5_population_audit,
    )

    parent = _parent()
    parent.loc[99, "lagged_delivery_difference_days"] = 0.0
    with pytest.raises(Phase5PopulationAuditError, match="delivery experience"):
        build_phase5_population_audit(
            parent, _selection(parent), source_artifact_sha256="a" * 64,
        )
