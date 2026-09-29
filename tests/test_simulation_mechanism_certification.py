from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import pytest


REGIMES = (
    "shifted_c7_m30",
    "shifted_c14_m60",
    "periodic_c7_i30",
    "periodic_c14_i60",
)
UNCERTAINTY = (
    "central_refit",
    "clustered_ci_lower",
    "clustered_ci_upper",
    "T10",
    "T15",
    "T20",
    "T25",
    "zero_effect",
)


def test_all_regimes_have_exact_multi_agent_multi_seed_scheduler_parity() -> None:
    from sme_sim.simulation.stress_verification import certify_approved_mechanisms

    records = certify_approved_mechanisms(
        config_path=Path("configs/simulation_engine.yaml"),
        repository_root=Path.cwd(),
        seeds=(44001, 44002),
        agent_ids=("parity-a", "parity-b"),
        sequence_count=3,
    )
    parity = [record for record in records if record.category == "scheduling_parity"]
    assert {record.identifier for record in parity} == set(REGIMES)
    assert all(record.passed and record.comparisons == 12 for record in parity)
    purchase_reset = [
        record for record in records
        if record.category == "scheduling_parity_purchase_reset"
    ]
    assert {record.identifier for record in purchase_reset} == set(REGIMES)
    assert all(record.passed and record.comparisons == 12 for record in purchase_reset)


def test_each_parity_branch_certifies_at_least_twelve_renewals_per_agent_seed() -> None:
    from sme_sim.simulation.stress_verification import certify_approved_mechanisms

    records = certify_approved_mechanisms(
        config_path=Path("configs/simulation_engine.yaml"),
        repository_root=Path.cwd(),
        seeds=(44001,),
        agent_ids=("depth",),
        sequence_count=12,
    )
    for category in ("scheduling_parity", "scheduling_parity_purchase_reset"):
        branch = [record for record in records if record.category == category]
        assert {record.identifier for record in branch} == set(REGIMES)
        assert all(record.passed and record.comparisons == 12 for record in branch)


def test_all_eight_signed_day_entries_are_consumable_and_provenance_bound() -> None:
    from sme_sim.simulation.stress_verification import certify_approved_mechanisms

    records = certify_approved_mechanisms(
        config_path=Path("configs/simulation_engine.yaml"),
        repository_root=Path.cwd(),
        seeds=(44001,),
        agent_ids=("one",),
        sequence_count=1,
    )
    uncertainty = [record for record in records if record.category == "delivery_uncertainty"]
    assert tuple(record.identifier for record in uncertainty) == UNCERTAINTY
    assert all(record.passed and record.units == "log_odds_per_signed_day" for record in uncertainty)
    assert all(record.provenance == record.identifier for record in uncertainty)
    assert all("engine_consumed=true" in record.detail for record in uncertainty)


def test_mechanism_evidence_schema_contains_no_selection_or_probability_fields() -> None:
    from sme_sim.simulation.stress_verification import MechanismAuditRecord

    names = {field.name.lower() for field in fields(MechanismAuditRecord)}
    prohibited = {"rank", "winner", "score", "selected", "preferred_regime", "probability", "weight"}
    assert not names & prohibited


def test_regime_binding_evidence_is_exact_and_no_regime_is_ranked() -> None:
    from sme_sim.simulation.stress_verification import certify_approved_mechanisms

    records = certify_approved_mechanisms(
        config_path=Path("configs/simulation_engine.yaml"),
        repository_root=Path.cwd(),
        seeds=(44005,),
        agent_ids=("binding",),
        sequence_count=2,
    )
    binding = [record for record in records if record.category == "regime_binding"]
    assert tuple(record.identifier for record in binding) == REGIMES
    assert all(record.passed and record.provenance == "phase4b_handoff" for record in binding)


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ({"alpha": -999.0}, "alpha"),
        ({"cooldown_days": 999.0}, "cooldown"),
        ({"mean_wait_days": 999.0}, "arrival"),
        ({"member_id": "unknown"}, "registry"),
        ({"regime_id": ""}, "provenance"),
    ),
)
def test_regime_binding_rejects_each_one_field_mutation(mutation: dict[str, object], message: str) -> None:
    from dataclasses import replace

    from sme_sim.simulation.engine_config import load_simulation_engine_config
    from sme_sim.simulation.handoff import load_and_validate_handoff
    from sme_sim.simulation.stress_verification import (
        MechanismBindingError,
        validate_bound_opportunity_regime,
    )

    config = load_simulation_engine_config("configs/simulation_engine.yaml")
    expected = load_and_validate_handoff(config, Path.cwd(), "shifted_c7_m30").opportunity_regime
    with pytest.raises(MechanismBindingError, match=message):
        validate_bound_opportunity_regime(replace(expected, **mutation), expected)

