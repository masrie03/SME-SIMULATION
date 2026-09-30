from __future__ import annotations

import math
from dataclasses import replace

import pytest


def _config():
    from sme_sim.simulation.experiment_config import load_phase5_experiment_config

    return load_phase5_experiment_config("configs/phase5_experiment.yaml")


def test_primary_registry_has_exactly_thirteen_unique_prespecified_scenarios() -> None:
    from sme_sim.simulation.experiment_registry import build_primary_scenario_registry

    cells = build_primary_scenario_registry(_config())
    assert len(cells) == 13
    assert len({cell.scenario_id for cell in cells}) == 13
    assert [cell.scenario_id for cell in cells] == [
        "P-10_D0", "P-5_D0", "P0_D0", "P+5_D0", "P+10_D0",
        "P0_D-5", "P0_D-2", "P0_D+2", "P0_D+5",
        "P-10_D-5", "P-10_D+5", "P+10_D-5", "P+10_D+5",
    ]
    assert {cell.price_change for cell in cells} == {-0.10, -0.05, 0.0, 0.05, 0.10}
    assert {cell.delivery_shift_days for cell in cells} == {-5.0, -2.0, 0.0, 2.0, 5.0}
    assert sum(cell.role == "INTERACTION_CORNER" for cell in cells) == 4
    assert sum(cell.scenario_id == "P0_D0" for cell in cells) == 1
    assert len(cells) != 25
    assert all(cell.price_exposure == pytest.approx(math.log1p(cell.price_change)) for cell in cells)


def test_opportunity_robustness_is_targeted_three_by_four_only() -> None:
    from sme_sim.simulation.experiment_registry import build_opportunity_robustness_registry

    cells = build_opportunity_robustness_registry(_config())
    assert len(cells) == 12
    assert {cell.context_id for cell in cells} == {"BASELINE", "FAVORABLE", "ADVERSE"}
    assert {cell.opportunity_registry_id for cell in cells} == {
        "shifted_c7_m30", "shifted_c14_m60", "periodic_c7_i30", "periodic_c14_i60",
    }
    assert all(cell.alpha_binding == "exact_protected_regime_alpha" for cell in cells)
    assert not any(hasattr(cell, name) for cell in cells for name in ("rank", "winner", "score"))


def test_delivery_uncertainty_registry_is_exact_three_by_eight() -> None:
    from sme_sim.simulation.experiment_registry import build_delivery_uncertainty_registry

    cells = build_delivery_uncertainty_registry(_config())
    assert len(cells) == 24
    assert {cell.delivery_shift_days for cell in cells} == {-5.0, 0.0, 5.0}
    assert {cell.delivery_sensitivity_id for cell in cells} == {
        "central_refit", "clustered_ci_lower", "clustered_ci_upper",
        "T10", "T15", "T20", "T25", "zero_effect",
    }
    assert all(cell.price_change == 0.0 for cell in cells)
    assert not any(hasattr(cell, name) for cell in cells for name in ("weight", "probability", "rank"))


def test_price_uncertainty_registry_is_unlocked_exact_three_by_three() -> None:
    from sme_sim.simulation.experiment_registry import (
        build_price_uncertainty_registry,
        require_executable_price_sensitivity,
    )

    cells = build_price_uncertainty_registry(_config())
    assert len(cells) == 9
    assert {cell.price_sensitivity_id for cell in cells} == {"low", "central", "high"}
    assert {cell.price_change for cell in cells} == {-0.10, 0.0, 0.10}
    assert {cell.theta_price for cell in cells} == {-1.0, -2.5, -4.0}
    assert {cell.provenance_class for cell in cells} == {"literature_informed_assumption"}
    assert all(not cell.locked for cell in cells)
    assert all(cell.delivery_shift_days == 0.0 for cell in cells)
    assert all(cell.opportunity_registry_id == "shifted_c7_m30" for cell in cells)
    assert all(cell.price_utility_contribution == 0.0 for cell in cells if cell.price_change == 0.0)
    assert require_executable_price_sensitivity(_config(), "central") == -2.5
    assert require_executable_price_sensitivity(_config(), "zero_reference") == 0.0


def test_primary_scenarios_bind_central_without_executing() -> None:
    from sme_sim.simulation.experiment_registry import build_primary_scenario_registry

    cells = build_primary_scenario_registry(_config())
    assert all(cell.price_sensitivity_id == "central" for cell in cells)
    assert all(cell.locked_pending_phase5b is False for cell in cells)


def test_no_cartesian_product_or_execution_path_is_created() -> None:
    from sme_sim.simulation.experiment_registry import (
        OpportunityAlphaBinding,
        build_experiment_design_registry,
    )

    bindings = tuple(
        OpportunityAlphaBinding(
            opportunity_registry_id=registry_id,
            regime_id=f"regime-{registry_id}",
            alpha=-6.0,
            provenance="protected_phase4b_handoff",
            handoff_sha256="a" * 64,
        )
        for registry_id in (
            "shifted_c7_m30", "shifted_c14_m60", "periodic_c7_i30", "periodic_c14_i60"
        )
    )
    registry = build_experiment_design_registry(_config(), bindings)
    assert len(registry.primary) == 13
    assert len(registry.opportunity_robustness) == 12
    assert len(registry.delivery_uncertainty) == 24
    assert len(registry.price_uncertainty) == 9
    assert registry.price_uncertainty_locked is False
    assert registry.execution_enabled is False
    assert not hasattr(registry, "cartesian_product")
    assert registry.opportunity_alpha_bindings == bindings


def test_exact_protected_handoff_alpha_bindings_are_materialized(tmp_path) -> None:
    from phase4c_fixtures import synthetic_engine_config
    from sme_sim.simulation.engine_config import ProtectedArtifactSpec
    from sme_sim.simulation.experiment_registry import bind_protected_opportunity_alphas

    engine_config = synthetic_engine_config(tmp_path)
    specs = dict(_config().protected_inputs)
    specs["handoff_manifest"] = ProtectedArtifactSpec(
        "handoff_manifest",
        engine_config.protected_inputs["handoff_manifest"].path,
        engine_config.protected_inputs["handoff_manifest"].sha256,
    )
    config = replace(_config(), protected_inputs=specs)
    bindings = bind_protected_opportunity_alphas(
        config, tmp_path, engine_config=engine_config,
    )
    assert [item.opportunity_registry_id for item in bindings] == [
        "shifted_c7_m30", "shifted_c14_m60", "periodic_c7_i30", "periodic_c14_i60",
    ]
    assert [item.alpha for item in bindings] == [
        -6.3231201171875, -5.6016845703125, -6.3170166015625, -5.6114501953125,
    ]
    assert all(len(item.regime_id) == 64 for item in bindings)
    assert all(item.provenance == "protected_phase4b_handoff" for item in bindings)


def test_alpha_binding_rejects_phase5_engine_handoff_hash_mismatch(tmp_path) -> None:
    from phase4c_fixtures import synthetic_engine_config
    from sme_sim.simulation.experiment_registry import (
        Phase5RegistryError,
        bind_protected_opportunity_alphas,
    )

    with pytest.raises(Phase5RegistryError, match="handoff hashes differ"):
        bind_protected_opportunity_alphas(
            _config(), tmp_path, engine_config=synthetic_engine_config(tmp_path),
        )
