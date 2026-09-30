from __future__ import annotations

import math

import pytest
import yaml


@pytest.mark.parametrize("change", [-0.10, -0.05, 0.0, 0.05, 0.10])
def test_price_exposure_is_exact_log_relative_price(change: float) -> None:
    from sme_sim.simulation.price_sensitivity import price_exposure

    assert price_exposure(change) == math.log1p(change)


@pytest.mark.parametrize("theta", [-1.0, -2.5, -4.0])
@pytest.mark.parametrize("change", [-0.10, 0.10])
def test_odds_multiplier_uses_exact_declared_equation(theta: float, change: float) -> None:
    from sme_sim.simulation.price_sensitivity import price_odds_multiplier

    assert price_odds_multiplier(theta, change) == pytest.approx((1.0 + change) ** theta)


def test_price_effect_direction_and_zero_invariants() -> None:
    from sme_sim.simulation.price_sensitivity import price_odds_multiplier, price_utility_contribution

    for theta in (-1.0, -2.5, -4.0):
        assert price_odds_multiplier(theta, 0.10) < 1.0
        assert price_odds_multiplier(theta, -0.10) > 1.0
        assert price_utility_contribution(theta, 0.0) == 0.0
    for change in (-0.10, -0.05, 0.0, 0.05, 0.10):
        assert price_utility_contribution(0.0, change) == 0.0
        assert price_odds_multiplier(0.0, change) == 1.0


def test_config_contains_no_false_precision_or_execution_unlocks() -> None:
    raw = yaml.safe_load(open("configs/phase5_experiment.yaml", encoding="utf-8"))
    registry = raw["price_sensitivity_registry"]
    prohibited = {"weight", "weights", "probability", "probabilities", "distribution", "prior", "confidence_interval"}
    assert not prohibited.intersection({key for entry in registry.values() for key in entry})
    assert raw["execution_enabled"] is False
    assert raw["phase_boundaries"]["phase5c_seed_stability"] is False
    assert raw["phase_boundaries"]["phase5d_scenario_execution"] is False
    assert raw["phase_boundaries"]["simulation_execution"] is False
    assert raw["phase_boundaries"]["alpha_calibration"] is False
    assert raw["phase_boundaries"]["coefficient_refit"] is False


def test_evidence_summary_records_transfer_boundary_and_assumption_labels() -> None:
    text = open("docs/evidence/phase5b_price_sensitivity_evidence.md", encoding="utf-8").read()
    assert "direct numerical transfer is not defensible" in text.lower()
    assert "bounded transfer is defensible" in text.lower()
    assert "literature-informed scenario assumptions" in text
    assert "No weights or probabilities are attached" in text
    assert "No cell is executed in Phase 5B" in text
