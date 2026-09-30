from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import yaml


CONFIG_PATH = Path("configs/phase5_experiment.yaml")


def _raw() -> dict[str, object]:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def test_repository_phase5b_config_loads_exact_frozen_contract() -> None:
    from sme_sim.simulation.experiment_config import load_phase5_experiment_config

    config = load_phase5_experiment_config(CONFIG_PATH)
    assert config.phase == "PHASE_5B_PRICE_EVIDENCE"
    assert config.execution_enabled is False
    assert config.population.population_id == "phase5_research_population_v1"
    assert config.population.source_expected_count == 52_230
    assert config.population.size == 10_000
    assert config.population.namespace == "phase5-research-population-v1"
    assert config.population.stratify_by == ("history_state",)
    assert config.population.identity_field == "customer_unique_id"
    assert config.primary_opportunity_regime == "shifted_c7_m30"
    assert config.opportunity_robustness_regimes == (
        "shifted_c14_m60", "periodic_c7_i30", "periodic_c14_i60",
    )
    assert config.delivery_sensitivity_primary == "central_refit"
    assert config.delivery_sensitivity_entries == (
        "central_refit", "clustered_ci_lower", "clustered_ci_upper",
        "T10", "T15", "T20", "T25", "zero_effect",
    )
    assert config.trace_level == "NONE"


def test_price_registry_has_exact_values_provenance_and_primary_binding() -> None:
    from sme_sim.simulation.experiment_config import load_phase5_experiment_config

    config = load_phase5_experiment_config(CONFIG_PATH)
    assert tuple(config.price_sensitivity_registry) == (
        "zero_reference", "low", "central", "high",
    )
    zero = config.price_sensitivity_registry["zero_reference"]
    assert zero.status == "APPROVED"
    assert zero.theta_price == 0.0
    assert zero.provenance_class == "scenario_controlled"
    assert zero.interpretation == "no price response / ablation reference"
    expected = {
        "low": (-1.0, "weak-to-moderate price sensitivity"),
        "central": (-2.5, "central exploratory price sensitivity"),
        "high": (-4.0, "strong but bounded price sensitivity"),
    }
    for name, (theta, interpretation) in expected.items():
        entry = config.price_sensitivity_registry[name]
        assert entry.status == "APPROVED"
        assert entry.theta_price == theta
        assert entry.provenance_class == "literature_informed_assumption"
        assert entry.interpretation == interpretation
    assert config.primary_price_sensitivity == "central"
    assert not any(
        prohibited in entry.__dataclass_fields__
        for entry in config.price_sensitivity_registry.values()
        for prohibited in ("weight", "probability", "confidence_interval", "distribution")
    )


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        (lambda raw: raw.update({"execution_enabled": True}), "execution"),
        (lambda raw: raw["population"].update({"size": 9999}), "population"),
        (lambda raw: raw["population"].update({"stratify_by": ["future_repeat"]}), "stratification"),
        (lambda raw: raw["price_sensitivity_registry"]["low"].update({"theta_price": -0.1}), "price sensitivity"),
        (lambda raw: raw["trace"].update({"production_level": "FULL"}), "trace"),
    ),
)
def test_frozen_or_later_phase_values_are_rejected(
    tmp_path: Path, mutation, message: str,
) -> None:
    from sme_sim.simulation.experiment_config import (
        Phase5ExperimentConfigError,
        load_phase5_experiment_config,
    )

    raw = deepcopy(_raw())
    mutation(raw)
    path = tmp_path / "phase5.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(Phase5ExperimentConfigError, match=message):
        load_phase5_experiment_config(path)


def test_phase_boundaries_resolve_phase5b_but_prohibit_experiment_execution() -> None:
    from sme_sim.simulation.experiment_config import load_phase5_experiment_config

    config = load_phase5_experiment_config(CONFIG_PATH)
    assert config.phase_boundaries == {
        "phase5b_price_selection": True,
        "phase5c_seed_stability": False,
        "phase5d_scenario_execution": False,
        "simulation_execution": False,
        "alpha_calibration": False,
        "coefficient_refit": False,
    }


@pytest.mark.parametrize(
    "mutation",
    (
        lambda raw: raw["population"].update({"hash_algorithm": "md5"}),
        lambda raw: raw["scenario_levels"].update({"alpha_held_fixed": False}),
        lambda raw: raw["primary_scenarios"][0].update({"price_change": -0.09}),
        lambda raw: raw["opportunity_robustness"]["contexts"][1].update({"delivery_shift_days": -4}),
        lambda raw: raw["delivery_uncertainty"].update({"delivery_shift_days": [-4, 0, 4]}),
        lambda raw: raw["price_uncertainty"].update({"unlock_phase": "PHASE_5A"}),
        lambda raw: raw["outputs"].update({"report": "outputs/reports/redirected.md"}),
        lambda raw: raw["protected_inputs"].pop("phase4d_certification"),
        lambda raw: raw["price_sensitivity_registry"]["zero_reference"].update({"provenance_class": "altered"}),
        lambda raw: raw["seeds"].update({"unexpected": True}),
        lambda raw: raw["outcomes"].update({"unexpected": "metric"}),
        lambda raw: raw["evidence_tiers"].update({"unexpected": "tier"}),
        lambda raw: raw["trace"].update({"unexpected": "field"}),
    ),
)
def test_nested_frozen_contract_drift_is_rejected(tmp_path: Path, mutation) -> None:
    from sme_sim.simulation.experiment_config import (
        Phase5ExperimentConfigError,
        load_phase5_experiment_config,
    )

    raw = deepcopy(_raw())
    mutation(raw)
    path = tmp_path / "phase5.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(Phase5ExperimentConfigError, match="frozen|contract|path|protected"):
        load_phase5_experiment_config(path)
