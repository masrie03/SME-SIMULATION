from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path

import pytest
import yaml

from sme_sim.simulation.comparative_evaluation import (
    ComparativeEvaluationConfigError,
    load_comparative_evaluation_config,
    validate_output_isolation,
    validate_protected_inputs,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/comparative_evaluation.yaml"


def _raw() -> dict[str, object]:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def _write(tmp_path: Path, raw: dict[str, object]) -> Path:
    path = tmp_path / "comparative.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


def test_frozen_comparative_contract_loads_exact_registry() -> None:
    config = load_comparative_evaluation_config(CONFIG_PATH)

    assert config.schema_version == "1.0"
    assert config.population_id == "phase5_research_population_v1"
    assert config.population_count == 10_000
    assert config.population_hash == "2bd5945e9ea9f70a11bd9316060246689faaf63ea8736d11609af58518b81dfb"
    assert config.horizon_days == 364
    assert [(item.scenario_id, item.price_change, item.delivery_shift_days) for item in config.scenarios] == [
        ("P0_D0", 0.0, 0.0),
        ("P-10_D0", -0.10, 0.0),
        ("P+10_D0", 0.10, 0.0),
        ("P0_D-5", 0.0, -5.0),
        ("P0_D+5", 0.0, 5.0),
    ]
    assert config.seeds == tuple(range(51001, 51031))
    assert config.opportunity_regime_id == "shifted_c7_m30"
    assert config.theta_price_id == "central"
    assert config.theta_price_value == -2.5
    assert config.delivery_sensitivity_id == "central_refit"
    assert config.cohort_probability == 0.022710
    assert config.cohort_probability_provenance == "protected_phase5d_simulated_baseline_reference"
    assert config.comparator_ids == ("cohort_bernoulli_baseline", "delivery_state_ablation")
    assert config.prohibitions == {
        "alpha_calibration": True,
        "behavioural_refit": True,
        "parameter_mutation": True,
        "unsupported_scenarios": True,
        "full_model_rerun": True,
    }
    assert set(config.outputs.as_paths()) == {
        "run_directory", "cohort_runs", "ablation_runs", "summary",
        "capability_comparison", "manifest", "report",
    }


@pytest.mark.parametrize(
    "mutation",
    [
        lambda raw: raw["scenarios"].append({"scenario_id": "P-5_D-2", "price_change": -0.05, "delivery_shift_days": -2}),
        lambda raw: raw["seeds"].append(51031),
        lambda raw: raw.__setitem__("horizon_days", 180),
        lambda raw: raw["population"].__setitem__("population_id", "other"),
        lambda raw: raw["opportunity"].__setitem__("alpha_binding_id", "wrong"),
        lambda raw: raw["price_sensitivity"].__setitem__("theta_price", -1.0),
        lambda raw: raw["delivery_sensitivity"].__setitem__("registry_id", "zero_effect"),
        lambda raw: raw["cohort_baseline"].__setitem__("provenance", "empirical_estimate"),
        lambda raw: raw["prohibitions"].pop("alpha_calibration"),
    ],
)
def test_loader_rejects_any_methodology_drift(tmp_path: Path, mutation) -> None:
    raw = _raw()
    mutation(raw)
    with pytest.raises(ComparativeEvaluationConfigError):
        load_comparative_evaluation_config(_write(tmp_path, raw))


def test_loader_rejects_unknown_keys(tmp_path: Path) -> None:
    raw = _raw()
    raw["automatic_model_selection"] = False
    with pytest.raises(ComparativeEvaluationConfigError, match="unexpected"):
        load_comparative_evaluation_config(_write(tmp_path, raw))


def test_protected_inputs_match_repository_bytes() -> None:
    config = load_comparative_evaluation_config(CONFIG_PATH)
    observed = validate_protected_inputs(ROOT, config)
    assert observed == {item.name: item.sha256 for item in config.protected_inputs}


def test_output_isolation_rejects_direct_and_hard_link_aliases(tmp_path: Path) -> None:
    source = tmp_path / "protected.csv"
    source.write_text("protected", encoding="utf-8")
    spec = next(iter(load_comparative_evaluation_config(CONFIG_PATH).protected_inputs))
    config = replace(
        load_comparative_evaluation_config(CONFIG_PATH),
        protected_inputs=(replace(spec, path=str(source), sha256=sha256(source.read_bytes()).hexdigest()),),
    )
    direct = replace(config, outputs=replace(config.outputs, report=str(source)))
    with pytest.raises(ComparativeEvaluationConfigError, match="aliases protected"):
        validate_output_isolation(tmp_path, direct)

    alias = tmp_path / "alias.md"
    try:
        os.link(source, alias)
    except OSError:
        pytest.skip("hard links unavailable")
    linked = replace(config, outputs=replace(config.outputs, report=str(alias)))
    with pytest.raises(ComparativeEvaluationConfigError, match="hard-link aliases protected"):
        validate_output_isolation(tmp_path, linked)
