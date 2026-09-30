from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest

from sme_sim.simulation.engine_config import ProtectedArtifactSpec
from sme_sim.simulation.experiment_config import load_phase5_experiment_config
from sme_sim.simulation.experiment_runner import (
    Phase5DesignIntegrityError,
    render_phase5a_design_report,
    run_phase5a_design,
)


ROOT = Path(__file__).resolve().parents[1]


def _source() -> pd.DataFrame:
    size = 52_230
    returning = 2_230
    states = ["returning"] * returning + ["first_purchase"] * (size - returning)
    available = [(index % 3) != 0 for index in range(size)]
    return pd.DataFrame({
        "customer_unique_id": [f"customer-{index:05d}" for index in range(size)],
        "history_state": states,
        "has_lagged_delivery_experience": available,
        "lagged_delivery_difference_days": [float(index % 9 - 4) if flag else None for index, flag in enumerate(available)],
        "initialization_t0": ["2018-03-02 15:00:37"] * size,
    })


def _prepared(tmp_path: Path):
    from phase4c_fixtures import synthetic_engine_config

    config = load_phase5_experiment_config(ROOT / "configs" / "phase5_experiment.yaml")
    engine_config = synthetic_engine_config(tmp_path)
    source_path = tmp_path / config.population.source_path
    source_path.parent.mkdir(parents=True)
    _source().to_csv(source_path, index=False)
    protected = {}
    for name, original in config.protected_inputs.items():
        if name == "handoff_manifest":
            engine_handoff = engine_config.protected_inputs["handoff_manifest"]
            protected[name] = ProtectedArtifactSpec(
                name, engine_handoff.path, engine_handoff.sha256,
            )
            continue
        path = tmp_path / original.path
        path.parent.mkdir(parents=True, exist_ok=True)
        if name != "initialization":
            path.write_text(f"protected-{name}\n", encoding="utf-8")
        protected[name] = ProtectedArtifactSpec(name, original.path, sha256(path.read_bytes()).hexdigest())
    return replace(config, protected_inputs=protected), engine_config


def test_runner_builds_only_approved_design_artifacts(tmp_path: Path) -> None:
    config, engine_config = _prepared(tmp_path)
    result = run_phase5a_design(config, tmp_path, engine_config=engine_config)
    assert len(result.population.population) == 10_000
    assert result.protected_before == result.protected_after
    assert result.registry.execution_enabled is False
    assert result.analysis.seeds.final_count is None
    for configured in config.outputs.values():
        assert (tmp_path / configured).is_file()
    assert not (tmp_path / "outputs" / "experiments" / "phase5_results.csv").exists()


def test_report_states_evidence_boundary_and_deferred_phases(tmp_path: Path) -> None:
    config, engine_config = _prepared(tmp_path)
    result = run_phase5a_design(config, tmp_path, engine_config=engine_config)
    report = render_phase5a_design_report(result)
    assert "not statistically representative of Malaysian SMEs or customers" in report
    assert "Phase 5B price-sensitivity assumptions are configuration metadata only" in report
    assert "No Phase 5C seed-stability experiment was performed." in report
    assert "No Phase 5D scenario execution was performed." in report
    assert "13" in report and "12" in report and "24" in report


def test_runner_rejects_output_alias_to_protected_input(tmp_path: Path) -> None:
    config, engine_config = _prepared(tmp_path)
    aliased = replace(config, outputs={**config.outputs, "population": config.population.source_path})
    with pytest.raises(Phase5DesignIntegrityError, match="aliases protected input"):
        run_phase5a_design(aliased, tmp_path, engine_config=engine_config)


def test_runner_detects_protected_input_mutation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config, engine_config = _prepared(tmp_path)
    import sme_sim.simulation.experiment_runner as runner

    original = runner.atomic_write_text

    def mutate_then_write(path, text):
        protected = tmp_path / config.protected_inputs["handoff_manifest"].path
        protected.write_text("mutated", encoding="utf-8")
        original(path, text)

    monkeypatch.setattr(runner, "atomic_write_text", mutate_then_write)
    with pytest.raises(Phase5DesignIntegrityError, match="protected input"):
        run_phase5a_design(config, tmp_path, engine_config=engine_config)


def test_runner_source_contains_no_simulation_execution_or_refit_calls() -> None:
    source = (ROOT / "src" / "sme_sim" / "simulation" / "experiment_runner.py").read_text(encoding="utf-8")
    for prohibited in ("run_simulation(", "calibrate_alpha(", "fit_logistic", "fit_delivery"):
        assert prohibited not in source
