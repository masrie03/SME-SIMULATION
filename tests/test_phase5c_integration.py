from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pandas as pd
import pytest

from test_simulation_engine import _prepared
from sme_sim.simulation.decision_runtime import ScenarioInputs
from sme_sim.simulation.engine import EngineContractError, prepare_simulation_run
from sme_sim.simulation.handoff import BoundPriceSensitivity
from sme_sim.simulation.phase5c_runner import (
    Phase5CProvenance,
    execute_resumable_campaign,
    load_phase5c_config,
    prepare_phase5c_execution,
    run_phase5c,
    validate_phase5c_repository_inputs,
)


APPROVED_PRICE = BoundPriceSensitivity(
    registry_id="central",
    theta_price=-2.5,
    provenance="literature_informed_assumption",
)


def _scenario(base, *, price=APPROVED_PRICE):
    return ScenarioInputs(-0.10, price, base.handoff.delivery_sensitivity, -5.0)


def test_engine_accepts_only_explicitly_approved_nonzero_price_binding():
    base = _prepared(seed=51001)
    reference = pd.DataFrame([record.__dict__ for record in base.delivery_reference])
    with pytest.raises(EngineContractError, match="protected handoff|approved"):
        prepare_simulation_run(
            config=base.config,
            handoff=base.handoff,
            initialization=base.initialization,
            delivery_reference=reference,
            scenario=_scenario(base),
            master_seed=51001,
        )

    prepared = prepare_simulation_run(
        config=base.config,
        handoff=base.handoff,
        initialization=base.initialization,
        delivery_reference=reference,
        scenario=_scenario(base),
        master_seed=51001,
        approved_price_sensitivity=APPROVED_PRICE,
    )
    assert prepared.scenario.price_sensitivity == APPROVED_PRICE

    wrong = replace(APPROVED_PRICE, theta_price=-1.0)
    with pytest.raises(EngineContractError, match="approved price sensitivity"):
        prepare_simulation_run(
            config=base.config,
            handoff=base.handoff,
            initialization=base.initialization,
            delivery_reference=reference,
            scenario=_scenario(base, price=wrong),
            master_seed=51001,
            approved_price_sensitivity=APPROVED_PRICE,
        )


def _provenance() -> Phase5CProvenance:
    return Phase5CProvenance(
        population_hash="a" * 64,
        population_artifact_sha256="b" * 64,
        phase5_config_sha256="c" * 64,
        phase5c_config_sha256="d" * 64,
        engine_config_sha256="e" * 64,
        theta_price_id="central",
        theta_price=-2.5,
        price_provenance="literature_informed_assumption",
        delivery_sensitivity_id="central_refit",
        opportunity_registry_id="shifted_c7_m30",
    )


def _stable_run(scenario_id: str, seed: int) -> dict[str, object]:
    index = seed - 51001
    baseline = 0.05 + ((index % 5) - 2) * 0.0002
    retention = {
        "P0_D0": baseline,
        "P-10_D-5": baseline + 0.004 + ((index % 3) - 1) * 0.0001,
        "P+10_D+5": baseline - 0.003 + ((index % 4) - 1.5) * 0.0001,
    }[scenario_id]
    return {
        "retention_rate_52w": retention,
        "purchases_per_customer": retention * 1.2,
        "opportunity_conversion_rate": retention / 10.0,
        "total_repeat_purchases": round(retention * 10_000),
        "retained_customer_count": round(retention * 10_000),
        "opportunities_per_customer": 12.0,
        "runtime_seconds": 0.01,
        "run_identity": f"run-{scenario_id}-{seed}",
        "trajectory_identity": f"trajectory-{scenario_id}-{seed}",
        "pairing_identity": f"pair-{seed}",
    }


def test_resumable_campaign_stops_at_30_and_does_not_repeat_completed_runs(tmp_path: Path):
    calls: list[tuple[str, int]] = []

    def run_one(scenario_id: str, seed: int) -> dict[str, object]:
        calls.append((scenario_id, seed))
        return _stable_run(scenario_id, seed)

    result = execute_resumable_campaign(
        run_one=run_one,
        run_directory=tmp_path / "runs",
        provenance=_provenance(),
    )
    assert result.decision.final_seed_count == 30
    assert result.decision.extend_to_40 is False
    assert result.total_simulator_runs == 90
    assert len(calls) == 90
    assert set(result.run_frame["scenario_id"]) == {"P0_D0", "P-10_D-5", "P+10_D+5"}
    assert set(result.checkpoint_statistics["checkpoint_n"]) == {5, 10, 20, 30}

    second = execute_resumable_campaign(
        run_one=run_one,
        run_directory=tmp_path / "runs",
        provenance=_provenance(),
    )
    assert second.total_simulator_runs == 90
    assert second.new_simulator_runs == 0
    assert len(calls) == 90


def test_corrupt_persisted_run_is_rejected_not_overwritten(tmp_path: Path):
    run_dir = tmp_path / "runs"
    run_dir.mkdir()
    bad = run_dir / "P0_D0__51001.json"
    bad.write_text(json.dumps({"scenario_id": "P0_D0", "seed": 51001}), encoding="utf-8")
    with pytest.raises(ValueError, match="persisted run"):
        execute_resumable_campaign(
            run_one=_stable_run,
            run_directory=run_dir,
            provenance=_provenance(),
        )
    assert json.loads(bad.read_text(encoding="utf-8")) == {"scenario_id": "P0_D0", "seed": 51001}


def test_repository_phase5c_config_freezes_only_three_scenarios_and_exact_provenance():
    config = load_phase5c_config("configs/phase5c_seed_stability.yaml")
    assert tuple(config.scenarios) == ("P0_D0", "P-10_D-5", "P+10_D+5")
    assert config.scenarios["P0_D0"] == (0.0, 0.0)
    assert config.scenarios["P-10_D-5"] == (-0.10, -5.0)
    assert config.scenarios["P+10_D+5"] == (0.10, 5.0)
    assert config.seeds == tuple(range(51001, 51041))
    assert config.checkpoints == (5, 10, 20, 30, 40)
    assert (config.theta_price_id, config.theta_price, config.price_provenance) == (
        "central", -2.5, "literature_informed_assumption",
    )
    assert config.phase5d_enabled is False
    assert config.phase5e_enabled is False


def test_real_repository_inputs_validate_exact_population_and_hashes():
    config = load_phase5c_config("configs/phase5c_seed_stability.yaml")
    validated = validate_phase5c_repository_inputs(Path.cwd(), config)
    assert len(validated.population) == 10_000
    assert validated.population["customer_unique_id"].is_unique
    assert validated.provenance.population_hash == (
        "2bd5945e9ea9f70a11bd9316060246689faaf63ea8736d11609af58518b81dfb"
    )
    assert validated.protected_hashes_before == validated.protected_hashes_after


def test_production_context_binds_exact_phase5_population_and_central_price():
    config = load_phase5c_config("configs/phase5c_seed_stability.yaml")
    context = prepare_phase5c_execution(Path.cwd(), config)
    assert context.initialization.population_count == 10_000
    assert context.handoff.population_count == 10_000
    assert context.handoff.cohort_identity_hash == context.validated.provenance.population_hash
    assert context.approved_price == APPROVED_PRICE
    assert context.handoff.opportunity_regime.member_id == "shifted_c7_m30"
    assert context.handoff.delivery_sensitivity.provenance == "central_refit"


def test_run_phase5c_can_use_injected_engine_without_executing_real_simulation(tmp_path: Path):
    config = load_phase5c_config("configs/phase5c_seed_stability.yaml")
    redirected = replace(
        config,
        outputs={
            "run_directory": str(tmp_path / "runs"),
            "consolidated_runs": str(tmp_path / "runs.csv"),
            "checkpoint_statistics": str(tmp_path / "stability.csv"),
            "secondary_statistics": str(tmp_path / "secondary.csv"),
            "decision": str(tmp_path / "decision.json"),
            "report": str(tmp_path / "report.md"),
        },
    )
    result = run_phase5c(Path.cwd(), redirected, run_one=_stable_run)
    assert result.decision.final_seed_count == 30
    assert (tmp_path / "decision.json").is_file()
    decision = json.loads((tmp_path / "decision.json").read_text(encoding="utf-8"))
    assert decision["final_seed_count"] == 30
    assert decision["total_simulator_runs"] == 90
    assert "Phase 5C" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_cli_entrypoint_runs_only_after_all_helpers_are_defined():
    source = Path("src/sme_sim/simulation/phase5c_runner.py").read_text(encoding="utf-8")
    assert source.rfind('if __name__ == "__main__"') > source.rfind("\ndef ")

