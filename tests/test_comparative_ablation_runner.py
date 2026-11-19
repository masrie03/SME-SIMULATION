from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import pytest

from sme_sim.simulation.comparative_evaluation import (
    ComparativeEvaluationConfigError,
    ExpectedAblationExecution,
    ablation_execution_identity,
    load_comparative_evaluation_config,
    run_ablation_campaign,
    validate_ablation_payload,
)
from sme_sim.simulation.phase5c_runner import load_phase5c_config, prepare_phase5c_execution


ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_comparative_evaluation_config(ROOT / "configs/comparative_evaluation.yaml")


def _expected() -> ExpectedAblationExecution:
    return ExpectedAblationExecution(
        scenario_id="P0_D0",
        seed=51001,
        population_hash=CONFIG.population_hash,
        horizon_days=364,
        opportunity_regime_id="shifted_c7_m30",
        alpha_binding_id=CONFIG.alpha_binding_id,
        theta_price_id="central",
        theta_price_value=-2.5,
        delivery_sensitivity_id="central_refit",
        production_trajectory_identity="a" * 64,
        pairing_identity="b" * 64,
        evaluation_execution_identity=ablation_execution_identity(
            production_trajectory_identity="a" * 64,
            comparator_id="delivery_state_ablation",
            scenario_id="P0_D0",
            seed=51001,
        ),
    )


def _payload(expected: ExpectedAblationExecution) -> dict[str, object]:
    row = {
        **expected.as_dict(),
        "representation": "delivery_state_ablation",
        "delivery_state_update_policy": "SUPPRESS_BEHAVIOURAL_EXPERIENCE_ONLY",
        "retention_rate_52w": 0.02,
        "retained_customer_count": 200,
        "total_repeat_purchases": 202,
        "purchases_per_customer": 0.0202,
        "opportunity_conversion_rate": 0.001,
        "opportunity_conversion_applicable": True,
        "opportunities_per_customer": 12.0,
        "realised_delivery_count": 200,
        "pending_delivery_count_at_end": 2,
        "runtime_seconds": 1.0,
        "peak_working_set_bytes": 123,
        "completion_status": "COMPLETE",
    }
    digest = sha256(json.dumps(row, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"row": row, "payload_integrity_sha256": digest}


def test_ablation_identity_is_deterministic_and_comparator_specific() -> None:
    expected = _expected()
    assert expected.evaluation_execution_identity == ablation_execution_identity(
        production_trajectory_identity="a" * 64,
        comparator_id="delivery_state_ablation",
        scenario_id="P0_D0",
        seed=51001,
    )
    assert expected.evaluation_execution_identity != ablation_execution_identity(
        production_trajectory_identity="a" * 64,
        comparator_id="other",
        scenario_id="P0_D0",
        seed=51001,
    )


def test_payload_validation_rejects_partial_mismatched_or_corrupt_results() -> None:
    expected = _expected()
    validate_ablation_payload(_payload(expected), expected)

    partial = _payload(expected)
    del partial["row"]["retention_rate_52w"]
    with pytest.raises(ComparativeEvaluationConfigError, match="partial"):
        validate_ablation_payload(partial, expected)

    mismatch = _payload(expected)
    mismatch["row"]["seed"] = 51002
    with pytest.raises(ComparativeEvaluationConfigError, match="mismatch|integrity"):
        validate_ablation_payload(mismatch, expected)

    corrupt = _payload(expected)
    corrupt["payload_integrity_sha256"] = "0" * 64
    with pytest.raises(ComparativeEvaluationConfigError, match="integrity"):
        validate_ablation_payload(corrupt, expected)

    wrong_pairing = _payload(expected)
    wrong_pairing["row"]["pairing_identity"] = "c" * 64
    wrong_pairing["payload_integrity_sha256"] = sha256(
        json.dumps(
            wrong_pairing["row"], sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()
    with pytest.raises(ComparativeEvaluationConfigError, match="pairing_identity"):
        validate_ablation_payload(wrong_pairing, expected)


def test_real_execution_context_preserves_approved_bindings() -> None:
    phase5c = load_phase5c_config(ROOT / "configs/phase5c_seed_stability.yaml")
    context = prepare_phase5c_execution(ROOT, phase5c)
    assert context.validated.provenance.population_hash == CONFIG.population_hash
    assert context.handoff.opportunity_regime.member_id == CONFIG.opportunity_regime_id
    assert context.handoff.opportunity_regime.regime_id == CONFIG.alpha_binding_id
    assert context.approved_price.registry_id == CONFIG.theta_price_id
    assert context.approved_price.theta_price == CONFIG.theta_price_value
    assert context.handoff.delivery_sensitivity.provenance == CONFIG.delivery_sensitivity_id


def test_campaign_executes_150_once_then_resumes_atomically(tmp_path: Path) -> None:
    outputs = replace(CONFIG.outputs, run_directory=str(tmp_path / "runs"))
    config = replace(CONFIG, outputs=outputs)
    calls: list[tuple[str, int]] = []

    def execute_one(_context, scenario, seed, _config):
        calls.append((scenario.scenario_id, seed))
        production = sha256(f"{scenario.scenario_id}:{seed}".encode()).hexdigest()
        expected = ExpectedAblationExecution.from_config(
            config, scenario, seed, production, "b" * 64
        )
        return _payload(expected)

    first = run_ablation_campaign(tmp_path, config, context=None, execute_one=execute_one)
    assert len(first.rows) == 150
    assert first.new_run_count == 150
    assert first.resumed_run_count == 0
    assert len(calls) == 150
    second = run_ablation_campaign(tmp_path, config, context=None, execute_one=execute_one)
    assert len(second.rows) == 150
    assert second.new_run_count == 0
    assert second.resumed_run_count == 150
    assert len(calls) == 150
    assert not list((tmp_path / "runs").glob("*.tmp"))


def test_campaign_replaces_incompatible_completed_payload(tmp_path: Path) -> None:
    outputs = replace(CONFIG.outputs, run_directory=str(tmp_path / "runs"))
    config = replace(CONFIG, outputs=outputs)
    run_dir = tmp_path / "runs"
    run_dir.mkdir(parents=True)
    path = run_dir / "P0_D0__51001.json"
    path.write_text('{"row":{"completion_status":"PARTIAL"}}', encoding="utf-8")
    calls = 0

    def execute_one(_context, scenario, seed, _config):
        nonlocal calls
        calls += 1
        production = sha256(f"{scenario.scenario_id}:{seed}".encode()).hexdigest()
        return _payload(
            ExpectedAblationExecution.from_config(
                config, scenario, seed, production, "b" * 64
            )
        )

    result = run_ablation_campaign(tmp_path, config, context=None, execute_one=execute_one)
    assert result.new_run_count == 150
    assert calls == 150
    assert json.loads(path.read_text(encoding="utf-8"))["row"]["completion_status"] == "COMPLETE"
