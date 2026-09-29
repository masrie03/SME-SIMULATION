from __future__ import annotations

from pathlib import Path

import pytest


def _gates(passed: bool = True):
    from sme_sim.simulation.verification_config import CertificationGate
    from sme_sim.simulation.verification_runner import CertificationGateRecord

    return tuple(
        CertificationGateRecord(gate, "PASS" if passed else "FAIL", "synthetic")
        for gate in tuple(CertificationGate)[:5]
    )


def test_certification_mapping_separates_correctness_from_performance() -> None:
    from sme_sim.simulation.verification_config import (
        CertificationStatus,
        PerformanceStatus,
    )
    from sme_sim.simulation.verification_runner import decide_certification

    assert decide_certification(_gates(False), PerformanceStatus.TARGET_MET) is CertificationStatus.FAIL
    assert decide_certification(_gates(True), PerformanceStatus.TARGET_MET) is CertificationStatus.PASS
    assert decide_certification(_gates(True), PerformanceStatus.TARGET_NOT_MET) is CertificationStatus.PASS_WITH_PERFORMANCE_LIMITATION
    assert decide_certification(_gates(True), PerformanceStatus.FULL_COHORT_LIMITATION) is CertificationStatus.PASS_WITH_PERFORMANCE_LIMITATION


def test_benchmark_refuses_to_start_until_gates_one_through_five_pass() -> None:
    from sme_sim.simulation.verification_runner import VerificationCampaignError, require_correctness_gates

    require_correctness_gates(_gates(True))
    with pytest.raises(VerificationCampaignError, match="G1-G5"):
        require_correctness_gates(_gates(False))


def test_full_cohort_safety_projection_skips_when_runtime_ceiling_is_exceeded() -> None:
    from sme_sim.simulation.verification_config import load_phase4d_verification_config
    from sme_sim.simulation.verification_runner import assess_full_cohort_safety

    config = load_phase4d_verification_config("configs/simulation_verification.yaml")
    safe, diagnostic = assess_full_cohort_safety(
        source_agent_count=25_000,
        source_median_seconds=702.45,
        source_peak_working_set_bytes=244_232_192,
        config=config,
    )

    assert safe is False
    assert "projected" in diagnostic.lower()
    assert "900" in diagnostic
    assert "52230" in diagnostic


def test_gate_schema_has_no_selection_or_phase5_population_fields() -> None:
    from dataclasses import fields

    from sme_sim.simulation.verification_runner import CertificationGateRecord, Phase4DCampaignResult

    names = {field.name.lower() for cls in (CertificationGateRecord, Phase4DCampaignResult) for field in fields(cls)}
    prohibited = {"winner", "rank", "score", "recommended_regime", "phase5_population", "selected"}
    assert not names & prohibited


def test_protected_hash_verification_is_exact_and_detects_mutation(tmp_path: Path) -> None:
    from dataclasses import replace
    from hashlib import sha256

    from sme_sim.simulation.engine_config import ProtectedArtifactSpec
    from sme_sim.simulation.verification_config import load_phase4d_verification_config
    from sme_sim.simulation.verification_runner import VerificationCampaignError, verify_protected_inputs

    artifact = tmp_path / "artifact.txt"
    artifact.write_text("evidence", encoding="utf-8")
    config = load_phase4d_verification_config("configs/simulation_verification.yaml")
    synthetic = replace(config, protected_inputs={
        "artifact": ProtectedArtifactSpec("artifact", str(artifact), sha256(artifact.read_bytes()).hexdigest())
    })
    before = verify_protected_inputs(synthetic, Path.cwd())
    assert before["artifact"] == sha256(b"evidence").hexdigest()
    artifact.write_text("mutated", encoding="utf-8")
    with pytest.raises(VerificationCampaignError, match="hash mismatch"):
        verify_protected_inputs(synthetic, Path.cwd())


def test_output_aliasing_is_rejected_before_campaign_write(tmp_path: Path) -> None:
    from dataclasses import replace
    from hashlib import sha256

    from sme_sim.simulation.engine_config import ProtectedArtifactSpec
    from sme_sim.simulation.verification_config import load_phase4d_verification_config
    from sme_sim.simulation.verification_runner import VerificationCampaignError, validate_campaign_outputs

    protected = tmp_path / "protected.txt"; protected.write_text("x", encoding="utf-8")
    config = load_phase4d_verification_config("configs/simulation_verification.yaml")
    bad = replace(
        config,
        protected_inputs={"artifact": ProtectedArtifactSpec("artifact", str(protected), sha256(b"x").hexdigest())},
        outputs={**config.outputs, "performance": str(protected)},
    )
    with pytest.raises(VerificationCampaignError, match="aliases protected"):
        validate_campaign_outputs(bad, Path.cwd())

