from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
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


def test_final_report_distinguishes_certification_from_phase5_research() -> None:
    from sme_sim.simulation.verification_runner import (
        Phase4DReportEvidence,
        render_phase4d_report,
    )

    performance = pd.DataFrame([
        {
            "request_id": f"measured-10000-{seed}",
            "status": "COMPLETE",
            "agent_count": 10000,
            "seed": seed,
            "end_to_end_nanoseconds": int(seconds * 1e9),
            "engine_nanoseconds": int((seconds - 1) * 1e9),
            "peak_working_set_bytes": 200_000_000,
            "tracemalloc_peak_bytes": 34_000_000,
            "processed_events": 120_000,
            "opportunities": 119_000,
            "purchases": 1_100,
            "realized_deliveries": 1_000,
            "pending_deliveries": 100,
            "maximum_queue_size": 10_100,
            "events_per_second": 450.0,
            "trace_mode": "NONE",
        }
        for seed, seconds in zip(range(44001, 44006), (270, 275, 280, 285, 290))
    ])
    evidence = Phase4DReportEvidence(
        certification_status="PASS_WITH_PERFORMANCE_LIMITATION",
        performance_status="FULL_COHORT_LIMITATION",
        gates=tuple(
            {"gate": f"G{number}", "status": "PASS", "detail": "synthetic"}
            for number in range(1, 6)
        ),
        performance=performance,
        trace_cost=pd.DataFrame([
            {"trace_level": "NONE", "behavioural_digest": "a", "retained_trace_records": 0, "retained_trace_bytes": 0},
            {"trace_level": "FULL", "behavioural_digest": "a", "retained_trace_records": 10, "retained_trace_bytes": 1000},
        ]),
        full_cohort=pd.DataFrame([{
            "status": "SKIPPED_FOR_SAFETY",
            "diagnostic": "projected wall-clock exceeds 900s ceiling",
        }]),
        protected_hashes_equal=True,
        limitations=("full cohort skipped for safety",),
        commit_hash="a" * 40,
        config_sha256="b" * 64,
        microtrace=pd.DataFrame([{"case_id": "MT_A", "passed": True}]),
        invariants=pd.DataFrame([{"name": "closed_population", "passed": True}]),
        replay=pd.DataFrame([
            {"check": name, "passed": True}
            for name in (
                "same_process_replay", "fresh_process_hashseed", "rng_domain_isolation",
                "crn_inert_price", "trace_invariance",
            )
        ]),
        stress=pd.DataFrame([{"case_id": "HORIZON_BOUNDARIES", "passed": True}]),
        mechanisms=pd.DataFrame([
            {"category": "scheduling_parity", "identifier": "shifted_c7_m30", "passed": True},
            {"category": "delivery_uncertainty", "identifier": "central_refit", "passed": True},
        ]),
    )

    report = render_phase4d_report(evidence)

    assert "PASS_WITH_PERFORMANCE_LIMITATION" in report
    assert "Average" not in report
    assert "PROJECTED sequential 30-seed runtime" in report
    assert "not an observed 30-seed batch" in report
    assert "Engine verification is not independent behavioural validation" in report
    assert "No Phase 5 research scenario matrix was executed" in report
    assert "Phase 5 population remains deferred" in report
    assert "preferred opportunity regime" not in report.lower()
    for heading in (
        "Microtrace certification", "Invariant and reconciliation certification",
        "Replay, RNG, CRN, and trace certification", "Failure injection and stress",
        "Cross-phase parity, binding, and uncertainty", "Scaling evidence",
    ):
        assert heading in report
    assert "Empirical seconds per processed event" in report
    assert "Benchmark execution commit" in report
    assert "Trace runtime ratio vs NONE" in report


def test_replay_evidence_requires_all_certification_checks() -> None:
    from sme_sim.simulation.verification_runner import replay_suite_passed

    fresh_detail = json.dumps({
        "regimes": ["periodic_c7_i30", "shifted_c7_m30"],
        "seeds": [44002, 44003], "trace_levels": ["NONE", "FULL"],
        "case_count": 8, "process_run_count": 16,
    })
    rng_detail = json.dumps({
        "domains": [
            "opportunity_wait", "purchase_bernoulli", "delivery_reference",
            "delivery_resample_attempt",
        ],
        "record_fields": [
            "domain", "agent", "sequence", "subdraw", "pairing_identity", "value",
        ],
        "isolation_cases": 4, "compared_other_domain_records": 36,
    })
    rows = pd.DataFrame([
        {"check": name, "passed": True, "detail": (
            fresh_detail if name == "fresh_process_hashseed"
            else rng_detail if name == "rng_domain_isolation" else "ok"
        )}
        for name in (
            "same_process_replay", "fresh_process_hashseed", "rng_domain_isolation",
            "crn_inert_price", "trace_invariance",
        )
    ])
    assert replay_suite_passed(rows)
    assert not replay_suite_passed(rows.iloc[:-1])


def test_final_certification_payload_includes_g6_and_preserves_scaling_count() -> None:
    from sme_sim.simulation.verification_runner import build_final_certification_payload

    prior = {
        "gates": [
            {"gate": f"G{number}", "status": "PASS", "detail": "ok"}
            for number in range(1, 6)
        ],
        "protected_before": {"a": "x"},
        "protected_after": {"a": "x"},
        "limitations": ["full cohort skipped"],
    }
    performance = pd.DataFrame([
        {
            "status": "COMPLETE",
            "agent_count": 10000,
            "end_to_end_nanoseconds": int(seconds * 1e9),
            "peak_working_set_bytes": 200_000_000,
        }
        for seconds in (270, 275, 280, 285, 290)
    ])
    payload = build_final_certification_payload(
        prior=prior,
        performance=performance,
        full_cohort_status="SKIPPED_FOR_SAFETY",
        commit_hash="a" * 40,
        config_sha256="b" * 64,
        runtime_target_seconds=60.0,
        memory_target_bytes=2 * 1024**3,
    )

    assert len(payload["gates"]) == 6
    assert payload["gates"][-1]["gate"] == "G6_PERFORMANCE_STATUS"
    assert payload["measurement_count"] == 5
    assert payload["primary_10000"]["projection_evidence_type"] == "PROJECTED"
    assert payload["primary_10000"]["projected_sequential_30_seed_seconds"] == 8400.0

