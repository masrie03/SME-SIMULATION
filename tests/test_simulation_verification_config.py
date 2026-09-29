from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from sme_sim.simulation.engine_config import TraceLevel
from sme_sim.simulation.verification_config import (
    CertificationGate,
    Phase4DVerificationConfig,
    Phase4DVerificationConfigError,
    load_phase4d_verification_config,
    phase4d_protected_paths,
    validate_trace_request,
)


CONFIG_PATH = Path("configs/simulation_verification.yaml")


def _raw_config() -> dict[str, object]:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def test_committed_phase4d_protocol_matches_frozen_researcher_decisions() -> None:
    config = load_phase4d_verification_config(CONFIG_PATH)

    assert config.schema_version == 1
    assert config.benchmark.namespace == "phase4d-benchmark-v1"
    assert config.benchmark.identity_separator_hex == "00"
    assert config.benchmark.seeds == (44001, 44002, 44003, 44004, 44005)
    assert config.benchmark.sizes == (256, 1000, 5000, 10000, 25000, 52230)
    assert config.benchmark.primary_size == 10000
    assert config.benchmark.primary_measured_repetitions == 5
    assert config.performance_target.reporting_periods == 52
    assert config.performance_target.seeds_per_run == 1
    assert config.performance_target.runtime_seconds == 60.0
    assert config.performance_target.peak_working_set_bytes == 2 * 1024**3
    assert config.performance_target.projected_sequential_seed_count == 30
    assert config.full_cohort.agents == 52230
    assert config.full_cohort.seed == 44005
    assert config.full_cohort.wall_clock_ceiling_seconds == 900.0
    assert config.full_cohort.working_set_ceiling_bytes == 4 * 1024**3
    assert config.full_cohort.opportunity_registry_id == "shifted_c7_m30"
    assert config.trace.performance_level is TraceLevel.NONE
    assert config.trace.certification_level is TraceLevel.SUMMARY
    assert config.trace.full_level is TraceLevel.FULL
    assert config.trace.maximum_full_agents == 256
    assert config.trace.maximum_full_events == 50000
    assert config.reference_conditions.theta_price == 0.0
    assert config.reference_conditions.delivery_shift_days == 0.0
    assert config.reference_conditions.delivery_sensitivity_provenance == "central_refit"
    assert config.certification_gates == tuple(CertificationGate)
    assert set(config.outputs) == {
        "microtrace_results",
        "invariant_audit",
        "replay_audit",
        "stress_results",
        "mechanism_audit",
        "performance",
        "memory",
        "trace_cost",
        "full_cohort",
        "certification",
        "report",
    }


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda raw: raw.update(extra="forbidden"), "engine verification config keys differ"),
        (lambda raw: raw["benchmark"].update(seeds=[44001]), "benchmark seeds are frozen"),
        (lambda raw: raw["benchmark"].update(sizes=[256, 1000, 52230]), "benchmark sizes are frozen"),
        (
            lambda raw: raw["performance_target"].update(runtime_seconds=61),
            "performance target is frozen",
        ),
        (
            lambda raw: raw["full_cohort"].update(opportunity_registry_id="periodic_c7_i30"),
            "full cohort reference conditions are frozen",
        ),
        (
            lambda raw: raw["reference_conditions"].update(theta_price=0.1),
            "reference conditions are frozen",
        ),
    ],
)
def test_unknown_or_changed_protocol_value_is_rejected(mutation, message: str) -> None:
    raw = deepcopy(_raw_config())
    mutation(raw)

    with pytest.raises(Phase4DVerificationConfigError, match=message):
        Phase4DVerificationConfig.from_mapping(raw)


def test_full_trace_bounds_are_both_enforced() -> None:
    config = load_phase4d_verification_config(CONFIG_PATH)

    validate_trace_request(
        config,
        level=TraceLevel.FULL,
        agents=256,
        retained_events=50000,
    )
    with pytest.raises(Phase4DVerificationConfigError, match="FULL trace agent limit"):
        validate_trace_request(
            config,
            level=TraceLevel.FULL,
            agents=257,
            retained_events=1,
        )
    with pytest.raises(Phase4DVerificationConfigError, match="FULL trace event limit"):
        validate_trace_request(
            config,
            level=TraceLevel.FULL,
            agents=1,
            retained_events=50001,
        )


def test_outputs_cannot_alias_protected_inputs() -> None:
    raw = deepcopy(_raw_config())
    raw["outputs"]["report"] = raw["protected_inputs"]["phase4c_engine_config"]["path"]

    with pytest.raises(Phase4DVerificationConfigError, match="aliases protected input"):
        Phase4DVerificationConfig.from_mapping(raw)


def test_protected_paths_resolve_under_repository_root() -> None:
    config = load_phase4d_verification_config(CONFIG_PATH)
    root = Path.cwd().resolve()

    paths = phase4d_protected_paths(config, root)

    assert len(paths) == len(config.protected_inputs)
    assert all(path.is_absolute() for path in paths)
    assert root / "configs/simulation_engine.yaml" in paths
