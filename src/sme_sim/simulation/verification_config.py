"""Strict, research-approved protocol for Phase 4D engine certification."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path
from typing import Mapping

from sme_sim.config import load_yaml_config
from sme_sim.simulation.engine_config import ProtectedArtifactSpec, TraceLevel


class Phase4DVerificationConfigError(ValueError):
    """Raised when the frozen Phase 4D protocol is incomplete or altered."""


class CertificationStatus(str, Enum):
    PASS = "PASS"
    PASS_WITH_PERFORMANCE_LIMITATION = "PASS_WITH_PERFORMANCE_LIMITATION"
    FAIL = "FAIL"


class PerformanceStatus(str, Enum):
    TARGET_MET = "TARGET_MET"
    TARGET_NOT_MET = "TARGET_NOT_MET"
    FULL_COHORT_LIMITATION = "FULL_COHORT_LIMITATION"
    NOT_MEASURED = "NOT_MEASURED"


class CertificationGate(str, Enum):
    G1_MANUAL_SEMANTIC_CORRECTNESS = "G1_MANUAL_SEMANTIC_CORRECTNESS"
    G2_INVARIANTS_RECONCILIATION = "G2_INVARIANTS_RECONCILIATION"
    G3_DETERMINISTIC_REPRODUCIBILITY = "G3_DETERMINISTIC_REPRODUCIBILITY"
    G4_CROSS_PHASE_PARITY = "G4_CROSS_PHASE_PARITY"
    G5_INTEGRITY = "G5_INTEGRITY"
    G6_PERFORMANCE_STATUS = "G6_PERFORMANCE_STATUS"


@dataclass(frozen=True)
class BenchmarkProtocol:
    namespace: str
    identity_separator_hex: str
    seeds: tuple[int, ...]
    sizes: tuple[int, ...]
    primary_size: int
    small_instrument_warmups: int
    primary_warmups: int
    primary_measured_repetitions: int
    size_25000_repetitions: int
    full_cohort_repetitions: int


@dataclass(frozen=True)
class PerformanceTarget:
    agents: int
    reporting_periods: int
    seeds_per_run: int
    runtime_seconds: float
    peak_working_set_bytes: int
    projected_sequential_seed_count: int


@dataclass(frozen=True)
class FullCohortProtocol:
    agents: int
    seed: int
    opportunity_registry_id: str
    wall_clock_ceiling_seconds: float
    working_set_ceiling_bytes: int
    trace_level: TraceLevel


@dataclass(frozen=True)
class TracePolicy:
    performance_level: TraceLevel
    certification_level: TraceLevel
    full_level: TraceLevel
    maximum_full_agents: int
    maximum_full_events: int


@dataclass(frozen=True)
class ReferenceConditions:
    theta_price: float
    price_adjustment: float
    delivery_sensitivity_provenance: str
    delivery_shift_days: float
    horizon_days: int


@dataclass(frozen=True)
class Phase4DVerificationConfig:
    schema_version: int
    benchmark: BenchmarkProtocol
    performance_target: PerformanceTarget
    full_cohort: FullCohortProtocol
    trace: TracePolicy
    reference_conditions: ReferenceConditions
    certification_gates: tuple[CertificationGate, ...]
    protected_inputs: Mapping[str, ProtectedArtifactSpec]
    outputs: Mapping[str, str]

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> "Phase4DVerificationConfig":
        _exact(
            raw,
            {
                "schema_version", "benchmark", "performance_target", "full_cohort",
                "trace", "reference_conditions", "certification_gates",
                "protected_inputs", "outputs",
            },
            "engine verification config",
        )
        benchmark_raw = _mapping(raw["benchmark"], "benchmark")
        _exact(
            benchmark_raw,
            {
                "namespace", "identity_separator_hex", "seeds", "sizes", "primary_size",
                "small_instrument_warmups", "primary_warmups",
                "primary_measured_repetitions", "size_25000_repetitions",
                "full_cohort_repetitions",
            },
            "benchmark",
        )
        benchmark = BenchmarkProtocol(
            _string(benchmark_raw["namespace"], "benchmark.namespace"),
            _string(benchmark_raw["identity_separator_hex"], "benchmark.identity_separator_hex"),
            _integer_tuple(benchmark_raw["seeds"], "benchmark.seeds"),
            _integer_tuple(benchmark_raw["sizes"], "benchmark.sizes"),
            _integer(benchmark_raw["primary_size"], "benchmark.primary_size"),
            _integer(benchmark_raw["small_instrument_warmups"], "benchmark.small_instrument_warmups"),
            _integer(benchmark_raw["primary_warmups"], "benchmark.primary_warmups"),
            _integer(benchmark_raw["primary_measured_repetitions"], "benchmark.primary_measured_repetitions"),
            _integer(benchmark_raw["size_25000_repetitions"], "benchmark.size_25000_repetitions"),
            _integer(benchmark_raw["full_cohort_repetitions"], "benchmark.full_cohort_repetitions"),
        )
        target_raw = _mapping(raw["performance_target"], "performance_target")
        _exact(target_raw, {"agents", "reporting_periods", "seeds_per_run", "runtime_seconds", "peak_working_set_bytes", "projected_sequential_seed_count"}, "performance_target")
        target = PerformanceTarget(
            _integer(target_raw["agents"], "performance_target.agents"),
            _integer(target_raw["reporting_periods"], "performance_target.reporting_periods"),
            _integer(target_raw["seeds_per_run"], "performance_target.seeds_per_run"),
            _number(target_raw["runtime_seconds"], "performance_target.runtime_seconds"),
            _integer(target_raw["peak_working_set_bytes"], "performance_target.peak_working_set_bytes"),
            _integer(target_raw["projected_sequential_seed_count"], "performance_target.projected_sequential_seed_count"),
        )
        full_raw = _mapping(raw["full_cohort"], "full_cohort")
        _exact(full_raw, {"agents", "seed", "opportunity_registry_id", "wall_clock_ceiling_seconds", "working_set_ceiling_bytes", "trace_level"}, "full_cohort")
        full = FullCohortProtocol(
            _integer(full_raw["agents"], "full_cohort.agents"),
            _integer(full_raw["seed"], "full_cohort.seed"),
            _string(full_raw["opportunity_registry_id"], "full_cohort.opportunity_registry_id"),
            _number(full_raw["wall_clock_ceiling_seconds"], "full_cohort.wall_clock_ceiling_seconds"),
            _integer(full_raw["working_set_ceiling_bytes"], "full_cohort.working_set_ceiling_bytes"),
            _trace_level(full_raw["trace_level"], "full_cohort.trace_level"),
        )
        trace_raw = _mapping(raw["trace"], "trace")
        _exact(trace_raw, {"performance_level", "certification_level", "full_level", "maximum_full_agents", "maximum_full_events"}, "trace")
        trace = TracePolicy(
            _trace_level(trace_raw["performance_level"], "trace.performance_level"),
            _trace_level(trace_raw["certification_level"], "trace.certification_level"),
            _trace_level(trace_raw["full_level"], "trace.full_level"),
            _integer(trace_raw["maximum_full_agents"], "trace.maximum_full_agents"),
            _integer(trace_raw["maximum_full_events"], "trace.maximum_full_events"),
        )
        reference_raw = _mapping(raw["reference_conditions"], "reference_conditions")
        _exact(reference_raw, {"theta_price", "price_adjustment", "delivery_sensitivity_provenance", "delivery_shift_days", "horizon_days"}, "reference_conditions")
        reference = ReferenceConditions(
            _number(reference_raw["theta_price"], "reference_conditions.theta_price"),
            _number(reference_raw["price_adjustment"], "reference_conditions.price_adjustment"),
            _string(reference_raw["delivery_sensitivity_provenance"], "reference_conditions.delivery_sensitivity_provenance"),
            _number(reference_raw["delivery_shift_days"], "reference_conditions.delivery_shift_days"),
            _integer(reference_raw["horizon_days"], "reference_conditions.horizon_days"),
        )
        gates = _gates(raw["certification_gates"])
        protected = _protected(raw["protected_inputs"])
        outputs_raw = _mapping(raw["outputs"], "outputs")
        outputs = {str(name): _string(value, f"outputs.{name}") for name, value in outputs_raw.items()}
        result = cls(
            _integer(raw["schema_version"], "schema_version"), benchmark, target, full,
            trace, reference, gates, protected, outputs,
        )
        _validate(result)
        return result


def load_phase4d_verification_config(path: str | Path) -> Phase4DVerificationConfig:
    return Phase4DVerificationConfig.from_mapping(load_yaml_config(path))


def validate_trace_request(
    config: Phase4DVerificationConfig,
    *,
    level: TraceLevel,
    agents: int,
    retained_events: int | None,
) -> None:
    if level is not TraceLevel.FULL:
        return
    if agents > config.trace.maximum_full_agents:
        raise Phase4DVerificationConfigError("FULL trace agent limit exceeded")
    if retained_events is None or retained_events > config.trace.maximum_full_events:
        raise Phase4DVerificationConfigError("FULL trace event limit exceeded")


def phase4d_protected_paths(
    config: Phase4DVerificationConfig, repository_root: Path
) -> tuple[Path, ...]:
    root = repository_root.resolve()
    return tuple(
        (Path(spec.path) if Path(spec.path).is_absolute() else root / spec.path).resolve()
        for spec in config.protected_inputs.values()
    )


def _validate(config: Phase4DVerificationConfig) -> None:
    if config.schema_version != 1:
        raise Phase4DVerificationConfigError("schema_version must equal 1")
    expected_benchmark = BenchmarkProtocol(
        "phase4d-benchmark-v1", "00", (44001, 44002, 44003, 44004, 44005),
        (256, 1000, 5000, 10000, 25000, 52230), 10000, 1, 1, 5, 3, 1,
    )
    if config.benchmark != expected_benchmark:
        if config.benchmark.seeds != expected_benchmark.seeds:
            raise Phase4DVerificationConfigError("benchmark seeds are frozen")
        if config.benchmark.sizes != expected_benchmark.sizes:
            raise Phase4DVerificationConfigError("benchmark sizes are frozen")
        raise Phase4DVerificationConfigError("benchmark protocol is frozen")
    if config.performance_target != PerformanceTarget(10000, 52, 1, 60.0, 2 * 1024**3, 30):
        raise Phase4DVerificationConfigError("performance target is frozen")
    if config.full_cohort != FullCohortProtocol(52230, 44005, "shifted_c7_m30", 900.0, 4 * 1024**3, TraceLevel.NONE):
        raise Phase4DVerificationConfigError("full cohort reference conditions are frozen")
    if config.trace != TracePolicy(TraceLevel.NONE, TraceLevel.SUMMARY, TraceLevel.FULL, 256, 50000):
        raise Phase4DVerificationConfigError("trace policy is frozen")
    if config.reference_conditions != ReferenceConditions(0.0, 0.0, "central_refit", 0.0, 364):
        raise Phase4DVerificationConfigError("reference conditions are frozen")
    if config.certification_gates != tuple(CertificationGate):
        raise Phase4DVerificationConfigError("certification gates are frozen")
    expected_outputs = {
        "microtrace_results", "invariant_audit", "replay_audit", "stress_results", "mechanism_audit",
        "performance", "memory", "trace_cost", "full_cohort", "certification", "report",
    }
    if set(config.outputs) != expected_outputs:
        raise Phase4DVerificationConfigError("output schema is frozen")
    protected = {Path(spec.path).resolve() for spec in config.protected_inputs.values()}
    outputs = [Path(path).resolve() for path in config.outputs.values()]
    if len(set(outputs)) != len(outputs):
        raise Phase4DVerificationConfigError("output paths must be unique")
    if protected.intersection(outputs):
        raise Phase4DVerificationConfigError("output aliases protected input")


def _protected(value: object) -> Mapping[str, ProtectedArtifactSpec]:
    raw = _mapping(value, "protected_inputs")
    result: dict[str, ProtectedArtifactSpec] = {}
    for name, item in raw.items():
        spec = _mapping(item, f"protected_inputs.{name}")
        _exact(spec, {"path", "sha256"}, f"protected_inputs.{name}")
        digest = _string(spec["sha256"], f"protected_inputs.{name}.sha256").lower()
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise Phase4DVerificationConfigError(f"protected_inputs.{name}.sha256 must be SHA-256")
        result[str(name)] = ProtectedArtifactSpec(str(name), _string(spec["path"], f"protected_inputs.{name}.path"), digest)
    return result


def _gates(value: object) -> tuple[CertificationGate, ...]:
    if not isinstance(value, list):
        raise Phase4DVerificationConfigError("certification_gates must be a list")
    try:
        return tuple(CertificationGate(_string(item, "certification_gates")) for item in value)
    except ValueError as exc:
        raise Phase4DVerificationConfigError("certification_gates contain an unknown gate") from exc


def _exact(raw: Mapping[str, object], expected: set[str], context: str) -> None:
    actual = set(raw)
    if actual != expected:
        raise Phase4DVerificationConfigError(
            f"{context} keys differ; missing={sorted(expected-actual)}, unknown={sorted(actual-expected)}"
        )


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise Phase4DVerificationConfigError(f"{name} must be a mapping")
    return value


def _string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise Phase4DVerificationConfigError(f"{name} must be a non-empty string")
    return value


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise Phase4DVerificationConfigError(f"{name} must be a non-negative integer")
    return value


def _integer_tuple(value: object, name: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise Phase4DVerificationConfigError(f"{name} must be a non-empty list")
    return tuple(_integer(item, name) for item in value)


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise Phase4DVerificationConfigError(f"{name} must be finite")
    return float(value)


def _trace_level(value: object, name: str) -> TraceLevel:
    try:
        return TraceLevel(_string(value, name))
    except ValueError as exc:
        raise Phase4DVerificationConfigError(f"{name} is not an approved trace level") from exc
