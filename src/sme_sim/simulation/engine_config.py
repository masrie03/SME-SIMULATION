"""Strict, fitted-value-free configuration for the Phase 4C engine."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path
from typing import Mapping

from sme_sim.config import load_yaml_config


class SimulationEngineConfigError(ValueError):
    """Raised when the Phase 4C production contract is changed or incomplete."""


class TraceLevel(str, Enum):
    NONE = "NONE"
    SUMMARY = "SUMMARY"
    DEBUG_SAMPLE = "DEBUG_SAMPLE"
    FULL = "FULL"


@dataclass(frozen=True)
class ClockConfig:
    horizon_days: int
    reporting_interval_days: int
    periods: int
    endpoint: str


@dataclass(frozen=True)
class TraceConfig:
    default_level: TraceLevel
    full_trace_max_records: int


@dataclass(frozen=True)
class ProtectedArtifactSpec:
    name: str
    path: str
    sha256: str


@dataclass(frozen=True)
class PriceSensitivitySpec:
    registry_id: str
    theta_price: float
    provenance: str


APPROVED_REGISTRY_IDS = (
    "shifted_c7_m30",
    "shifted_c14_m60",
    "periodic_c7_i30",
    "periodic_c14_i60",
)


@dataclass(frozen=True)
class SimulationEngineConfig:
    schema_version: int
    clock: ClockConfig
    queue_architecture: str
    production_event_types: tuple[str, ...]
    approved_opportunity_registry_ids: tuple[str, ...]
    price_sensitivity: PriceSensitivitySpec
    trace: TraceConfig
    protected_inputs: Mapping[str, ProtectedArtifactSpec]
    outputs: Mapping[str, str]

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> "SimulationEngineConfig":
        _exact(raw, {"schema_version", "clock", "queue", "approved_opportunity_registry_ids", "price_sensitivity", "trace", "protected_inputs", "outputs"}, "engine config")
        clock_raw = _mapping(raw["clock"], "clock")
        _exact(clock_raw, {"horizon_days", "reporting_interval_days", "periods", "endpoint"}, "clock")
        clock = ClockConfig(
            horizon_days=_integer(clock_raw["horizon_days"], "clock.horizon_days"),
            reporting_interval_days=_integer(clock_raw["reporting_interval_days"], "clock.reporting_interval_days"),
            periods=_integer(clock_raw["periods"], "clock.periods"),
            endpoint=_string(clock_raw["endpoint"], "clock.endpoint"),
        )
        queue = _mapping(raw["queue"], "queue")
        _exact(queue, {"architecture", "production_event_types"}, "queue")
        events = _string_tuple(queue["production_event_types"], "queue.production_event_types")
        registry = _string_tuple(raw["approved_opportunity_registry_ids"], "approved_opportunity_registry_ids")
        price_raw = _mapping(raw["price_sensitivity"], "price_sensitivity")
        _exact(price_raw, {"registry_id", "theta_price", "provenance"}, "price_sensitivity")
        theta = _number(price_raw["theta_price"], "price_sensitivity.theta_price")
        trace_raw = _mapping(raw["trace"], "trace")
        _exact(trace_raw, {"default_level", "full_trace_max_records"}, "trace")
        try:
            trace_level = TraceLevel(_string(trace_raw["default_level"], "trace.default_level"))
        except ValueError as exc:
            raise SimulationEngineConfigError("trace.default_level is not approved") from exc
        protected_raw = _mapping(raw["protected_inputs"], "protected_inputs")
        protected: dict[str, ProtectedArtifactSpec] = {}
        for name, value in protected_raw.items():
            spec = _mapping(value, f"protected_inputs.{name}")
            _exact(spec, {"path", "sha256"}, f"protected_inputs.{name}")
            digest = _string(spec["sha256"], f"protected_inputs.{name}.sha256").lower()
            if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
                raise SimulationEngineConfigError(f"protected_inputs.{name}.sha256 must be SHA-256")
            protected[str(name)] = ProtectedArtifactSpec(str(name), _string(spec["path"], f"protected_inputs.{name}.path"), digest)
        outputs_raw = _mapping(raw["outputs"], "outputs")
        outputs = {str(k): _string(v, f"outputs.{k}") for k, v in outputs_raw.items()}
        result = cls(
            schema_version=_integer(raw["schema_version"], "schema_version"),
            clock=clock,
            queue_architecture=_string(queue["architecture"], "queue.architecture"),
            production_event_types=events,
            approved_opportunity_registry_ids=registry,
            price_sensitivity=PriceSensitivitySpec(
                _string(price_raw["registry_id"], "price_sensitivity.registry_id"), theta,
                _string(price_raw["provenance"], "price_sensitivity.provenance"),
            ),
            trace=TraceConfig(trace_level, _integer(trace_raw["full_trace_max_records"], "trace.full_trace_max_records")),
            protected_inputs=protected,
            outputs=outputs,
        )
        _validate(result)
        return result


def load_simulation_engine_config(path: str | Path) -> SimulationEngineConfig:
    return SimulationEngineConfig.from_mapping(load_yaml_config(path))


def _validate(config: SimulationEngineConfig) -> None:
    if config.schema_version != 1:
        raise SimulationEngineConfigError("schema_version must equal 1")
    if config.clock.horizon_days != 364:
        raise SimulationEngineConfigError("clock.horizon_days must equal 364")
    if (config.clock.reporting_interval_days, config.clock.periods) != (7, 52):
        raise SimulationEngineConfigError("clock must define 52 seven-day periods")
    if config.clock.endpoint != "half_open":
        raise SimulationEngineConfigError("clock.endpoint must be half_open")
    if config.queue_architecture != "global_min_heap":
        raise SimulationEngineConfigError("queue.architecture must be global_min_heap")
    if config.production_event_types != ("delivery_realization", "purchase_opportunity"):
        raise SimulationEngineConfigError("production event types are frozen")
    if config.approved_opportunity_registry_ids != APPROVED_REGISTRY_IDS:
        raise SimulationEngineConfigError("approved opportunity registry is frozen")
    price = config.price_sensitivity
    if price.theta_price != 0.0:
        raise SimulationEngineConfigError("nonzero production theta_price requires a later approved registry")
    if (price.registry_id, price.provenance) != ("zero_effect", "phase3d_scenario_controlled_reference"):
        raise SimulationEngineConfigError("zero price sensitivity provenance is frozen")
    if config.trace.full_trace_max_records < 1:
        raise SimulationEngineConfigError("trace cap must be positive")


def _exact(raw: Mapping[str, object], expected: set[str], context: str) -> None:
    actual = set(raw)
    if actual != expected:
        raise SimulationEngineConfigError(f"{context} keys differ; missing={sorted(expected-actual)}, unknown={sorted(actual-expected)}")


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise SimulationEngineConfigError(f"{name} must be a mapping")
    return value


def _string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SimulationEngineConfigError(f"{name} must be a non-empty string")
    return value


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SimulationEngineConfigError(f"{name} must be an integer")
    return value


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise SimulationEngineConfigError(f"{name} must be finite")
    return float(value)


def _string_tuple(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise SimulationEngineConfigError(f"{name} must be a non-empty list")
    return tuple(_string(item, name) for item in value)

