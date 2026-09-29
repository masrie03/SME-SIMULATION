"""Strict declarative contract for Phase 5A experiment design only."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from sme_sim.config import load_yaml_config
from sme_sim.simulation.engine_config import ProtectedArtifactSpec


class Phase5ExperimentConfigError(ValueError):
    """Raised when the frozen Phase 5A design is incomplete or altered."""


@dataclass(frozen=True)
class Phase5PopulationSpec:
    population_id: str
    source_path: str
    source_expected_count: int
    size: int
    namespace: str
    identity_field: str
    stratify_by: tuple[str, ...]
    strata: tuple[str, ...]


@dataclass(frozen=True)
class PriceSensitivityEntry:
    status: str
    theta_price: float | None
    provenance: str


@dataclass(frozen=True)
class Phase5ExperimentConfig:
    schema_version: int
    phase: str
    execution_enabled: bool
    population: Phase5PopulationSpec
    primary_opportunity_regime: str
    opportunity_robustness_regimes: tuple[str, ...]
    delivery_sensitivity_primary: str
    delivery_sensitivity_entries: tuple[str, ...]
    price_sensitivity_registry: Mapping[str, PriceSensitivityEntry]
    raw: Mapping[str, object]
    trace_level: str
    phase_boundaries: Mapping[str, bool]
    protected_inputs: Mapping[str, ProtectedArtifactSpec]
    outputs: Mapping[str, str]

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> "Phase5ExperimentConfig":
        expected_top = {
            "schema_version", "phase", "execution_enabled", "population",
            "opportunity", "delivery_sensitivity", "price_sensitivity_registry",
            "scenario_levels", "primary_scenarios", "opportunity_robustness",
            "delivery_uncertainty", "price_uncertainty", "seeds", "outcomes",
            "evidence_tiers", "trace", "phase_boundaries", "protected_inputs",
            "outputs",
        }
        _exact(raw, expected_top, "Phase 5 experiment config")
        population_raw = _mapping(raw["population"], "population")
        _exact(population_raw, {
            "population_id", "source_path", "source_expected_count", "size",
            "namespace", "identity_field", "hash_algorithm", "identity_separator_hex",
            "stratify_by", "strata", "allocation", "representativeness_claim",
        }, "population")
        population = Phase5PopulationSpec(
            _string(population_raw["population_id"], "population.population_id"),
            _string(population_raw["source_path"], "population.source_path"),
            _integer(population_raw["source_expected_count"], "population.source_expected_count"),
            _integer(population_raw["size"], "population.size"),
            _string(population_raw["namespace"], "population.namespace"),
            _string(population_raw["identity_field"], "population.identity_field"),
            _strings(population_raw["stratify_by"], "population.stratify_by"),
            _strings(population_raw["strata"], "population.strata"),
        )
        opportunity = _mapping(raw["opportunity"], "opportunity")
        delivery = _mapping(raw["delivery_sensitivity"], "delivery_sensitivity")
        registry_raw = _mapping(raw["price_sensitivity_registry"], "price_sensitivity_registry")
        registry: dict[str, PriceSensitivityEntry] = {}
        for name, value in registry_raw.items():
            item = _mapping(value, f"price_sensitivity_registry.{name}")
            _exact(item, {"status", "theta_price", "provenance"}, f"price_sensitivity_registry.{name}")
            theta = item["theta_price"]
            if theta is not None:
                theta = _number(theta, f"price_sensitivity_registry.{name}.theta_price")
            registry[str(name)] = PriceSensitivityEntry(
                _string(item["status"], f"price_sensitivity_registry.{name}.status"),
                theta,
                _string(item["provenance"], f"price_sensitivity_registry.{name}.provenance"),
            )
        trace = _mapping(raw["trace"], "trace")
        boundaries_raw = _mapping(raw["phase_boundaries"], "phase_boundaries")
        protected = _protected(raw["protected_inputs"])
        outputs_raw = _mapping(raw["outputs"], "outputs")
        config = cls(
            _integer(raw["schema_version"], "schema_version"),
            _string(raw["phase"], "phase"),
            _boolean(raw["execution_enabled"], "execution_enabled"),
            population,
            _string(opportunity["primary_regime"], "opportunity.primary_regime"),
            _strings(opportunity["robustness_regimes"], "opportunity.robustness_regimes"),
            _string(delivery["primary"], "delivery_sensitivity.primary"),
            _strings(delivery["entries"], "delivery_sensitivity.entries"),
            MappingProxyType(registry),
            MappingProxyType(dict(raw)),
            _string(trace["production_level"], "trace.production_level"),
            MappingProxyType({str(k): _boolean(v, f"phase_boundaries.{k}") for k, v in boundaries_raw.items()}),
            protected,
            MappingProxyType({str(k): _string(v, f"outputs.{k}") for k, v in outputs_raw.items()}),
        )
        _validate(config)
        return config


def load_phase5_experiment_config(path: str | Path) -> Phase5ExperimentConfig:
    return Phase5ExperimentConfig.from_mapping(load_yaml_config(path))


def _validate(config: Phase5ExperimentConfig) -> None:
    if config.schema_version != 1 or config.phase != "PHASE_5A_DESIGN_ONLY":
        raise Phase5ExperimentConfigError("Phase 5A schema/phase is frozen")
    if config.execution_enabled:
        raise Phase5ExperimentConfigError("experiment execution is prohibited in Phase 5A")
    expected_population = Phase5PopulationSpec(
        "phase5_research_population_v1",
        "data/processed/olist_simulation_initialization.csv",
        52_230, 10_000, "phase5-research-population-v1",
        "customer_unique_id", ("history_state",), ("first_purchase", "returning"),
    )
    if config.population != expected_population:
        if config.population.stratify_by != ("history_state",):
            raise Phase5ExperimentConfigError("population stratification is frozen to history_state")
        raise Phase5ExperimentConfigError("population design is frozen")
    if config.primary_opportunity_regime != "shifted_c7_m30":
        raise Phase5ExperimentConfigError("primary opportunity regime is frozen")
    if config.opportunity_robustness_regimes != (
        "shifted_c14_m60", "periodic_c7_i30", "periodic_c14_i60",
    ):
        raise Phase5ExperimentConfigError("opportunity robustness registry is frozen")
    expected_delivery = (
        "central_refit", "clustered_ci_lower", "clustered_ci_upper",
        "T10", "T15", "T20", "T25", "zero_effect",
    )
    if config.delivery_sensitivity_primary != "central_refit" or config.delivery_sensitivity_entries != expected_delivery:
        raise Phase5ExperimentConfigError("delivery sensitivity registry is frozen")
    if tuple(config.price_sensitivity_registry) != ("zero_reference", "low", "central", "high"):
        raise Phase5ExperimentConfigError("price sensitivity registry is frozen")
    zero = config.price_sensitivity_registry["zero_reference"]
    if zero.status != "APPROVED" or zero.theta_price != 0.0:
        raise Phase5ExperimentConfigError("zero price reference must remain approved at zero")
    for name in ("low", "central", "high"):
        entry = config.price_sensitivity_registry[name]
        if entry.status != "PENDING_PHASE_5B" or entry.theta_price is not None:
            raise Phase5ExperimentConfigError("nonzero price sensitivity requires Phase 5B approval")
    if config.trace_level != "NONE":
        raise Phase5ExperimentConfigError("production trace must remain NONE")
    expected_boundaries = {
        "phase5b_price_selection": False,
        "phase5c_seed_stability": False,
        "phase5d_scenario_execution": False,
        "simulation_execution": False,
        "alpha_calibration": False,
        "coefficient_refit": False,
    }
    if dict(config.phase_boundaries) != expected_boundaries:
        raise Phase5ExperimentConfigError("Phase 5A phase boundaries are frozen")
    if set(config.outputs) != {"population", "population_audit", "report"}:
        raise Phase5ExperimentConfigError("Phase 5A output schema is frozen")
    protected_paths = {Path(item.path).resolve() for item in config.protected_inputs.values()}
    output_paths = [Path(path).resolve() for path in config.outputs.values()]
    if len(output_paths) != len(set(output_paths)) or protected_paths.intersection(output_paths):
        raise Phase5ExperimentConfigError("output aliases protected input")


def _protected(value: object) -> Mapping[str, ProtectedArtifactSpec]:
    raw = _mapping(value, "protected_inputs")
    result: dict[str, ProtectedArtifactSpec] = {}
    for name, value in raw.items():
        item = _mapping(value, f"protected_inputs.{name}")
        _exact(item, {"path", "sha256"}, f"protected_inputs.{name}")
        digest = _string(item["sha256"], f"protected_inputs.{name}.sha256").lower()
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise Phase5ExperimentConfigError(f"protected_inputs.{name}.sha256 must be SHA-256")
        result[str(name)] = ProtectedArtifactSpec(
            str(name), _string(item["path"], f"protected_inputs.{name}.path"), digest,
        )
    return MappingProxyType(result)


def _exact(raw: Mapping[str, object], expected: set[str], context: str) -> None:
    if set(raw) != expected:
        raise Phase5ExperimentConfigError(f"{context} keys differ")


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise Phase5ExperimentConfigError(f"{name} must be a mapping")
    return value


def _string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise Phase5ExperimentConfigError(f"{name} must be a non-empty string")
    return value


def _strings(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise Phase5ExperimentConfigError(f"{name} must be a non-empty list")
    return tuple(_string(item, name) for item in value)


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise Phase5ExperimentConfigError(f"{name} must be a non-negative integer")
    return value


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise Phase5ExperimentConfigError(f"{name} must be finite")
    return float(value)


def _boolean(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise Phase5ExperimentConfigError(f"{name} must be boolean")
    return value
