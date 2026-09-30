"""Strict declarative contract for the frozen Phase 5 experiment design."""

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
    theta_price: float
    provenance_class: str
    interpretation: str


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
    primary_price_sensitivity: str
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
            "primary_price_sensitivity",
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
            _exact(item, {"status", "theta_price", "provenance_class", "interpretation"}, f"price_sensitivity_registry.{name}")
            theta = _number(item["theta_price"], f"price_sensitivity_registry.{name}.theta_price")
            registry[str(name)] = PriceSensitivityEntry(
                _string(item["status"], f"price_sensitivity_registry.{name}.status"),
                theta,
                _string(item["provenance_class"], f"price_sensitivity_registry.{name}.provenance_class"),
                _string(item["interpretation"], f"price_sensitivity_registry.{name}.interpretation"),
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
            _string(raw["primary_price_sensitivity"], "primary_price_sensitivity"),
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
    if config.schema_version != 1 or config.phase != "PHASE_5B_PRICE_EVIDENCE":
        raise Phase5ExperimentConfigError("Phase 5B schema/phase is frozen")
    if config.execution_enabled:
        raise Phase5ExperimentConfigError("experiment execution remains prohibited in Phase 5B")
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
    if (zero.status, zero.theta_price, zero.provenance_class, zero.interpretation) != (
        "APPROVED", 0.0, "scenario_controlled", "no price response / ablation reference",
    ):
        raise Phase5ExperimentConfigError("zero price reference differs from the frozen contract")
    expected_price = {
        "low": (-1.0, "weak-to-moderate price sensitivity"),
        "central": (-2.5, "central exploratory price sensitivity"),
        "high": (-4.0, "strong but bounded price sensitivity"),
    }
    for name, (theta, interpretation) in expected_price.items():
        entry = config.price_sensitivity_registry[name]
        if (
            entry.status != "APPROVED"
            or entry.theta_price != theta
            or entry.provenance_class != "literature_informed_assumption"
            or entry.interpretation != interpretation
        ):
            raise Phase5ExperimentConfigError("price sensitivity registry differs from the frozen Phase 5B decision")
    if config.primary_price_sensitivity != "central":
        raise Phase5ExperimentConfigError("central must remain the primary Phase 5 price sensitivity")
    if config.trace_level != "NONE":
        raise Phase5ExperimentConfigError("production trace must remain NONE")
    expected_boundaries = {
        "phase5b_price_selection": True,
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
    _validate_frozen_raw_contract(config)
    protected_paths = {Path(item.path).resolve() for item in config.protected_inputs.values()}
    output_paths = [Path(path).resolve() for path in config.outputs.values()]
    if len(output_paths) != len(set(output_paths)) or protected_paths.intersection(output_paths):
        raise Phase5ExperimentConfigError("output aliases protected input")


def _validate_frozen_raw_contract(config: Phase5ExperimentConfig) -> None:
    """Reject cardinality-preserving drift in the researcher-approved design."""

    raw = config.raw
    population = _mapping(raw["population"], "population")
    expected_population_policy = {
        "hash_algorithm": "sha256",
        "identity_separator_hex": "00",
        "allocation": "largest_remainder_deterministic",
        "representativeness_claim": "prohibited",
    }
    if any(population.get(key) != value for key, value in expected_population_policy.items()):
        raise Phase5ExperimentConfigError("population policy differs from the frozen contract")

    opportunity = _mapping(raw["opportunity"], "opportunity")
    _exact(opportunity, {
        "primary_regime", "robustness_regimes", "alpha_source", "recalibration_permitted",
    }, "opportunity")
    if opportunity.get("alpha_source") != "protected_phase4b_handoff_exact_regime_binding" or opportunity.get("recalibration_permitted") is not False:
        raise Phase5ExperimentConfigError("opportunity policy differs from the frozen contract")

    delivery = _mapping(raw["delivery_sensitivity"], "delivery_sensitivity")
    _exact(delivery, {"primary", "entries", "weights_permitted", "ranking_permitted"}, "delivery_sensitivity")
    if delivery.get("weights_permitted") is not False or delivery.get("ranking_permitted") is not False:
        raise Phase5ExperimentConfigError("delivery sensitivity policy differs from the frozen contract")

    if raw["price_sensitivity_registry"] != {
        "zero_reference": {
            "status": "APPROVED", "theta_price": 0.0,
            "provenance_class": "scenario_controlled",
            "interpretation": "no price response / ablation reference",
        },
        "low": {
            "status": "APPROVED", "theta_price": -1.0,
            "provenance_class": "literature_informed_assumption",
            "interpretation": "weak-to-moderate price sensitivity",
        },
        "central": {
            "status": "APPROVED", "theta_price": -2.5,
            "provenance_class": "literature_informed_assumption",
            "interpretation": "central exploratory price sensitivity",
        },
        "high": {
            "status": "APPROVED", "theta_price": -4.0,
            "provenance_class": "literature_informed_assumption",
            "interpretation": "strong but bounded price sensitivity",
        },
    }:
        raise Phase5ExperimentConfigError("price sensitivity registry contract is frozen")
    if raw["primary_price_sensitivity"] != "central":
        raise Phase5ExperimentConfigError("primary price sensitivity contract is frozen")

    scenario_levels = _mapping(raw["scenario_levels"], "scenario_levels")
    expected_levels = {
        "price_changes": [-0.10, -0.05, 0.00, 0.05, 0.10],
        "price_transformation": "log1p_proportional_change",
        "delivery_shift_days": [-5, -2, 0, 2, 5],
        "delivery_interpretation": "negative_improved_positive_worse",
        "alpha_held_fixed": True,
        "delivery_invalid_duration_policy": "reject_resample_never_clamp",
    }
    if dict(scenario_levels) != expected_levels:
        raise Phase5ExperimentConfigError("scenario-level contract is frozen")

    expected_primary = [
        {"scenario_id": "P-10_D0", "price_change": -0.10, "delivery_shift_days": 0, "role": "PRICE_MAIN_EFFECT"},
        {"scenario_id": "P-5_D0", "price_change": -0.05, "delivery_shift_days": 0, "role": "PRICE_MAIN_EFFECT"},
        {"scenario_id": "P0_D0", "price_change": 0.00, "delivery_shift_days": 0, "role": "SHARED_BASELINE"},
        {"scenario_id": "P+5_D0", "price_change": 0.05, "delivery_shift_days": 0, "role": "PRICE_MAIN_EFFECT"},
        {"scenario_id": "P+10_D0", "price_change": 0.10, "delivery_shift_days": 0, "role": "PRICE_MAIN_EFFECT"},
        {"scenario_id": "P0_D-5", "price_change": 0.00, "delivery_shift_days": -5, "role": "DELIVERY_MAIN_EFFECT"},
        {"scenario_id": "P0_D-2", "price_change": 0.00, "delivery_shift_days": -2, "role": "DELIVERY_MAIN_EFFECT"},
        {"scenario_id": "P0_D+2", "price_change": 0.00, "delivery_shift_days": 2, "role": "DELIVERY_MAIN_EFFECT"},
        {"scenario_id": "P0_D+5", "price_change": 0.00, "delivery_shift_days": 5, "role": "DELIVERY_MAIN_EFFECT"},
        {"scenario_id": "P-10_D-5", "price_change": -0.10, "delivery_shift_days": -5, "role": "INTERACTION_CORNER"},
        {"scenario_id": "P-10_D+5", "price_change": -0.10, "delivery_shift_days": 5, "role": "INTERACTION_CORNER"},
        {"scenario_id": "P+10_D-5", "price_change": 0.10, "delivery_shift_days": -5, "role": "INTERACTION_CORNER"},
        {"scenario_id": "P+10_D+5", "price_change": 0.10, "delivery_shift_days": 5, "role": "INTERACTION_CORNER"},
    ]
    if raw["primary_scenarios"] != expected_primary:
        raise Phase5ExperimentConfigError("primary scenario contract is frozen")

    expected_opportunity = {
        "contexts": [
            {"context_id": "BASELINE", "price_change": 0.00, "delivery_shift_days": 0},
            {"context_id": "FAVORABLE", "price_change": -0.10, "delivery_shift_days": -5},
            {"context_id": "ADVERSE", "price_change": 0.10, "delivery_shift_days": 5},
        ],
        "include_primary_regime": True,
        "expected_cells": 12,
    }
    if raw["opportunity_robustness"] != expected_opportunity:
        raise Phase5ExperimentConfigError("opportunity robustness contract is frozen")
    if raw["delivery_uncertainty"] != {
        "price_change": 0.00, "delivery_shift_days": [-5, 0, 5], "expected_cells": 24,
    }:
        raise Phase5ExperimentConfigError("delivery uncertainty contract is frozen")
    if raw["price_uncertainty"] != {
        "locked": False, "unlock_phase": "PHASE_5B",
        "sensitivity_levels": ["low", "central", "high"],
        "price_changes": [-0.10, 0.00, 0.10],
        "delivery_shift_days": 0, "expected_cells": 9,
    }:
        raise Phase5ExperimentConfigError("price uncertainty contract is frozen")

    if raw["seeds"] != {
        "candidate_registry": list(range(51_001, 51_041)),
        "stability_checkpoints": [5, 10, 20, 30, 40],
        "minimum_final_count": 30,
        "final_count": None,
        "final_decision_phase": "PHASE_5C",
        "common_random_numbers": True,
        "scenario_seed_assignment": "same_seed_across_scenarios",
    }:
        raise Phase5ExperimentConfigError("seed contract is frozen")
    if raw["outcomes"] != {
        "primary": {
            "name": "retention_rate_52w",
            "definition": "initial_customers_with_at_least_one_qualifying_simulated_repeat_divided_by_initial_customers",
            "horizon_weeks": 52,
        },
        "secondary": [
            "total_repeat_purchases", "purchases_per_customer",
            "opportunity_to_purchase_conversion_rate",
            "mean_repeat_purchases_among_retained_customers",
            "weekly_repeat_purchase_count", "weekly_cumulative_retained_customers",
            "opportunity_count_per_customer", "delivery_experience_summaries",
        ],
        "paired_differences": [
            "delta_retention", "delta_purchases_per_customer", "delta_conversion",
        ],
        "scenario_summary_statistics": [
            "mean", "median", "standard_deviation", "minimum", "maximum",
            "percentile_2_5", "percentile_97_5",
        ],
        "paired_summary_statistics": [
            "mean_paired_difference", "median_paired_difference",
            "percentile_2_5", "percentile_97_5",
        ],
        "classical_p_values_primary": False,
    }:
        raise Phase5ExperimentConfigError("outcome contract is frozen")
    if raw["evidence_tiers"] != {
        "tier_1_primary": "primary_13_scenarios",
        "tier_2_opportunity_robustness": "targeted_3_contexts_x_4_regimes",
        "tier_3_parameter_uncertainty": "targeted_delivery_and_price",
        "cartesian_product_permitted": False,
    }:
        raise Phase5ExperimentConfigError("evidence-tier contract is frozen")
    if raw["trace"] != {"production_level": "NONE"}:
        raise Phase5ExperimentConfigError("trace contract is frozen")

    expected_protected = {
        "initialization": ("data/processed/olist_simulation_initialization.csv", "eecd96b9814d9610083ae6055fe9ebcc90b80d3c7f246e71f87ad67f8a18a62f"),
        "handoff_manifest": ("outputs/calibration/phase4b_handoff_manifest.json", "c2f56ecb3d8a4798b20f0c39dd2587fb5fc64dc7216651cc79a36db7018da1d0"),
        "phase4b_config": ("configs/simulation_calibration.yaml", "9a43a7dd94791b5b9d30100a49bc1ec9094a00aa57686faf03f15400fd27341d"),
        "phase4c_engine_config": ("configs/simulation_engine.yaml", "eba98a27ab1c557c3b3f198425eea9d01710db90d20b5403bdb06084c1afb566"),
        "phase4d_config": ("configs/simulation_verification.yaml", "2a54b18788f99df4dd054b24d8223b837bf0a0b1083b61f150b7369d99817673"),
        "phase4d_certification": ("outputs/verification/phase4d_certification.json", "f55647ec2f531200a3e78bfbb8c23c04ad9b7ffaf1a2c1c16664971fc520400c"),
    }
    observed_protected = {
        name: (spec.path, spec.sha256) for name, spec in config.protected_inputs.items()
    }
    if observed_protected != expected_protected:
        raise Phase5ExperimentConfigError("protected-input contract is frozen")
    if dict(config.outputs) != {
        "population": "data/processed/phase5_research_population.csv",
        "population_audit": "outputs/experiments/phase5_population_audit.csv",
        "report": "outputs/reports/phase5a_experiment_design.md",
    }:
        raise Phase5ExperimentConfigError("output paths differ from the frozen contract")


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
