"""Bounded comparative evaluation configuration and execution support."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from sme_sim.config import load_yaml_config


class ComparativeEvaluationConfigError(ValueError):
    """The comparative-evaluation contract is incomplete or altered."""


COHORT_COMPARATOR_NAMESPACE = "comparative-cohort-bernoulli-v1"


@dataclass(frozen=True)
class ComparativeScenario:
    scenario_id: str
    price_change: float
    delivery_shift_days: float


@dataclass(frozen=True)
class ProtectedInput:
    name: str
    path: str
    sha256: str


@dataclass(frozen=True)
class ComparativeOutputPaths:
    run_directory: str
    cohort_runs: str
    ablation_runs: str
    summary: str
    capability_comparison: str
    manifest: str
    report: str

    def as_paths(self) -> Mapping[str, str]:
        return {
            "run_directory": self.run_directory,
            "cohort_runs": self.cohort_runs,
            "ablation_runs": self.ablation_runs,
            "summary": self.summary,
            "capability_comparison": self.capability_comparison,
            "manifest": self.manifest,
            "report": self.report,
        }


@dataclass(frozen=True)
class ComparativeEvaluationConfig:
    schema_version: str
    population_id: str
    population_count: int
    population_path: str
    population_hash: str
    population_artifact_sha256: str
    horizon_days: int
    scenarios: tuple[ComparativeScenario, ...]
    seeds: tuple[int, ...]
    opportunity_regime_id: str
    alpha_binding_id: str
    theta_price_id: str
    theta_price_value: float
    theta_price_provenance: str
    delivery_sensitivity_id: str
    cohort_probability: float
    cohort_probability_provenance: str
    comparator_ids: tuple[str, ...]
    full_model_source_path: str
    protected_inputs: tuple[ProtectedInput, ...]
    outputs: ComparativeOutputPaths
    prohibitions: Mapping[str, bool]


_TOP_KEYS = {
    "schema_version", "phase", "comparators", "population", "horizon_days",
    "scenarios", "seeds", "opportunity", "price_sensitivity",
    "delivery_sensitivity", "cohort_baseline", "full_model_reuse",
    "protected_inputs", "outputs", "prohibitions",
}
_SCENARIOS = (
    ComparativeScenario("P0_D0", 0.0, 0.0),
    ComparativeScenario("P-10_D0", -0.10, 0.0),
    ComparativeScenario("P+10_D0", 0.10, 0.0),
    ComparativeScenario("P0_D-5", 0.0, -5.0),
    ComparativeScenario("P0_D+5", 0.0, 5.0),
)
_PROHIBITIONS = {
    "alpha_calibration": True,
    "behavioural_refit": True,
    "parameter_mutation": True,
    "unsupported_scenarios": True,
    "full_model_rerun": True,
}


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ComparativeEvaluationConfigError(f"{name} must be a mapping")
    return value


def _exact(value: Mapping[str, object], expected: set[str], name: str) -> None:
    missing = expected - set(value)
    extra = set(value) - expected
    if missing:
        raise ComparativeEvaluationConfigError(f"{name} missing keys: {sorted(missing)}")
    if extra:
        raise ComparativeEvaluationConfigError(f"{name} unexpected keys: {sorted(extra)}")


def load_comparative_evaluation_config(path: str | Path) -> ComparativeEvaluationConfig:
    raw = _mapping(load_yaml_config(path), "comparative config")
    _exact(raw, _TOP_KEYS, "comparative config")
    if raw["schema_version"] != "1.0" or raw["phase"] != "BOUNDED_COMPARATIVE_EVALUATION":
        raise ComparativeEvaluationConfigError("comparative schema/phase differs from approval")
    comparators = tuple(raw["comparators"])
    if comparators != ("cohort_bernoulli_baseline", "delivery_state_ablation"):
        raise ComparativeEvaluationConfigError("comparator registry differs from approval")

    population = _mapping(raw["population"], "population")
    _exact(population, {"population_id", "count", "path", "identity_hash", "artifact_sha256"}, "population")
    if (population["population_id"], population["count"]) != ("phase5_research_population_v1", 10_000):
        raise ComparativeEvaluationConfigError("population differs from approval")
    if raw["horizon_days"] != 364:
        raise ComparativeEvaluationConfigError("horizon differs from approval")

    scenarios_raw = raw["scenarios"]
    if not isinstance(scenarios_raw, list):
        raise ComparativeEvaluationConfigError("scenarios must be a list")
    scenarios: list[ComparativeScenario] = []
    for index, item in enumerate(scenarios_raw):
        spec = _mapping(item, f"scenarios[{index}]")
        _exact(spec, {"scenario_id", "price_change", "delivery_shift_days"}, f"scenarios[{index}]")
        scenarios.append(ComparativeScenario(str(spec["scenario_id"]), float(spec["price_change"]), float(spec["delivery_shift_days"])))
    if tuple(scenarios) != _SCENARIOS:
        raise ComparativeEvaluationConfigError("scenario registry differs from approval")
    seeds = tuple(int(item) for item in raw["seeds"])
    if seeds != tuple(range(51001, 51031)):
        raise ComparativeEvaluationConfigError("seed registry differs from approval")

    opportunity = _mapping(raw["opportunity"], "opportunity")
    _exact(opportunity, {"registry_id", "alpha_binding_id"}, "opportunity")
    if opportunity != {
        "registry_id": "shifted_c7_m30",
        "alpha_binding_id": "ebd926bf29599c4421d8683e38dcfe807bde69a73a44ab6296936edeba2c4e0d",
    }:
        raise ComparativeEvaluationConfigError("opportunity/alpha binding differs from approval")
    price = _mapping(raw["price_sensitivity"], "price_sensitivity")
    _exact(price, {"registry_id", "theta_price", "provenance_class"}, "price_sensitivity")
    if price != {"registry_id": "central", "theta_price": -2.5, "provenance_class": "literature_informed_assumption"}:
        raise ComparativeEvaluationConfigError("price sensitivity differs from approval")
    delivery = _mapping(raw["delivery_sensitivity"], "delivery_sensitivity")
    if delivery != {"registry_id": "central_refit"}:
        raise ComparativeEvaluationConfigError("delivery sensitivity differs from approval")

    cohort = _mapping(raw["cohort_baseline"], "cohort_baseline")
    _exact(cohort, {"probability", "provenance", "source_scenario", "source_horizon_days", "empirical_estimate", "exact_realized_rate_required"}, "cohort_baseline")
    if cohort != {
        "probability": 0.022710,
        "provenance": "protected_phase5d_simulated_baseline_reference",
        "source_scenario": "P0_D0",
        "source_horizon_days": 364,
        "empirical_estimate": False,
        "exact_realized_rate_required": False,
    }:
        raise ComparativeEvaluationConfigError("cohort baseline differs from approval")
    reuse = _mapping(raw["full_model_reuse"], "full_model_reuse")
    if reuse != {"source_path": "outputs/experiments/phase5d/phase5d_runs.csv", "expected_rows": 150, "rerun_allowed": False}:
        raise ComparativeEvaluationConfigError("full-model reuse contract differs from approval")

    protected_raw = _mapping(raw["protected_inputs"], "protected_inputs")
    protected: list[ProtectedInput] = []
    for name, item in protected_raw.items():
        spec = _mapping(item, f"protected_inputs.{name}")
        _exact(spec, {"path", "sha256"}, f"protected_inputs.{name}")
        digest = str(spec["sha256"]).lower()
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise ComparativeEvaluationConfigError(f"protected_inputs.{name}.sha256 must be SHA-256")
        protected.append(ProtectedInput(str(name), str(spec["path"]), digest))
    outputs_raw = _mapping(raw["outputs"], "outputs")
    output_keys = {"run_directory", "cohort_runs", "ablation_runs", "summary", "capability_comparison", "manifest", "report"}
    _exact(outputs_raw, output_keys, "outputs")
    outputs = ComparativeOutputPaths(**{key: str(outputs_raw[key]) for key in output_keys})
    prohibitions = dict(_mapping(raw["prohibitions"], "prohibitions"))
    if prohibitions != _PROHIBITIONS:
        raise ComparativeEvaluationConfigError("prohibitions differ from approval")

    return ComparativeEvaluationConfig(
        schema_version="1.0", population_id=str(population["population_id"]),
        population_count=int(population["count"]), population_path=str(population["path"]),
        population_hash=str(population["identity_hash"]), population_artifact_sha256=str(population["artifact_sha256"]),
        horizon_days=364, scenarios=tuple(scenarios), seeds=seeds,
        opportunity_regime_id=str(opportunity["registry_id"]), alpha_binding_id=str(opportunity["alpha_binding_id"]),
        theta_price_id=str(price["registry_id"]), theta_price_value=float(price["theta_price"]),
        theta_price_provenance=str(price["provenance_class"]), delivery_sensitivity_id=str(delivery["registry_id"]),
        cohort_probability=float(cohort["probability"]), cohort_probability_provenance=str(cohort["provenance"]),
        comparator_ids=comparators, full_model_source_path=str(reuse["source_path"]),
        protected_inputs=tuple(protected), outputs=outputs, prohibitions=prohibitions,
    )


def validate_protected_inputs(root: Path, config: ComparativeEvaluationConfig) -> dict[str, str]:
    observed: dict[str, str] = {}
    for item in config.protected_inputs:
        path = (root / item.path).resolve()
        if not path.is_file():
            raise ComparativeEvaluationConfigError(f"protected input missing: {item.name}")
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != item.sha256:
            raise ComparativeEvaluationConfigError(f"protected input hash mismatch: {item.name}")
        observed[item.name] = digest
    return observed


def validate_output_isolation(root: Path, config: ComparativeEvaluationConfig) -> None:
    protected = [(item.name, (root / item.path).resolve()) for item in config.protected_inputs]
    for output_name, raw_path in config.outputs.as_paths().items():
        output = (root / raw_path).resolve()
        for protected_name, source in protected:
            if output == source:
                raise ComparativeEvaluationConfigError(
                    f"output {output_name} aliases protected input {protected_name}"
                )
            if output.exists() and source.exists():
                try:
                    same = os.path.samefile(output, source)
                except OSError:
                    same = False
                if same:
                    raise ComparativeEvaluationConfigError(
                        f"output {output_name} hard-link aliases protected input {protected_name}"
                    )


def cohort_draw_identity(config: ComparativeEvaluationConfig, seed: int) -> str:
    if seed not in config.seeds:
        raise ComparativeEvaluationConfigError("cohort seed is outside the approved registry")
    payload = "\x00".join((
        COHORT_COMPARATOR_NAMESPACE,
        config.population_id,
        config.population_hash,
        str(seed),
    )).encode("utf-8")
    return sha256(payload).hexdigest()


def draw_cohort_repeat_indicators(
    config: ComparativeEvaluationConfig,
    customer_ids: Sequence[str],
    seed: int,
) -> np.ndarray:
    canonical_ids = tuple(sorted(str(item) for item in customer_ids))
    if len(canonical_ids) != config.population_count:
        raise ComparativeEvaluationConfigError("cohort population count differs from approval")
    if len(set(canonical_ids)) != len(canonical_ids):
        raise ComparativeEvaluationConfigError("cohort customer identities are not unique")
    identity = cohort_draw_identity(config, seed)
    rng_seed = int.from_bytes(bytes.fromhex(identity)[:8], byteorder="big", signed=False)
    rng = np.random.default_rng(rng_seed)
    return np.asarray(rng.random(len(canonical_ids)) < config.cohort_probability, dtype=np.bool_)


def build_cohort_comparator_rows(
    config: ComparativeEvaluationConfig,
    population: pd.DataFrame,
) -> pd.DataFrame:
    required = {"customer_unique_id", "research_population_id"}
    if not required.issubset(population.columns):
        raise ComparativeEvaluationConfigError("cohort population is missing identity fields")
    if len(population) != config.population_count:
        raise ComparativeEvaluationConfigError("cohort population count differs from approval")
    if not population["research_population_id"].astype(str).eq(config.population_id).all():
        raise ComparativeEvaluationConfigError("cohort population ID differs from approval")
    customer_ids = tuple(population["customer_unique_id"].astype(str))
    rows: list[dict[str, object]] = []
    for seed in config.seeds:
        indicators = draw_cohort_repeat_indicators(config, customer_ids, seed)
        retained = int(indicators.sum())
        incidence = retained / config.population_count
        draw_identity = cohort_draw_identity(config, seed)
        vector_digest = sha256(indicators.astype(np.uint8).tobytes()).hexdigest()
        for scenario in config.scenarios:
            rows.append({
                "representation": "cohort_bernoulli_baseline",
                "scenario_id": scenario.scenario_id,
                "seed": seed,
                "price_change": scenario.price_change,
                "delivery_shift_days": scenario.delivery_shift_days,
                "population_id": config.population_id,
                "population_hash": config.population_hash,
                "population_count": config.population_count,
                "horizon_days": config.horizon_days,
                "cohort_probability": config.cohort_probability,
                "cohort_probability_provenance": config.cohort_probability_provenance,
                "draw_identity": draw_identity,
                "draw_vector_sha256": vector_digest,
                "retention_rate_52w": incidence,
                "retained_customer_count": retained,
                "total_repeat_purchases": retained,
                "purchases_per_customer": incidence,
                "opportunity_conversion_rate": np.nan,
                "opportunity_conversion_applicable": False,
            })
    return pd.DataFrame(rows)
