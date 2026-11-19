"""Bounded comparative evaluation configuration and execution support."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import argparse
import json
from math import sqrt
import os
from pathlib import Path
import time
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from sme_sim.config import load_yaml_config
from sme_sim.simulation.atomic_io import atomic_write_dataframe_csv, atomic_write_text
from sme_sim.simulation.decision_runtime import ScenarioInputs
from sme_sim.simulation.engine import (
    prepare_simulation_run,
    run_delivery_state_ablation,
)
from sme_sim.simulation.engine_config import TraceLevel
from sme_sim.simulation.performance_verification import (
    PerformanceVerificationError,
    windows_process_memory_bytes,
)
from sme_sim.simulation.phase5c_runner import Phase5CExecutionContext
from sme_sim.simulation.phase5c_runner import load_phase5c_config, prepare_phase5c_execution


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


@dataclass(frozen=True)
class FullModelReuseAudit:
    row_count: int
    reference_mean_retention: float
    full_model_rerun_count: int
    source_artifact_sha256: str
    reconciled: bool


@dataclass(frozen=True)
class ExpectedAblationExecution:
    scenario_id: str
    seed: int
    population_hash: str
    horizon_days: int
    opportunity_regime_id: str
    alpha_binding_id: str
    theta_price_id: str
    theta_price_value: float
    delivery_sensitivity_id: str
    production_trajectory_identity: str
    pairing_identity: str
    evaluation_execution_identity: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_config(
        cls,
        config: ComparativeEvaluationConfig,
        scenario: ComparativeScenario,
        seed: int,
        production_trajectory_identity: str,
        pairing_identity: str,
    ) -> "ExpectedAblationExecution":
        return cls(
            scenario.scenario_id,
            seed,
            config.population_hash,
            config.horizon_days,
            config.opportunity_regime_id,
            config.alpha_binding_id,
            config.theta_price_id,
            config.theta_price_value,
            config.delivery_sensitivity_id,
            production_trajectory_identity,
            pairing_identity,
            ablation_execution_identity(
                production_trajectory_identity=production_trajectory_identity,
                comparator_id="delivery_state_ablation",
                scenario_id=scenario.scenario_id,
                seed=seed,
            ),
        )


@dataclass(frozen=True)
class AblationCampaignResult:
    rows: tuple[Mapping[str, object], ...]
    new_run_count: int
    resumed_run_count: int
    failure_count: int
    wall_clock_seconds: float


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


def _protected(config: ComparativeEvaluationConfig, name: str) -> ProtectedInput:
    try:
        return next(item for item in config.protected_inputs if item.name == name)
    except StopIteration as exc:  # pragma: no cover - strict loader supplies these
        raise ComparativeEvaluationConfigError(f"protected input missing from config: {name}") from exc


def reconcile_full_model_reference(
    rows: pd.DataFrame,
    *,
    config: ComparativeEvaluationConfig,
    canonical_results: pd.DataFrame,
    phase5d_manifest: Mapping[str, object],
) -> FullModelReuseAudit:
    if len(rows) != 150:
        raise ComparativeEvaluationConfigError("full-model matrix must contain exactly 150 rows")
    required = {
        "scenario_id", "seed", "price_change", "delivery_shift_days",
        "population_id", "population_hash", "engine_config_sha256",
        "opportunity_regime_id", "regime_id", "alpha_value", "theta_price_id",
        "theta_price_value", "price_provenance", "delivery_sensitivity_id",
        "completion_status", "retention_rate_52w",
    }
    missing = required - set(rows.columns)
    if missing:
        raise ComparativeEvaluationConfigError(f"full-model matrix missing fields: {sorted(missing)}")
    if rows.duplicated(["scenario_id", "seed"]).any():
        raise ComparativeEvaluationConfigError("full-model matrix contains duplicate rows")
    expected_pairs = {
        (scenario.scenario_id, seed)
        for scenario in config.scenarios
        for seed in config.seeds
    }
    observed_pairs = set(zip(rows["scenario_id"].astype(str), rows["seed"].astype(int)))
    if observed_pairs != expected_pairs:
        raise ComparativeEvaluationConfigError("full-model matrix differs from approved scenario-seed registry")
    scenario_map = {item.scenario_id: item for item in config.scenarios}
    for scenario_id, expected in scenario_map.items():
        subset = rows.loc[rows["scenario_id"].eq(scenario_id)]
        if not subset["price_change"].astype(float).eq(expected.price_change).all() or not subset[
            "delivery_shift_days"
        ].astype(float).eq(expected.delivery_shift_days).all():
            raise ComparativeEvaluationConfigError(f"scenario values differ: {scenario_id}")

    checks = {
        "population_id": (config.population_id, "population"),
        "population_hash": (config.population_hash, "population"),
        "engine_config_sha256": (_protected(config, "engine_config").sha256, "engine"),
        "opportunity_regime_id": (config.opportunity_regime_id, "regime"),
        "regime_id": (config.alpha_binding_id, "regime"),
        "alpha_value": (-6.3231201171875, "alpha"),
        "theta_price_id": (config.theta_price_id, "price"),
        "theta_price_value": (config.theta_price_value, "price"),
        "price_provenance": (config.theta_price_provenance, "price"),
        "delivery_sensitivity_id": (config.delivery_sensitivity_id, "delivery"),
        "completion_status": ("COMPLETE", "completion"),
    }
    for field, (expected, label) in checks.items():
        if not rows[field].eq(expected).all():
            raise ComparativeEvaluationConfigError(f"full-model {label} binding mismatch: {field}")

    if phase5d_manifest.get("valid_results") != 390 or phase5d_manifest.get("failure_count") != 0:
        raise ComparativeEvaluationConfigError("Phase 5D manifest is incomplete")
    before = phase5d_manifest.get("protected_hashes_before")
    after = phase5d_manifest.get("protected_hashes_after")
    if before != after:
        raise ComparativeEvaluationConfigError("Phase 5D protected hashes did not reconcile")

    canonical = canonical_results.loc[
        canonical_results["table_id"].eq("phase5d_price_axis")
        & canonical_results["scenario_id"].eq("P0_D0")
    ]
    if len(canonical) != 1:
        raise ComparativeEvaluationConfigError("Phase 5F canonical baseline is missing or ambiguous")
    canonical_mean = float(canonical.iloc[0]["mean"])
    observed_mean = float(rows.loc[rows["scenario_id"].eq("P0_D0"), "retention_rate_52w"].astype(float).mean())
    if abs(observed_mean - canonical_mean) > 1e-15:
        raise ComparativeEvaluationConfigError("Phase 5D baseline does not reconcile with Phase 5F")
    return FullModelReuseAudit(
        row_count=len(rows),
        reference_mean_retention=observed_mean,
        full_model_rerun_count=0,
        source_artifact_sha256=_protected(config, "phase5d_runs").sha256,
        reconciled=True,
    )


def load_full_model_reference_rows(
    root: Path,
    config: ComparativeEvaluationConfig,
) -> pd.DataFrame:
    source = (root / config.full_model_source_path).resolve()
    if sha256(source.read_bytes()).hexdigest() != _protected(config, "phase5d_runs").sha256:
        raise ComparativeEvaluationConfigError("protected Phase 5D run matrix hash mismatch")
    frame = pd.read_csv(source, float_precision="round_trip")
    approved = {item.scenario_id for item in config.scenarios}
    selected = frame.loc[frame["scenario_id"].isin(approved)].copy()
    canonical_spec = _protected(config, "phase5f_canonical")
    canonical = pd.read_csv(root / canonical_spec.path, float_precision="round_trip")
    manifest_spec = _protected(config, "phase5d_manifest")
    manifest = json.loads((root / manifest_spec.path).read_text(encoding="utf-8"))
    audit = reconcile_full_model_reference(
        selected,
        config=config,
        canonical_results=canonical,
        phase5d_manifest=manifest,
    )
    selected["representation"] = "full_event_model"
    selected["execution_source"] = "phase5d_reuse"
    selected["source_artifact"] = config.full_model_source_path
    selected["source_artifact_sha256"] = audit.source_artifact_sha256
    selected["horizon_days"] = config.horizon_days
    return selected.sort_values(["scenario_id", "seed"], kind="mergesort").reset_index(drop=True)


def ablation_execution_identity(
    *,
    production_trajectory_identity: str,
    comparator_id: str,
    scenario_id: str,
    seed: int,
) -> str:
    payload = "\x00".join((
        "comparative-evaluation-ablation-v1",
        production_trajectory_identity,
        comparator_id,
        scenario_id,
        str(seed),
    )).encode("utf-8")
    return sha256(payload).hexdigest()


def _row_integrity(row: Mapping[str, object]) -> str:
    return sha256(
        json.dumps(dict(row), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def validate_ablation_payload(
    payload: Mapping[str, object],
    expected: ExpectedAblationExecution,
) -> None:
    row = payload.get("row")
    if not isinstance(row, Mapping):
        raise ComparativeEvaluationConfigError("ablation payload is partial")
    required = {
        *expected.as_dict(),
        "representation", "delivery_state_update_policy", "pairing_identity",
        "retention_rate_52w", "retained_customer_count", "total_repeat_purchases",
        "purchases_per_customer", "opportunity_conversion_rate",
        "opportunity_conversion_applicable", "opportunities_per_customer",
        "realised_delivery_count", "pending_delivery_count_at_end",
        "runtime_seconds", "peak_working_set_bytes", "completion_status",
    }
    if not required.issubset(row):
        raise ComparativeEvaluationConfigError("ablation payload is partial")
    observed_integrity = payload.get("payload_integrity_sha256")
    if not isinstance(observed_integrity, str) or observed_integrity != _row_integrity(row):
        raise ComparativeEvaluationConfigError("ablation payload integrity mismatch")
    for field, value in expected.as_dict().items():
        if row[field] != value:
            raise ComparativeEvaluationConfigError(f"ablation payload mismatch: {field}")
    if row["representation"] != "delivery_state_ablation":
        raise ComparativeEvaluationConfigError("ablation payload representation mismatch")
    if row["delivery_state_update_policy"] != "SUPPRESS_BEHAVIOURAL_EXPERIENCE_ONLY":
        raise ComparativeEvaluationConfigError("ablation payload policy mismatch")
    if row["completion_status"] != "COMPLETE":
        raise ComparativeEvaluationConfigError("ablation payload is partial")


def _prepare_ablation(
    context: Phase5CExecutionContext,
    scenario: ComparativeScenario,
    seed: int,
):
    return prepare_simulation_run(
        config=context.engine_config,
        handoff=context.handoff,
        initialization=context.initialization,
        delivery_reference=context.delivery_reference,
        scenario=ScenarioInputs(
            scenario.price_change,
            context.approved_price,
            context.handoff.delivery_sensitivity,
            scenario.delivery_shift_days,
        ),
        master_seed=seed,
        emit_final_states=False,
        trace_level=TraceLevel.NONE,
        approved_price_sensitivity=context.approved_price,
    )


def _expected_ablation(
    context: Phase5CExecutionContext,
    config: ComparativeEvaluationConfig,
    scenario: ComparativeScenario,
    seed: int,
) -> ExpectedAblationExecution:
    prepared = _prepare_ablation(context, scenario, seed)
    return ExpectedAblationExecution.from_config(
        config,
        scenario,
        seed,
        prepared.identities.trajectory_identity,
        prepared.identities.pairing_identity,
    )


def execute_ablation_run(
    context: Phase5CExecutionContext,
    scenario: ComparativeScenario,
    seed: int,
    config: ComparativeEvaluationConfig,
) -> Mapping[str, object]:
    prepared = _prepare_ablation(context, scenario, seed)
    expected = ExpectedAblationExecution.from_config(
        config,
        scenario,
        seed,
        prepared.identities.trajectory_identity,
        prepared.identities.pairing_identity,
    )
    started = time.perf_counter()
    result = run_delivery_state_ablation(prepared)
    elapsed = time.perf_counter() - started
    try:
        _, peak_working_set = windows_process_memory_bytes(os.getpid())
    except (OSError, PerformanceVerificationError):
        peak_working_set = None
    metrics = result.run_metrics
    if metrics.opportunity_to_purchase_conversion_rate is None:
        raise ComparativeEvaluationConfigError("ablation opportunity conversion is missing")
    row = {
        **expected.as_dict(),
        "representation": "delivery_state_ablation",
        "delivery_state_update_policy": "SUPPRESS_BEHAVIOURAL_EXPERIENCE_ONLY",
        "pairing_identity": result.pairing_identity,
        "retention_rate_52w": metrics.retention_rate,
        "retained_customer_count": metrics.retained_customer_count,
        "total_repeat_purchases": metrics.repeat_purchase_count,
        "purchases_per_customer": metrics.purchases_per_customer,
        "opportunity_conversion_rate": metrics.opportunity_to_purchase_conversion_rate,
        "opportunity_conversion_applicable": True,
        "opportunities_per_customer": metrics.realised_opportunity_count / metrics.initial_customer_count,
        "realised_delivery_count": metrics.realised_delivery_count,
        "pending_delivery_count_at_end": metrics.pending_delivery_count_at_end,
        "runtime_seconds": elapsed,
        "peak_working_set_bytes": peak_working_set,
        "completion_status": "COMPLETE",
    }
    return {"row": row, "payload_integrity_sha256": _row_integrity(row)}


def run_ablation_campaign(
    root: Path,
    config: ComparativeEvaluationConfig,
    context: Phase5CExecutionContext | None,
    *,
    execute_one=None,
) -> AblationCampaignResult:
    run_directory = (root / config.outputs.run_directory).resolve()
    run_directory.mkdir(parents=True, exist_ok=True)
    runner = execute_one or execute_ablation_run
    rows: list[Mapping[str, object]] = []
    new_count = 0
    resumed_count = 0
    failures = 0
    started = time.perf_counter()
    for scenario in config.scenarios:
        for seed in config.seeds:
            path = run_directory / f"{scenario.scenario_id}__{seed}.json"
            expected: ExpectedAblationExecution | None = None
            if context is not None:
                expected = _expected_ablation(context, config, scenario, seed)
            if path.exists():
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    if expected is None:
                        production_identity = str(payload["row"]["production_trajectory_identity"])
                        expected = ExpectedAblationExecution.from_config(
                            config,
                            scenario,
                            seed,
                            production_identity,
                            str(payload["row"]["pairing_identity"]),
                        )
                    validate_ablation_payload(payload, expected)
                except (KeyError, TypeError, ValueError, json.JSONDecodeError, ComparativeEvaluationConfigError):
                    payload = None
                if payload is not None:
                    rows.append(dict(payload["row"]))
                    resumed_count += 1
                    continue
            try:
                payload = runner(context, scenario, seed, config)
                if expected is None:
                    production_identity = str(payload["row"]["production_trajectory_identity"])
                    expected = ExpectedAblationExecution.from_config(
                        config,
                        scenario,
                        seed,
                        production_identity,
                        str(payload["row"]["pairing_identity"]),
                    )
                validate_ablation_payload(payload, expected)
                atomic_write_text(
                    path,
                    json.dumps(payload, sort_keys=True, allow_nan=False, indent=2) + "\n",
                )
            except Exception as exc:
                failures += 1
                failure_path = run_directory / f"{scenario.scenario_id}__{seed}.failure.json"
                atomic_write_text(
                    failure_path,
                    json.dumps({"scenario_id": scenario.scenario_id, "seed": seed, "error": repr(exc)}, sort_keys=True, indent=2) + "\n",
                )
                raise
            rows.append(dict(payload["row"]))
            new_count += 1
    return AblationCampaignResult(
        tuple(rows), new_count, resumed_count, failures, time.perf_counter() - started
    )


def _summary_stats(values: pd.Series) -> dict[str, float | int]:
    array = values.astype(float).to_numpy()
    n = len(array)
    sd = float(np.std(array, ddof=1))
    return {
        "n": n,
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "sd": sd,
        "mcse": sd / sqrt(n),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
        "q025": float(np.quantile(array, 0.025)),
        "q975": float(np.quantile(array, 0.975)),
    }


def summarize_comparative_rows(rows: pd.DataFrame) -> pd.DataFrame:
    required = {
        "representation", "scenario_id", "seed", "retention_rate_52w",
        "retained_customer_count", "total_repeat_purchases", "purchases_per_customer",
        "opportunity_conversion_rate", "opportunity_conversion_applicable",
    }
    missing = required - set(rows.columns)
    if missing:
        raise ComparativeEvaluationConfigError(f"comparative rows missing fields: {sorted(missing)}")
    if rows.duplicated(["representation", "scenario_id", "seed"]).any():
        raise ComparativeEvaluationConfigError("comparative rows contain duplicate keys")
    summaries: list[dict[str, object]] = []
    for (representation, scenario_id), group in rows.groupby(
        ["representation", "scenario_id"], sort=True
    ):
        applicable_values = group["opportunity_conversion_applicable"].fillna(False).astype(bool)
        applicable = bool(applicable_values.all())
        conversion = (
            float(group["opportunity_conversion_rate"].astype(float).mean())
            if applicable
            else np.nan
        )
        summaries.append({
            "representation": representation,
            "scenario_id": scenario_id,
            **_summary_stats(group["retention_rate_52w"]),
            "retained_customer_count_mean": float(group["retained_customer_count"].astype(float).mean()),
            "total_repeat_purchases_mean": float(group["total_repeat_purchases"].astype(float).mean()),
            "purchases_per_customer_mean": float(group["purchases_per_customer"].astype(float).mean()),
            "opportunity_conversion_applicable": applicable,
            "opportunity_conversion_rate_mean": conversion,
        })
    return pd.DataFrame(summaries).sort_values(
        ["representation", "scenario_id"], kind="mergesort"
    ).reset_index(drop=True)


def build_capability_comparison() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "representation": "full_event_model",
            "persistent_identity": True,
            "continuous_event_time": True,
            "multiple_opportunities": True,
            "multiple_repeat_purchases": True,
            "dynamic_history_state": True,
            "dynamic_delivery_state": True,
            "price_scenarios": True,
            "delivery_scenarios": True,
            "weekly_reporting": True,
            "customer_level_trace_capability": True,
        },
        {
            "representation": "cohort_bernoulli_baseline",
            "persistent_identity": True,
            "continuous_event_time": False,
            "multiple_opportunities": False,
            "multiple_repeat_purchases": False,
            "dynamic_history_state": False,
            "dynamic_delivery_state": False,
            "price_scenarios": False,
            "delivery_scenarios": False,
            "weekly_reporting": False,
            "customer_level_trace_capability": False,
        },
        {
            "representation": "delivery_state_ablation",
            "persistent_identity": True,
            "continuous_event_time": True,
            "multiple_opportunities": True,
            "multiple_repeat_purchases": True,
            "dynamic_history_state": True,
            "dynamic_delivery_state": False,
            "price_scenarios": True,
            "delivery_scenarios": True,
            "weekly_reporting": True,
            "customer_level_trace_capability": True,
        },
    ])


def _markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        rendered = []
        for value in row:
            if pd.isna(value):
                rendered.append("not applicable")
            elif isinstance(value, float):
                rendered.append(f"{value:.6f}")
            else:
                rendered.append(str(value))
        lines.append("| " + " | ".join(rendered) + " |")
    return "\n".join(lines)


def render_comparative_report(
    *,
    summary: pd.DataFrame,
    capabilities: pd.DataFrame,
    manifest: Mapping[str, object],
) -> str:
    full_retention = summary.loc[
        summary["representation"].eq("full_event_model"), ["scenario_id", "mean"]
    ].sort_values("scenario_id")
    ablation_retention = summary.loc[
        summary["representation"].eq("delivery_state_ablation"), ["scenario_id", "mean"]
    ].sort_values("scenario_id")
    retention_identical = (
        len(full_retention) == len(ablation_retention) == 5
        and full_retention["scenario_id"].tolist() == ablation_retention["scenario_id"].tolist()
        and np.array_equal(
            full_retention["mean"].to_numpy(), ablation_retention["mean"].to_numpy()
        )
    )
    null_statement = (
        "Retention was identical between the full model and delivery-state ablation "
        "in the mean summary for every one of the five scenarios. "
        "Small secondary repeat-purchase or conversion differences remain visible in the tables."
        if retention_identical
        else "Retention differed between the full model and delivery-state ablation in at least one tested scenario."
    )
    cohort_seconds = float(manifest.get("cohort_generation_seconds", 0.0))
    full_seconds = float(manifest.get("full_model_source_runtime_seconds", 0.0))
    ablation_seconds = float(manifest.get("ablation_simulator_runtime_seconds", 0.0))
    peak_bytes = manifest.get("ablation_peak_working_set_bytes")
    peak_text = "not available" if peak_bytes is None else f"{int(peak_bytes) / (1024 ** 2):.1f} MiB"
    return f"""# Comparative Baseline and Delivery-State Ablation Evaluation

## Purpose and evidence boundary

This bounded RO3 evaluation compares representational capabilities. It is not model selection, predictive validation, causal inference, expert assessment, or a Malaysian behavioural estimate.

The cohort Bernoulli probability `0.022710` is a protected Phase 5D simulated baseline reference used only for 364-day comparator alignment. It is not an empirical probability estimate and is not the Phase 4B 180-day calibration target. Each seed has one shared customer draw vector across the five scenarios; realized incidence may vary across seeds.

## Execution provenance

Exactly {manifest.get('full_model_reused_rows', 0)} protected Phase 5D rows were reused and no full-model reference run was executed. The delivery-state ablation suppresses only `lagged_delivery_difference_days` and `has_lagged_delivery_experience` updates after otherwise normal delivery realization.

CRN alignment applies to corresponding logical events with the same master seed, RNG domains, keys, and pairing identity. Genuine downstream trajectory divergence is preserved after the ablated mechanism changes behaviour; no artificial draws or events force alignment.

## Comparative results

{_markdown_table(summary)}

Cohort opportunity conversion is not applicable because that representation has no opportunity process.

### Delivery-state ablation finding

{null_statement}

## Resource and runtime evidence

- Cohort comparator generation: {cohort_seconds:.3f} seconds for 30 draw vectors and 150 analytical memberships.
- Protected full-model source runtime sum: {full_seconds:.3f} seconds for the reused 150 rows; no full-model run was executed here.
- Delivery-state ablation simulator runtime sum: {ablation_seconds:.3f} seconds; peak recorded process working set: {peak_text}.

These figures are descriptive resource evidence, not directly comparable wall-clock benchmarks: the protected full-model timings came from prior execution, while the ablation runs used resumable seed-sharded orchestration under concurrent CPU contention.

## Capability comparison

{_markdown_table(capabilities)}

## Interpretation boundary

Any null delivery-ablation result describes this implemented model and tested envelope only. It does not establish that delivery is unimportant in real customer behaviour. Greater representational capability does not establish predictive superiority.
"""


def _output_paths(root: Path, config: ComparativeEvaluationConfig) -> dict[str, Path]:
    return {name: (root / path).resolve() for name, path in config.outputs.as_paths().items()}


def run_comparative_evaluation(
    root: Path,
    config_path: Path | None = None,
    *,
    config: ComparativeEvaluationConfig | None = None,
) -> Mapping[str, object]:
    root = root.resolve()
    if config is None:
        path = config_path or root / "configs/comparative_evaluation.yaml"
        config = load_comparative_evaluation_config(path)
        config_digest = sha256(Path(path).read_bytes()).hexdigest()
    else:
        config_digest = "in_memory_test_configuration"
    before = validate_protected_inputs(root, config)
    validate_output_isolation(root, config)
    full = load_full_model_reference_rows(root, config)
    outputs = _output_paths(root, config)

    population = pd.read_csv(root / config.population_path)
    cohort_started = time.perf_counter()
    cohort = build_cohort_comparator_rows(config, population)
    cohort_seconds = time.perf_counter() - cohort_started
    phase5c = load_phase5c_config(root / "configs/phase5c_seed_stability.yaml")
    context = prepare_phase5c_execution(root, phase5c)
    campaign = run_ablation_campaign(root, config, context)
    ablation = pd.DataFrame(campaign.rows)

    full = full.copy()
    full["opportunity_conversion_applicable"] = True
    full["representation"] = "full_event_model"
    combined = pd.concat([full, cohort, ablation], ignore_index=True, sort=False)
    summary = summarize_comparative_rows(combined)
    capabilities = build_capability_comparison()

    atomic_write_dataframe_csv(outputs["cohort_runs"], cohort.sort_values(["scenario_id", "seed"]))
    atomic_write_dataframe_csv(outputs["ablation_runs"], ablation.sort_values(["scenario_id", "seed"]))
    atomic_write_dataframe_csv(outputs["summary"], summary)
    atomic_write_dataframe_csv(outputs["capability_comparison"], capabilities)
    after = validate_protected_inputs(root, config)
    if before != after:
        raise ComparativeEvaluationConfigError("protected inputs changed during evaluation")
    artifact_hashes = {
        name: sha256(outputs[name].read_bytes()).hexdigest()
        for name in ("cohort_runs", "ablation_runs", "summary", "capability_comparison")
    }
    manifest: dict[str, object] = {
        "schema_version": "1.0",
        "configuration_sha256": config_digest,
        "population_id": config.population_id,
        "population_hash": config.population_hash,
        "population_count": config.population_count,
        "horizon_days": config.horizon_days,
        "scenario_ids": [item.scenario_id for item in config.scenarios],
        "seeds": list(config.seeds),
        "full_model_reused_rows": len(full),
        "full_model_rerun_count": 0,
        "cohort_rows": len(cohort),
        "cohort_draw_count": len(config.seeds),
        "cohort_generation_seconds": cohort_seconds,
        "ablation_rows": len(ablation),
        "ablation_new_run_count": campaign.new_run_count,
        "ablation_resumed_run_count": campaign.resumed_run_count,
        "ablation_failure_count": campaign.failure_count,
        "ablation_campaign_wall_clock_seconds": campaign.wall_clock_seconds,
        "ablation_simulator_runtime_seconds": float(ablation["runtime_seconds"].sum()),
        "ablation_simulator_runtime_seconds_mean": float(ablation["runtime_seconds"].mean()),
        "ablation_simulator_runtime_seconds_median": float(ablation["runtime_seconds"].median()),
        "full_model_source_runtime_seconds": float(full["runtime_seconds"].sum()),
        "full_model_source_runtime_seconds_mean": float(full["runtime_seconds"].mean()),
        "full_model_source_runtime_seconds_median": float(full["runtime_seconds"].median()),
        "ablation_peak_working_set_bytes": (
            None if ablation["peak_working_set_bytes"].isna().all()
            else int(ablation["peak_working_set_bytes"].dropna().max())
        ),
        "protected_hashes_before": before,
        "protected_hashes_after": after,
        "generated_artifact_hashes": artifact_hashes,
        "no_alpha_calibration": True,
        "no_behavioural_refit": True,
        "no_parameter_mutation": True,
        "no_full_model_rerun": True,
    }
    report = render_comparative_report(summary=summary, capabilities=capabilities, manifest=manifest)
    atomic_write_text(outputs["manifest"], json.dumps(manifest, sort_keys=True, allow_nan=False, indent=2) + "\n")
    atomic_write_text(outputs["report"], report)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/comparative_evaluation.yaml"))
    args = parser.parse_args(argv)
    config_path = args.config if args.config.is_absolute() else args.root / args.config
    run_comparative_evaluation(args.root, config_path)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
