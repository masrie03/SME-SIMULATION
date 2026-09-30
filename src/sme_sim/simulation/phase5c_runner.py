"""Atomic, resumable orchestration for the frozen Phase 5C seed decision."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Mapping
import time
import argparse

import pandas as pd

from sme_sim.config import load_yaml_config
from sme_sim.simulation.atomic_io import atomic_write_dataframe_csv, atomic_write_text
from sme_sim.simulation.decision_runtime import ScenarioInputs
from sme_sim.simulation.engine import prepare_simulation_run, run_simulation
from sme_sim.simulation.engine_config import TraceLevel, load_simulation_engine_config
from sme_sim.simulation.experiment_config import load_phase5_experiment_config
from sme_sim.simulation.handoff import (
    BoundPriceSensitivity,
    ValidatedSimulationHandoff,
    hash_protected_inputs,
    load_and_validate_handoff,
    validate_output_isolation,
)
from sme_sim.simulation.phase5c_seed_stability import (
    CHECKPOINTS,
    PRIMARY_SCENARIOS,
    Phase5CDecision,
    compute_checkpoint_summaries,
    decide_final_seed_count,
    summarize_secondary_metrics,
    validate_run_frame,
)
from sme_sim.simulation.runtime_state import InitializedPopulation, initialize_population


@dataclass(frozen=True)
class Phase5CProvenance:
    population_hash: str
    population_artifact_sha256: str
    phase5_config_sha256: str
    phase5c_config_sha256: str
    engine_config_sha256: str
    theta_price_id: str
    theta_price: float
    price_provenance: str
    delivery_sensitivity_id: str
    opportunity_registry_id: str


@dataclass(frozen=True)
class Phase5CConfig:
    scenarios: Mapping[str, tuple[float, float]]
    seeds: tuple[int, ...]
    checkpoints: tuple[int, ...]
    theta_price_id: str
    theta_price: float
    price_provenance: str
    delivery_sensitivity_id: str
    opportunity_registry_id: str
    source: Mapping[str, object]
    outputs: Mapping[str, str]
    phase5d_enabled: bool
    phase5e_enabled: bool


@dataclass(frozen=True)
class ValidatedPhase5CInputs:
    population: pd.DataFrame
    provenance: Phase5CProvenance
    protected_hashes_before: Mapping[str, str]
    protected_hashes_after: Mapping[str, str]


@dataclass(frozen=True)
class Phase5CExecutionContext:
    config: Phase5CConfig
    validated: ValidatedPhase5CInputs
    engine_config: object
    handoff: ValidatedSimulationHandoff
    initialization: InitializedPopulation
    delivery_reference: pd.DataFrame
    approved_price: BoundPriceSensitivity
    protected_hashes: Mapping[str, str]


@dataclass(frozen=True)
class Phase5CCampaignResult:
    decision: Phase5CDecision
    run_frame: pd.DataFrame
    checkpoint_statistics: pd.DataFrame
    secondary_statistics: pd.DataFrame
    total_simulator_runs: int
    new_simulator_runs: int


RunOne = Callable[[str, int], Mapping[str, object]]

_METRIC_FIELDS = (
    "retention_rate_52w",
    "purchases_per_customer",
    "opportunity_conversion_rate",
    "total_repeat_purchases",
    "retained_customer_count",
    "opportunities_per_customer",
    "runtime_seconds",
    "run_identity",
    "trajectory_identity",
    "pairing_identity",
)


def load_phase5c_config(path: str | Path) -> Phase5CConfig:
    raw = load_yaml_config(path)
    expected = {
        "schema_version", "phase", "execution_enabled", "source",
        "opportunity_registry_id", "delivery_sensitivity_id", "price_sensitivity",
        "scenarios", "seeds", "checkpoints", "absolute_tolerance", "z_95",
        "trace_level", "phase_boundaries", "outputs",
    }
    if set(raw) != expected:
        raise ValueError("Phase 5C configuration keys differ from the frozen contract")
    if (raw["schema_version"], raw["phase"], raw["execution_enabled"]) != (
        1, "PHASE_5C_SEED_STABILITY", True,
    ):
        raise ValueError("Phase 5C execution state is not approved")
    scenario_raw = raw["scenarios"]
    if not isinstance(scenario_raw, Mapping) or tuple(scenario_raw) != PRIMARY_SCENARIOS:
        raise ValueError("Phase 5C scenario registry differs from approval")
    scenarios = {
        str(name): (float(value["price_change"]), float(value["delivery_shift_days"]))
        for name, value in scenario_raw.items()
    }
    if scenarios != {
        "P0_D0": (0.0, 0.0), "P-10_D-5": (-0.1, -5.0),
        "P+10_D+5": (0.1, 5.0),
    }:
        raise ValueError("Phase 5C scenario values differ from approval")
    price = raw["price_sensitivity"]
    if not isinstance(price, Mapping) or (
        price.get("registry_id"), price.get("theta_price"), price.get("provenance_class")
    ) != ("central", -2.5, "literature_informed_assumption"):
        raise ValueError("Phase 5C price binding differs from Phase 5B")
    seeds = tuple(int(value) for value in raw["seeds"])
    checkpoints = tuple(int(value) for value in raw["checkpoints"])
    if seeds != tuple(range(51001, 51041)) or checkpoints != CHECKPOINTS:
        raise ValueError("Phase 5C seeds/checkpoints differ from the frozen rule")
    if raw["absolute_tolerance"] != 0.001 or raw["z_95"] != 1.96:
        raise ValueError("Phase 5C stopping-rule constants differ")
    if raw["trace_level"] != "NONE":
        raise ValueError("Phase 5C production trace must be NONE")
    boundaries = raw["phase_boundaries"]
    if boundaries != {
        "phase5c_execution": True, "phase5d_execution": False,
        "phase5e_execution": False, "alpha_calibration": False,
        "behavioural_refit": False,
    }:
        raise ValueError("Phase boundary registry differs from approval")
    outputs = raw["outputs"]
    if not isinstance(outputs, Mapping) or len(set(outputs.values())) != len(outputs):
        raise ValueError("Phase 5C output registry is invalid")
    return Phase5CConfig(
        MappingProxyType(scenarios), seeds, checkpoints,
        "central", -2.5, "literature_informed_assumption",
        str(raw["delivery_sensitivity_id"]), str(raw["opportunity_registry_id"]),
        MappingProxyType(dict(raw["source"])),
        MappingProxyType({str(k): str(v) for k, v in outputs.items()}),
        bool(boundaries["phase5d_execution"]), bool(boundaries["phase5e_execution"]),
    )


def validate_phase5c_repository_inputs(
    repository_root: Path, config: Phase5CConfig, *, config_path: str | Path = "configs/phase5c_seed_stability.yaml",
) -> ValidatedPhase5CInputs:
    root = repository_root.resolve()
    source = config.source
    protected = {
        "phase5_config": (str(source["phase5_config"]), str(source["phase5_config_sha256"])),
        "population": (str(source["population"]), str(source["population_artifact_sha256"])),
        "engine_config": (str(source["engine_config"]), str(source["engine_config_sha256"])),
    }
    before = _verify_hashes(root, protected)
    phase5 = load_phase5_experiment_config(root / protected["phase5_config"][0])
    if phase5.population.population_id != source["population_id"] or phase5.population.size != source["population_count"]:
        raise ValueError("Phase 5 population contract differs")
    if phase5.primary_opportunity_regime != config.opportunity_registry_id:
        raise ValueError("Phase 5 opportunity binding differs")
    entry = phase5.price_sensitivity_registry[phase5.primary_price_sensitivity]
    if (phase5.primary_price_sensitivity, entry.theta_price, entry.provenance_class) != (
        config.theta_price_id, config.theta_price, config.price_provenance,
    ):
        raise ValueError("Phase 5 price binding differs")
    population = pd.read_csv(root / protected["population"][0])
    if len(population) != int(source["population_count"]):
        raise ValueError("Phase 5 population count differs")
    if population["customer_unique_id"].astype(str).duplicated().any():
        raise ValueError("Phase 5 population identities are not unique")
    if not population["research_population_id"].astype(str).eq(source["population_id"]).all():
        raise ValueError("Phase 5 population ID differs")
    identity_hash = sha256(
        b"\x00".join(value.encode("utf-8") for value in population["customer_unique_id"].astype(str))
    ).hexdigest()
    if identity_hash != source["population_identity_sha256"]:
        raise ValueError("Phase 5 population identity hash differs")
    phase5c_hash = sha256((root / config_path).read_bytes()).hexdigest()
    provenance = Phase5CProvenance(
        identity_hash, before["population"], before["phase5_config"], phase5c_hash,
        before["engine_config"], config.theta_price_id, config.theta_price,
        config.price_provenance, config.delivery_sensitivity_id,
        config.opportunity_registry_id,
    )
    after = _verify_hashes(root, protected)
    if before != after:
        raise ValueError("protected inputs changed during validation")
    return ValidatedPhase5CInputs(
        population, provenance, MappingProxyType(before), MappingProxyType(after)
    )


def prepare_phase5c_execution(
    repository_root: Path, config: Phase5CConfig,
) -> Phase5CExecutionContext:
    root = repository_root.resolve()
    validated = validate_phase5c_repository_inputs(root, config)
    engine_config = load_simulation_engine_config(root / str(config.source["engine_config"]))
    engine_hashes = dict(hash_protected_inputs(engine_config, root))
    handoff = load_and_validate_handoff(
        engine_config, root, config.opportunity_registry_id,
        delivery_sensitivity_provenance=config.delivery_sensitivity_id,
    )
    population_hash = validated.provenance.population_hash
    subset_handoff = replace(
        handoff,
        cohort_identity_hash=population_hash,
        population_count=len(validated.population),
    )
    population_frame = validated.population.copy(deep=True)
    population_frame["cohort_identity_hash"] = population_hash
    initialization = initialize_population(
        population_frame, subset_handoff, subset_handoff.opportunity_regime
    )
    delivery_path = root / engine_config.protected_inputs["delivery_reference"].path
    delivery_reference = pd.read_csv(delivery_path)
    approved_price = BoundPriceSensitivity(
        config.theta_price_id, config.theta_price, config.price_provenance
    )
    protected = {
        **dict(validated.protected_hashes_before),
        **{f"engine:{name}": digest for name, digest in engine_hashes.items()},
    }
    return Phase5CExecutionContext(
        config, validated, engine_config, subset_handoff, initialization,
        delivery_reference, approved_price, MappingProxyType(protected),
    )


def run_phase5c(
    repository_root: Path,
    config: Phase5CConfig,
    *,
    run_one: RunOne | None = None,
) -> Phase5CCampaignResult:
    """Run the frozen three-scenario campaign and render generated evidence."""

    root = repository_root.resolve()
    context = prepare_phase5c_execution(root, config)
    outputs = {name: _resolve(root, value) for name, value in config.outputs.items()}
    protected_paths = [
        root / str(config.source["phase5_config"]),
        root / str(config.source["population"]),
        root / str(config.source["engine_config"]),
        *[root / spec.path for spec in context.engine_config.protected_inputs.values()],
    ]
    validate_output_isolation(outputs.values(), protected_paths)
    effective_runner = run_one or _production_runner(context)
    started = time.perf_counter()
    result = execute_resumable_campaign(
        run_one=effective_runner,
        run_directory=outputs["run_directory"],
        provenance=context.validated.provenance,
    )
    elapsed = time.perf_counter() - started
    atomic_write_dataframe_csv(outputs["consolidated_runs"], result.run_frame)
    atomic_write_dataframe_csv(outputs["checkpoint_statistics"], result.checkpoint_statistics)
    atomic_write_dataframe_csv(outputs["secondary_statistics"], result.secondary_statistics)
    after = prepare_phase5c_execution(root, config).protected_hashes
    if dict(context.protected_hashes) != dict(after):
        raise ValueError("protected artifacts changed during Phase 5C execution")
    decision_payload = {
        **asdict(result.decision),
        "total_simulator_runs": result.total_simulator_runs,
        "new_simulator_runs": result.new_simulator_runs,
        "campaign_wall_clock_seconds": elapsed,
        "simulator_runtime_seconds": float(result.run_frame["runtime_seconds"].sum()),
        "protected_hashes_before": dict(context.protected_hashes),
        "protected_hashes_after": dict(after),
        "scenarios": list(PRIMARY_SCENARIOS),
    }
    atomic_write_text(
        outputs["decision"],
        json.dumps(decision_payload, sort_keys=True, allow_nan=False, indent=2) + "\n",
    )
    atomic_write_text(outputs["report"], _render_report(result, decision_payload))
    return result


def _production_runner(context: Phase5CExecutionContext) -> RunOne:
    def run_one(scenario_id: str, seed: int) -> Mapping[str, object]:
        price_change, delivery_shift = context.config.scenarios[scenario_id]
        scenario = ScenarioInputs(
            price_change, context.approved_price,
            context.handoff.delivery_sensitivity, delivery_shift,
        )
        prepared = prepare_simulation_run(
            config=context.engine_config,
            handoff=context.handoff,
            initialization=context.initialization,
            delivery_reference=context.delivery_reference,
            scenario=scenario,
            master_seed=seed,
            emit_final_states=False,
            trace_level=TraceLevel.NONE,
            approved_price_sensitivity=context.approved_price,
        )
        started = time.perf_counter()
        result = run_simulation(prepared)
        elapsed = time.perf_counter() - started
        metrics = result.run_metrics
        if metrics.opportunity_to_purchase_conversion_rate is None:
            raise ValueError("production run has no opportunity conversion rate")
        return {
            "retention_rate_52w": metrics.retention_rate,
            "purchases_per_customer": metrics.purchases_per_customer,
            "opportunity_conversion_rate": metrics.opportunity_to_purchase_conversion_rate,
            "total_repeat_purchases": metrics.repeat_purchase_count,
            "retained_customer_count": metrics.retained_customer_count,
            "opportunities_per_customer": metrics.realised_opportunity_count / metrics.initial_customer_count,
            "runtime_seconds": elapsed,
            "run_identity": result.run_identity,
            "trajectory_identity": result.trajectory_identity,
            "pairing_identity": result.pairing_identity,
        }
    return run_one


def _render_report(
    result: Phase5CCampaignResult, decision_payload: Mapping[str, object],
) -> str:
    table = "\n".join(_markdown_table(result.checkpoint_statistics))
    return "\n".join([
        "# Phase 5C Seed-Stability Decision",
        "",
        "## Evidence boundary",
        "",
        "Only `P0_D0`, `P-10_D-5`, and `P+10_D+5` were executed. "
        "This phase determines the frozen seed count; it does not execute Phase 5D or Phase 5E.",
        "",
        "## Frozen stopping decision",
        "",
        f"- Final seed count: **{result.decision.final_seed_count}**",
        f"- Extended to 40: **{result.decision.extend_to_40}**",
        f"- Stability limitation: **{result.decision.stability_limitation}**",
        f"- Total simulator runs: **{result.total_simulator_runs}**",
        f"- Simulator runtime: **{float(decision_payload['simulator_runtime_seconds']):.3f} seconds**",
        "",
        "## Checkpoint statistics",
        "",
        table,
        "",
        "## Integrity and scope",
        "",
        "Protected Phase 4/5 inputs were hash-identical before and after execution. "
        "No alpha calibration, behavioural refit, Phase 5D execution, or Phase 5E execution occurred.",
        "",
    ])


def _markdown_table(frame: pd.DataFrame) -> list[str]:
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        values = []
        for value in row:
            if pd.isna(value):
                values.append("")
            elif isinstance(value, float):
                values.append(f"{value:.8f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _main() -> int:
    parser = argparse.ArgumentParser(description="Run frozen Phase 5C seed stability")
    parser.add_argument("--repository-root", default=".")
    parser.add_argument("--config", default="configs/phase5c_seed_stability.yaml")
    args = parser.parse_args()
    root = Path(args.repository_root).resolve()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = root / config_path
    config = load_phase5c_config(config_path)
    result = run_phase5c(root, config)
    print(json.dumps(asdict(result.decision), sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())


def _verify_hashes(root: Path, protected: Mapping[str, tuple[str, str]]) -> dict[str, str]:
    observed: dict[str, str] = {}
    for name, (relative, expected) in protected.items():
        path = root / relative
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"protected input hash mismatch: {name}")
        observed[name] = digest
    return observed


def execute_resumable_campaign(
    *,
    run_one: RunOne,
    run_directory: str | Path,
    provenance: Phase5CProvenance,
) -> Phase5CCampaignResult:
    """Execute only frozen checkpoint prefixes and resume exact persisted runs."""

    directory = Path(run_directory)
    directory.mkdir(parents=True, exist_ok=True)
    rows = _load_existing(directory, provenance)
    new_runs = 0
    executed: list[int] = []

    for checkpoint in CHECKPOINTS[:4]:
        new_runs += _complete_prefix(checkpoint, rows, directory, provenance, run_one)
        frame = pd.DataFrame(rows.values())
        validate_run_frame(frame)
        executed.append(checkpoint)

    statistics = compute_checkpoint_summaries(frame, executed_checkpoints=executed)
    decision = decide_final_seed_count(statistics)
    if decision.extend_to_40:
        new_runs += _complete_prefix(40, rows, directory, provenance, run_one)
        frame = pd.DataFrame(rows.values())
        validate_run_frame(frame)
        executed.append(40)
        statistics = compute_checkpoint_summaries(frame, executed_checkpoints=executed)
        decision = decide_final_seed_count(statistics)

    frame = frame.sort_values(["seed", "scenario_id"], kind="mergesort").reset_index(drop=True)
    secondary = summarize_secondary_metrics(frame, checkpoint_n=decision.final_seed_count)
    return Phase5CCampaignResult(
        decision=decision,
        run_frame=frame,
        checkpoint_statistics=statistics,
        secondary_statistics=secondary,
        total_simulator_runs=len(frame),
        new_simulator_runs=new_runs,
    )


def _complete_prefix(
    checkpoint: int,
    rows: dict[tuple[str, int], dict[str, object]],
    directory: Path,
    provenance: Phase5CProvenance,
    run_one: RunOne,
) -> int:
    created = 0
    for seed in range(51001, 51001 + checkpoint):
        for scenario_id in PRIMARY_SCENARIOS:
            key = (scenario_id, seed)
            if key in rows:
                continue
            metrics = dict(run_one(scenario_id, seed))
            row = {"scenario_id": scenario_id, "seed": seed, **asdict(provenance), **metrics}
            _validate_persisted_row(row, provenance, expected_key=key)
            path = directory / f"{scenario_id}__{seed}.json"
            atomic_write_text(
                path,
                json.dumps(row, sort_keys=True, allow_nan=False, indent=2) + "\n",
                validator=lambda candidate, p=provenance, k=key: _validate_file(candidate, p, k),
            )
            rows[key] = row
            created += 1
    return created


def _load_existing(
    directory: Path, provenance: Phase5CProvenance,
) -> dict[tuple[str, int], dict[str, object]]:
    rows: dict[tuple[str, int], dict[str, object]] = {}
    for path in sorted(directory.glob("*.json")):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            key = (str(row["scenario_id"]), int(row["seed"]))
            _validate_persisted_row(row, provenance, expected_key=key)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid persisted run: {path}") from exc
        if key in rows:
            raise ValueError(f"duplicate persisted run: {key}")
        rows[key] = row
    return rows


def _validate_file(
    path: Path, provenance: Phase5CProvenance, key: tuple[str, int],
) -> None:
    row = json.loads(path.read_text(encoding="utf-8"))
    _validate_persisted_row(row, provenance, expected_key=key)


def _validate_persisted_row(
    row: Mapping[str, object],
    provenance: Phase5CProvenance,
    *,
    expected_key: tuple[str, int],
) -> None:
    if (row.get("scenario_id"), row.get("seed")) != expected_key:
        raise ValueError("persisted run identity differs")
    if expected_key[0] not in PRIMARY_SCENARIOS or not 51001 <= expected_key[1] <= 51040:
        raise ValueError("persisted run lies outside the frozen registry")
    for field, expected in asdict(provenance).items():
        if row.get(field) != expected:
            raise ValueError(f"persisted run provenance mismatch: {field}")
    missing = [field for field in _METRIC_FIELDS if field not in row]
    if missing:
        raise ValueError(f"persisted run missing fields: {missing}")

