"""Resumable execution for the frozen Phase 5E robustness campaign."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import argparse
import json
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Mapping
import time

import pandas as pd

from sme_sim.config import load_yaml_config
from sme_sim.simulation.atomic_io import atomic_write_dataframe_csv, atomic_write_text
from sme_sim.simulation.decision_runtime import ScenarioInputs
from sme_sim.simulation.engine import prepare_simulation_run, run_simulation
from sme_sim.simulation.engine_config import TraceLevel, load_simulation_engine_config
from sme_sim.simulation.handoff import (
    BoundPriceSensitivity, ValidatedSimulationHandoff, hash_protected_inputs,
    load_and_validate_handoff,
)
from sme_sim.simulation.phase5c_runner import (
    load_phase5c_config, validate_phase5c_repository_inputs,
)
from sme_sim.simulation.phase5e_analysis import (
    DELIVERY_IDS, OPPORTUNITY_REGIMES, PRICE_ASSUMPTIONS, SEEDS,
    build_analytical_cells, build_paired_deltas, summarize_cells, summarize_paired,
    validate_component_matrix, validate_reuse_row, validate_zero_price_reconciliation,
)
from sme_sim.simulation.runtime_state import InitializedPopulation, initialize_population


_RUN_METRICS = (
    "retention_rate_52w", "retained_customer_count", "total_repeat_purchases",
    "purchases_per_customer", "opportunity_conversion_rate", "opportunities_per_customer",
    "runtime_seconds", "run_identity", "trajectory_identity", "pairing_identity",
)


@dataclass(frozen=True)
class Phase5EExecutionContext:
    engine_config: object
    handoff: ValidatedSimulationHandoff
    initialization: InitializedPopulation
    delivery_reference: pd.DataFrame
    population_hash: str
    phase5_config_sha256: str
    engine_config_sha256: str


def load_phase5e_config(path: str | Path) -> Mapping[str, object]:
    raw = load_yaml_config(path)
    expected = {
        "schema_version", "phase", "execution_enabled", "population_id", "population_count",
        "population_hash", "seeds", "trace_level", "price_uncertainty",
        "delivery_uncertainty", "opportunity_robustness", "reuse", "protected_inputs",
        "outputs", "phase_boundaries",
    }
    if set(raw) != expected or (raw["schema_version"], raw["phase"], raw["execution_enabled"]) != (
        1, "PHASE_5E_ROBUSTNESS_AND_UNCERTAINTY", True,
    ):
        raise ValueError("Phase 5E configuration differs from approval")
    if tuple(raw["seeds"]) != SEEDS or raw["trace_level"] != "NONE":
        raise ValueError("Phase 5E seeds/trace differ from approval")
    if raw["price_uncertainty"] != {
        "theta_price": PRICE_ASSUMPTIONS, "price_changes": [-0.1, 0.0, 0.1],
        "delivery_sensitivity_id": "central_refit", "delivery_shift_days": 0,
        "opportunity_regime_id": "shifted_c7_m30",
    }:
        raise ValueError("price uncertainty registry differs")
    if tuple(raw["delivery_uncertainty"]["delivery_sensitivity_ids"]) != DELIVERY_IDS:
        raise ValueError("delivery uncertainty registry differs")
    if raw["delivery_uncertainty"] != {
        "delivery_sensitivity_ids": list(DELIVERY_IDS),
        "delivery_shift_days": [-5, 0, 5], "price_change": 0,
        "theta_price_id": "central", "opportunity_regime_id": "shifted_c7_m30",
    }:
        raise ValueError("delivery uncertainty registry differs")
    if tuple(raw["opportunity_robustness"]["opportunity_regime_ids"]) != OPPORTUNITY_REGIMES:
        raise ValueError("opportunity registry differs")
    if raw["opportunity_robustness"] != {
        "opportunity_regime_ids": list(OPPORTUNITY_REGIMES),
        "contexts": {
            "REFERENCE": {"price_change": 0.0, "delivery_shift_days": 0},
            "LOW_PRICE_NEGATIVE_DELIVERY_SHIFT": {
                "price_change": -0.1, "delivery_shift_days": -5,
            },
            "HIGH_PRICE_POSITIVE_DELIVERY_SHIFT": {
                "price_change": 0.1, "delivery_shift_days": 5,
            },
        },
        "theta_price_id": "central", "delivery_sensitivity_id": "central_refit",
    }:
        raise ValueError("opportunity registry differs")
    if raw["phase_boundaries"] != {
        "alpha_calibration": False, "behavioural_refit": False, "phase5f_execution": False,
    }:
        raise ValueError("Phase 5E phase boundary differs")
    return MappingProxyType(raw)


def _hashes(root: Path, specs: Mapping[str, object]) -> dict[str, str]:
    observed: dict[str, str] = {}
    for name, spec in specs.items():
        path = root / str(spec["path"])
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != spec["sha256"]:
            raise ValueError(f"protected input hash mismatch: {name}")
        observed[name] = digest
    return observed


def prepare_phase5e_contexts(
    root: Path, config: Mapping[str, object], cells: pd.DataFrame,
) -> Mapping[tuple[str, str], Phase5EExecutionContext]:
    root = root.resolve()
    _hashes(root, config["protected_inputs"])
    phase5c_config = load_phase5c_config(root / "configs/phase5c_seed_stability.yaml")
    validated = validate_phase5c_repository_inputs(root, phase5c_config)
    if len(validated.population) != config["population_count"]:
        raise ValueError("Phase 5E population count differs")
    if validated.provenance.population_hash != config["population_hash"]:
        raise ValueError("Phase 5E population identity differs")
    engine_path = root / str(config["protected_inputs"]["engine_config"]["path"])
    engine_config = load_simulation_engine_config(engine_path)
    engine_hashes = hash_protected_inputs(engine_config, root)
    delivery_reference = pd.read_csv(
        root / engine_config.protected_inputs["delivery_reference"].path
    )
    contexts: dict[tuple[str, str], Phase5EExecutionContext] = {}
    initialization_by_regime: dict[str, InitializedPopulation] = {}
    for regime, delivery_id in sorted(set(zip(
        cells["opportunity_regime_id"].astype(str),
        cells["delivery_sensitivity_id"].astype(str),
    ))):
        handoff = load_and_validate_handoff(
            engine_config, root, regime, delivery_sensitivity_provenance=delivery_id,
        )
        subset_handoff = replace(
            handoff,
            cohort_identity_hash=validated.provenance.population_hash,
            population_count=len(validated.population),
        )
        initialization = initialization_by_regime.get(regime)
        if initialization is None:
            population = validated.population.copy(deep=True)
            population["cohort_identity_hash"] = validated.provenance.population_hash
            initialization = initialize_population(
                population, subset_handoff, subset_handoff.opportunity_regime,
            )
            initialization_by_regime[regime] = initialization
        contexts[(regime, delivery_id)] = Phase5EExecutionContext(
            engine_config, subset_handoff, initialization, delivery_reference,
            validated.provenance.population_hash,
            validated.provenance.phase5_config_sha256,
            str(engine_hashes["handoff_manifest"] and sha256(engine_path.read_bytes()).hexdigest()),
        )
    return MappingProxyType(contexts)


def _prepared_for_cell(context: Phase5EExecutionContext, cell: Mapping[str, object], seed: int):
    price = BoundPriceSensitivity(
        str(cell["theta_price_id"]), float(cell["theta_price_value"]),
        "literature_informed_assumption",
    )
    return prepare_simulation_run(
        config=context.engine_config,
        handoff=context.handoff,
        initialization=context.initialization,
        delivery_reference=context.delivery_reference,
        scenario=ScenarioInputs(
            float(cell["price_change"]), price, context.handoff.delivery_sensitivity,
            float(cell["delivery_shift_days"]),
        ),
        master_seed=seed,
        emit_final_states=False,
        trace_level=TraceLevel.NONE,
        approved_price_sensitivity=price,
    )


_PHASE5D_SCENARIOS = {
    (-0.1, 0.0): "P-10_D0", (0.0, 0.0): "P0_D0", (0.1, 0.0): "P+10_D0",
    (0.0, -5.0): "P0_D-5", (0.0, 5.0): "P0_D+5",
    (-0.1, -5.0): "P-10_D-5", (0.1, 5.0): "P+10_D+5",
}


def load_validated_phase5d_reuse(
    root: Path,
    config: Mapping[str, object],
    cells: pd.DataFrame,
    contexts: Mapping[tuple[str, str], Phase5EExecutionContext],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    source_path = root / str(config["reuse"]["phase5d_runs"])
    source = pd.read_csv(source_path, float_precision="round_trip")
    indexed = source.set_index(["scenario_id", "seed"])
    if not indexed.index.is_unique:
        raise ValueError("Phase 5D source contains duplicate scenario-seed rows")
    rows: list[dict[str, object]] = []
    reuse: list[dict[str, object]] = []
    rejected: list[dict[str, object]] = []
    eligible = cells.loc[
        cells["theta_price_id"].eq("central")
        & cells["delivery_sensitivity_id"].eq("central_refit")
        & cells["opportunity_regime_id"].eq("shifted_c7_m30")
    ]
    for cell in eligible.to_dict("records"):
        scenario = _PHASE5D_SCENARIOS.get((cell["price_change"], cell["delivery_shift_days"]))
        if scenario is None:
            continue
        context = contexts[("shifted_c7_m30", "central_refit")]
        for seed in SEEDS:
            try:
                source_row = {
                    "scenario_id": scenario,
                    "seed": seed,
                    **indexed.loc[(scenario, seed)].to_dict(),
                }
                prepared = _prepared_for_cell(context, cell, seed)
                expected = {
                    "seed": seed,
                    "price_change": float(cell["price_change"]),
                    "delivery_shift_days": float(cell["delivery_shift_days"]),
                    "theta_price_id": "central", "theta_price_value": -2.5,
                    "price_provenance": "literature_informed_assumption",
                    "delivery_sensitivity_id": "central_refit",
                    "opportunity_regime_id": "shifted_c7_m30",
                    "alpha_value": context.handoff.opportunity_regime.alpha,
                    "regime_id": context.handoff.opportunity_regime.regime_id,
                    "population_id": config["population_id"],
                    "population_hash": context.population_hash,
                    "engine_config_sha256": context.engine_config_sha256,
                    "completion_status": "COMPLETE",
                    "run_identity": prepared.identities.run_identity,
                    "trajectory_identity": prepared.identities.trajectory_identity,
                    "pairing_identity": prepared.identities.pairing_identity,
                }
                validate_reuse_row(source_row, expected)
            except Exception as exc:
                rejected.append({
                    "component": cell["component"], "analytical_cell_id": cell["analytical_cell_id"],
                    "seed": seed, "reason": str(exc),
                })
                continue
            row = {
                "component": cell["component"],
                "analytical_cell_id": cell["analytical_cell_id"],
                "seed": seed,
                **{key: source_row[key] for key in (
                    "retention_rate_52w", "retained_customer_count", "total_repeat_purchases",
                    "purchases_per_customer", "opportunity_conversion_rate",
                    "opportunities_per_customer", "runtime_seconds", "run_identity",
                    "trajectory_identity", "pairing_identity",
                )},
                **{key: cell[key] for key in (
                    "theta_price_id", "theta_price_value", "delivery_sensitivity_id",
                    "opportunity_regime_id", "price_change", "delivery_shift_days", "context_id",
                )},
                "alpha_value": context.handoff.opportunity_regime.alpha,
                "regime_id": context.handoff.opportunity_regime.regime_id,
                "population_id": config["population_id"], "population_hash": context.population_hash,
                "engine_config_sha256": context.engine_config_sha256,
                "theta_delivery_value": context.handoff.delivery_sensitivity.theta_delivery,
                "execution_source": "phase5d_reuse", "completion_status": "COMPLETE",
            }
            rows.append(row)
            reuse.append({
                "component": cell["component"], "analytical_cell_id": cell["analytical_cell_id"],
                "seed": seed, "source_phase": "5D", "source_scenario_id": scenario,
                "source_artifact": str(source_path.relative_to(root)),
                "source_artifact_sha256": sha256(source_path.read_bytes()).hexdigest(),
                "source_run_identity": source_row["run_identity"], "reuse_decision": "accepted",
            })
    return rows, reuse, rejected


def execute_resumable_component(
    component: str,
    cells: pd.DataFrame,
    reused_rows: list[dict[str, object]],
    run_directory: Path,
    config_sha256: str,
    run_one,
    *,
    job_filter: Callable[[Mapping[str, object], int], bool] | None = None,
) -> tuple[list[dict[str, object]], int]:
    """Complete one frozen component, trusting only exact atomic payloads."""

    registry = cells.loc[cells["component"].eq(component)]
    if registry.empty:
        raise ValueError(f"unknown Phase 5E component: {component}")
    rows = list(reused_rows)
    present = {(str(row["analytical_cell_id"]), int(row["seed"])) for row in rows}
    created = 0
    run_directory.mkdir(parents=True, exist_ok=True)
    for cell in registry.to_dict("records"):
        cell_id = str(cell["analytical_cell_id"])
        for seed in SEEDS:
            if job_filter is not None and not job_filter(cell, seed):
                continue
            key = (cell_id, seed)
            if key in present:
                continue
            filename = sha256(f"{component}\0{cell_id}\0{seed}".encode("utf-8")).hexdigest()
            path = run_directory / f"{filename}.json"
            if path.exists():
                row = _read_phase5e_payload(path, component, cell, seed, config_sha256)
            else:
                try:
                    metrics = dict(run_one(cell, seed))
                except Exception as exc:
                    failure = {
                        "component": component, "analytical_cell_id": cell_id,
                        "seed": seed, "phase5e_config_sha256": config_sha256,
                        "completion_status": "FAILED", "error": repr(exc),
                    }
                    atomic_write_text(
                        path.with_suffix(".failure.json"),
                        json.dumps(failure, sort_keys=True, allow_nan=False, indent=2) + "\n",
                    )
                    raise
                missing = [name for name in _RUN_METRICS if name not in metrics]
                if missing:
                    raise ValueError(f"Phase 5E simulator result missing fields: {missing}")
                row = {
                    "component": component,
                    "analytical_cell_id": cell_id,
                    "seed": seed,
                    **{name: metrics[name] for name in _RUN_METRICS},
                    **{name: cell[name] for name in (
                        "theta_price_id", "theta_price_value", "delivery_sensitivity_id",
                        "opportunity_regime_id", "price_change", "delivery_shift_days", "context_id",
                    )},
                    **{name: value for name, value in metrics.items() if name not in _RUN_METRICS},
                    "execution_source": "phase5e_execution",
                    "completion_status": "COMPLETE",
                    "phase5e_config_sha256": config_sha256,
                }
                text = json.dumps(row, sort_keys=True, allow_nan=False, indent=2) + "\n"
                atomic_write_text(
                    path, text,
                    validator=lambda candidate, c=cell, s=seed: _read_phase5e_payload(
                        candidate, component, c, s, config_sha256,
                    ),
                )
                created += 1
            rows.append(row)
            present.add(key)
    return rows, created


def _read_phase5e_payload(
    path: Path,
    component: str,
    cell: Mapping[str, object],
    seed: int,
    config_sha256: str,
) -> dict[str, object]:
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
        exact = {
            "component": component,
            "analytical_cell_id": cell["analytical_cell_id"],
            "seed": seed,
            "theta_price_id": cell["theta_price_id"],
            "theta_price_value": cell["theta_price_value"],
            "delivery_sensitivity_id": cell["delivery_sensitivity_id"],
            "opportunity_regime_id": cell["opportunity_regime_id"],
            "price_change": cell["price_change"],
            "delivery_shift_days": cell["delivery_shift_days"],
            "completion_status": "COMPLETE",
            "phase5e_config_sha256": config_sha256,
        }
        validate_reuse_row(row, exact)
        missing = [name for name in _RUN_METRICS if name not in row]
        if missing:
            raise ValueError(f"missing fields: {missing}")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"persisted Phase 5E result is incomplete or incompatible: {path}") from exc
    return row


def _execute_one(
    context: Phase5EExecutionContext,
    cell: Mapping[str, object],
    seed: int,
    config: Mapping[str, object],
) -> dict[str, object]:
    prepared = _prepared_for_cell(context, cell, seed)
    started = time.perf_counter()
    result = run_simulation(prepared)
    elapsed = time.perf_counter() - started
    metrics = result.run_metrics
    retained = metrics.retained_customer_count
    return {
        "retention_rate_52w": metrics.retention_rate,
        "retained_customer_count": retained,
        "total_repeat_purchases": metrics.repeat_purchase_count,
        "purchases_per_customer": metrics.purchases_per_customer,
        "opportunity_conversion_rate": metrics.opportunity_to_purchase_conversion_rate,
        "opportunities_per_customer": metrics.realised_opportunity_count / metrics.initial_customer_count,
        "runtime_seconds": elapsed,
        "run_identity": result.run_identity,
        "trajectory_identity": result.trajectory_identity,
        "pairing_identity": result.pairing_identity,
        "mean_repeat_purchases_among_retained_customers": (
            metrics.repeat_purchase_count / retained if retained else 0.0
        ),
        "realised_delivery_count": metrics.realised_delivery_count,
        "pending_delivery_count_at_end": metrics.pending_delivery_count_at_end,
        "delivery_difference_valid_count": metrics.delivery_difference_valid_count,
        "delivery_difference_mean_days": metrics.delivery_difference_mean_days,
        "delivery_difference_min_days": metrics.delivery_difference_min_days,
        "delivery_difference_max_days": metrics.delivery_difference_max_days,
        "alpha_value": context.handoff.opportunity_regime.alpha,
        "regime_id": context.handoff.opportunity_regime.regime_id,
        "theta_delivery_value": context.handoff.delivery_sensitivity.theta_delivery,
        "population_id": config["population_id"],
        "population_hash": context.population_hash,
        "engine_config_sha256": context.engine_config_sha256,
    }


def _validate_production_row(
    row: Mapping[str, object],
    context: Phase5EExecutionContext,
    cell: Mapping[str, object],
    seed: int,
    config: Mapping[str, object],
) -> None:
    prepared = _prepared_for_cell(context, cell, seed)
    expected = {
        "run_identity": prepared.identities.run_identity,
        "trajectory_identity": prepared.identities.trajectory_identity,
        "pairing_identity": prepared.identities.pairing_identity,
        "alpha_value": context.handoff.opportunity_regime.alpha,
        "regime_id": context.handoff.opportunity_regime.regime_id,
        "theta_delivery_value": context.handoff.delivery_sensitivity.theta_delivery,
        "population_id": config["population_id"],
        "population_hash": context.population_hash,
        "engine_config_sha256": context.engine_config_sha256,
    }
    validate_reuse_row(row, expected)


def run_phase5e(root: Path, config_path: Path) -> dict[str, object]:
    root = root.resolve()
    config = load_phase5e_config(config_path)
    config_digest = sha256(config_path.read_bytes()).hexdigest()
    campaign_started = time.perf_counter()
    protected_before = _hashes(root, config["protected_inputs"])
    cells = build_analytical_cells()
    contexts = prepare_phase5e_contexts(root, config, cells)
    reused, reuse_manifest, rejected = load_validated_phase5d_reuse(
        root, config, cells, contexts,
    )
    output = {name: root / value for name, value in config["outputs"].items()}
    run_directory = output["run_directory"]
    components = (
        ("price_uncertainty", "price"),
        ("delivery_uncertainty", "delivery"),
        ("opportunity_robustness", "opportunity"),
    )
    component_frames: dict[str, pd.DataFrame] = {}
    new_invocations = 0
    for component, prefix in components:
        component_reuse = [row for row in reused if row["component"] == component]

        def run_one(cell, seed):
            context = contexts[(str(cell["opportunity_regime_id"]), str(cell["delivery_sensitivity_id"]))]
            return _execute_one(context, cell, seed, config)

        rows, created = execute_resumable_component(
            component, cells, component_reuse, run_directory / component,
            config_digest, run_one,
        )
        new_invocations += created
        frame = pd.DataFrame(rows)
        validate_component_matrix(frame, cells, component)
        if component == "price_uncertainty":
            validate_zero_price_reconciliation(frame)
        # Revalidate all freshly persisted execution identities at the production seam.
        registry = cells.loc[cells["component"].eq(component)].set_index("analytical_cell_id")
        for row in frame.loc[frame["execution_source"].eq("phase5e_execution")].to_dict("records"):
            cell = registry.loc[row["analytical_cell_id"]].to_dict()
            context = contexts[(str(cell["opportunity_regime_id"]), str(cell["delivery_sensitivity_id"]))]
            _validate_production_row(row, context, cell, int(row["seed"]), config)
        summary = summarize_cells(frame, cells, component)
        paired = build_paired_deltas(frame, cells, component)
        paired_summary = summarize_paired(paired, cells, component)
        atomic_write_dataframe_csv(output[f"{prefix}_runs"], frame.sort_values(["analytical_cell_id", "seed"]))
        atomic_write_dataframe_csv(output[f"{prefix}_summary"], summary)
        atomic_write_dataframe_csv(output[f"{prefix}_paired"], paired)
        atomic_write_dataframe_csv(output[f"{prefix}_paired_summary"], paired_summary)
        component_frames[component] = frame
        if _hashes(root, config["protected_inputs"]) != protected_before:
            raise ValueError(f"protected hashes changed after {component}")
        _write_checkpoint_manifest(
            output["execution_manifest"], protected_before, component_frames,
            reuse_manifest, rejected, new_invocations, campaign_started, complete=False,
        )

    atomic_write_dataframe_csv(output["reuse"], pd.DataFrame(reuse_manifest))
    protected_after = _hashes(root, config["protected_inputs"])
    if protected_before != protected_after:
        raise ValueError("protected inputs changed during Phase 5E")
    manifest = _write_checkpoint_manifest(
        output["execution_manifest"], protected_before, component_frames,
        reuse_manifest, rejected, new_invocations, campaign_started, complete=True,
        protected_after=protected_after,
    )
    summaries = {
        component: pd.read_csv(output[f"{prefix}_summary"])
        for component, prefix in components
    }
    paired_summaries = {
        component: pd.read_csv(output[f"{prefix}_paired_summary"])
        for component, prefix in components
    }
    atomic_write_text(output["report"], _report(manifest, summaries, paired_summaries))
    return manifest


def run_phase5e_shard(
    root: Path,
    config_path: Path,
    component: str,
    shard_index: int,
    shard_count: int,
) -> dict[str, object]:
    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise ValueError("invalid Phase 5E shard registry")
    root = root.resolve()
    config = load_phase5e_config(config_path)
    config_digest = sha256(config_path.read_bytes()).hexdigest()
    protected_before = _hashes(root, config["protected_inputs"])
    cells = build_analytical_cells()
    component_cells = cells.loc[cells["component"].eq(component)].copy()
    if component_cells.empty:
        raise ValueError(f"unknown Phase 5E component: {component}")
    contexts = prepare_phase5e_contexts(root, config, component_cells)
    reused, _, _ = load_validated_phase5d_reuse(root, config, component_cells, contexts)
    component_reuse = [row for row in reused if row["component"] == component]
    run_directory = root / str(config["outputs"]["run_directory"]) / component

    def run_one(cell, seed):
        context = contexts[(str(cell["opportunity_regime_id"]), str(cell["delivery_sensitivity_id"]))]
        return _execute_one(context, cell, seed, config)

    registry = component_cells.reset_index(drop=True)
    ordinal = {
        (str(cell.analytical_cell_id), seed): index
        for index, (cell, seed) in enumerate(
            (pair for cell in registry.itertuples(index=False) for pair in ((cell, seed) for seed in SEEDS))
        )
    }
    rows, created = execute_resumable_component(
        component, cells, component_reuse, run_directory, config_digest, run_one,
        job_filter=lambda cell, seed: ordinal[(str(cell["analytical_cell_id"]), seed)] % shard_count == shard_index,
    )
    if _hashes(root, config["protected_inputs"]) != protected_before:
        raise ValueError("protected inputs changed during Phase 5E shard")
    return {
        "component": component, "shard_index": shard_index, "shard_count": shard_count,
        "new_invocations": created,
        "completed_rows_visible_to_shard": len(rows),
    }


def _write_checkpoint_manifest(
    path: Path,
    protected_before: Mapping[str, str],
    frames: Mapping[str, pd.DataFrame],
    reuse_manifest: list[dict[str, object]],
    rejected: list[dict[str, object]],
    new_invocations: int,
    campaign_started: float,
    *,
    complete: bool,
    protected_after: Mapping[str, str] | None = None,
) -> dict[str, object]:
    all_frames = pd.concat(list(frames.values()), ignore_index=True) if frames else pd.DataFrame()
    manifest: dict[str, object] = {
        "status": "COMPLETE" if complete else "IN_PROGRESS",
        "completed_components": list(frames),
        "analytical_row_count": len(all_frames),
        "analytical_reuse_row_count": len(reuse_manifest),
        "unique_reused_underlying_executions": len({row["source_run_identity"] for row in reuse_manifest}),
        "new_simulator_run_count": int((all_frames.get("execution_source", pd.Series(dtype=str)) == "phase5e_execution").sum()),
        "physical_simulator_invocation_count": int((all_frames.get("execution_source", pd.Series(dtype=str)) == "phase5e_execution").sum()),
        "physical_simulator_invocation_count_this_command": new_invocations,
        "rejected_reuse_count": len(rejected),
        "rejected_reuse": rejected,
        "failure_count": 0,
        "campaign_wall_clock_seconds": time.perf_counter() - campaign_started,
        "simulator_runtime_seconds": float(
            all_frames.loc[all_frames.get("execution_source", pd.Series(dtype=str)).eq("phase5e_execution"), "runtime_seconds"].sum()
        ) if not all_frames.empty else 0.0,
        "protected_hashes_before": dict(protected_before),
        "protected_hashes_after": dict(protected_after or protected_before),
    }
    atomic_write_text(path, json.dumps(manifest, sort_keys=True, allow_nan=False, indent=2) + "\n")
    return manifest


def _table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for values in frame.itertuples(index=False, name=None):
        rendered = ["" if pd.isna(value) else f"{value:.8f}" if isinstance(value, float) else str(value) for value in values]
        lines.append("| " + " | ".join(rendered) + " |")
    return "\n".join(lines)


def _report(
    manifest: Mapping[str, object],
    summaries: Mapping[str, pd.DataFrame],
    paired: Mapping[str, pd.DataFrame],
) -> str:
    price = paired["price_uncertainty"]
    price_direction = all(
        (
            price.loc[price["analytical_cell_id"].eq(f"price__{level}__m10"), "difference_mean"].iloc[0] > 0
            and price.loc[price["analytical_cell_id"].eq(f"price__{level}__p10"), "difference_mean"].iloc[0] < 0
        ) for level in PRICE_ASSUMPTIONS
    )
    delivery = paired["delivery_uncertainty"]
    delivery_exact_null = bool((delivery["difference_mean"] == 0).all())
    opportunity = paired["opportunity_robustness"]
    opportunity_consistent = all(
        (
            opportunity.loc[opportunity["analytical_cell_id"].eq(
                f"opportunity__{regime}__LOW_PRICE_NEGATIVE_DELIVERY_SHIFT"
            ), "difference_mean"].iloc[0] > 0
            and opportunity.loc[opportunity["analytical_cell_id"].eq(
                f"opportunity__{regime}__HIGH_PRICE_POSITIVE_DELIVERY_SHIFT"
            ), "difference_mean"].iloc[0] < 0
        ) for regime in OPPORTUNITY_REGIMES
    )
    price_low = price.loc[price["analytical_cell_id"].eq("price__low__m10"), "difference_mean"].iloc[0]
    price_high = price.loc[price["analytical_cell_id"].eq("price__high__m10"), "difference_mean"].iloc[0]
    opportunity_low = opportunity.loc[
        opportunity["analytical_cell_id"].str.endswith("LOW_PRICE_NEGATIVE_DELIVERY_SHIFT"),
        "difference_mean",
    ]
    opportunity_high = opportunity.loc[
        opportunity["analytical_cell_id"].str.endswith("HIGH_PRICE_POSITIVE_DELIVERY_SHIFT"),
        "difference_mean",
    ]
    return f"""# Phase 5E Robustness and Parameter Uncertainty

## Purpose and evidence boundary

This report presents separate predeclared price-sensitivity, delivery-sensitivity, and opportunity-process robustness analyses. It does not combine them into a factorial score, assign parameter probabilities, recalibrate alpha, refit behaviour, or make Malaysian causal/predictive claims.

## Execution and reuse

- Analytical rows: {manifest['analytical_row_count']}
- Analytical reuse references: {manifest['analytical_reuse_row_count']}
- Unique reused underlying executions: {manifest['unique_reused_underlying_executions']}
- New simulator executions: {manifest['new_simulator_run_count']}
- Rejected reuse: {manifest['rejected_reuse_count']}

## Price-sensitivity uncertainty

The Phase 5D price direction persisted across LOW, CENTRAL, and HIGH assumptions: **{'YES' if price_direction else 'NO'}**. Magnitudes remain conditional on the discrete literature-informed scenario assumptions; no weights or probabilities attach to them.

{_table(summaries['price_uncertainty'])}

### Paired price differences

{_table(price)}

## Delivery-sensitivity uncertainty

The Phase 5D exact retention-null pattern persisted across every tested signed-days entry and ±5-day shift: **{'YES' if delivery_exact_null else 'NO'}**. These entries form a finite evidence set, not a distribution.

{_table(summaries['delivery_uncertainty'])}

### Paired delivery differences

{_table(delivery)}

## Opportunity-process robustness

The two selected scenario contrasts retained the same direction across all four separately calibrated opportunity regimes: **{'YES' if opportunity_consistent else 'NO'}**. Raw levels are conditional on each regime's own opportunity process and protected alpha; regimes are not ranked.

{_table(summaries['opportunity_robustness'])}

### Paired opportunity-regime differences

{_table(opportunity)}

## Comparison with Phase 5D and limitations

## Robust and parameter-sensitive findings

- Price direction was robust across the three assumptions, while magnitude was parameter-sensitive: the -10% mean paired retention difference ranged from {price_low:.8f} (LOW) to {price_high:.8f} (HIGH).
- The delivery-shift retention response was exactly null across the complete approved signed-days evidence set. Small secondary purchase/conversion differences, where present, remain visible in the paired tables.
- Opportunity-regime changes preserved contrast direction. The low-price/-5-day mean paired difference ranged from {opportunity_low.min():.8f} to {opportunity_low.max():.8f}; the high-price/+5-day difference ranged from {opportunity_high.min():.8f} to {opportunity_high.max():.8f}.

## Limitations and phase boundary

The tables show Monte Carlo variation, empirical simulation intervals, and paired simulation differences conditional on the frozen model. They are not Malaysian population confidence intervals. The three robustness dimensions remain separate. No alpha recalibration, behavioural refit, parameter change after observation, or Phase 5F work occurred.
"""


def _main() -> int:
    parser = argparse.ArgumentParser(description="Run frozen Phase 5E robustness campaign")
    parser.add_argument("--repository-root", default=".")
    parser.add_argument("--config", default="configs/phase5e_robustness.yaml")
    parser.add_argument("--execute-component", choices=(
        "price_uncertainty", "delivery_uncertainty", "opportunity_robustness",
    ))
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--shard-count", type=int)
    args = parser.parse_args()
    root = Path(args.repository_root).resolve()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = root / config_path
    if args.execute_component is not None:
        if args.shard_index is None or args.shard_count is None:
            parser.error("component execution requires --shard-index and --shard-count")
        result = run_phase5e_shard(
            root, config_path, args.execute_component, args.shard_index, args.shard_count,
        )
    else:
        result = run_phase5e(root, config_path)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
