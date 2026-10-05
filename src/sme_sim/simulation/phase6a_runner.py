"""Configuration and execution boundary for Phase 6A pattern validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import argparse
import json
import math
import numbers
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
import time

import numpy as np
import pandas as pd

from sme_sim.config import load_yaml_config
from sme_sim.simulation.atomic_io import atomic_write_dataframe_csv, atomic_write_text
from sme_sim.simulation.decision_runtime import ScenarioInputs
from sme_sim.simulation.engine import prepare_simulation_run, run_simulation
from sme_sim.simulation.engine_config import TraceLevel
from sme_sim.simulation.handoff import validate_output_isolation
from sme_sim.simulation.phase5c_runner import (
    Phase5CExecutionContext,
    load_phase5c_config,
    prepare_phase5c_execution,
)
from sme_sim.simulation.phase6a_validation import (
    CUMULATIVE_HORIZONS,
    aggregate_pattern_evidence,
    build_empirical_agent_patterns,
    summarize_agent_patterns,
)


@dataclass(frozen=True)
class Phase6AConfig:
    t0: str
    empirical_population_count: int
    simulation_population_id: str
    simulation_population_count: int
    horizon_days: int
    cumulative_horizons: tuple[int, ...]
    scenario_id: str
    opportunity_registry_id: str
    theta_price_id: str
    theta_price: float
    price_provenance: str
    delivery_sensitivity_id: str
    seeds: tuple[int, ...]
    protected_inputs: Mapping[str, Mapping[str, str]]
    outputs: Mapping[str, str]


def load_phase6a_config(path: str | Path) -> Phase6AConfig:
    raw = load_yaml_config(path)
    expected = {
        "schema_version", "phase", "execution_enabled", "t0",
        "empirical_population_count", "simulation_population_id",
        "simulation_population_count", "empirical_horizon_days",
        "cumulative_horizons", "scenario", "trace_level", "seeds",
        "distance_metrics", "phase_boundaries", "protected_inputs", "outputs",
    }
    if set(raw) != expected or (raw["schema_version"], raw["phase"], raw["execution_enabled"]) != (
        1, "PHASE_6A_PATTERN_ORIENTED_VALIDATION", True,
    ):
        raise ValueError("Phase 6A configuration differs from approval")
    scenario = raw["scenario"]
    if scenario != {
        "scenario_id": "P0_D0", "price_change": 0.0, "delivery_shift_days": 0.0,
        "opportunity_registry_id": "shifted_c7_m30", "theta_price_id": "central",
        "theta_price": -2.5, "price_provenance": "literature_informed_assumption",
        "delivery_sensitivity_id": "central_refit",
    }:
        raise ValueError("Phase 6A baseline scenario differs from approval")
    seeds = tuple(int(value) for value in raw["seeds"])
    if seeds != tuple(range(51001, 51031)):
        raise ValueError("Phase 6A seeds differ from approval")
    horizons = tuple(int(value) for value in raw["cumulative_horizons"])
    if horizons != (30, 60, 90, 120, 180) or raw["empirical_horizon_days"] != 180:
        raise ValueError("Phase 6A horizons differ from approval")
    if raw["trace_level"] != "NONE":
        raise ValueError("Phase 6A production trace must be NONE")
    if raw["phase_boundaries"] != {
        "parameter_change": False, "alpha_calibration": False,
        "behavioural_refit": False, "scenario_expansion": False, "clustering": False,
    }:
        raise ValueError("Phase 6A boundary registry differs from approval")
    return Phase6AConfig(
        str(raw["t0"]), int(raw["empirical_population_count"]),
        str(raw["simulation_population_id"]), int(raw["simulation_population_count"]),
        int(raw["empirical_horizon_days"]), horizons, str(scenario["scenario_id"]),
        str(scenario["opportunity_registry_id"]), str(scenario["theta_price_id"]),
        float(scenario["theta_price"]), str(scenario["price_provenance"]),
        str(scenario["delivery_sensitivity_id"]), seeds,
        MappingProxyType(dict(raw["protected_inputs"])),
        MappingProxyType({str(k): str(v) for k, v in raw["outputs"].items()}),
    )


def execute_resumable_validation(
    run_directory: str | Path,
    seeds: tuple[int, ...],
    provenance: Mapping[str, object],
    run_one,
) -> list[dict[str, object]]:
    """Execute missing seed runs and trust only exact atomic completed payloads."""

    directory = Path(run_directory)
    directory.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for seed in seeds:
        filename = sha256(f"phase6a\0P0_D0\0{seed}".encode("utf-8")).hexdigest()
        path = directory / f"{filename}.json"
        if path.exists():
            row = _read_validation_payload(path, seed, provenance)
        else:
            row = dict(run_one(seed))
            _validate_validation_payload(row, seed, provenance)
            atomic_write_text(
                path,
                json.dumps(row, sort_keys=True, allow_nan=False, indent=2) + "\n",
                validator=lambda candidate, s=seed: _read_validation_payload(
                    candidate, s, provenance
                ),
            )
        rows.append(row)
    return sorted(rows, key=lambda item: int(item["seed"]))


def _read_validation_payload(
    path: Path, seed: int, provenance: Mapping[str, object]
) -> dict[str, object]:
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
        _validate_validation_payload(row, seed, provenance)
    except (json.JSONDecodeError, TypeError, ValueError, KeyError) as exc:
        raise ValueError(f"persisted Phase 6A result is incomplete or incompatible: {path}") from exc
    return row


def _validate_validation_payload(
    row: Mapping[str, object], seed: int, provenance: Mapping[str, object]
) -> None:
    for field, expected in provenance.items():
        if row.get(field) != expected:
            raise ValueError(f"Phase 6A persisted provenance mismatch: {field}")
    required = {
        "seed", "trajectory_identity", "pairing_identity", "retention_rate_52w",
        "retained_customer_count_52w", "runtime_seconds", "cumulative_rates",
        "time_to_first_days", "repeat_count_proportions", "history_state",
        "completion_status",
    }
    if set(required) - set(row):
        raise ValueError("Phase 6A persisted result is missing required fields")
    if row["seed"] != seed or row["completion_status"] != "COMPLETE":
        raise ValueError("Phase 6A persisted result identity/status differs")
    if {int(value) for value in row["cumulative_rates"].keys()} != {30, 60, 90, 120, 180}:
        raise ValueError("Phase 6A cumulative horizon registry differs")
    if set(row["repeat_count_proportions"].keys()) != {"0", "1", "2+"}:
        raise ValueError("Phase 6A repeat-count registry differs")
    if set(row["history_state"].keys()) != {"first_purchase", "returning"}:
        raise ValueError("Phase 6A history-state registry differs")


def _hashes(root: Path, protected: Mapping[str, Mapping[str, str]]) -> dict[str, str]:
    observed: dict[str, str] = {}
    for name, spec in protected.items():
        path = root / str(spec["path"])
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != str(spec["sha256"]):
            raise ValueError(f"protected input hash mismatch: {name}")
        observed[name] = digest
    return observed


def validate_phase6a_output_isolation(
    outputs: tuple[Path, ...], protected_inputs: tuple[Path, ...]
) -> None:
    """Reject direct or filesystem-level aliasing of generated and frozen evidence."""

    validate_output_isolation(outputs, protected_inputs)


def _prepare_context(root: Path, config: Phase6AConfig) -> Phase5CExecutionContext:
    phase5c = load_phase5c_config(root / "configs/phase5c_seed_stability.yaml")
    context = prepare_phase5c_execution(root, phase5c)
    if (
        config.simulation_population_count != len(context.validated.population)
        or config.simulation_population_id
        != str(context.validated.population["research_population_id"].iloc[0])
        or config.opportunity_registry_id != context.config.opportunity_registry_id
        or config.theta_price_id != context.config.theta_price_id
        or config.theta_price != context.config.theta_price
        or config.price_provenance != context.config.price_provenance
        or config.delivery_sensitivity_id != context.config.delivery_sensitivity_id
    ):
        raise ValueError("Phase 6A simulation binding differs from frozen Phase 5")
    return context


def _production_run_one(
    context: Phase5CExecutionContext,
    config: Phase6AConfig,
    provenance: Mapping[str, object],
    phase5c_baseline: pd.DataFrame,
):
    baseline = phase5c_baseline.set_index("seed")

    def run_one(seed: int) -> dict[str, object]:
        prepared = prepare_simulation_run(
            config=context.engine_config,
            handoff=context.handoff,
            initialization=context.initialization,
            delivery_reference=context.delivery_reference,
            scenario=ScenarioInputs(
                0.0, context.approved_price, context.handoff.delivery_sensitivity, 0.0
            ),
            master_seed=seed,
            emit_final_states=False,
            trace_level=TraceLevel.NONE,
            approved_price_sensitivity=context.approved_price,
            validation_horizon_days=float(config.horizon_days),
        )
        started = time.perf_counter()
        result = run_simulation(prepared)
        elapsed = time.perf_counter() - started
        if result.validation_records is None:
            raise ValueError("Phase 6A validation instrumentation is unavailable")
        agents = pd.DataFrame(asdict(record) for record in result.validation_records)
        agents = agents.rename(columns={"repeat_count": "repeat_count_180d"})
        summary = summarize_agent_patterns(agents, seed=seed)
        source = baseline.loc[seed]
        scalar_checks = {
            "retention_rate_52w": result.run_metrics.retention_rate,
            "retained_customer_count": result.run_metrics.retained_customer_count,
            "total_repeat_purchases": result.run_metrics.repeat_purchase_count,
            "trajectory_identity": result.trajectory_identity,
            "pairing_identity": result.pairing_identity,
        }
        for field, actual in scalar_checks.items():
            if actual != source[field]:
                raise ValueError(f"validation instrumentation changed Phase 5C baseline: {field}")
        return {
            **dict(provenance),
            "seed": seed,
            "trajectory_identity": result.trajectory_identity,
            "pairing_identity": result.pairing_identity,
            "retention_rate_52w": result.run_metrics.retention_rate,
            "retained_customer_count_52w": result.run_metrics.retained_customer_count,
            "runtime_seconds": elapsed,
            "cumulative_rates": {str(k): v for k, v in summary["cumulative_rates"].items()},
            "time_to_first_days": list(summary["time_to_first_days"]),
            "repeat_count_proportions": summary["repeat_count_proportions"],
            "history_state": summary["history_state"],
            "completion_status": "COMPLETE",
        }

    return run_one


def _empirical_output(summary: Mapping[str, object]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for day in CUMULATIVE_HORIZONS:
        rows.append({"pattern": "cumulative_first_repeat", "dimension": str(day), "value": summary["cumulative_rates"][day]})
    for metric, value in summarize_time_to_first_repeat(summary["time_to_first_days"]).items():
        rows.append({"pattern": "time_to_first_repeat", "dimension": metric, "value": value})
    for category, value in summary["repeat_count_proportions"].items():
        rows.append({"pattern": "repeat_count_distribution", "dimension": category, "value": value})
    for state, values in summary["history_state"].items():
        rows.append({"pattern": "history_state_repeat_rate", "dimension": state, "value": values["repeat_rate"], "count": values["population_count"]})
    return pd.DataFrame(rows)


def _simulated_output(summaries: list[dict[str, object]]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for summary in summaries:
        seed = summary["seed"]
        for day in CUMULATIVE_HORIZONS:
            rows.append({"seed": seed, "pattern": "cumulative_first_repeat", "dimension": str(day), "value": summary["cumulative_rates"][day]})
        for metric, value in summarize_time_to_first_repeat(summary["time_to_first_days"]).items():
            rows.append({"seed": seed, "pattern": "time_to_first_repeat", "dimension": metric, "value": value})
        for category, value in summary["repeat_count_proportions"].items():
            rows.append({"seed": seed, "pattern": "repeat_count_distribution", "dimension": category, "value": value})
        for state, values in summary["history_state"].items():
            rows.append({"seed": seed, "pattern": "history_state_repeat_rate", "dimension": state, "value": values["repeat_rate"], "count": values["population_count"]})
    return pd.DataFrame(rows)


def summarize_time_to_first_repeat(values):
    from sme_sim.simulation.phase6a_validation import summarize_time_to_first_repeat as summarize

    return summarize(values)


def _build_history_comparison(
    evidence: Mapping[str, object], simulated: list[dict[str, object]]
) -> pd.DataFrame:
    history = evidence["history_state_comparison"].copy()
    gaps = [
        item["history_state"]["returning"]["repeat_rate"]
        - item["history_state"]["first_purchase"]["repeat_rate"]
        for item in simulated
    ]
    gap_row = {
        "history_state": "returning_minus_first_purchase",
        "empirical_repeat_rate": evidence["empirical_history_gap"],
        "simulation_mean_repeat_rate": evidence["simulation_mean_history_gap"],
        "simulation_sd_repeat_rate": np.std(gaps, ddof=1) if len(gaps) > 1 else 0.0,
        "gap_difference_simulation_minus_empirical": evidence["history_gap_discrepancy"],
        "absolute_gap_discrepancy": abs(float(evidence["history_gap_discrepancy"])),
    }
    return pd.concat([history, pd.DataFrame([gap_row])], ignore_index=True, sort=False)


def run_phase6a(
    repository_root: Path,
    config_path: Path,
    *,
    seeds: tuple[int, ...] | None = None,
    finalize: bool = True,
) -> dict[str, object]:
    root = repository_root.resolve()
    config = load_phase6a_config(config_path)
    before = _hashes(root, config.protected_inputs)
    context = _prepare_context(root, config)
    config_hash = sha256(config_path.read_bytes()).hexdigest()
    provenance = {
        "scenario_id": "P0_D0",
        "phase6a_config_sha256": config_hash,
        "population_hash": context.validated.provenance.population_hash,
    }
    phase5c_runs = pd.read_csv(root / str(config.protected_inputs["phase5c_runs"]["path"]), float_precision="round_trip")
    baseline = phase5c_runs.loc[phase5c_runs["scenario_id"].eq("P0_D0")].copy()
    if tuple(sorted(baseline["seed"].astype(int)))[:30] != config.seeds:
        raise ValueError("Phase 5C baseline seed registry differs")
    run_one = _production_run_one(context, config, provenance, baseline)
    selected = config.seeds if seeds is None else seeds
    outputs = {name: root / value for name, value in config.outputs.items()}
    validate_phase6a_output_isolation(
        tuple(outputs.values()),
        tuple(root / str(spec["path"]) for spec in config.protected_inputs.values()),
    )
    campaign_started = time.perf_counter()
    payloads = execute_resumable_validation(outputs["run_directory"], selected, provenance, run_one)
    if not finalize:
        after = _hashes(root, config.protected_inputs)
        if before != after:
            raise ValueError("protected inputs changed during Phase 6A execution")
        return {"completed_seed_count": len(payloads), "protected_hashes": after}
    if selected != config.seeds:
        raise ValueError("final Phase 6A aggregation requires all approved seeds")

    initialization = pd.read_csv(root / str(config.protected_inputs["initialization"]["path"]))
    temporal = pd.read_csv(
        root / str(config.protected_inputs["temporal_index"]["path"]),
        usecols=["customer_unique_id", "episode_start_timestamp"],
    )
    empirical_agents = build_empirical_agent_patterns(
        initialization, temporal, t0=pd.Timestamp(config.t0), horizon_days=config.horizon_days
    )
    empirical = summarize_agent_patterns(empirical_agents)
    if empirical["population_count"] != config.empirical_population_count:
        raise ValueError("empirical Phase 4B cohort count differs")
    if sum(value >= 1 for value in empirical_agents["repeat_count_180d"]) != 589:
        raise ValueError("empirical 180-day calibration target differs")
    simulated = [
        {
            "seed": row["seed"],
            "population_count": config.simulation_population_count,
            "cumulative_rates": {int(k): v for k, v in row["cumulative_rates"].items()},
            "time_to_first_days": tuple(row["time_to_first_days"]),
            "repeat_count_proportions": row["repeat_count_proportions"],
            "history_state": row["history_state"],
        }
        for row in payloads
    ]
    evidence = aggregate_pattern_evidence(empirical, simulated)
    comparison = evidence["pattern_comparison"].copy()
    for metric in ("n", "mean", "median", "sd", "p25", "p75", "p90", "p95"):
        comparison.loc[len(comparison)] = {
            "pattern": "time_to_first_repeat", "dimension": metric,
            "evidence_role": "PATTERN_EVIDENCE",
            "empirical_value": evidence["empirical_time_summary"][metric],
            "simulation_mean": evidence["simulated_time_summary"][metric],
            "absolute_difference": evidence["simulated_time_summary"][metric] - evidence["empirical_time_summary"][metric],
        }
    history = _build_history_comparison(evidence, simulated)
    empirical_frame = _empirical_output(empirical)
    simulated_frame = _simulated_output(simulated)
    atomic_write_dataframe_csv(outputs["empirical_patterns"], empirical_frame)
    atomic_write_dataframe_csv(outputs["simulated_patterns"], simulated_frame)
    atomic_write_dataframe_csv(outputs["pattern_comparison"], comparison)
    atomic_write_dataframe_csv(outputs["history_state_comparison"], history)
    after = _hashes(root, config.protected_inputs)
    if before != after:
        raise ValueError("protected inputs changed during Phase 6A execution")
    elapsed = time.perf_counter() - campaign_started
    manifest = {
        "phase": "PHASE_6A_PATTERN_ORIENTED_VALIDATION",
        "scenario_id": "P0_D0", "seeds": list(config.seeds),
        "new_simulator_runs": len(payloads),
        "simulator_runtime_seconds": float(sum(row["runtime_seconds"] for row in payloads)),
        "campaign_wall_clock_seconds": elapsed,
        "empirical_population_count": config.empirical_population_count,
        "simulation_population_count": config.simulation_population_count,
        "wasserstein_distance_days": evidence["wasserstein_distance_days"],
        "jensen_shannon_divergence_base2": evidence["jensen_shannon_divergence"],
        "instrumentation_neutrality": "PASS",
        "protected_hashes_before": before, "protected_hashes_after": after,
        "parameters_changed": False, "clustering_used": False,
        "malaysian_predictive_validity_claimed": False,
    }
    atomic_write_text(outputs["manifest"], json.dumps(manifest, sort_keys=True, allow_nan=False, indent=2) + "\n")
    atomic_write_text(outputs["report"], _render_report(comparison, history, evidence, manifest))
    return manifest


def _render_report(comparison, history, evidence, manifest) -> str:
    def table(frame):
        def cell(value) -> str:
            if value is None or (not isinstance(value, str) and pd.isna(value)):
                return ""
            if isinstance(value, numbers.Real) and not isinstance(value, (bool, numbers.Integral)):
                return f"{float(value):.8f}" if math.isfinite(float(value)) else str(value)
            return str(value).replace("|", "\\|").replace("\n", " ")

        columns = [str(column).replace("|", "\\|") for column in frame.columns]
        lines = [
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join("---" for _ in columns) + " |",
        ]
        lines.extend(
            "| " + " | ".join(cell(value) for value in row) + " |"
            for row in frame.itertuples(index=False, name=None)
        )
        return "\n".join(lines)

    return "\n".join([
        "# Phase 6A Pattern-Oriented Empirical Validation", "",
        "## Evidence boundary", "",
        "Olist supplies Brazilian proxy-data pattern plausibility evidence only. This is not Malaysian predictive validation, causal validation, or practitioner validation. No parameter was changed or fitted.", "",
        "The planned SME/practitioner expert assessment could not be completed because of participant-access constraints. This computational extension strengthens the evaluation but is not an equivalent substitute, and RO3's expert-perceived usefulness component remains incomplete.", "",
        "## Pattern comparison", "", table(comparison), "",
        f"- Wasserstein distance for time to first repeat: **{evidence['wasserstein_distance_days']:.8f} days**",
        f"- Jensen-Shannon divergence for 0/1/2+ counts (base 2): **{evidence['jensen_shannon_divergence']:.8f}**", "",
        "The 180-day aggregate endpoint is labelled `CALIBRATION_BOUND_ENDPOINT`; it is a consistency check because alpha was calibrated to that endpoint. The 30/60/90/120-day trajectory and repeat-count structure provide the more independent pattern evidence.", "",
        "## Structural history-state comparison", "", table(history), "",
        "History state is structural-only. Any observed discrepancy is retained as a limitation and does not introduce a history-state coefficient.", "",
        "## Scope confirmation", "",
        f"Exactly {len(manifest['seeds'])} baseline seeds were evaluated with trace `NONE`. No scenario matrix, K-means, clustering, alpha recalibration, behavioural refit, or parameter change occurred.", "",
        "Computational validation does not replace an SME-practitioner usefulness assessment.", "",
    ])


def _main() -> int:
    parser = argparse.ArgumentParser(description="Run frozen Phase 6A pattern validation")
    parser.add_argument("--repository-root", default=".")
    parser.add_argument("--config", default="configs/phase6a_pattern_validation.yaml")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    root = Path(args.repository_root).resolve()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = root / config_path
    if args.seed is not None and args.seed not in range(51001, 51031):
        raise ValueError("Phase 6A seed lies outside the approved registry")
    result = run_phase6a(
        root, config_path,
        seeds=(args.seed,) if args.seed is not None else None,
        finalize=args.seed is None,
    )
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
