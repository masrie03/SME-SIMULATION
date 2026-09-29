"""Hash-guarded, single-run smoke runner for the Phase 4C engine."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from typing import Sequence

import pandas as pd

from sme_sim.simulation.atomic_io import atomic_write_dataframe_csv, atomic_write_text
from sme_sim.simulation.decision_runtime import ScenarioInputs
from sme_sim.simulation.engine import prepare_simulation_run, run_simulation
from sme_sim.simulation.engine_config import load_simulation_engine_config
from sme_sim.simulation.handoff import (
    HandoffValidationError,
    ValidatedSimulationHandoff,
    hash_protected_inputs,
    load_and_validate_handoff,
    validate_output_isolation,
)
from sme_sim.simulation.results import SimulationResult
from sme_sim.simulation.runtime_state import AgentStore, InitializedPopulation
from sme_sim.simulation.semantics import HistoryState
from sme_sim.simulation.state import CustomerState


class RunnerIntegrityError(RuntimeError):
    """Raised when smoke output could mutate or outlive protected evidence."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one protected Phase 4C smoke simulation")
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/simulation_engine.yaml"))
    parser.add_argument("--opportunity-registry-id", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--synthetic-smoke", action="store_true", required=True)
    return parser


def write_simulation_outputs(
    result: SimulationResult, *, summary_path: Path, weekly_path: Path
) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    weekly_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "smoke_only": True,
        "run_identity": result.run_identity,
        "trajectory_identity": result.trajectory_identity,
        "pairing_identity": result.pairing_identity,
        "regime_id": result.regime_id,
        "cohort_identity_hash": result.cohort_identity_hash,
        "seed": result.seed,
        "horizon_days": result.horizon_days,
        "endpoint_convention": result.endpoint_convention,
        "run_metrics": asdict(result.run_metrics),
        "diagnostics": asdict(result.diagnostics),
        "protected_artifact_hashes": dict(result.artifact_hashes),
    }
    atomic_write_text(summary_path, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    atomic_write_dataframe_csv(
        weekly_path,
        pd.DataFrame([asdict(row) for row in result.weekly_metrics]),
    )


def guarded_write_outputs(
    result: SimulationResult,
    *,
    summary_path: Path,
    weekly_path: Path,
    protected_paths: tuple[Path, ...],
) -> None:
    try:
        validate_output_isolation((summary_path, weekly_path), protected_paths)
    except HandoffValidationError as exc:
        raise RunnerIntegrityError(str(exc)) from exc
    write_simulation_outputs(result, summary_path=summary_path, weekly_path=weekly_path)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = args.repository_root.resolve()
    config_path = args.config if args.config.is_absolute() else root / args.config
    config = load_simulation_engine_config(config_path)
    before = dict(hash_protected_inputs(config, root))
    handoff = load_and_validate_handoff(config, root, args.opportunity_registry_id)

    # Read both protected production inputs to verify their schemas and hashes, but
    # execute only the explicit synthetic smoke population in this Phase 4C runner.
    initialization_path = _protected_path(root, config.protected_inputs["initialization"].path)
    delivery_path = _protected_path(root, config.protected_inputs["delivery_reference"].path)
    initialization_frame = pd.read_csv(initialization_path)
    delivery_reference = pd.read_csv(delivery_path)
    if initialization_frame.empty:
        raise RunnerIntegrityError("protected initialization input is empty")

    smoke_handoff, smoke_population = _synthetic_smoke_population(handoff)
    scenario = ScenarioInputs(
        price_adjustment=0.0,
        price_sensitivity=smoke_handoff.price_sensitivity,
        delivery_sensitivity=smoke_handoff.delivery_sensitivity,
        delivery_shift_days=0.0,
    )
    prepared = prepare_simulation_run(
        config=config,
        handoff=smoke_handoff,
        initialization=smoke_population,
        delivery_reference=delivery_reference,
        scenario=scenario,
        master_seed=args.seed,
        emit_final_states=False,
    )
    result = run_simulation(prepared)
    summary = _protected_path(root, config.outputs["smoke_result"])
    weekly = _protected_path(root, config.outputs["smoke_weekly"])
    protected_paths = tuple(
        _protected_path(root, item.path) for item in config.protected_inputs.values()
    )
    guarded_write_outputs(
        result,
        summary_path=summary,
        weekly_path=weekly,
        protected_paths=protected_paths,
    )
    after = dict(hash_protected_inputs(config, root))
    if before != after:
        raise RunnerIntegrityError("protected artifact hash changed during smoke execution")
    return 0


def _synthetic_smoke_population(
    handoff: ValidatedSimulationHandoff,
) -> tuple[ValidatedSimulationHandoff, InitializedPopulation]:
    cohort_hash = "phase4c-synthetic-smoke-v1"
    # The protected conditional alphas imply a rare event. A deterministic
    # 256-agent synthetic cohort remains small while exercising successful
    # purchase and delivery paths for the documented smoke seed.
    states: dict[str, CustomerState] = {}
    for index in range(256):
        agent_id = f"smoke-{index:03d}"
        has_delivery = index % 3 != 0
        states[agent_id] = CustomerState(
            agent_id,
            HistoryState.FIRST_PURCHASE if index % 5 == 0 else HistoryState.RETURNING,
            0,
            -30.0 + float(index % 20),
            0.0,
            0,
            None if not has_delivery else float((index % 7) - 3),
            has_delivery,
        )
    smoke_handoff = replace(handoff, cohort_identity_hash=cohort_hash, population_count=len(states))
    population = InitializedPopulation(
        AgentStore(states), handoff.t0, cohort_hash, len(states),
        handoff.opportunity_regime.member_id, handoff.opportunity_regime.regime_id,
    )
    return smoke_handoff, population


def _protected_path(root: Path, configured: str) -> Path:
    path = Path(configured)
    return path if path.is_absolute() else root / path


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
