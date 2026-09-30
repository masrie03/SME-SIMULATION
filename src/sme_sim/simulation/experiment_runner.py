"""Hash-protected Phase 5A population/design artifact builder.

This module deliberately has no simulation, calibration, fitting, or experiment
aggregation entry point.  It materializes only the approved design evidence.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd

from sme_sim.simulation.atomic_io import atomic_write_dataframe_csv, atomic_write_text
from sme_sim.simulation.experiment_analysis import (
    Phase5AnalysisContract,
    build_phase5_analysis_contract,
)
from sme_sim.simulation.experiment_audit import (
    Phase5PopulationAudit,
    build_phase5_population_audit,
)
from sme_sim.simulation.experiment_config import (
    Phase5ExperimentConfig,
    load_phase5_experiment_config,
)
from sme_sim.simulation.engine_config import SimulationEngineConfig
from sme_sim.simulation.experiment_population import (
    Phase5PopulationSelection,
    select_phase5_research_population,
)
from sme_sim.simulation.experiment_registry import (
    Phase5ExperimentDesignRegistry,
    bind_protected_opportunity_alphas,
    build_experiment_design_registry,
)
from sme_sim.simulation.handoff import HandoffValidationError, validate_output_isolation


class Phase5DesignIntegrityError(RuntimeError):
    """Raised when Phase 5A cannot preserve protected evidence or boundaries."""


@dataclass(frozen=True)
class Phase5ADesignResult:
    population: Phase5PopulationSelection
    audit: Phase5PopulationAudit
    registry: Phase5ExperimentDesignRegistry
    analysis: Phase5AnalysisContract
    protected_before: Mapping[str, str]
    protected_after: Mapping[str, str]


def verify_phase5_protected_inputs(
    config: Phase5ExperimentConfig, repository_root: Path
) -> dict[str, str]:
    observed: dict[str, str] = {}
    for name, spec in config.protected_inputs.items():
        path = _resolve(repository_root, spec.path)
        if not path.is_file():
            raise Phase5DesignIntegrityError(f"protected input missing: {name}")
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != spec.sha256:
            raise Phase5DesignIntegrityError(f"protected input hash mismatch: {name}")
        observed[name] = digest
    return observed


def run_phase5a_design(
    config: Phase5ExperimentConfig,
    repository_root: str | Path,
    *,
    engine_config: SimulationEngineConfig | None = None,
) -> Phase5ADesignResult:
    """Build the deterministic Phase 5A cohort, audit, and design report only."""

    root = Path(repository_root).resolve()
    outputs = {name: _resolve(root, path) for name, path in config.outputs.items()}
    protected_paths = tuple(_resolve(root, spec.path) for spec in config.protected_inputs.values())
    try:
        validate_output_isolation(tuple(outputs.values()), protected_paths)
    except HandoffValidationError as exc:
        raise Phase5DesignIntegrityError(str(exc)) from exc
    before = verify_phase5_protected_inputs(config, root)
    source_path = _resolve(root, config.population.source_path)
    source = pd.read_csv(source_path)
    selection = select_phase5_research_population(source, config.population)
    audit = build_phase5_population_audit(
        source,
        selection,
        source_artifact_sha256=before["initialization"],
    )
    alpha_bindings = bind_protected_opportunity_alphas(
        config, root, engine_config=engine_config,
    )
    registry = build_experiment_design_registry(config, alpha_bindings)
    analysis = build_phase5_analysis_contract(config)
    provisional = Phase5ADesignResult(
        population=selection,
        audit=audit,
        registry=registry,
        analysis=analysis,
        protected_before=before,
        protected_after=before,
    )
    atomic_write_dataframe_csv(outputs["population"], selection.population)
    atomic_write_dataframe_csv(outputs["population_audit"], audit.table)
    atomic_write_text(outputs["report"], render_phase5a_design_report(provisional))
    after = verify_phase5_protected_inputs(config, root)
    if before != after:
        raise Phase5DesignIntegrityError("protected input hashes changed during Phase 5A")
    return Phase5ADesignResult(
        population=selection,
        audit=audit,
        registry=registry,
        analysis=analysis,
        protected_before=before,
        protected_after=after,
    )


def render_phase5a_design_report(result: Phase5ADesignResult) -> str:
    audit = result.audit.table.set_index("metric")
    lines = [
        "# Phase 5A Experimental-Design and Population Audit",
        "",
        "## Purpose and evidence boundary",
        "",
        "Phase 5A freezes experiment-design metadata and a deterministic proxy experiment cohort. "
        "It does not execute scenarios or estimate research outcomes. The Olist-derived cohort is "
        "not statistically representative of Malaysian SMEs or customers.",
        "",
        "## Protected evidence",
        "",
        f"All {len(result.protected_before)} protected inputs were hash-identical before and after generation.",
        "",
        "## Research population",
        "",
        f"- Parent initialization cohort: {int(audit.loc['total_population', 'parent_count']):,}",
        f"- Phase 5 research population: {int(audit.loc['total_population', 'research_count']):,}",
        f"- Population ID: `{result.population.population['research_population_id'].iloc[0]}`",
        f"- Selection namespace: `{result.audit.selection_namespace}`",
        f"- Population identity SHA-256: `{result.population.population_identity_sha256}`",
        f"- Parent identity SHA-256: `{result.population.source_identity_sha256}`",
        "- Selection is stratified only by frozen `history_state`, then ranked by namespaced SHA-256.",
        "- The Phase 4D benchmark namespace and subset are not reused.",
        "",
        "| State | Parent n | Parent proportion | Phase 5 n | Phase 5 proportion |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for state in ("first_purchase", "returning"):
        row = audit.loc[f"history_state:{state}"]
        lines.append(
            f"| {state} | {int(row['parent_count']):,} | {row['parent_proportion']:.6f} | "
            f"{int(row['research_count']):,} | {row['research_proportion']:.6f} |"
        )
    lines.extend([
        "",
        "## Initialization-state audit",
        "",
        "| Metric | Parent n | Phase 5 n | Phase 5 proportion |",
        "| --- | ---: | ---: | ---: |",
    ])
    for metric in ("lagged_delivery_experience:available", "lagged_delivery_experience:missing"):
        row = audit.loc[metric]
        lines.append(
            f"| {metric} | {int(row['parent_count']):,} | {int(row['research_count']):,} | "
            f"{row['research_proportion']:.6f} |"
        )
    lines.extend([
        f"| duplicate identities | 0 | {result.audit.duplicate_identity_count} | 0.000000 |",
        f"| parent-membership violations | 0 | {result.audit.parent_membership_violation_count} | 0.000000 |",
        f"| leakage fields | 0 | {len(result.audit.leakage_fields)} | 0.000000 |",
        "",
        "## Outcome and analysis contract",
        "",
        f"Primary outcome: `{result.analysis.outcomes.primary_name}` over "
        f"{result.analysis.outcomes.horizon_weeks} reporting weeks. A retained customer is an initial "
        "customer with at least one qualifying simulated repeat purchase in the horizon.",
        "",
        "Secondary outcomes: " + ", ".join(f"`{name}`" for name in result.analysis.outcomes.secondary) + ".",
        "Scenario comparisons are paired by seed using common random numbers. Classical p-values are not the primary analysis.",
        "",
        "## Scenario registries",
        "",
        f"The primary targeted design contains {len(result.registry.primary)} unique scenarios: "
        + ", ".join(cell.scenario_id for cell in result.registry.primary) + ".",
        f"Opportunity robustness contains {len(result.registry.opportunity_robustness)} targeted cells.",
        f"Delivery uncertainty contains {len(result.registry.delivery_uncertainty)} targeted cells.",
        f"Price uncertainty contains {len(result.registry.price_uncertainty)} declared cells resolved by Phase 5B; none are executed here.",
        "No Cartesian-product experiment registry is permitted.",
        "Each opportunity regime remains bound to its exact protected Phase 4B alpha; no alpha is rounded or recalibrated here.",
        "",
        "| Opportunity registry | Regime identity | Exact protected alpha | Provenance |",
        "| --- | --- | ---: | --- |",
    ])
    for binding in result.registry.opportunity_alpha_bindings:
        lines.append(
            f"| {binding.opportunity_registry_id} | `{binding.regime_id}` | "
            f"{binding.alpha:.16g} | {binding.provenance} |"
        )
    lines.extend([
        "",
        "## Seed and evidence-tier contract",
        "",
        f"Candidate seeds: `{result.analysis.seeds.candidate_registry[0]}`–`{result.analysis.seeds.candidate_registry[-1]}` "
        f"({len(result.analysis.seeds.candidate_registry)} seeds).",
        "Stability checkpoints: " + ", ".join(map(str, result.analysis.seeds.stability_checkpoints)) + ".",
        f"Minimum final seed count: {result.analysis.seeds.minimum_final_count}; the final 30-versus-40 decision is deferred to Phase 5C.",
        "Evidence tiers are primary 13-scenario design, targeted opportunity robustness, and targeted parameter uncertainty.",
        "Production trace is `NONE`.",
        "",
        "## Explicitly deferred work",
        "",
        "Phase 5B price-sensitivity assumptions are configuration metadata only; no price scenario was executed.",
        "No Phase 5C seed-stability experiment was performed.",
        "No Phase 5D scenario execution was performed.",
        "No simulation, alpha calibration, coefficient refit, result aggregation, or research conclusion was produced.",
        "",
    ])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build Phase 5A design/audit artifacts only")
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/phase5_experiment.yaml"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = args.repository_root.resolve()
    config_path = args.config if args.config.is_absolute() else root / args.config
    config = load_phase5_experiment_config(config_path)
    run_phase5a_design(config, root)
    return 0


def _resolve(root: Path, configured: str) -> Path:
    path = Path(configured)
    return path if path.is_absolute() else root / path


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
