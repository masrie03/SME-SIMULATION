"""Stage-aware Phase 4B audit runner and locked calibration boundary."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Any, Iterable

import pandas as pd

from sme_sim.simulation.calibration_config import (
    CalibrationApprovalError,
    SimulationCalibrationConfig,
    load_simulation_calibration_config,
    require_stage_c_approval,
)
from sme_sim.simulation.initialization import (
    SnapshotTarget,
    T0PopulationAudit,
    audit_initialization_population,
    build_snapshot_repeat_target,
    derive_t0,
)
from sme_sim.simulation.opportunity import validate_candidate_assumption_table
from sme_sim.simulation.semantics import load_simulation_semantics


@dataclass(frozen=True)
class Phase4BAuditResult:
    observation_end: pd.Timestamp
    t0: pd.Timestamp
    population_audit: T0PopulationAudit
    target: SnapshotTarget
    candidate_table: pd.DataFrame
    audit_table: pd.DataFrame
    protected_hashes_before: dict[str, str]
    protected_hashes_after: dict[str, str]
    input_integrity_passed: bool
    full_cohort_feasible: bool
    stage: str = "AUDIT_ONLY"


@dataclass(frozen=True)
class Phase4BCalibrationResult:
    """Typed Stage C result boundary; no real instance is created in audit mode."""

    alpha: float
    regime_id: str
    delivery_refit_record: dict[str, Any]
    handoff_manifest: dict[str, Any]


def run_phase4b_audit(
    config: SimulationCalibrationConfig,
    *,
    temporal_path: str | Path,
    features_path: str | Path,
    candidate_table: pd.DataFrame | None,
    t0_audit_path: str | Path,
    candidate_path: str | Path,
    report_path: str | Path,
    additional_protected_paths: Iterable[str | Path] = (),
    semantics_path: str | Path = "configs/simulation_semantics.yaml",
) -> Phase4BAuditResult:
    """Run Stage B read-only evidence audit and write audit-only outputs."""

    if config.stage.value != "AUDIT_ONLY":
        raise CalibrationApprovalError("Stage B audit runner requires AUDIT_ONLY configuration.")
    temporal_path = Path(temporal_path)
    features_path = Path(features_path)
    outputs = tuple(map(Path, (t0_audit_path, candidate_path, report_path)))
    protected = (temporal_path, features_path, *map(Path, additional_protected_paths))
    _validate_output_paths(outputs, protected)
    before = _hash_paths(protected)
    temporal = pd.read_csv(temporal_path)
    features = pd.read_csv(features_path)
    for column in (
        "episode_start_timestamp", "episode_end_timestamp", "episode_completion_timestamp"
    ):
        temporal[column] = pd.to_datetime(temporal[column], errors="coerce")
    observation_end = temporal["episode_end_timestamp"].max()
    t0 = derive_t0(observation_end, config.t0.horizon_days)
    semantics = load_simulation_semantics(semantics_path)
    population = audit_initialization_population(temporal, features, t0, semantics)
    target = build_snapshot_repeat_target(population, temporal, config.t0.horizon_days)
    candidates = (
        propose_opportunity_candidates(temporal)
        if candidate_table is None
        else validate_candidate_assumption_table(candidate_table)
    )
    audit_table = _build_audit_table(observation_end, population, target)
    provisional = Phase4BAuditResult(
        observation_end=observation_end,
        t0=t0,
        population_audit=population,
        target=target,
        candidate_table=candidates,
        audit_table=audit_table,
        protected_hashes_before=before,
        protected_hashes_after=before,
        input_integrity_passed=True,
        full_cohort_feasible=True,
    )
    _atomic_csv(audit_table, outputs[0])
    _atomic_csv(candidates, outputs[1])
    _atomic_text(render_phase4b_report(provisional), outputs[2])
    after = _hash_paths(protected)
    if before != after:
        raise RuntimeError("Protected Phase 1–4A evidence changed during Phase 4B audit.")
    result = Phase4BAuditResult(
        **{**provisional.__dict__, "protected_hashes_after": after, "input_integrity_passed": before == after}
    )
    _atomic_text(render_phase4b_report(result), outputs[2])
    return result


def run_phase4b_calibration(
    config: SimulationCalibrationConfig,
    **_: Any,
) -> Phase4BCalibrationResult:
    """Guard the future Stage C entry point before any input is loaded or fit."""

    require_stage_c_approval(config)
    raise NotImplementedError(
        "Stage C orchestration remains locked until an approved numerical registry is committed."
    )


def build_phase4c_handoff_manifest(
    config: SimulationCalibrationConfig,
    *,
    alpha: float,
    regime_id: str,
    delivery_refit_record: dict[str, Any],
    acceptance_flags: dict[str, bool],
    unresolved_fields: Iterable[str],
) -> dict[str, Any]:
    """Build a handoff only for an explicitly approved, fully accepted Stage C run."""

    require_stage_c_approval(config)
    unresolved = tuple(unresolved_fields)
    if unresolved or not acceptance_flags or not all(acceptance_flags.values()):
        raise CalibrationApprovalError(
            "Phase 4C handoff requires all acceptance flags and no unresolved fields."
        )
    if delivery_refit_record.get("delivery_refit_intercept_simulator_consumable") is not False:
        raise CalibrationApprovalError("Delivery-refit intercept must be marked non-consumable.")
    return {
        "approved": True,
        "regime_id": regime_id,
        "simulation_baseline": {"alpha": alpha, "simulator_consumable": True},
        "delivery_refit": {
            **delivery_refit_record,
            "theta_delivery_signed_days_simulator_consumable": True,
        },
        "acceptance_flags": dict(acceptance_flags),
        "unresolved_fields": [],
    }


def propose_opportunity_candidates(episodes: pd.DataFrame) -> pd.DataFrame:
    """Create a small labelled assumption grid with purchase timing as context only."""

    ordered = episodes.sort_values(
        ["customer_unique_id", "episode_start_timestamp", "episode_index"], kind="mergesort"
    ).copy()
    starts = pd.to_datetime(ordered["episode_start_timestamp"], errors="raise")
    intervals = starts.groupby(ordered["customer_unique_id"], sort=False).diff().dt.total_seconds().div(86400).dropna()
    median = float(intervals.median()) if len(intervals) else float("nan")
    context = (
        f"Researcher assumption candidate; successful-purchase interval median={median:.3f} days "
        "is plausibility context only and is not an observed opportunity wait."
    )
    rows = [
        ("shifted_c7_m30", "shifted_exponential", "primary", 7.0, 30.0, None),
        ("shifted_c14_m60", "shifted_exponential", "primary", 14.0, 60.0, None),
        ("periodic_c7_i30", "deterministic_periodic", "sensitivity", 7.0, None, 30.0),
        ("periodic_c14_i60", "deterministic_periodic", "sensitivity", 14.0, None, 60.0),
    ]
    frame = pd.DataFrame(rows, columns=[
        "member_id", "family", "role", "cooldown_days", "mean_wait_days", "interval_days"
    ])
    frame["assumption_not_empirically_identified"] = True
    frame["provenance"] = context
    frame["approval_status"] = "UNAPPROVED_RESEARCHER_CANDIDATE"
    return validate_candidate_assumption_table(frame)


def render_phase4b_report(result: Phase4BAuditResult) -> str:
    exclusions = result.population_audit.exclusions
    unresolved = int(exclusions["reason"].eq("latest_pre_t0_delivery_unresolved").sum()) if len(exclusions) else 0
    rows = result.population_audit.rows
    delivery_valid = int(rows["index_episode_max_delivery_difference_days"].notna().sum())
    return "\n".join([
        "# Olist Phase 4B simulation-calibration bridge — Stage B audit draft",
        "",
        "## Evidence boundary",
        "",
        "The Brazilian Olist proxy evidence does not establish Malaysian behavioural parameters.",
        "Opportunity candidates are researcher assumptions; successful purchase timing is plausibility context, not an identified opportunity process.",
        "",
        "## snapshot-specific target and full cohort",
        "",
        f"- Observation end: `{result.observation_end.isoformat()}`",
        f"- Rule-derived T0: `{result.t0.isoformat()}`",
        f"- Retained full cohort: {len(rows):,}",
        f"- Customers excluded for an unresolved latest pre-T0 purchase: {unresolved:,}",
        f"- Lagged-delivery state available: {delivery_valid:,} / {len(rows):,}",
        f"- Snapshot-specific 180-day repeats: {result.target.repeat_customer_count:,} / {result.target.population_count:,} ({result.target.repeat_rate:.6%})",
        "",
        "No unresolved latest purchase is backdated to an older delivered state.",
        "",
        "## Calibration boundary",
        "",
        "Opportunity plausibility is not calibration. No real alpha calibration or delivery refit was run.",
        "Future alpha is configuration-bound alpha and must be recalibrated when its reference regime changes.",
        "The historical delivery nuisance refit intercept is not simulator alpha.",
        "Delivery uncertainty is a finite non-distribution signed-days sensitivity set, not a probability distribution.",
        "Price retains a zero-effect price sensitivity reference; non-zero response remains assumption-driven.",
        "Alpha remains fixed during ordinary sweeps over price/delivery sensitivity and service/input scenarios.",
        "",
        "## Researcher-review gate",
        "",
        "All numerical opportunity rows remain unapproved researcher candidates. Stage C requires explicit version-controlled approval of the registry and solver controls.",
        "There is no Phase 4C engine/scenario experiment implemented.",
        "",
        f"Protected input hashes unchanged: {result.input_integrity_passed}.",
        "",
    ])


def _build_audit_table(
    observation_end: pd.Timestamp,
    population: T0PopulationAudit,
    target: SnapshotTarget,
) -> pd.DataFrame:
    rows = population.rows
    exclusions = population.exclusions
    prior = pd.to_numeric(rows["prior_episode_count"], errors="coerce")
    values: list[tuple[str, object]] = [
        ("stage", "AUDIT_ONLY"),
        ("observation_end", observation_end.isoformat()),
        ("t0", population.cutoff.isoformat()),
        ("followup_horizon_days", target.horizon_days),
        ("source_customer_count", population.source_customer_count),
        ("pre_t0_customer_count", population.pre_t0_customer_count),
        ("initialization_cohort_count", len(rows)),
        ("excluded_count", len(exclusions)),
        ("unresolved_latest_purchase_exclusions", int(exclusions["reason"].eq("latest_pre_t0_delivery_unresolved").sum()) if len(exclusions) else 0),
        ("required_state_exclusions", int(exclusions["reason"].eq("latest_pre_t0_required_state_unavailable").sum()) if len(exclusions) else 0),
        ("first_purchase_count", int(prior.eq(0).sum())),
        ("returning_count", int(prior.ge(1).sum())),
        ("lagged_delivery_available_count", int(rows["index_episode_max_delivery_difference_days"].notna().sum())),
        ("lagged_delivery_missing_count", int(rows["index_episode_max_delivery_difference_days"].isna().sum())),
        ("target_population_count", target.population_count),
        ("target_repeat_customer_count", target.repeat_customer_count),
        ("target_repeat_rate", target.repeat_rate),
        ("full_cohort_feasible", True),
    ]
    return pd.DataFrame(values, columns=["metric", "value"])


def _hash_paths(paths: Iterable[Path]) -> dict[str, str]:
    return {str(path.resolve()): sha256(path.read_bytes()).hexdigest() for path in paths}


def _validate_output_paths(outputs: Iterable[Path], protected: Iterable[Path]) -> None:
    protected_resolved = {path.resolve() for path in protected}
    for output in outputs:
        if output.resolve() in protected_resolved:
            raise ValueError("Phase 4B output aliases protected input evidence.")


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _atomic_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "calibrate"))
    parser.add_argument("--config", type=Path, default=root / "configs/simulation_calibration.yaml")
    args = parser.parse_args(argv)
    config = load_simulation_calibration_config(args.config)
    if args.mode == "calibrate":
        try:
            run_phase4b_calibration(config)
        except CalibrationApprovalError as exc:
            print(f"researcher review required before Stage C: {exc}", file=sys.stderr)
            return 2
        return 0
    protected = [root / path for path in config.protected_inputs.values()]
    result = run_phase4b_audit(
        config,
        temporal_path=root / config.protected_inputs["temporal_index"],
        features_path=root / config.protected_inputs["historical_features"],
        candidate_table=None,
        t0_audit_path=root / config.outputs["t0_audit"],
        candidate_path=root / config.outputs["opportunity_candidates"],
        report_path=root / config.outputs["draft_report"],
        additional_protected_paths=[
            path for path in protected
            if path not in {
                root / config.protected_inputs["temporal_index"],
                root / config.protected_inputs["historical_features"],
            }
        ],
        semantics_path=root / config.protected_inputs["phase4a_semantics"],
    )
    print(f"Phase 4B Stage B audit written for T0 {result.t0.isoformat()}")
    print("researcher review required before Stage C")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
