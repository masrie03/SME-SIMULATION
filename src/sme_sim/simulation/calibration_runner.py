"""Stage-aware Phase 4B audit runner and locked calibration boundary."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Iterable

import pandas as pd

from sme_sim.simulation.calibration_config import (
    CalibrationApprovalError,
    SimulationCalibrationConfig,
    load_simulation_calibration_config,
    require_stage_c_approval,
    build_calibration_regime_id,
)
from sme_sim.simulation.baseline_calibration import (
    AlphaCalibrationError,
    prepare_first_repeat_evaluator,
    solve_alpha_bisection,
    summarize_seed_rates,
    verify_alpha_stability,
)
from sme_sim.simulation.delivery_calibration import (
    build_delivery_pair_reference,
    build_delivery_uncertainty_set,
    fit_central_delivery_proxy,
)
from sme_sim.simulation.initialization import (
    SnapshotTarget,
    T0PopulationAudit,
    audit_initialization_population,
    build_snapshot_repeat_target,
    derive_t0,
    materialize_initialization_records,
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
    """Hash-protected outputs from the approved Stage C calibration."""

    t0: pd.Timestamp
    target: SnapshotTarget
    cohort_identity_hash: str
    initialization_rows: int
    delivery_reference_rows: int
    baseline_table: pd.DataFrame
    delivery_refit_record: dict[str, Any]
    delivery_uncertainty_table: pd.DataFrame
    handoff_manifest: dict[str, Any]
    protected_hashes_before: dict[str, str]
    protected_hashes_after: dict[str, str]
    input_integrity_passed: bool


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
    *,
    calibration_config_path: str | Path | None = None,
    temporal_path: str | Path | None = None,
    features_path: str | Path | None = None,
    orders_path: str | Path | None = None,
    temporal_robustness_path: str | Path | None = None,
    stage_b_audit_path: str | Path | None = None,
    initialization_path: str | Path | None = None,
    delivery_reference_path: str | Path | None = None,
    baseline_path: str | Path | None = None,
    delivery_refit_path: str | Path | None = None,
    delivery_uncertainty_path: str | Path | None = None,
    handoff_path: str | Path | None = None,
    report_path: str | Path | None = None,
    additional_protected_paths: Iterable[str | Path] = (),
    semantics_path: str | Path = "configs/simulation_semantics.yaml",
) -> Phase4BCalibrationResult:
    """Execute only the explicitly approved, full-cohort Stage C bridge."""

    require_stage_c_approval(config)
    if config.solver_controls is None:
        raise CalibrationApprovalError("Approved Stage C solver controls are missing.")
    required_paths = {
        "temporal_path": temporal_path, "features_path": features_path,
        "calibration_config_path": calibration_config_path,
        "orders_path": orders_path, "temporal_robustness_path": temporal_robustness_path,
        "stage_b_audit_path": stage_b_audit_path, "initialization_path": initialization_path,
        "delivery_reference_path": delivery_reference_path, "baseline_path": baseline_path,
        "delivery_refit_path": delivery_refit_path,
        "delivery_uncertainty_path": delivery_uncertainty_path,
        "handoff_path": handoff_path, "report_path": report_path,
    }
    omitted = [name for name, value in required_paths.items() if value is None]
    if omitted:
        raise ValueError("Stage C is missing required paths: " + ", ".join(omitted))
    inputs = tuple(map(Path, (
        calibration_config_path, temporal_path, features_path, orders_path, temporal_robustness_path,
        stage_b_audit_path, *additional_protected_paths,
    )))
    outputs = tuple(map(Path, (
        initialization_path, delivery_reference_path, baseline_path,
        delivery_refit_path, delivery_uncertainty_path, handoff_path, report_path,
    )))
    _validate_output_paths(outputs, inputs)
    before = _hash_paths(inputs)

    temporal = pd.read_csv(temporal_path)
    features = pd.read_csv(features_path)
    orders = pd.read_csv(orders_path)
    robustness = pd.read_csv(temporal_robustness_path)
    for column in ("episode_start_timestamp", "episode_end_timestamp", "episode_completion_timestamp"):
        temporal[column] = pd.to_datetime(temporal[column], errors="raise")
    observation_end = temporal["episode_end_timestamp"].max()
    t0 = derive_t0(observation_end, config.t0.horizon_days)
    if t0 != config.t0.approved_t0 or observation_end != config.t0.approved_observation_end:
        raise RuntimeError("Rule-derived T0/observation end does not match the approved Stage C snapshot.")
    semantics = load_simulation_semantics(semantics_path)
    population = audit_initialization_population(temporal, features, t0, semantics)
    target_recomputed = build_snapshot_repeat_target(population, temporal, config.t0.horizon_days)
    stage_b_metrics = _read_stage_b_metrics(Path(stage_b_audit_path))
    target_population = int(stage_b_metrics["target_population_count"])
    target_repeats = int(stage_b_metrics["target_repeat_customer_count"])
    target = SnapshotTarget(t0, config.t0.horizon_days, target_population, target_repeats, target_repeats / target_population)
    unresolved = int(population.exclusions["reason"].eq("latest_pre_t0_delivery_unresolved").sum())
    expected = (
        config.t0.expected_population_count,
        config.t0.expected_repeat_count,
        config.t0.expected_unresolved_exclusions,
    )
    actual = (len(population.rows), target.repeat_customer_count, unresolved)
    if actual != expected or target_recomputed != target:
        raise RuntimeError(f"Approved Stage C population/target invariants failed: expected={expected}, actual={actual}.")
    cohort_hash = _cohort_identity_hash(population.rows, t0)

    base = materialize_initialization_records(population, cooldown_days=0.0)
    initialization = base[[
        "customer_unique_id", "episode_index", "last_purchase_time", "history_state",
        "lagged_delivery_difference_days", "has_lagged_delivery_experience",
        "delivery_utility_input",
    ]].copy()
    for member in config.opportunity_registry:
        materialized = materialize_initialization_records(population, cooldown_days=member.cooldown_days)
        initialization[f"eligibility_not_before__{member.member_id}"] = materialized["eligibility_not_before"]
        initialization[f"initially_eligible__{member.member_id}"] = materialized["initially_eligible"]
    initialization["initialization_t0"] = t0
    initialization["cohort_identity_hash"] = cohort_hash

    delivery_reference = build_delivery_pair_reference(temporal, orders)
    historical = features.copy(deep=True)
    historical["signed_delivery_difference_days"] = pd.to_numeric(
        historical["index_episode_max_delivery_difference_days"], errors="coerce"
    )
    refit = fit_central_delivery_proxy(historical)
    if not refit.converged or refit.used_fallback_estimator:
        raise RuntimeError("Approved ordinary-MLE delivery refit was not usable.")
    refit_record = {
        **refit.to_record(),
        "delivery_refit_intercept_role": "NON_SIMULATOR_BASELINE",
        "simulator_relevant_parameter": "theta_delivery_signed_days",
        "source_observable_rows": int(historical["primary_outcome_observable"].eq(True).sum()),
    }
    uncertainty = build_delivery_uncertainty_set(refit, robustness)
    uncertainty_table = build_delivery_uncertainty_table(uncertainty)

    baseline_rows: list[dict[str, Any]] = []
    controls = config.solver_controls
    all_seeds = controls.calibration_seeds + controls.verification_seeds
    for member in config.opportunity_registry:
        cohort = materialize_initialization_records(population, cooldown_days=member.cooldown_days)
        start = time.perf_counter()
        evaluator = prepare_first_repeat_evaluator(
            cohort,
            member,
            theta_delivery=refit.theta_delivery_signed_days,
            t0=t0,
            horizon_days=config.t0.horizon_days,
            available_seeds=all_seeds,
            cohort_identity_hash=cohort_hash,
        )
        preparation_seconds = time.perf_counter() - start
        regime_id = build_calibration_regime_id(
            config=config,
            t0=t0,
            cohort_identity_hash=cohort_hash,
            opportunity_member=member,
            reference_conditions=config.reference_conditions,
            delivery_sensitivity_value=refit.theta_delivery_signed_days,
            calibration_seeds=controls.calibration_seeds,
        )
        solved = solve_alpha_bisection(
            evaluator, target_rate=target.repeat_rate, controls=controls, regime_id=regime_id
        )
        replay = solve_alpha_bisection(
            evaluator, target_rate=target.repeat_rate, controls=controls, regime_id=regime_id
        )
        verification = verify_alpha_stability(
            evaluator, alpha=solved.alpha, target_rate=target.repeat_rate, controls=controls
        )
        calibration_eval = evaluator(solved.alpha, controls.calibration_seeds)
        calibration_summary = summarize_seed_rates(calibration_eval.seed_rates)
        verification_summary = summarize_seed_rates(verification.seed_rates)
        calibration_accepted = abs(calibration_eval.rate - target.repeat_rate) <= controls.rate_tolerance
        verification_accepted = abs(verification.rate - target.repeat_rate) <= controls.verification_tolerance
        reproducible = abs(replay.alpha - solved.alpha) <= controls.stability_tolerance
        accepted = calibration_accepted and verification_accepted and reproducible
        baseline_rows.append({
            "opportunity_registry_id": member.member_id,
            "opportunity_family": member.family.value,
            "opportunity_role": member.role.value,
            "cooldown_days": member.cooldown_days,
            "post_cooldown_mean_wait_days": member.mean_wait_days,
            "interval_days": member.interval_days,
            "assumption_status": "APPROVED_RESEARCHER_ASSUMPTION_NOT_EMPIRICALLY_ESTIMATED",
            "regime_id": regime_id,
            "cohort_identity_hash": cohort_hash,
            "population_count": target.population_count,
            "target_repeat_count": target.repeat_customer_count,
            "target_repeat_rate": target.repeat_rate,
            "alpha": solved.alpha,
            "iterations": solved.iterations,
            "converged": solved.converged,
            "calibration_repeat_rate": calibration_eval.rate,
            "calibration_rate_difference": calibration_eval.rate - target.repeat_rate,
            "calibration_seed_sd": calibration_summary.standard_deviation,
            "verification_repeat_rate": verification.rate,
            "verification_rate_difference": verification.rate - target.repeat_rate,
            "verification_seed_sd": verification_summary.standard_deviation,
            "verification_seed_min": verification_summary.minimum,
            "verification_seed_max": verification_summary.maximum,
            "verification_mc_interval_lower": verification_summary.interval_lower,
            "verification_mc_interval_upper": verification_summary.interval_upper,
            "calibration_accepted": calibration_accepted,
            "verification_accepted": verification_accepted,
            "reproducible": reproducible,
            "accepted": accepted,
            "preparation_seconds": preparation_seconds,
            "theta_price_reference": 0.0,
            "price_scenario_shift_reference": 0.0,
            "theta_delivery_reference": refit.theta_delivery_signed_days,
            "delivery_scenario_shift_days_reference": 0.0,
            "calibration_seed_count": len(controls.calibration_seeds),
            "verification_seed_count": len(controls.verification_seeds),
        })
    baseline_table = pd.DataFrame(baseline_rows)
    if not baseline_table["accepted"].all():
        raise AlphaCalibrationError("One or more approved opportunity regimes failed Stage C acceptance.")
    calibration_records = baseline_table.to_dict(orient="records")
    manifest = build_phase4c_handoff_manifest(
        config,
        calibration_records=calibration_records,
        delivery_refit_record=refit_record,
        acceptance_flags={
            "all_regimes_accepted": True,
            "population_target_reconciled": True,
            "ordinary_mle_clustered_refit": True,
            "intercept_alpha_separated": True,
            "same_scale_uncertainty": True,
            "price_zero_effect_reference": True,
            "protected_hashes": True,
        },
        unresolved_fields=(),
        protected_input_hashes=before,
        calibration_config_sha256=before[str(Path(calibration_config_path).resolve())],
    )
    provisional = Phase4BCalibrationResult(
        t0=t0, target=target, cohort_identity_hash=cohort_hash,
        initialization_rows=len(initialization),
        delivery_reference_rows=delivery_reference.valid_count,
        baseline_table=baseline_table,
        delivery_refit_record=refit_record,
        delivery_uncertainty_table=uncertainty_table,
        handoff_manifest=manifest,
        protected_hashes_before=before, protected_hashes_after=before,
        input_integrity_passed=True,
    )
    _atomic_csv(initialization, Path(initialization_path))
    _atomic_csv(delivery_reference.pairs, Path(delivery_reference_path))
    _atomic_csv(baseline_table, Path(baseline_path))
    _atomic_csv(pd.DataFrame([refit_record]), Path(delivery_refit_path))
    _atomic_csv(uncertainty_table, Path(delivery_uncertainty_path))
    _atomic_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", Path(handoff_path))
    _atomic_text(render_phase4b_calibration_report(provisional), Path(report_path))
    after = _hash_paths(inputs)
    if before != after:
        raise RuntimeError("Protected Phase 1–4A/Stage B evidence changed during Stage C.")
    result = Phase4BCalibrationResult(
        **{**provisional.__dict__, "protected_hashes_after": after, "input_integrity_passed": True}
    )
    _atomic_text(render_phase4b_calibration_report(result), Path(report_path))
    return result


def build_phase4c_handoff_manifest(
    config: SimulationCalibrationConfig,
    *,
    alpha: float | None = None,
    regime_id: str | None = None,
    calibration_records: list[dict[str, Any]] | None = None,
    delivery_refit_record: dict[str, Any],
    acceptance_flags: dict[str, bool],
    unresolved_fields: Iterable[str],
    protected_input_hashes: dict[str, str] | None = None,
    calibration_config_sha256: str | None = None,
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
    if not protected_input_hashes or not calibration_config_sha256:
        raise CalibrationApprovalError("Phase 4C handoff requires protected and configuration hashes.")
    if calibration_records is None:
        if alpha is None or regime_id is None:
            raise CalibrationApprovalError("Handoff requires calibration records.")
        calibration_records = [{"alpha": alpha, "regime_id": regime_id, "accepted": True}]
    if len(calibration_records) != len(config.opportunity_registry):
        raise CalibrationApprovalError("Handoff requires one accepted alpha per opportunity registry member.")
    if not all(record.get("accepted") is True for record in calibration_records):
        raise CalibrationApprovalError("Handoff cannot include an unaccepted calibration regime.")
    expected_ids = [member.member_id for member in config.opportunity_registry]
    actual_ids = [str(record.get("opportunity_registry_id")) for record in calibration_records]
    if actual_ids != expected_ids:
        raise CalibrationApprovalError("Handoff calibration registry IDs do not match the approved registry IDs.")
    regime_records: list[dict[str, Any]] = []
    for record in calibration_records:
        copied = dict(record)
        alpha_value = copied.pop("alpha")
        copied["simulation_baseline"] = {
            "alpha": alpha_value,
            "simulator_consumable": True,
            "semantic_role": "conditional_purchase_utility_intercept_per_realised_eligible_opportunity",
        }
        regime_records.append(copied)
    controls = config.solver_controls
    assert controls is not None
    return _json_safe({
        "approved": True,
        "calibration_configuration": {
            "configuration_sha256": calibration_config_sha256,
            "approval_id": config.researcher_approval.approval_id if config.researcher_approval else None,
            "t0": config.t0.approved_t0,
            "observation_end": config.t0.approved_observation_end,
            "horizon_days": config.t0.horizon_days,
            "calibration_seeds": list(controls.calibration_seeds),
            "verification_seeds": list(controls.verification_seeds),
            "reference_conditions": {
                "price_exposure": config.reference_conditions.price_exposure,
                "delivery_process": config.reference_conditions.delivery_process,
                "delivery_sensitivity": config.reference_conditions.delivery_sensitivity,
                "missing_delivery_contribution": config.reference_conditions.missing_delivery_contribution,
            },
        },
        "protected_input_hashes": dict(protected_input_hashes),
        "opportunity_regimes": regime_records,
        "delivery_refit": {
            **delivery_refit_record,
            "delivery_refit_intercept_role": "NON_SIMULATOR_BASELINE",
            "theta_delivery_signed_days_simulator_consumable": True,
        },
        "reference_price": {
            "price_scenario_shift": 0.0,
            "theta_price": 0.0,
            "interpretation": "scenario-controlled zero-effect reference, not evidence of no real-world effect",
        },
        "acceptance_flags": dict(acceptance_flags),
        "unresolved_fields": [],
    })


def build_delivery_uncertainty_table(entries: Iterable[Any]) -> pd.DataFrame:
    """Serialize the finite sensitivity set without probabilistic metadata."""

    return pd.DataFrame([
        {
            "theta_delivery_signed_days": entry.value,
            "provenance": "|".join(entry.provenance),
            "parameterization": entry.parameterization,
            "is_distribution": False,
        }
        for entry in entries
    ], columns=[
        "theta_delivery_signed_days", "provenance", "parameterization", "is_distribution"
    ])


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


def render_phase4b_calibration_report(result: Phase4BCalibrationResult) -> str:
    refit = result.delivery_refit_record
    baseline_lines = []
    for row in result.baseline_table.itertuples(index=False):
        baseline_lines.append(
            f"| {row.opportunity_registry_id} | {row.alpha:.6f} | "
            f"{row.calibration_repeat_rate:.8f} | {row.verification_repeat_rate:.8f} | "
            f"{row.iterations} | {bool(row.accepted)} |"
        )
    uncertainty_lines = [
        f"| {row.provenance} | {row.theta_delivery_signed_days:.9f} |"
        for row in result.delivery_uncertainty_table.itertuples(index=False)
    ]
    return "\n".join([
        "# Olist Phase 4B simulation-calibration bridge — final Stage C report",
        "",
        "## Evidence boundary",
        "",
        "The Brazilian Olist data provide associative proxy calibration and methodological-demonstration evidence only; these values are not Malaysian behavioural parameters or causal effects.",
        "The four opportunity processes are approved researcher assumptions, not empirically estimated opportunity processes, and no configuration is ranked or selected as a winner.",
        "",
        "## Approved snapshot target",
        "",
        f"- T0: `{result.t0.isoformat()}`",
        f"- Full initialization cohort: {result.target.population_count:,}",
        f"- Observed repeat customers in `(T0, T0+180d]`: {result.target.repeat_customer_count:,}",
        f"- Exact target rate: {result.target.repeat_rate:.12f}",
        f"- Cohort identity SHA-256: `{result.cohort_identity_hash}`",
        "",
        "## Delivery-only central proxy refit",
        "",
        f"- Eligible observations: {refit['n_observations']:,}; positives: {refit['positives']:,}; customer clusters: {refit['n_clusters']:,}",
        f"- `theta_delivery` (signed days): {refit['theta_delivery_signed_days']:.9f}",
        f"- Customer-clustered SE: {refit['theta_clustered_se']:.9f}",
        f"- 95% CI: [{refit['theta_ci_lower']:.9f}, {refit['theta_ci_upper']:.9f}]",
        f"- Nuisance regression intercept: {refit['delivery_refit_intercept']:.9f} (`NON_SIMULATOR_BASELINE`)",
        "",
        "The delivery-refit intercept is not simulator alpha and is structurally marked non-consumable. No Olist price coefficient was refitted; `theta_price=0` is a scenario-controlled reference assumption, not evidence of no real-world price effect.",
        "",
        "## Opportunity-regime alpha calibration",
        "",
        "| Registry ID | Alpha | Calibration rate | Verification rate | Iterations | Accepted |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
        *baseline_lines,
        "",
        "Each alpha is bound to its own opportunity regime and exact reference configuration. Verification seeds were not used to tune alpha. Later ordinary price/delivery sensitivity or scenario sweeps must hold alpha fixed.",
        "",
        "## Finite signed-days uncertainty set",
        "",
        "| Provenance | Signed-days coefficient |",
        "| --- | ---: |",
        *uncertainty_lines,
        "",
        "This is a finite unweighted sensitivity set, not a probability distribution. Binary-late and late-only coefficients are excluded.",
        "",
        "## Integrity and phase boundary",
        "",
        f"- Protected evidence hash-identical before/after: {result.input_integrity_passed}",
        f"- Initialization rows: {result.initialization_rows:,}",
        f"- Coherent delivery-reference rows: {result.delivery_reference_rows:,}",
        "- No Phase 4C simulator, delivery scenario experiment, nonzero price sensitivity, or Phase 5 experiment was implemented.",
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


def _read_stage_b_metrics(path: Path) -> dict[str, str]:
    frame = pd.read_csv(path, dtype=str)
    if set(frame.columns) != {"metric", "value"}:
        raise RuntimeError("Stage B audit artifact has an unexpected schema.")
    if frame["metric"].duplicated().any():
        raise RuntimeError("Stage B audit artifact contains duplicate metrics.")
    return dict(zip(frame["metric"], frame["value"], strict=True))


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(nested) for key, nested in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(nested) for nested in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item") and callable(value.item):
        return _json_safe(value.item())
    return value


def _cohort_identity_hash(rows: pd.DataFrame, t0: pd.Timestamp) -> str:
    required = ["customer_unique_id", "episode_index", "episode_start_timestamp", "index_timestamp"]
    missing = [column for column in required if column not in rows]
    if missing:
        raise RuntimeError("Initialization cohort identity fields are missing: " + ", ".join(missing))
    ordered = rows[required].sort_values(required[:2], kind="mergesort").copy()
    for column in ("episode_start_timestamp", "index_timestamp"):
        ordered[column] = pd.to_datetime(ordered[column], errors="raise").map(lambda value: value.isoformat())
    payload = {
        "t0": pd.Timestamp(t0).isoformat(),
        "rows": ordered.astype(str).to_dict(orient="records"),
    }
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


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
            protected = [root / path for path in config.protected_inputs.values()]
            result = run_phase4b_calibration(
                config,
                calibration_config_path=args.config,
                temporal_path=root / config.protected_inputs["temporal_index"],
                features_path=root / config.protected_inputs["historical_features"],
                orders_path=root / config.protected_inputs["orders"],
                temporal_robustness_path=root / config.protected_inputs["phase3c_temporal"],
                stage_b_audit_path=root / config.protected_inputs["phase4b_stage_b_audit"],
                initialization_path=root / config.outputs["initialization"],
                delivery_reference_path=root / config.outputs["delivery_reference"],
                baseline_path=root / config.outputs["baseline_calibration"],
                delivery_refit_path=root / config.outputs["delivery_refit"],
                delivery_uncertainty_path=root / config.outputs["delivery_uncertainty"],
                handoff_path=root / config.outputs["handoff_manifest"],
                report_path=root / config.outputs["draft_report"],
                additional_protected_paths=[
                    path for path in protected
                    if path not in {
                        root / config.protected_inputs["temporal_index"],
                        root / config.protected_inputs["historical_features"],
                        root / config.protected_inputs["orders"],
                        root / config.protected_inputs["phase3c_temporal"],
                        root / config.protected_inputs["phase4b_stage_b_audit"],
                    }
                ],
                semantics_path=root / config.protected_inputs["phase4a_semantics"],
            )
        except CalibrationApprovalError as exc:
            print(f"researcher review required before Stage C: {exc}", file=sys.stderr)
            return 2
        print(f"Phase 4B Stage C completed for {len(result.baseline_table)} opportunity regimes")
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
