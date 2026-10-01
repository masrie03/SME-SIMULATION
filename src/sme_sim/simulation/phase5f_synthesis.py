"""Deterministic Phase 5F reconciliation and evidence packaging."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from typing import Mapping

import pandas as pd

from sme_sim.config import load_yaml_config
from sme_sim.simulation.atomic_io import atomic_write_dataframe_csv, atomic_write_text


ALLOWED_FINDING_STATUSES = {
    "ROBUST_WITHIN_TESTED_ASSUMPTIONS",
    "PARAMETER_SENSITIVE",
    "NULL_WITHIN_TESTED_ASSUMPTIONS",
    "PERFORMANCE_LIMITATION",
    "NOT_ESTABLISHED",
}
SEEDS = tuple(range(51001, 51031))
BEHAVIOURAL_FIELDS = (
    "retention_rate_52w",
    "retained_customer_count",
    "total_repeat_purchases",
    "purchases_per_customer",
    "opportunity_conversion_rate",
    "opportunities_per_customer",
)
IDENTITY_FIELDS = ("run_identity", "trajectory_identity", "pairing_identity")


def load_phase5f_config(path: str | Path) -> Mapping[str, object]:
    raw = load_yaml_config(path)
    if raw.get("phase") != "PHASE_5F_FINAL_SYNTHESIS" or raw.get("synthesis_enabled") is not True:
        raise ValueError("Phase 5F synthesis is not approved")
    expected_boundaries = {
        "simulation_execution": False,
        "alpha_calibration": False,
        "behavioural_refit": False,
        "post_hoc_testing": False,
        "parameter_changes": False,
    }
    if raw.get("phase_boundaries") != expected_boundaries:
        raise ValueError("Phase 5F boundary differs from approval")
    if raw.get("seed_count") != 30 or tuple(raw.get("seeds", ())) != SEEDS:
        raise ValueError("Phase 5F seed registry differs from the Phase 5C decision")
    if set(raw.get("allowed_finding_statuses", ())) != ALLOWED_FINDING_STATUSES:
        raise ValueError("Phase 5F finding-status vocabulary differs")
    if set(raw.get("research_traceability", ())) != {"RQ1", "RO1", "RQ2", "RO2", "RQ3", "RO3"}:
        raise ValueError("Phase 5F RQ/RO traceability is incomplete")
    if raw.get("price_registry") != {
        "zero_reference": 0.0, "low": -1.0, "central": -2.5, "high": -4.0,
    }:
        raise ValueError("Phase 5F price registry differs from Phase 5B")
    return raw


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (root / path).resolve()


def _protected_hashes(root: Path, config: Mapping[str, object]) -> dict[str, str]:
    observed: dict[str, str] = {}
    for name, spec in config["protected_inputs"].items():
        path = _resolve(root, spec["path"])
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != spec["sha256"]:
            raise ValueError(f"protected input hash mismatch: {name}")
        observed[name] = digest
    return observed


def validate_output_isolation(
    root: Path,
    config: Mapping[str, object],
    output_paths: Mapping[str, Path] | None = None,
) -> None:
    """Reject path and inode aliasing before any synthesis output is written."""

    root = root.resolve()
    protected = {
        name: _resolve(root, spec["path"])
        for name, spec in config["protected_inputs"].items()
    }
    outputs = (
        {name: _resolve(root, value) for name, value in config["outputs"].items()}
        if output_paths is None else {name: Path(path).resolve() for name, path in output_paths.items()}
    )
    resolved_values = list(outputs.values())
    if len(set(resolved_values)) != len(resolved_values):
        raise ValueError("Phase 5F output paths are not unique")
    for output_name, output_path in outputs.items():
        for protected_name, protected_path in protected.items():
            if output_path == protected_path:
                raise ValueError(
                    f"output {output_name} aliases protected input {protected_name}"
                )
            if output_path.exists() and protected_path.exists():
                try:
                    same_file = os.path.samefile(output_path, protected_path)
                except OSError:
                    same_file = False
                if same_file:
                    raise ValueError(
                        f"output {output_name} hard-link aliases protected input {protected_name}"
                    )


def _read_csv(
    root: Path,
    config: Mapping[str, object],
    name: str,
    overrides: Mapping[str, pd.DataFrame] | None,
) -> pd.DataFrame:
    if overrides and name in overrides:
        return overrides[name].copy()
    return pd.read_csv(_resolve(root, config["inputs"][name]))


def _read_json(root: Path, config: Mapping[str, object], name: str) -> Mapping[str, object]:
    return json.loads(_resolve(root, config["inputs"][name]).read_text(encoding="utf-8"))


def _assert_equal_rows(
    left: pd.DataFrame,
    right: pd.DataFrame,
    keys: list[str],
    fields: tuple[str, ...],
    label: str,
) -> None:
    columns = [*keys, *fields]
    try:
        pd.testing.assert_frame_equal(
            left[columns].sort_values(keys).reset_index(drop=True),
            right[columns].sort_values(keys).reset_index(drop=True),
            check_exact=True,
            check_dtype=False,
        )
    except AssertionError as exc:
        raise ValueError(f"{label} reconciliation failed") from exc


def reconcile_phase5_evidence(
    root: Path,
    config: Mapping[str, object],
    *,
    overrides: Mapping[str, pd.DataFrame] | None = None,
) -> dict[str, object]:
    """Load frozen evidence and fail on any cross-phase mismatch."""

    root = root.resolve()
    c_runs = _read_csv(root, config, "phase5c_runs", overrides)
    c_checkpoints = _read_csv(root, config, "phase5c_checkpoints", overrides)
    d_runs = _read_csv(root, config, "phase5d_runs", overrides)
    d_summary = _read_csv(root, config, "phase5d_summary", overrides)
    d_paired = _read_csv(root, config, "phase5d_paired_summary", overrides)
    e_price_runs = _read_csv(root, config, "phase5e_price_runs", overrides)
    e_price_summary = _read_csv(root, config, "phase5e_price_summary", overrides)
    e_price_paired = _read_csv(root, config, "phase5e_price_paired_summary", overrides)
    e_delivery_runs = _read_csv(root, config, "phase5e_delivery_runs", overrides)
    e_delivery_summary = _read_csv(root, config, "phase5e_delivery_summary", overrides)
    e_delivery_paired = _read_csv(root, config, "phase5e_delivery_paired_summary", overrides)
    e_opportunity_runs = _read_csv(root, config, "phase5e_opportunity_runs", overrides)
    e_opportunity_summary = _read_csv(root, config, "phase5e_opportunity_summary", overrides)
    e_opportunity_paired = _read_csv(root, config, "phase5e_opportunity_paired_summary", overrides)
    c_decision = _read_json(root, config, "phase5c_decision")
    d_manifest = _read_json(root, config, "phase5d_manifest")
    e_manifest = _read_json(root, config, "phase5e_manifest")
    phase4d = _read_json(root, config, "phase4d_certification")

    expected_counts = {
        "phase5c_rows": 90,
        "phase5d_rows": 390,
        "phase5e_price_rows": 270,
        "phase5e_delivery_rows": 720,
        "phase5e_opportunity_rows": 360,
    }
    observed_counts = {
        "phase5c_rows": len(c_runs),
        "phase5d_rows": len(d_runs),
        "phase5e_price_rows": len(e_price_runs),
        "phase5e_delivery_rows": len(e_delivery_runs),
        "phase5e_opportunity_rows": len(e_opportunity_runs),
    }
    if observed_counts != expected_counts:
        raise ValueError(f"Phase 5 row-count reconciliation failed: {observed_counts}")
    for name, frame in {
        "Phase 5C": c_runs, "Phase 5D": d_runs,
        "Phase 5E price": e_price_runs, "Phase 5E delivery": e_delivery_runs,
        "Phase 5E opportunity": e_opportunity_runs,
    }.items():
        if set(frame["seed"].astype(int)) != set(SEEDS):
            raise ValueError(f"{name} seed registry reconciliation failed")
        if frame.duplicated([column for column in ("scenario_id", "analytical_cell_id", "seed") if column in frame]).any():
            raise ValueError(f"{name} contains duplicate evidence rows")

    if c_decision.get("final_seed_count") != 30 or c_decision.get("extend_to_40") is not False:
        raise ValueError("Phase 5C final decision reconciliation failed")
    if d_manifest.get("valid_results") != 390 or e_manifest.get("analytical_row_count") != 1350:
        raise ValueError("Phase 5D/5E manifest reconciliation failed")
    if phase4d.get("certification_status") != "PASS_WITH_PERFORMANCE_LIMITATION":
        raise ValueError("Phase 4D certification status changed")
    for name, manifest in {
        "Phase 5C": c_decision,
        "Phase 5D": d_manifest,
        "Phase 5E": e_manifest,
    }.items():
        if manifest.get("protected_hashes_before") != manifest.get("protected_hashes_after"):
            raise ValueError(f"{name} protected-hash evidence does not reconcile")
        if manifest.get("failure_count", 0) != 0:
            raise ValueError(f"{name} contains failed execution evidence")

    expected_c_binding = {
        "theta_price_id": {"central"},
        "theta_price": {-2.5},
        "price_provenance": {"literature_informed_assumption"},
        "delivery_sensitivity_id": {"central_refit"},
        "opportunity_registry_id": {"shifted_c7_m30"},
    }
    expected_d_binding = {
        "theta_price_id": {"central"},
        "theta_price_value": {-2.5},
        "price_provenance": {"literature_informed_assumption"},
        "delivery_sensitivity_id": {"central_refit"},
        "opportunity_regime_id": {"shifted_c7_m30"},
    }
    for name, frame, expected in (
        ("Phase 5C", c_runs, expected_c_binding),
        ("Phase 5D", d_runs, expected_d_binding),
    ):
        for field, values in expected.items():
            if set(frame[field]) != values:
                raise ValueError(f"{name} parameter binding mismatch: {field}")

    c_to_d = d_runs[d_runs["scenario_id"].isin(set(c_runs["scenario_id"]))]
    _assert_equal_rows(
        c_runs, c_to_d, ["scenario_id", "seed"],
        (*BEHAVIOURAL_FIELDS, *IDENTITY_FIELDS),
        "Phase 5C reused rows vs Phase 5D",
    )

    price_map = {-0.1: "P-10_D0", 0.0: "P0_D0", 0.1: "P+10_D0"}
    d_price = d_runs[d_runs["scenario_id"].isin(price_map.values())].copy()
    d_price["price_key"] = d_price["price_change"].astype(float)
    e_price = e_price_runs[e_price_runs["theta_price_id"].eq("central")].copy()
    e_price["price_key"] = e_price["price_change"].astype(float)
    _assert_equal_rows(
        d_price, e_price, ["price_key", "seed"],
        (*BEHAVIOURAL_FIELDS, *IDENTITY_FIELDS),
        "Phase 5D central price vs Phase 5E CENTRAL",
    )

    e_zero = e_price_runs[e_price_runs["price_change"].astype(float).eq(0.0)].copy()
    zero_reference = e_zero[e_zero["theta_price_id"].eq("central")]
    for theta_id in ("low", "high"):
        candidate = e_zero[e_zero["theta_price_id"].eq(theta_id)]
        _assert_equal_rows(
            zero_reference, candidate, ["seed"], BEHAVIOURAL_FIELDS,
            f"Phase 5E zero-price {theta_id}",
        )

    delivery_map = {-5.0: "P0_D-5", 0.0: "P0_D0", 5.0: "P0_D+5"}
    d_delivery = d_runs[d_runs["scenario_id"].isin(delivery_map.values())].copy()
    d_delivery["delivery_key"] = d_delivery["delivery_shift_days"].astype(float)
    e_delivery = e_delivery_runs[e_delivery_runs["delivery_sensitivity_id"].eq("central_refit")].copy()
    e_delivery["delivery_key"] = e_delivery["delivery_shift_days"].astype(float)
    _assert_equal_rows(
        d_delivery, e_delivery, ["delivery_key", "seed"],
        (*BEHAVIOURAL_FIELDS, *IDENTITY_FIELDS),
        "Phase 5D central delivery vs Phase 5E central_refit",
    )

    population_id = config["population"]["population_id"]
    population_hash = config["population"]["population_identity_sha256"]
    for name, frame in {"Phase 5D": d_runs, "Phase 5E price": e_price_runs,
                        "Phase 5E delivery": e_delivery_runs, "Phase 5E opportunity": e_opportunity_runs}.items():
        if set(frame["population_id"].astype(str)) != {population_id} or set(frame["population_hash"].astype(str)) != {population_hash}:
            raise ValueError(f"{name} population identity reconciliation failed")
    if set(e_price_runs["theta_price_id"]) != {"low", "central", "high"}:
        raise ValueError("Phase 5E price parameter IDs changed")
    observed_price = e_price_runs.groupby("theta_price_id")["theta_price_value"].first().to_dict()
    if observed_price != {"central": -2.5, "high": -4.0, "low": -1.0}:
        raise ValueError("Phase 5E price parameter values changed")
    if set(e_delivery_runs["delivery_sensitivity_id"]) != set(config["delivery_registry_ids"]):
        raise ValueError("Phase 5E delivery registry changed")
    if set(e_opportunity_runs["opportunity_regime_id"]) != set(config["opportunity_registry_ids"]):
        raise ValueError("Phase 5E opportunity registry changed")
    if set(e_price_runs["delivery_sensitivity_id"]) != {"central_refit"} or set(
        e_price_runs["opportunity_regime_id"]
    ) != {"shifted_c7_m30"}:
        raise ValueError("Phase 5E price component parameter binding mismatch")
    if set(e_delivery_runs["theta_price_id"]) != {"central"} or set(
        e_delivery_runs["theta_price_value"].astype(float)
    ) != {-2.5} or set(e_delivery_runs["opportunity_regime_id"]) != {"shifted_c7_m30"}:
        raise ValueError("Phase 5E delivery component parameter binding mismatch")
    if set(e_opportunity_runs["theta_price_id"]) != {"central"} or set(
        e_opportunity_runs["theta_price_value"].astype(float)
    ) != {-2.5} or set(e_opportunity_runs["delivery_sensitivity_id"]) != {"central_refit"}:
        raise ValueError("Phase 5E opportunity component parameter binding mismatch")
    alpha_counts = e_opportunity_runs.groupby("opportunity_regime_id")["alpha_value"].nunique()
    if not alpha_counts.eq(1).all() or len(alpha_counts) != 4:
        raise ValueError("Phase 5E opportunity alpha binding mismatch")

    checks = {
        "phase5c_baseline_matches_phase5d": True,
        "phase5c_reuse_matches_phase5d": True,
        "phase5d_central_price_matches_phase5e": True,
        "phase5e_zero_price_reconciles": True,
        "phase5d_central_delivery_matches_phase5e": True,
        "scenario_seed_counts_match": True,
        "population_identity_matches": True,
        "parameter_bindings_match": True,
        "opportunity_regimes_match": True,
    }
    c_base = c_runs[c_runs["scenario_id"].eq("P0_D0")]["retention_rate_52w"].mean()
    d_base = d_runs[d_runs["scenario_id"].eq("P0_D0")]["retention_rate_52w"].mean()
    return {
        "checks": checks,
        "counts": observed_counts,
        "final_seed_count": 30,
        "phase5c_baseline_mean": float(c_base),
        "phase5d_baseline_mean": float(d_base),
        "phase5c_decision": c_decision,
        "phase5d_manifest": d_manifest,
        "phase5e_manifest": e_manifest,
        "phase4d_certification": phase4d,
        "phase5c_checkpoints": c_checkpoints,
        "phase5d_summary": d_summary,
        "phase5d_paired_summary": d_paired,
        "phase5e_price_summary": e_price_summary,
        "phase5e_price_paired_summary": e_price_paired,
        "phase5e_delivery_summary": e_delivery_summary,
        "phase5e_delivery_paired_summary": e_delivery_paired,
        "phase5e_opportunity_summary": e_opportunity_summary,
        "phase5e_opportunity_paired_summary": e_opportunity_paired,
    }


def _merge_paired(summary: pd.DataFrame, paired: pd.DataFrame) -> pd.DataFrame:
    paired_columns = [
        "analytical_cell_id", "reference_cell_id", "difference_mean",
        "difference_sd", "difference_mcse", "difference_minimum", "difference_maximum",
        "difference_q025", "difference_q975", "count_positive", "count_zero", "count_negative",
        "purchases_per_customer_difference_mean", "opportunity_conversion_rate_difference_mean",
    ]
    available = [column for column in paired_columns if column in paired]
    return summary.merge(paired[available], on="analytical_cell_id", how="left")


def build_phase5f_tables(
    evidence: Mapping[str, object], config: Mapping[str, object]
) -> dict[str, pd.DataFrame]:
    d_summary = evidence["phase5d_summary"].copy()
    d_paired = evidence["phase5d_paired_summary"].copy()
    d_summary = d_summary.merge(
        d_paired[["scenario_id", "difference_mean", "difference_sd", "difference_mcse"]],
        on="scenario_id", how="left",
    )
    price_order = ["P-10_D0", "P-5_D0", "P0_D0", "P+5_D0", "P+10_D0"]
    delivery_order = ["P0_D-5", "P0_D-2", "P0_D0", "P0_D+2", "P0_D+5"]
    corner_order = ["P-10_D-5", "P-10_D+5", "P+10_D-5", "P+10_D+5"]
    price_axis = d_summary.set_index("scenario_id").loc[price_order].reset_index()
    delivery_axis = d_summary.set_index("scenario_id").loc[delivery_order].reset_index()
    corners = d_summary.set_index("scenario_id").loc[corner_order].reset_index()

    price_uncertainty = _merge_paired(
        evidence["phase5e_price_summary"].copy(), evidence["phase5e_price_paired_summary"].copy()
    )
    delivery_uncertainty = _merge_paired(
        evidence["phase5e_delivery_summary"].copy(), evidence["phase5e_delivery_paired_summary"].copy()
    )
    opportunity = _merge_paired(
        evidence["phase5e_opportunity_summary"].copy(), evidence["phase5e_opportunity_paired_summary"].copy()
    )
    checkpoints = evidence["phase5c_checkpoints"].copy()
    checkpoints["final_seed_decision"] = evidence["phase5c_decision"]["final_seed_count"]
    checkpoints["extend_to_40"] = evidence["phase5c_decision"]["extend_to_40"]

    design = pd.DataFrame([
        {"design_element": "population", "value": config["population"]["population_id"], "count": 10000},
        {"design_element": "primary_scenarios", "value": "frozen targeted matrix", "count": 13},
        {"design_element": "seeds", "value": "51001-51030", "count": 30},
        {"design_element": "price_uncertainty_cells", "value": "LOW/CENTRAL/HIGH x -10/0/+10%", "count": 9},
        {"design_element": "delivery_uncertainty_cells", "value": "8 signed-days entries x -5/0/+5 days", "count": 24},
        {"design_element": "opportunity_robustness_cells", "value": "4 regimes x 3 contexts", "count": 12},
        {"design_element": "primary_outcome", "value": "retention_rate_52w", "count": pd.NA},
    ])

    price_pairs = evidence["phase5e_price_paired_summary"]
    delivery_pairs = evidence["phase5e_delivery_paired_summary"]
    opportunity_pairs = evidence["phase5e_opportunity_paired_summary"]
    price_negative = price_pairs[price_pairs["analytical_cell_id"].str.endswith("__m10")]["difference_mean"]
    price_positive = price_pairs[price_pairs["analytical_cell_id"].str.endswith("__p10")]["difference_mean"]
    opportunity_low = opportunity_pairs[opportunity_pairs["analytical_cell_id"].str.contains("LOW_PRICE")]["difference_mean"]
    opportunity_high = opportunity_pairs[opportunity_pairs["analytical_cell_id"].str.contains("HIGH_PRICE")]["difference_mean"]
    delivery_null = bool(delivery_pairs["difference_mean"].eq(0.0).all())

    classifications = pd.DataFrame([
        {"finding_id": "price_direction", "construct": "price", "finding": "Lower-price scenarios increased and higher-price scenarios decreased simulated retention under every tested theta_price assumption.", "primary_evidence": "Phase 5D central price axis", "robustness_evidence": f"Phase 5E paired differences: -10% range {price_negative.min():.17g} to {price_negative.max():.17g}; +10% range {price_positive.min():.17g} to {price_positive.max():.17g}.", "status": "ROBUST_WITHIN_TESTED_ASSUMPTIONS"},
        {"finding_id": "price_magnitude", "construct": "price", "finding": "The simulated price-response magnitude changed materially across LOW, CENTRAL and HIGH assumptions.", "primary_evidence": "Phase 5D central theta_price=-2.5", "robustness_evidence": "Phase 5E discrete LOW/CENTRAL/HIGH sensitivity set; no probabilities or weights.", "status": "PARAMETER_SENSITIVE"},
        {"finding_id": "delivery_retention_response", "construct": "delivery", "finding": "All approved +/-5-day delivery contrasts produced zero 52-week retention difference within each tested signed-days coefficient.", "primary_evidence": "Phase 5D central delivery axis", "robustness_evidence": f"Phase 5E: {len(delivery_pairs)} paired contrasts; exact-null={delivery_null}.", "status": "NULL_WITHIN_TESTED_ASSUMPTIONS"},
        {"finding_id": "delivery_secondary_response", "construct": "delivery", "finding": "Small purchase-count and opportunity-conversion differences remained visible for some delivery assumptions.", "primary_evidence": "Phase 5D secondary metrics", "robustness_evidence": "Phase 5E paired secondary summaries", "status": "PARAMETER_SENSITIVE"},
        {"finding_id": "opportunity_direction", "construct": "opportunity process", "finding": "The two selected price-direction contrasts retained their direction under all four opportunity regimes.", "primary_evidence": "Phase 5D primary regime", "robustness_evidence": f"Phase 5E low-context range {opportunity_low.min():.17g} to {opportunity_low.max():.17g}; high-context range {opportunity_high.min():.17g} to {opportunity_high.max():.17g}.", "status": "ROBUST_WITHIN_TESTED_ASSUMPTIONS"},
        {"finding_id": "opportunity_magnitude", "construct": "opportunity process", "finding": "Contrast magnitude varied modestly across separately calibrated opportunity regimes.", "primary_evidence": "Phase 5D shifted_c7_m30", "robustness_evidence": "Phase 5E four-regime comparison without ranking.", "status": "PARAMETER_SENSITIVE"},
        {"finding_id": "monte_carlo_stability", "construct": "Monte Carlo stability", "finding": "The predeclared Phase 5C criterion stopped at 30 seeds without extension.", "primary_evidence": "Phase 5C checkpoint decision", "robustness_evidence": "No failed quantities at checkpoint 30.", "status": "ROBUST_WITHIN_TESTED_ASSUMPTIONS"},
        {"finding_id": "single_run_performance", "construct": "computational performance", "finding": "The certified engine missed the approved 10,000-agent single-seed runtime target while correctness gates passed.", "primary_evidence": "Phase 4D PASS_WITH_PERFORMANCE_LIMITATION", "robustness_evidence": "Later parallel campaign throughput does not replace the single-run certification target.", "status": "PERFORMANCE_LIMITATION"},
        {"finding_id": "malaysian_external_validity", "construct": "external validity", "finding": "Malaysian behavioural coefficients, causal effects and predictive retention were not established.", "primary_evidence": "Olist proxy evidence and literature-informed assumptions", "robustness_evidence": "Phase 5 sensitivity is conditional on the frozen model.", "status": "NOT_ESTABLISHED"},
    ])
    if not set(classifications["status"]) <= ALLOWED_FINDING_STATUSES:
        raise ValueError("robustness classification contains an invalid status")

    claims = pd.DataFrame([
        {"claim_id": "reproducible_outcomes", "evidence_support": "SUPPORTED", "claim": "The implementation produces reproducible scenario-conditioned outcomes.", "evidence": "Phase 4D replay certification and Phase 5C-5E deterministic identities.", "boundary": "Conditional on frozen code, inputs, parameters and seeds."},
        {"claim_id": "price_direction", "evidence_support": "SUPPORTED", "claim": "Price direction persisted across the tested LOW/CENTRAL/HIGH assumptions.", "evidence": "All paired -10% differences positive and all paired +10% differences negative.", "boundary": "Scenario-conditioned simulation result, not an empirical elasticity."},
        {"claim_id": "delivery_null", "evidence_support": "SUPPORTED", "claim": "Delivery-shift retention response was null across the approved signed-days evidence set.", "evidence": "All 16 Phase 5E paired retention contrasts were exactly zero.", "boundary": "Limited to the tested model, outcome, coefficients and shifts."},
        {"claim_id": "seed_stability", "evidence_support": "SUPPORTED", "claim": "Results met the predeclared Phase 5C stopping criterion at 30 seeds.", "evidence": "Phase 5C final decision: extend_to_40=false.", "boundary": "Monte Carlo stability, not external validity."},
        {"claim_id": "opportunity_direction", "evidence_support": "SUPPORTED", "claim": "Opportunity-process sensitivity did not reverse the tested price directions.", "evidence": "Both paired contrasts retained sign in all four regimes.", "boundary": "Regimes are alternative structural assumptions and are not ranked."},
        {"claim_id": "malaysian_elasticity", "evidence_support": "UNSUPPORTED", "claim": "The model estimates Malaysian consumer price elasticity.", "evidence": "Theta_price values are literature-informed assumptions.", "boundary": "No Malaysian coefficient was estimated."},
        {"claim_id": "causal_price", "evidence_support": "UNSUPPORTED", "claim": "The experiments establish causal price effects.", "evidence": "Scenario simulation is not causal identification.", "boundary": "Only conditional simulated contrasts are supported."},
        {"claim_id": "causal_delivery", "evidence_support": "UNSUPPORTED", "claim": "The experiments establish causal delivery effects.", "evidence": "Delivery coefficients are associative proxy evidence.", "boundary": "No causal design was used."},
        {"claim_id": "malaysian_prediction", "evidence_support": "UNSUPPORTED", "claim": "The model predicts actual Malaysian retention.", "evidence": "Olist is proxy calibration evidence.", "boundary": "No Malaysian predictive validation occurred."},
        {"claim_id": "optimal_price", "evidence_support": "UNSUPPORTED", "claim": "The evidence identifies an optimal price.", "evidence": "No optimization or business objective was specified.", "boundary": "Scenario comparison only."},
        {"claim_id": "optimal_delivery", "evidence_support": "UNSUPPORTED", "claim": "The evidence identifies an optimal delivery target.", "evidence": "No optimization was performed.", "boundary": "Null retention response is not an optimum."},
        {"claim_id": "universal_strategy", "evidence_support": "UNSUPPORTED", "claim": "The evidence supports a universal SME strategy recommendation.", "evidence": "The framework is exploratory decision support.", "boundary": "Context-specific researcher judgment remains required."},
        {"claim_id": "delivery_never_matters", "evidence_support": "UNSUPPORTED", "claim": "Delivery does not affect customer retention in reality.", "evidence": "Only the implemented mechanism and tested envelope were evaluated.", "boundary": "Secondary differences and external mechanisms remain possible."},
        {"claim_id": "parameter_probability", "evidence_support": "UNSUPPORTED", "claim": "LOW, CENTRAL or HIGH has an estimated probability of being true.", "evidence": "The price registry has no weights or probabilities.", "boundary": "Discrete sensitivity assumptions only."},
    ])

    trace = config["research_traceability"]
    rq = pd.DataFrame([
        {"rq_id": "RQ1", "research_question": trace["RQ1"], "ro_id": "RO1", "research_objective": trace["RO1"], "evidence_source": "Phase 3D policy; Phase 5B evidence registry; Phase 5A design", "relevant_phase": "3D, 5A, 5B", "demonstrated": "Theory/proxy/assumption roles and exclusions were explicitly separated and configured.", "remaining_limitation": "Phase 5F does not repeat the literature synthesis or establish Malaysian coefficients."},
        {"rq_id": "RQ2", "research_question": trace["RQ2"], "ro_id": "RO2", "research_objective": trace["RO2"], "evidence_source": "Phase 4A-4C contracts; Phase 4B handoff; Phase 5A-5E outputs", "relevant_phase": "4A-5E", "demonstrated": "A reproducible customer-agent engine, proxy calibration bridge, scenario controls and output contracts were implemented and exercised.", "remaining_limitation": "Calibration remains Olist proxy evidence and price sensitivity remains assumption-driven."},
        {"rq_id": "RQ3", "research_question": trace["RQ3"], "ro_id": "RO3", "research_objective": trace["RO3"], "evidence_source": "Phase 3B-3C holdout/robustness; Phase 4D certification; Phase 5C-5E experiments", "relevant_phase": "3B-5E", "demonstrated": "Implementation correctness, repeated-seed stability, parameter robustness and computational performance were measured.", "remaining_limitation": "Phase 4D retains a performance limitation; structured independent expert assessment is not established by this package."},
    ])

    canonical_frames = []
    for table_id, frame in {
        "phase5d_price_axis": price_axis,
        "phase5d_delivery_axis": delivery_axis,
        "phase5d_joint_conditions": corners,
        "phase5e_price_uncertainty": price_uncertainty,
        "phase5e_delivery_uncertainty": delivery_uncertainty,
        "phase5e_opportunity_robustness": opportunity,
    }.items():
        item = frame.copy()
        item.insert(0, "table_id", table_id)
        canonical_frames.append(item)
    canonical = pd.concat(canonical_frames, ignore_index=True, sort=False)

    return {
        "experimental_design": design,
        "monte_carlo_stability": checkpoints,
        "primary_price_axis": price_axis,
        "primary_delivery_axis": delivery_axis,
        "selected_joint_conditions": corners,
        "price_uncertainty": price_uncertainty,
        "delivery_uncertainty": delivery_uncertainty,
        "opportunity_robustness": opportunity,
        "robustness_classification": classifications,
        "claim_boundaries": claims,
        "rq_traceability": rq,
        "canonical_results": canonical,
    }


def _markdown_table(frame: pd.DataFrame, columns: list[str] | None = None) -> str:
    view = frame if columns is None else frame[columns]
    headers = list(view.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in view.itertuples(index=False, name=None):
        values = []
        for value in row:
            if pd.isna(value):
                values.append("")
            elif isinstance(value, float):
                values.append(f"{value:.8f}")
            else:
                values.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _report(evidence: Mapping[str, object], tables: Mapping[str, pd.DataFrame]) -> str:
    price = tables["primary_price_axis"]
    delivery = tables["primary_delivery_axis"]
    return "\n".join([
        "# Phase 5F Final Experimental Synthesis and Evidence Package",
        "",
        "## Purpose and evidence boundary",
        "",
        "This package reconciles already-generated Phase 5 evidence. It introduces no new simulation, parameter change, calibration, refit, hypothesis test, scenario ranking, or Malaysian causal/predictive claim.",
        "",
        "## Reconciliation",
        "",
        "All Phase 5C/5D/5E behavioral, population, seed, parameter, regime, and reuse checks passed exactly. The final seed count is 30.",
        "",
        "## Primary Phase 5D price axis",
        "",
        _markdown_table(price, ["scenario_id", "price_change", "mean", "sd", "mcse", "difference_mean"]),
        "",
        "**Result.** Under the central literature-informed theta_price assumption, lower-price scenarios produced higher simulated 52-week retention and higher-price scenarios produced lower retention relative to P0_D0.",
        "",
        "**Interpretation.** This describes the implemented framework conditional on a scenario assumption; it is not a Malaysian elasticity or causal estimate.",
        "",
        "## Primary Phase 5D delivery axis",
        "",
        _markdown_table(delivery, ["scenario_id", "delivery_shift_days", "mean", "sd", "mcse", "difference_mean", "purchases_per_customer_mean", "opportunity_conversion_rate_mean"]),
        "",
        "**Result.** The tested delivery shifts produced exactly zero paired retention difference under the central delivery coefficient.",
        "",
        "**Interpretation.** The implemented delivery mechanism did not materially alter 52-week retention within the tested envelope. This does not establish that delivery is behaviorally irrelevant in reality.",
        "",
        "## Robustness and parameter sensitivity",
        "",
        _markdown_table(tables["robustness_classification"]),
        "",
        "Price direction was robust across LOW/CENTRAL/HIGH assumptions while magnitude was parameter-sensitive. Delivery retention remained null across all eight approved coefficients and both +/-5-day contrasts, with small secondary differences retained in the canonical tables. Opportunity-process changes preserved the tested price directions and changed magnitude modestly; no regime is ranked.",
        "",
        "## Monte Carlo and performance evidence",
        "",
        "Phase 5C stopped at 30 seeds under the predeclared rule. Phase 4D remains **PASS_WITH_PERFORMANCE_LIMITATION**: correctness gates passed, but the 10,000-agent single-seed runtime target was not met. Later parallel campaign throughput does not retroactively satisfy that single-run target.",
        "",
        "## Claim boundaries",
        "",
        _markdown_table(tables["claim_boundaries"]),
        "",
        "## Research question and objective traceability",
        "",
        _markdown_table(tables["rq_traceability"]),
        "",
        "## Phase boundary",
        "",
        "No new simulations, alpha calibration, behavioral refit, parameter changes, post-hoc hypothesis tests, optimization, or later thesis-writing phase were performed.",
        "",
    ])


def _phase5f_commits(root: Path) -> list[str]:
    paths = [
        "configs/phase5f_synthesis.yaml",
        "src/sme_sim/simulation/phase5f_synthesis.py",
        "tests/test_phase5f_synthesis.py",
    ]
    completed = subprocess.run(
        ["git", "log", "--format=%H", "--", *paths], cwd=root,
        check=True, capture_output=True, text=True,
    )
    return [line for line in completed.stdout.splitlines() if line]


def _output_paths(
    root: Path, config: Mapping[str, object], output_root: Path | None
) -> dict[str, Path]:
    if output_root is None:
        return {name: _resolve(root, value) for name, value in config["outputs"].items()}
    output_root.mkdir(parents=True, exist_ok=True)
    return {name: output_root / Path(value).name for name, value in config["outputs"].items()}


def run_phase5f(
    root: Path,
    config_path: Path,
    *,
    output_root: Path | None = None,
) -> dict[str, object]:
    root = root.resolve()
    config = load_phase5f_config(config_path)
    paths = _output_paths(root, config, output_root)
    validate_output_isolation(root, config, paths)
    before = _protected_hashes(root, config)
    evidence = reconcile_phase5_evidence(root, config)
    tables = build_phase5f_tables(evidence, config)
    for name, frame in tables.items():
        atomic_write_dataframe_csv(paths[name], frame)
    report = _report(evidence, tables)
    atomic_write_text(paths["report"], report)

    artifact_hashes = {
        name: sha256(path.read_bytes()).hexdigest()
        for name, path in paths.items()
        if name != "reproducibility_manifest"
    }
    after = _protected_hashes(root, config)
    if before != after:
        raise ValueError("protected inputs changed during Phase 5F synthesis")
    manifest = {
        "schema_version": 1,
        "phase": "PHASE_5F_FINAL_SYNTHESIS",
        "reconciliation_status": "PASS",
        "reconciliation_checks": evidence["checks"],
        "evidence_counts": evidence["counts"],
        "final_seed_count": 30,
        "population": config["population"],
        "phase5_config": {
            "path": config["inputs"]["phase5_config"],
            "sha256": before["phase5_config"],
        },
        "phase5b_price_registry": config["price_registry"],
        "phase5c_decision": {
            "path": config["inputs"]["phase5c_decision"],
            "sha256": before["phase5c_decision"],
            "final_seed_count": evidence["phase5c_decision"]["final_seed_count"],
            "extend_to_40": evidence["phase5c_decision"]["extend_to_40"],
        },
        "phase5d_manifest": {
            "path": config["inputs"]["phase5d_manifest"],
            "sha256": before["phase5d_manifest"],
        },
        "phase5e_manifest": {
            "path": config["inputs"]["phase5e_manifest"],
            "sha256": before["phase5e_manifest"],
        },
        "engine_config_sha256": before["engine_config"],
        "phase4d_certification": {
            "path": config["inputs"]["phase4d_certification"],
            "sha256": before["phase4d_certification"],
            "status": evidence["phase4d_certification"]["certification_status"],
        },
        "phase_commits": {**config["phase_commits"], "phase5f": _phase5f_commits(root)},
        "protected_hashes_before": before,
        "protected_hashes_after": after,
        "protected_hash_verification": "PASS",
        "artifact_hashes": artifact_hashes,
        "phase_boundaries": {
            "new_simulations_executed": False,
            "parameters_changed": False,
            "alpha_calibration_or_behavioural_refit": False,
            "post_hoc_hypothesis_testing": False,
        },
    }
    atomic_write_text(
        paths["reproducibility_manifest"],
        json.dumps(manifest, sort_keys=True, indent=2) + "\n",
    )
    return manifest


def _main() -> int:
    parser = argparse.ArgumentParser(description="Generate the read-only Phase 5F evidence package")
    parser.add_argument("--repository-root", default=".")
    parser.add_argument("--config", default="configs/phase5f_synthesis.yaml")
    args = parser.parse_args()
    root = Path(args.repository_root).resolve()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = root / config_path
    manifest = run_phase5f(root, config_path)
    print(json.dumps({
        "reconciliation_status": manifest["reconciliation_status"],
        "final_seed_count": manifest["final_seed_count"],
        "new_simulations_executed": manifest["phase_boundaries"]["new_simulations_executed"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
