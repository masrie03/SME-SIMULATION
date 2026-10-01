from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd
import pytest
import sme_sim.simulation.phase5f_synthesis as synthesis

from sme_sim.simulation.phase5f_synthesis import (
    ALLOWED_FINDING_STATUSES,
    build_phase5f_tables,
    load_phase5f_config,
    reconcile_phase5_evidence,
    run_phase5f,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "phase5f_synthesis.yaml"


def test_phase5f_config_is_read_only_and_freezes_exact_rq_ro_wording():
    config = load_phase5f_config(CONFIG)
    assert config["phase"] == "PHASE_5F_FINAL_SYNTHESIS"
    assert config["phase_boundaries"] == {
        "simulation_execution": False,
        "alpha_calibration": False,
        "behavioural_refit": False,
        "post_hoc_testing": False,
        "parameter_changes": False,
    }
    assert config["seed_count"] == 30
    trace = config["research_traceability"]
    assert trace["RQ1"].startswith("Which theory-grounded behavioural and market variables")
    assert trace["RO1"].startswith("Synthesise relevant consumer-decision")
    assert trace["RQ3"].endswith("computational lightness?")
    assert trace["RO3"].endswith("structured independent expert assessment.")


def test_real_phase5_evidence_reconciles_exactly_and_has_frozen_counts():
    config = load_phase5f_config(CONFIG)
    evidence = reconcile_phase5_evidence(ROOT, config)
    assert evidence["checks"]
    assert all(evidence["checks"].values())
    assert evidence["counts"] == {
        "phase5c_rows": 90,
        "phase5d_rows": 390,
        "phase5e_price_rows": 270,
        "phase5e_delivery_rows": 720,
        "phase5e_opportunity_rows": 360,
    }
    assert evidence["final_seed_count"] == 30
    assert evidence["phase5d_baseline_mean"] == pytest.approx(0.02271, abs=0.0)
    assert evidence["phase5c_baseline_mean"] == evidence["phase5d_baseline_mean"]


def test_tables_cover_all_required_evidence_without_ranking_or_p_values():
    config = load_phase5f_config(CONFIG)
    tables = build_phase5f_tables(reconcile_phase5_evidence(ROOT, config), config)
    assert set(tables) == {
        "experimental_design",
        "monte_carlo_stability",
        "primary_price_axis",
        "primary_delivery_axis",
        "selected_joint_conditions",
        "price_uncertainty",
        "delivery_uncertainty",
        "opportunity_robustness",
        "robustness_classification",
        "claim_boundaries",
        "rq_traceability",
        "canonical_results",
    }
    assert len(tables["primary_price_axis"]) == 5
    assert len(tables["primary_delivery_axis"]) == 5
    assert len(tables["selected_joint_conditions"]) == 4
    assert len(tables["price_uncertainty"]) == 9
    assert len(tables["delivery_uncertainty"]) == 24
    assert len(tables["opportunity_robustness"]) == 12

    classifications = tables["robustness_classification"]
    assert set(classifications["status"]) <= ALLOWED_FINDING_STATUSES
    assert {
        "price_direction",
        "price_magnitude",
        "delivery_retention_response",
        "opportunity_direction",
        "single_run_performance",
    } <= set(classifications["finding_id"])
    assert classifications.set_index("finding_id").loc[
        "price_direction", "status"
    ] == "ROBUST_WITHIN_TESTED_ASSUMPTIONS"
    assert classifications.set_index("finding_id").loc[
        "price_magnitude", "status"
    ] == "PARAMETER_SENSITIVE"
    assert classifications.set_index("finding_id").loc[
        "delivery_retention_response", "status"
    ] == "NULL_WITHIN_TESTED_ASSUMPTIONS"
    assert classifications.set_index("finding_id").loc[
        "single_run_performance", "status"
    ] == "PERFORMANCE_LIMITATION"

    claims = tables["claim_boundaries"]
    assert set(claims["evidence_support"]) == {"SUPPORTED", "UNSUPPORTED"}
    assert (claims.query("evidence_support == 'UNSUPPORTED'").shape[0] >= 8)
    forbidden = ("rank", "score", "p_value", "pvalue", "winner")
    for frame in tables.values():
        assert not any(token in column.lower() for token in forbidden for column in frame)


def test_generator_is_deterministic_complete_and_does_not_execute_simulation(tmp_path: Path):
    config = load_phase5f_config(CONFIG)
    first = tmp_path / "first"
    second = tmp_path / "second"
    result_a = run_phase5f(ROOT, CONFIG, output_root=first)
    result_b = run_phase5f(ROOT, CONFIG, output_root=second)
    assert result_a["protected_hashes_before"] == result_a["protected_hashes_after"]
    assert result_b["protected_hashes_before"] == result_b["protected_hashes_after"]
    assert result_a["reconciliation_status"] == "PASS"
    assert result_b["reconciliation_status"] == "PASS"

    expected = {
        "phase5_canonical_results.csv",
        "phase5_experimental_design_summary.csv",
        "phase5c_monte_carlo_stability.csv",
        "phase5d_primary_price_axis.csv",
        "phase5d_primary_delivery_axis.csv",
        "phase5d_selected_joint_conditions.csv",
        "phase5e_price_uncertainty.csv",
        "phase5e_delivery_uncertainty.csv",
        "phase5e_opportunity_robustness.csv",
        "phase5_robustness_classification.csv",
        "phase5_claim_boundaries.csv",
        "phase5_rq_traceability.csv",
        "phase5_reproducibility_manifest.json",
        "phase5f_final_synthesis.md",
    }
    assert {path.name for path in first.iterdir()} == expected
    assert {path.name for path in second.iterdir()} == expected
    for name in expected:
        assert (first / name).read_bytes() == (second / name).read_bytes()

    manifest = json.loads((first / "phase5_reproducibility_manifest.json").read_text())
    assert manifest["final_seed_count"] == 30
    assert manifest["reconciliation_status"] == "PASS"
    assert manifest["population"]["population_id"] == "phase5_research_population_v1"
    assert manifest["phase5c_decision"]["final_seed_count"] == 30
    assert manifest["phase4d_certification"]["status"] == "PASS_WITH_PERFORMANCE_LIMITATION"
    assert manifest["phase_boundaries"]["new_simulations_executed"] is False
    assert manifest["phase_boundaries"]["post_hoc_hypothesis_testing"] is False
    assert manifest["artifact_hashes"]
    assert pd.read_csv(first / "phase5_canonical_results.csv").shape[0] > 0

    source = (ROOT / "src/sme_sim/simulation/phase5f_synthesis.py").read_text()
    assert "run_simulation" not in source
    assert "prepare_simulation_run" not in source
    assert "scipy.stats" not in source


def test_reconciliation_fails_closed_on_any_phase5d_central_row_mismatch():
    config = load_phase5f_config(CONFIG)
    price = pd.read_csv(ROOT / config["inputs"]["phase5e_price_runs"])
    price.loc[
        (price["theta_price_id"] == "central")
        & (price["price_change"] == -0.1)
        & (price["seed"] == 51001),
        "retention_rate_52w",
    ] += 0.0001
    with pytest.raises(ValueError, match="Phase 5D.*Phase 5E|reconciliation"):
        reconcile_phase5_evidence(ROOT, config, overrides={"phase5e_price_runs": price})


def test_reconciliation_rejects_matching_behavior_with_wrong_parameter_binding():
    config = load_phase5f_config(CONFIG)
    phase5d = pd.read_csv(ROOT / config["inputs"]["phase5d_runs"])
    phase5d["theta_price_value"] = -1.0
    with pytest.raises(ValueError, match="parameter binding"):
        reconcile_phase5_evidence(ROOT, config, overrides={"phase5d_runs": phase5d})


def test_output_isolation_rejects_protected_path_and_existing_hardlink(tmp_path: Path):
    config = copy.deepcopy(load_phase5f_config(CONFIG))
    config["outputs"]["canonical_results"] = config["protected_inputs"]["phase5d_runs"]["path"]
    with pytest.raises(ValueError, match="aliases protected input"):
        synthesis.validate_output_isolation(ROOT, config)

    protected = tmp_path / "protected.csv"
    protected.write_text("protected\n", encoding="utf-8")
    alias = tmp_path / "alias.csv"
    try:
        alias.hardlink_to(protected)
    except OSError:
        pytest.skip("hard links unavailable on this filesystem")
    config = copy.deepcopy(load_phase5f_config(CONFIG))
    config["protected_inputs"] = {
        "fixture": {"path": str(protected), "sha256": "unused"}
    }
    config["outputs"] = {"canonical_results": str(alias)}
    with pytest.raises(ValueError, match="hard-link aliases protected input"):
        synthesis.validate_output_isolation(ROOT, config)
