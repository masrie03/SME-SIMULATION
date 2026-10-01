from __future__ import annotations

import pandas as pd
import numpy as np
import pytest

from sme_sim.simulation.phase5d_analysis import (
    PRIMARY_SCENARIOS,
    SEEDS,
    build_corner_contrast,
    build_paired_deltas,
    summarize_paired,
    summarize_scenarios,
    validate_complete_matrix,
    validate_reuse_row,
)
from sme_sim.simulation.phase5c_runner import load_phase5c_config, prepare_phase5c_execution
from sme_sim.simulation.phase5d_runner import (
    IncompletePhase5DArtifact, _hashes, _reuse_rows, _validate_completed_payload,
    load_phase5d_config,
)
from pathlib import Path


def _runs() -> pd.DataFrame:
    rows = []
    for seed in SEEDS:
        base = 0.02 + (seed - 51001) * 0.00001
        for i, (scenario, price, delivery) in enumerate(PRIMARY_SCENARIOS):
            rows.append({
                "scenario_id": scenario, "seed": seed,
                "price_change": price, "delivery_shift_days": delivery,
                "retention_rate_52w": base + i * 0.001,
                "purchases_per_customer": base * 2 + i * 0.002,
                "opportunity_conversion_rate": base / 10 + i * 0.0001,
                "total_repeat_purchases": 200 + i,
                "retained_customer_count": 200 + i,
                "opportunities_per_customer": 10.0,
            })
    return pd.DataFrame(rows)


def test_matrix_is_exactly_thirteen_by_thirty():
    assert len(PRIMARY_SCENARIOS) == 13
    assert SEEDS == tuple(range(51001, 51031))
    frame = _runs()
    validate_complete_matrix(frame)
    assert len(frame) == 390
    with pytest.raises(ValueError, match="duplicate|complete"):
        validate_complete_matrix(pd.concat([frame, frame.iloc[[0]]]))


def test_reuse_requires_all_exact_execution_bindings():
    expected = {
        "scenario_id": "P0_D0", "seed": 51001, "population_hash": "p",
        "phase5_config_sha256": "c", "engine_config_sha256": "e",
        "theta_price_id": "central", "theta_price": -2.5,
        "price_provenance": "literature_informed_assumption",
        "delivery_sensitivity_id": "central_refit",
        "opportunity_registry_id": "shifted_c7_m30",
        "run_identity": "r", "trajectory_identity": "t", "pairing_identity": "q",
    }
    validate_reuse_row(expected, expected)
    for field in expected:
        broken = dict(expected); broken[field] = "wrong"
        with pytest.raises(ValueError, match="reuse mismatch"):
            validate_reuse_row(broken, expected)
    incomplete = dict(expected); incomplete.pop("run_identity")
    with pytest.raises(ValueError, match="incomplete"):
        validate_reuse_row(incomplete, expected)


def test_scenario_and_paired_summaries_use_sample_statistics_and_exact_pairing():
    frame = _runs()
    summary = summarize_scenarios(frame)
    assert len(summary) == 13
    assert set(["n", "mean", "median", "sd", "mcse", "q025", "q975"]).issubset(summary)
    paired = build_paired_deltas(frame)
    assert len(paired) == 12 * 30
    assert paired.groupby("scenario_id")["seed"].nunique().eq(30).all()
    assert np.allclose(
        paired.loc[paired["scenario_id"].eq("P-10_D0"), "delta_retention"], -0.002
    )
    paired_summary = summarize_paired(paired)
    assert len(paired_summary) == 12
    assert (paired_summary["count_positive"] + paired_summary["count_zero"] + paired_summary["count_negative"]).eq(30).all()


def test_missing_or_duplicate_reference_pair_fails():
    frame = _runs()
    missing = frame.loc[~(frame["scenario_id"].eq("P0_D0") & frame["seed"].eq(51001))]
    with pytest.raises(ValueError, match="complete|reference"):
        build_paired_deltas(missing)


def test_corner_contrast_uses_frozen_orientation_per_seed():
    contrast = build_corner_contrast(_runs())
    assert len(contrast) == 30
    assert contrast["joint_corner_contrast"].abs().lt(1e-12).all()


def test_real_phase5c_reuse_candidates_all_match_exact_prepared_identities():
    root = Path.cwd()
    config = load_phase5d_config(root / "configs/phase5d_primary_experiments.yaml")
    context = prepare_phase5c_execution(
        root, load_phase5c_config(root / "configs/phase5c_seed_stability.yaml")
    )
    rows, manifest, rejected = _reuse_rows(root, config, context)
    assert len(rows) == 90
    assert len(manifest) == 90
    assert rejected == []
    assert {row["execution_source"] for row in rows} == {"phase5c_reuse"}


def test_resume_rejects_partial_or_config_mismatched_payload():
    payload = {
        "row": {"scenario_id": "P-5_D0", "seed": 51001,
                "phase5d_config_sha256": "a" * 64, "completion_status": "COMPLETE",
                "mean_repeat_purchases_among_retained_customers": 1.2,
                "delivery_summary_available": True,
                "realised_delivery_count": 10,
                "pending_delivery_count_at_end": 1,
                "delivery_difference_valid_count": 10,
                "delivery_difference_mean_days": 0.5,
                "delivery_difference_min_days": -2.0,
                "delivery_difference_max_days": 3.0},
        "weekly": [{"week_index": week} for week in range(52)],
    }
    _validate_completed_payload(payload, "P-5_D0", 51001, "a" * 64)
    for mutation in (
        {"row": {**payload["row"], "phase5d_config_sha256": "b" * 64}, "weekly": payload["weekly"]},
        {"row": {**payload["row"], "seed": 51002}, "weekly": payload["weekly"]},
        {"row": payload["row"]},
    ):
        with pytest.raises(ValueError, match="completed Phase 5D"):
            _validate_completed_payload(mutation, "P-5_D0", 51001, "a" * 64)
    incomplete = {"row": {k: v for k, v in payload["row"].items() if k != "delivery_difference_mean_days"}, "weekly": payload["weekly"]}
    with pytest.raises(IncompletePhase5DArtifact):
        _validate_completed_payload(incomplete, "P-5_D0", 51001, "a" * 64)


def test_all_phase5d_protected_hashes_match_before_execution():
    config = load_phase5d_config("configs/phase5d_primary_experiments.yaml")
    observed = _hashes(Path.cwd(), config["protected_inputs"])
    assert set(observed) == set(config["protected_inputs"])

