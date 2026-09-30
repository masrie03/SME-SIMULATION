import math

import numpy as np
import pandas as pd
import pytest

from sme_sim.simulation.phase5c_seed_stability import (
    CANDIDATE_SEEDS,
    CHECKPOINTS,
    PRIMARY_QUANTITIES,
    PRIMARY_SCENARIOS,
    build_primary_quantity_series,
    checkpoint_seed_prefix,
    compute_checkpoint_summaries,
    decide_final_seed_count,
    summarize_quantity,
    summarize_secondary_metrics,
    validate_phase5d_reuse_metadata,
    validate_run_frame,
    validate_seed_registry,
)


def make_runs(n_seeds: int = 40) -> pd.DataFrame:
    seeds = list(CANDIDATE_SEEDS[:n_seeds])
    rows = []

    for i, seed in enumerate(seeds):
        baseline = 0.0500 + ((i % 5) - 2) * 0.0002
        favorable = baseline + 0.0040 + ((i % 3) - 1) * 0.0001
        adverse = baseline - 0.0030 + ((i % 4) - 1.5) * 0.0001
        values = {
            "P0_D0": baseline,
            "P-10_D-5": favorable,
            "P+10_D+5": adverse,
        }
        for scenario, retention in values.items():
            rows.append({
                "scenario_id": scenario,
                "seed": seed,
                "retention_rate_52w": retention,
                "purchases_per_customer": retention * 1.2,
                "opportunity_conversion_rate": retention / 10,
                "total_repeat_purchases": int(round(retention * 10_000)),
                "retained_customer_count": int(round(retention * 10_000)),
                "opportunities_per_customer": 12.0 + (i % 2) * 0.1,
                "population_hash": "abc123",
                "config_hash": "cfg456",
                "theta_price_id": "central",
            })
    return pd.DataFrame(rows)


def test_frozen_seed_registry_is_exact():
    assert len(CANDIDATE_SEEDS) == 40
    assert CANDIDATE_SEEDS[0] == 51001
    assert CANDIDATE_SEEDS[-1] == 51040
    assert validate_seed_registry(CANDIDATE_SEEDS) == CANDIDATE_SEEDS


def test_seed_registry_rejects_missing_or_reordered_seed():
    bad = list(CANDIDATE_SEEDS)
    bad[0], bad[1] = bad[1], bad[0]
    with pytest.raises(ValueError, match="must match"):
        validate_seed_registry(bad)


@pytest.mark.parametrize(
    ("checkpoint", "expected_last"),
    [(5, 51005), (10, 51010), (20, 51020), (30, 51030), (40, 51040)],
)
def test_checkpoint_seed_prefix_uses_first_n_frozen_seeds(checkpoint, expected_last):
    seeds = checkpoint_seed_prefix(checkpoint)
    assert len(seeds) == checkpoint
    assert seeds[-1] == expected_last


def test_unsupported_checkpoint_is_rejected():
    with pytest.raises(ValueError, match="Unsupported checkpoint"):
        checkpoint_seed_prefix(25)


def test_run_frame_rejects_duplicate_scenario_seed_result():
    frame = pd.concat([make_runs(5), make_runs(5).iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate scenario/seed"):
        validate_run_frame(frame)


def test_run_frame_rejects_unknown_scenario():
    frame = make_runs(5)
    frame.loc[0, "scenario_id"] = "NOT_APPROVED"
    with pytest.raises(ValueError, match="Unexpected scenarios"):
        validate_run_frame(frame)


def test_primary_quantities_are_paired_by_identical_seed():
    frame = make_runs(30)
    quantities = build_primary_quantity_series(frame, checkpoint_n=30)
    assert tuple(quantities) == PRIMARY_QUANTITIES
    assert list(quantities["baseline_retention"].index) == list(CANDIDATE_SEEDS[:30])
    assert np.allclose(
        quantities["delta_retention_favorable"],
        frame.query("scenario_id == 'P-10_D-5'").sort_values("seed").iloc[:30]["retention_rate_52w"].to_numpy()
        - frame.query("scenario_id == 'P0_D0'").sort_values("seed").iloc[:30]["retention_rate_52w"].to_numpy(),
    )


def test_missing_seed_in_one_scenario_breaks_pairing():
    frame = make_runs(30)
    frame = frame.loc[~(frame["scenario_id"].eq("P+10_D+5") & frame["seed"].eq(51017))].copy()
    with pytest.raises(ValueError, match="Missing P\\+10_D\\+5 results"):
        build_primary_quantity_series(frame, checkpoint_n=30)


def test_summary_math_matches_manual_mcse_and_half_width():
    values = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
    sd = np.std(values, ddof=1)
    result = summarize_quantity(
        values, quantity="baseline_retention", checkpoint_n=5,
        previous_checkpoint_mean=None, previous_checkpoint_n=None,
    )
    assert result.mean == pytest.approx(0.03)
    assert result.sd == pytest.approx(sd)
    assert result.mcse == pytest.approx(sd / math.sqrt(5))
    assert result.mc_95_half_width == pytest.approx(1.96 * sd / math.sqrt(5))
    assert result.absolute_drift is None
    assert result.drift_pass is None


def test_summary_drift_is_absolute_mean_change():
    result = summarize_quantity(
        np.array([0.0501] * 30), quantity="baseline_retention", checkpoint_n=30,
        previous_checkpoint_mean=0.0507, previous_checkpoint_n=20,
    )
    assert result.absolute_drift == pytest.approx(0.0006)
    assert result.drift_pass is True


def test_checkpoint_summaries_have_exact_three_primary_quantities():
    stability = compute_checkpoint_summaries(make_runs(30), executed_checkpoints=(5, 10, 20, 30))
    assert set(stability["quantity"]) == set(PRIMARY_QUANTITIES)
    assert set(stability["checkpoint_n"]) == {5, 10, 20, 30}
    assert len(stability) == 12


def test_all_pass_at_30_stops_without_40():
    stability = compute_checkpoint_summaries(make_runs(30), executed_checkpoints=(5, 10, 20, 30))
    decision = decide_final_seed_count(stability)
    assert decision.final_seed_count == 30
    assert decision.extend_to_40 is False
    assert decision.stability_limitation is False


def test_any_failure_at_30_requires_extension_to_40():
    stability = compute_checkpoint_summaries(make_runs(30), executed_checkpoints=(5, 10, 20, 30))
    mask = stability["quantity"].eq("baseline_retention") & stability["checkpoint_n"].eq(30)
    stability.loc[mask, "precision_pass"] = False
    decision = decide_final_seed_count(stability)
    assert decision.final_seed_count == 40
    assert decision.extend_to_40 is True
    assert decision.failed_quantities_at_30 == ("baseline_retention",)


def test_40_is_final_even_if_stability_target_still_fails():
    stability = compute_checkpoint_summaries(make_runs(40), executed_checkpoints=(5, 10, 20, 30, 40))
    stability.loc[stability["quantity"].eq("baseline_retention") & stability["checkpoint_n"].eq(30), "precision_pass"] = False
    stability.loc[stability["quantity"].eq("delta_retention_adverse") & stability["checkpoint_n"].eq(40), "drift_pass"] = False
    decision = decide_final_seed_count(stability)
    assert decision.final_seed_count == 40
    assert decision.extend_to_40 is True
    assert decision.stability_limitation is True
    assert decision.failed_quantities_at_40 == ("delta_retention_adverse",)


def test_secondary_metrics_do_not_enter_primary_stopping_decision():
    frame = make_runs(30)
    frame["purchases_per_customer"] = np.arange(len(frame), dtype=float) * 1000
    secondary = summarize_secondary_metrics(frame, checkpoint_n=30)
    decision = decide_final_seed_count(compute_checkpoint_summaries(frame, executed_checkpoints=(5, 10, 20, 30)))
    assert not secondary.empty
    assert decision.final_seed_count == 30


def test_phase5d_reuse_metadata_requires_exact_binding():
    frame = make_runs(5)
    validate_phase5d_reuse_metadata(frame, expected_values={
        "population_hash": "abc123", "config_hash": "cfg456", "theta_price_id": "central",
    })
    broken = frame.copy()
    broken.loc[broken.index[0], "config_hash"] = "different"
    with pytest.raises(ValueError, match="reuse mismatch"):
        validate_phase5d_reuse_metadata(broken, expected_values={"config_hash": "cfg456"})


def test_primary_scenario_registry_is_exact_and_small():
    assert PRIMARY_SCENARIOS == ("P0_D0", "P-10_D-5", "P+10_D+5")
    assert len(PRIMARY_SCENARIOS) == 3


def test_checkpoint_registry_is_frozen():
    assert CHECKPOINTS == (5, 10, 20, 30, 40)
