from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pathlib import Path
import yaml

from sme_sim.simulation.phase5e_analysis import (
    DELIVERY_IDS,
    OPPORTUNITY_REGIMES,
    PRICE_ASSUMPTIONS,
    SEEDS,
    build_analytical_cells,
    build_paired_deltas,
    summarize_cells,
    summarize_paired,
    validate_zero_price_reconciliation,
    validate_component_matrix,
    validate_reuse_row,
)
from sme_sim.simulation.phase5e_runner import (
    execute_resumable_component,
    load_phase5e_config,
    load_validated_phase5d_reuse,
    prepare_phase5e_contexts,
)


def _synthetic_runs(component: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    cells = build_analytical_cells().query("component == @component").copy()
    rows: list[dict[str, object]] = []
    for cell_index, cell in enumerate(cells.itertuples(index=False)):
        for seed_index, seed in enumerate(SEEDS):
            value = 0.01 + cell_index * 0.001 + seed_index * 0.00001
            rows.append({
                "component": component,
                "analytical_cell_id": cell.analytical_cell_id,
                "seed": seed,
                "retention_rate_52w": value,
                "purchases_per_customer": 2 * value,
                "opportunity_conversion_rate": value / 5,
                "total_repeat_purchases": 100 + cell_index,
                "retained_customer_count": round(value * 10_000),
                "opportunities_per_customer": 10.0,
            })
    return pd.DataFrame(rows), cells


def test_frozen_registries_build_only_the_three_approved_components():
    assert PRICE_ASSUMPTIONS == {"low": -1.0, "central": -2.5, "high": -4.0}
    assert DELIVERY_IDS == (
        "central_refit", "clustered_ci_lower", "clustered_ci_upper",
        "T10", "T15", "T20", "T25", "zero_effect",
    )
    assert OPPORTUNITY_REGIMES == (
        "shifted_c7_m30", "shifted_c14_m60", "periodic_c7_i30", "periodic_c14_i60",
    )
    assert SEEDS == tuple(range(51001, 51031))
    cells = build_analytical_cells()
    assert cells.groupby("component").size().to_dict() == {
        "price_uncertainty": 9,
        "delivery_uncertainty": 24,
        "opportunity_robustness": 12,
    }
    assert len(cells) == 45
    price = cells.query("component == 'price_uncertainty'")
    assert set(price.theta_price_id) == {"low", "central", "high"}
    assert set(price.price_change) == {-0.1, 0.0, 0.1}
    assert "zero_reference" not in set(price.theta_price_id)
    delivery = cells.query("component == 'delivery_uncertainty'")
    assert set(delivery.delivery_sensitivity_id) == set(DELIVERY_IDS)
    assert set(delivery.delivery_shift_days) == {-5.0, 0.0, 5.0}
    opportunity = cells.query("component == 'opportunity_robustness'")
    assert set(opportunity.opportunity_regime_id) == set(OPPORTUNITY_REGIMES)
    assert set(opportunity.context_id) == {
        "REFERENCE", "LOW_PRICE_NEGATIVE_DELIVERY_SHIFT",
        "HIGH_PRICE_POSITIVE_DELIVERY_SHIFT",
    }


@pytest.mark.parametrize("component,expected_rows,expected_contrasts", [
    ("price_uncertainty", 270, 180),
    ("delivery_uncertainty", 720, 480),
    ("opportunity_robustness", 360, 240),
])
def test_component_matrix_pairing_and_summaries_are_exact(
    component: str, expected_rows: int, expected_contrasts: int,
):
    runs, cells = _synthetic_runs(component)
    validate_component_matrix(runs, cells, component)
    assert len(runs) == expected_rows
    summary = summarize_cells(runs, cells, component)
    assert len(summary) == len(cells)
    assert {"n", "mean", "median", "sd", "mcse", "q025", "q975"} <= set(summary)
    paired = build_paired_deltas(runs, cells, component)
    assert len(paired) == expected_contrasts
    paired_summary = summarize_paired(paired, cells, component)
    assert len(paired_summary) == expected_contrasts // 30
    assert {
        "purchases_per_customer_difference_mean",
        "purchases_per_customer_difference_sd",
        "purchases_per_customer_difference_mcse",
        "opportunity_conversion_rate_difference_mean",
        "opportunity_conversion_rate_difference_sd",
        "opportunity_conversion_rate_difference_mcse",
    } <= set(paired_summary)
    assert (
        paired_summary.count_positive
        + paired_summary.count_zero
        + paired_summary.count_negative
    ).eq(30).all()


def test_pairing_uses_each_assumptions_own_zero_reference():
    runs, cells = _synthetic_runs("price_uncertainty")
    paired = build_paired_deltas(runs, cells, "price_uncertainty")
    low_minus = paired.query("analytical_cell_id == 'price__low__m10'")
    central_minus = paired.query("analytical_cell_id == 'price__central__m10'")
    assert low_minus.reference_cell_id.eq("price__low__zero").all()
    assert central_minus.reference_cell_id.eq("price__central__zero").all()
    assert np.allclose(low_minus.delta_retention, -0.001)


def test_duplicate_missing_and_reuse_provenance_mismatches_fail():
    runs, cells = _synthetic_runs("price_uncertainty")
    with pytest.raises(ValueError, match="duplicate|matrix"):
        validate_component_matrix(pd.concat([runs, runs.iloc[[0]]]), cells, "price_uncertainty")
    with pytest.raises(ValueError, match="matrix"):
        validate_component_matrix(runs.iloc[:-1], cells, "price_uncertainty")
    expected = {
        "seed": 51001, "population_hash": "p", "run_identity": "r",
        "theta_price_id": "central", "delivery_sensitivity_id": "central_refit",
        "opportunity_regime_id": "shifted_c7_m30", "alpha_value": -6.3,
    }
    validate_reuse_row(expected, expected)
    for field in expected:
        broken = dict(expected); broken[field] = "wrong"
        with pytest.raises(ValueError, match="reuse mismatch"):
            validate_reuse_row(broken, expected)


def test_phase5e_config_and_real_phase5d_reuse_are_exactly_frozen():
    root = Path.cwd()
    config = load_phase5e_config(root / "configs/phase5e_robustness.yaml")
    assert config["phase_boundaries"] == {
        "alpha_calibration": False, "behavioural_refit": False, "phase5f_execution": False,
    }
    cells = build_analytical_cells()
    contexts = prepare_phase5e_contexts(root, config, cells)
    rows, reuse, rejected = load_validated_phase5d_reuse(root, config, cells, contexts)
    assert len(rows) == 270
    assert len(reuse) == 270
    assert rejected == []
    assert len({row["source_run_identity"] for row in reuse}) == 210
    assert {row["execution_source"] for row in rows} == {"phase5d_reuse"}
    assert {row["theta_delivery_value"] for row in rows} == {-0.003483469387952793}


@pytest.mark.parametrize("mutate", [
    lambda raw: raw["delivery_uncertainty"].update({"delivery_shift_days": [-5, 0, 2, 5]}),
    lambda raw: raw["delivery_uncertainty"].update({"price_change": 0.1}),
    lambda raw: raw["opportunity_robustness"].update({"theta_price_id": "low"}),
    lambda raw: raw["opportunity_robustness"]["contexts"]["REFERENCE"].update({"price_change": 0.1}),
])
def test_phase5e_config_rejects_any_nonapproved_component_value(tmp_path: Path, mutate):
    raw = yaml.safe_load(Path("configs/phase5e_robustness.yaml").read_text(encoding="utf-8"))
    mutate(raw)
    path = tmp_path / "phase5e.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="registry|configuration"):
        load_phase5e_config(path)


def test_component_persistence_is_atomic_strict_and_resumable(tmp_path: Path):
    cells = build_analytical_cells().query("component == 'price_uncertainty'").copy()
    reused = [{
        "component": "price_uncertainty", "analytical_cell_id": "price__central__zero",
        "seed": seed, "retention_rate_52w": 0.02, "purchases_per_customer": 0.021,
        "opportunity_conversion_rate": 0.002, "total_repeat_purchases": 210,
        "retained_customer_count": 200, "opportunities_per_customer": 10.0,
        "runtime_seconds": 1.0, "run_identity": f"reuse-{seed}",
        "trajectory_identity": f"reuse-{seed}", "pairing_identity": f"pair-{seed}",
        "execution_source": "phase5d_reuse", "completion_status": "COMPLETE",
    } for seed in SEEDS]
    calls: list[tuple[str, int]] = []

    def run_one(cell, seed):
        calls.append((cell["analytical_cell_id"], seed))
        return {
            "retention_rate_52w": 0.01, "purchases_per_customer": 0.011,
            "opportunity_conversion_rate": 0.001, "total_repeat_purchases": 110,
            "retained_customer_count": 100, "opportunities_per_customer": 10.0,
            "runtime_seconds": 0.1, "run_identity": f"{cell['analytical_cell_id']}-{seed}",
            "trajectory_identity": f"{cell['analytical_cell_id']}-{seed}",
            "pairing_identity": f"pair-{seed}",
        }

    first, created = execute_resumable_component(
        "price_uncertainty", cells, reused, tmp_path, "a" * 64, run_one,
    )
    assert len(first) == 270
    assert created == 240
    assert len(calls) == 240
    calls.clear()
    second, created = execute_resumable_component(
        "price_uncertainty", cells, reused, tmp_path, "a" * 64, run_one,
    )
    assert len(second) == 270
    assert created == 0
    assert calls == []
    completed = next(tmp_path.glob("*.json"))
    completed.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="persisted Phase 5E"):
        execute_resumable_component(
            "price_uncertainty", cells, reused, tmp_path, "a" * 64, run_one,
        )


def test_shard_filter_executes_disjoint_identity_subset(tmp_path: Path):
    cells = build_analytical_cells().query("component == 'price_uncertainty'").copy()
    calls: list[tuple[str, int]] = []

    def run_one(cell, seed):
        calls.append((cell["analytical_cell_id"], seed))
        return {
            "retention_rate_52w": 0.01, "purchases_per_customer": 0.011,
            "opportunity_conversion_rate": 0.001, "total_repeat_purchases": 110,
            "retained_customer_count": 100, "opportunities_per_customer": 10.0,
            "runtime_seconds": 0.1, "run_identity": f"{cell['analytical_cell_id']}-{seed}",
            "trajectory_identity": f"{cell['analytical_cell_id']}-{seed}",
            "pairing_identity": f"pair-{seed}",
        }

    rows, created = execute_resumable_component(
        "price_uncertainty", cells, [], tmp_path, "a" * 64, run_one,
        job_filter=lambda _cell, seed: seed % 2 == 0,
    )
    assert created == 9 * 15
    assert len(rows) == created
    assert all(seed % 2 == 0 for _, seed in calls)


def test_execution_failure_is_persisted_separately_and_never_completed(tmp_path: Path):
    cells = build_analytical_cells().query("component == 'price_uncertainty'").head(1)

    def fail(_cell, _seed):
        raise RuntimeError("synthetic execution failure")

    with pytest.raises(RuntimeError, match="synthetic execution failure"):
        execute_resumable_component(
            "price_uncertainty", cells, [], tmp_path, "a" * 64, fail,
            job_filter=lambda _cell, seed: seed == 51001,
        )
    failures = list(tmp_path.glob("*.failure.json"))
    assert len(failures) == 1
    assert '"completion_status": "FAILED"' in failures[0].read_text(encoding="utf-8")
    assert list(tmp_path.glob("*.json")) == failures


def test_zero_price_cells_reconcile_actual_behavior_by_seed():
    runs, _ = _synthetic_runs("price_uncertainty")
    zero_ids = ["price__low__zero", "price__central__zero", "price__high__zero"]
    baseline = runs.loc[runs.analytical_cell_id.eq(zero_ids[0])].copy()
    identical = pd.concat([
        baseline.assign(analytical_cell_id=cell_id) for cell_id in zero_ids
    ], ignore_index=True)
    identical["delivery_difference_mean_days"] = -11.0
    identical.loc[
        identical.analytical_cell_id.eq("price__central__zero"),
        "delivery_difference_mean_days",
    ] = np.nan
    validate_zero_price_reconciliation(identical)
    broken = identical.copy()
    broken.loc[broken.analytical_cell_id.eq("price__high__zero"), "retention_rate_52w"] += 0.0001
    with pytest.raises(ValueError, match="zero-price reconciliation"):
        validate_zero_price_reconciliation(broken)
