from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from sme_sim.simulation.phase6a_runner import (
    _build_history_comparison,
    _render_report,
    execute_resumable_validation,
    load_phase6a_config,
    validate_phase6a_output_isolation,
)


def test_phase6a_config_freezes_only_baseline_30_seed_validation() -> None:
    config = load_phase6a_config(Path("configs/phase6a_pattern_validation.yaml"))
    assert config.t0 == "2018-03-02 15:00:37"
    assert config.empirical_population_count == 52230
    assert config.simulation_population_count == 10000
    assert config.scenario_id == "P0_D0"
    assert config.seeds == tuple(range(51001, 51031))
    assert config.cumulative_horizons == (30, 60, 90, 120, 180)
    assert config.opportunity_registry_id == "shifted_c7_m30"
    assert config.theta_price_id == "central"
    assert config.delivery_sensitivity_id == "central_refit"


def test_phase6a_config_rejects_scenario_or_seed_expansion(tmp_path: Path) -> None:
    raw = yaml.safe_load(Path("configs/phase6a_pattern_validation.yaml").read_text())
    raw["scenario"]["scenario_id"] = "P-10_D0"
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="baseline"):
        load_phase6a_config(path)

    raw = yaml.safe_load(Path("configs/phase6a_pattern_validation.yaml").read_text())
    raw["seeds"].append(51031)
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="seeds"):
        load_phase6a_config(path)


def test_phase6a_runs_are_atomic_resumable_and_exactly_bound(tmp_path: Path) -> None:
    calls: list[int] = []

    def run_one(seed: int):
        calls.append(seed)
        return {
            "seed": seed,
            "scenario_id": "P0_D0",
            "phase6a_config_sha256": "c" * 64,
            "population_hash": "p" * 64,
            "trajectory_identity": f"trajectory-{seed}",
            "pairing_identity": f"pairing-{seed}",
            "retention_rate_52w": 0.02,
            "retained_customer_count_52w": 2,
            "runtime_seconds": 0.1,
            "cumulative_rates": {"30": 0.0, "60": 0.0, "90": 0.01, "120": 0.01, "180": 0.01},
            "time_to_first_days": [90.0],
            "repeat_count_proportions": {"0": 0.99, "1": 0.01, "2+": 0.0},
            "history_state": {
                "first_purchase": {"population_count": 90, "repeat_count": 1, "repeat_rate": 1 / 90},
                "returning": {"population_count": 10, "repeat_count": 0, "repeat_rate": 0.0},
            },
            "completion_status": "COMPLETE",
        }

    provenance = {
        "scenario_id": "P0_D0", "phase6a_config_sha256": "c" * 64,
        "population_hash": "p" * 64,
    }
    first = execute_resumable_validation(tmp_path, (51001, 51002), provenance, run_one)
    second = execute_resumable_validation(tmp_path, (51001, 51002), provenance, run_one)
    assert len(first) == len(second) == 2
    assert calls == [51001, 51002]

    damaged = next(tmp_path.glob("*.json"))
    damaged.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete or incompatible"):
        execute_resumable_validation(tmp_path, (51001, 51002), provenance, run_one)


def test_phase6a_report_rendering_has_no_optional_tabulate_dependency() -> None:
    comparison = __import__("pandas").DataFrame(
        [{"pattern": "cumulative_repeat_rate", "value": 0.0123456789}]
    )
    history = __import__("pandas").DataFrame(
        [{"history_state": "first_purchase", "repeat_rate_gap": -0.001}]
    )
    evidence = {"wasserstein_distance_days": 1.25, "jensen_shannon_divergence": 0.01}
    manifest = {"seeds": list(range(51001, 51031))}

    report = _render_report(comparison, history, evidence, manifest)

    assert "| pattern | value |" in report
    assert "| cumulative_repeat_rate | 0.01234568 |" in report
    assert "| first_purchase | -0.00100000 |" in report


def test_phase6a_outputs_cannot_alias_protected_inputs(tmp_path: Path) -> None:
    protected = tmp_path / "protected.csv"
    protected.write_text("frozen\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="aliases protected input"):
        validate_phase6a_output_isolation(
            (protected,),
            (protected,),
        )


def test_history_comparison_reports_requested_gap_discrepancy() -> None:
    evidence = {
        "history_state_comparison": __import__("pandas").DataFrame(
            [
                {"history_state": "first_purchase", "empirical_repeat_rate": 0.01},
                {"history_state": "returning", "empirical_repeat_rate": 0.05},
            ]
        ),
        "empirical_history_gap": 0.04,
        "simulation_mean_history_gap": 0.015,
        "history_gap_discrepancy": -0.025,
    }
    simulated = [
        {
            "history_state": {
                "first_purchase": {"repeat_rate": 0.01},
                "returning": {"repeat_rate": 0.025},
            }
        }
    ]

    output = _build_history_comparison(evidence, simulated)
    gap = output.loc[output["history_state"].eq("returning_minus_first_purchase")].iloc[0]

    assert gap["empirical_repeat_rate"] == pytest.approx(0.04)
    assert gap["simulation_mean_repeat_rate"] == pytest.approx(0.015)
    assert gap["gap_difference_simulation_minus_empirical"] == pytest.approx(-0.025)
    assert gap["absolute_gap_discrepancy"] == pytest.approx(0.025)
