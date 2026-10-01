from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from sme_sim.simulation.phase6a_runner import (
    execute_resumable_validation,
    load_phase6a_config,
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
