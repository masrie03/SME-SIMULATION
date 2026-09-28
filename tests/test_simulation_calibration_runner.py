"""Tests for the stage-aware Phase 4B audit/calibration runner."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest

from sme_sim.simulation.calibration_config import (
    CalibrationApprovalError,
    load_simulation_calibration_config,
)
from sme_sim.simulation.calibration_runner import (
    build_phase4c_handoff_manifest,
    main,
    render_phase4b_report,
    run_phase4b_audit,
    run_phase4b_calibration,
)


def _inputs(tmp_path: Path):
    temporal = pd.DataFrame(
        {
            "customer_unique_id": ["A", "A", "B", "C"],
            "episode_index": [1, 2, 1, 1],
            "episode_start_timestamp": pd.to_datetime(["2020-01-01", "2020-08-01", "2020-01-05", "2020-01-10"]),
            "episode_end_timestamp": pd.to_datetime(["2020-01-01", "2020-08-01", "2020-01-05", "2020-01-10"]),
            "episode_completion_timestamp": pd.to_datetime(["2020-01-05", "2020-08-05", "2020-08-01", "2020-01-15"]),
        }
    )
    features = pd.DataFrame(
        {
            "customer_unique_id": ["A", "B", "C"], "episode_index": [1, 1, 1],
            "index_timestamp": pd.to_datetime(["2020-01-05", "2020-08-01", "2020-01-15"]),
            "primary_index_eligible": [True, True, True], "prior_episode_count": [0, 0, 0],
            "index_episode_max_delivery_difference_days": [-1.0, 2.0, float("nan")],
        }
    )
    temporal_path, features_path = tmp_path / "temporal.csv", tmp_path / "features.csv"
    temporal.to_csv(temporal_path, index=False); features.to_csv(features_path, index=False)
    return temporal_path, features_path


def _candidates() -> pd.DataFrame:
    return pd.DataFrame([
        {"member_id": "s1", "family": "shifted_exponential", "role": "primary", "cooldown_days": 7.0, "mean_wait_days": 30.0, "interval_days": None, "assumption_not_empirically_identified": True, "provenance": "researcher candidate"},
        {"member_id": "p1", "family": "deterministic_periodic", "role": "sensitivity", "cooldown_days": 7.0, "mean_wait_days": None, "interval_days": 30.0, "assumption_not_empirically_identified": True, "provenance": "researcher candidate"},
    ])


def test_audit_runner_hashes_inputs_and_writes_only_audit_outputs(tmp_path: Path) -> None:
    temporal, features = _inputs(tmp_path)
    before = {path: sha256(path.read_bytes()).hexdigest() for path in (temporal, features)}
    result = run_phase4b_audit(
        load_simulation_calibration_config("configs/simulation_calibration.yaml"),
        temporal_path=temporal, features_path=features, candidate_table=_candidates(),
        t0_audit_path=tmp_path / "audit.csv", candidate_path=tmp_path / "candidates.csv",
        report_path=tmp_path / "report.md",
    )
    assert result.input_integrity_passed
    assert before == {path: sha256(path.read_bytes()).hexdigest() for path in (temporal, features)}
    assert {path.name for path in tmp_path.iterdir()} == {"temporal.csv", "features.csv", "audit.csv", "candidates.csv", "report.md"}
    assert result.target.population_count == result.population_audit.rows.shape[0]


def test_output_aliasing_protected_input_is_rejected(tmp_path: Path) -> None:
    temporal, features = _inputs(tmp_path)
    with pytest.raises(ValueError, match="aliases protected"):
        run_phase4b_audit(
            load_simulation_calibration_config("configs/simulation_calibration.yaml"),
            temporal_path=temporal, features_path=features, candidate_table=_candidates(),
            t0_audit_path=temporal, candidate_path=tmp_path / "c.csv", report_path=tmp_path / "r.md",
        )


def test_audit_only_configuration_blocks_calibration_and_handoff() -> None:
    config = load_simulation_calibration_config("configs/simulation_calibration.yaml")
    with pytest.raises(CalibrationApprovalError, match="AUDIT_ONLY"):
        run_phase4b_calibration(config)
    with pytest.raises(CalibrationApprovalError, match="AUDIT_ONLY"):
        build_phase4c_handoff_manifest(config, alpha=1.0, regime_id="r", delivery_refit_record={}, acceptance_flags={}, unresolved_fields=())


def test_cli_calibration_mode_exits_nonzero_at_researcher_gate(capsys) -> None:
    assert main(["calibrate", "--config", "configs/simulation_calibration.yaml"]) == 2
    assert "researcher review required before Stage C" in capsys.readouterr().err


def test_report_states_methodological_boundaries(tmp_path: Path) -> None:
    temporal, features = _inputs(tmp_path)
    result = run_phase4b_audit(
        load_simulation_calibration_config("configs/simulation_calibration.yaml"),
        temporal_path=temporal, features_path=features, candidate_table=_candidates(),
        t0_audit_path=tmp_path / "a.csv", candidate_path=tmp_path / "c.csv", report_path=tmp_path / "r.md",
    )
    report = render_phase4b_report(result)
    for phrase in (
        "Brazilian Olist proxy", "researcher assumptions", "snapshot-specific",
        "full cohort", "unresolved latest", "configuration-bound alpha",
        "nuisance refit intercept", "finite non-distribution", "zero-effect price",
        "fixed during ordinary sweeps", "plausibility is not calibration",
        "no Phase 4C engine/scenario experiment implemented",
    ):
        assert phrase in report
