"""Tests for the stage-aware Phase 4B audit/calibration runner."""

from __future__ import annotations

from hashlib import sha256
from dataclasses import replace
from pathlib import Path
import json

import pandas as pd
import pytest

from sme_sim.simulation.calibration_config import (
    CalibrationApprovalError,
    load_simulation_calibration_config,
    CalibrationStage,
)
from sme_sim.simulation.calibration_runner import (
    build_delivery_uncertainty_table,
    build_phase4c_handoff_manifest,
    main,
    render_phase4b_report,
    run_phase4b_audit,
    run_phase4b_calibration,
)
from sme_sim.simulation.delivery_calibration import DeliveryUncertaintyEntry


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


def _audit_config():
    approved = load_simulation_calibration_config("configs/simulation_calibration.yaml")
    return replace(
        approved,
        stage=CalibrationStage.AUDIT_ONLY,
        opportunity_registry=(),
        researcher_approval=None,
        solver_controls=None,
        t0=replace(
            approved.t0,
            approved_t0=None,
            approved_observation_end=None,
            expected_population_count=None,
            expected_repeat_count=None,
            expected_unresolved_exclusions=None,
        ),
        delivery=replace(approved.delivery, maximum_resampling_attempts=None),
    )


def test_audit_runner_hashes_inputs_and_writes_only_audit_outputs(tmp_path: Path) -> None:
    temporal, features = _inputs(tmp_path)
    before = {path: sha256(path.read_bytes()).hexdigest() for path in (temporal, features)}
    result = run_phase4b_audit(
        _audit_config(),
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
            _audit_config(),
            temporal_path=temporal, features_path=features, candidate_table=_candidates(),
            t0_audit_path=temporal, candidate_path=tmp_path / "c.csv", report_path=tmp_path / "r.md",
        )


def test_audit_only_configuration_blocks_calibration_and_handoff() -> None:
    config = _audit_config()
    with pytest.raises(CalibrationApprovalError, match="AUDIT_ONLY"):
        run_phase4b_calibration(config)
    with pytest.raises(CalibrationApprovalError, match="AUDIT_ONLY"):
        build_phase4c_handoff_manifest(config, alpha=1.0, regime_id="r", delivery_refit_record={}, acceptance_flags={}, unresolved_fields=())


def test_explicit_approved_repository_config_does_not_weaken_audit_gate() -> None:
    config_path = Path("configs/simulation_calibration.yaml")
    approved = load_simulation_calibration_config(config_path)
    audit = _audit_config()
    assert approved.stage is CalibrationStage.CALIBRATION_APPROVED
    with pytest.raises(CalibrationApprovalError, match="AUDIT_ONLY"):
        run_phase4b_calibration(audit)


def test_report_states_methodological_boundaries(tmp_path: Path) -> None:
    temporal, features = _inputs(tmp_path)
    result = run_phase4b_audit(
        _audit_config(),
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


def test_handoff_manifest_carries_all_regimes_and_keeps_refit_intercept_separate() -> None:
    config = load_simulation_calibration_config("configs/simulation_calibration.yaml")
    calibrations = [
        {
            "opportunity_registry_id": member.member_id,
            "regime_id": f"regime-{index}",
            "alpha": -5.0 - index,
            "accepted": True,
            "unused_parameter": float("nan"),
        }
        for index, member in enumerate(config.opportunity_registry)
    ]
    refit = {
        "delivery_refit_intercept": -4.0,
        "delivery_refit_intercept_simulator_consumable": False,
        "theta_delivery_signed_days": -0.01,
    }
    manifest = build_phase4c_handoff_manifest(
        config,
        calibration_records=calibrations,
        delivery_refit_record=refit,
        acceptance_flags={"all_regimes_accepted": True, "protected_hashes": True},
        unresolved_fields=(),
        protected_input_hashes={"upstream.csv": "a" * 64},
        calibration_config_sha256="b" * 64,
    )
    assert len(manifest["opportunity_regimes"]) == 4
    assert manifest["opportunity_regimes"][0]["simulation_baseline"]["simulator_consumable"] is True
    assert "alpha" not in manifest["opportunity_regimes"][0]
    assert "alpha" not in manifest["delivery_refit"]
    assert manifest["delivery_refit"]["delivery_refit_intercept_role"] == "NON_SIMULATOR_BASELINE"
    assert manifest["reference_price"]["theta_price"] == 0.0
    json.dumps(manifest, allow_nan=False)

    duplicated = [dict(calibrations[0]) for _ in calibrations]
    with pytest.raises(CalibrationApprovalError, match="registry IDs"):
        build_phase4c_handoff_manifest(
            config,
            calibration_records=duplicated,
            delivery_refit_record=refit,
            acceptance_flags={"accepted": True},
            unresolved_fields=(),
            protected_input_hashes={"upstream.csv": "a" * 64},
            calibration_config_sha256="b" * 64,
        )


def test_uncertainty_artifact_has_no_weights_probabilities_or_selection_fields() -> None:
    frame = build_delivery_uncertainty_table((
        DeliveryUncertaintyEntry(-0.01, ("central_refit",)),
        DeliveryUncertaintyEntry(0.0, ("zero_effect",)),
    ))
    assert list(frame.columns) == [
        "theta_delivery_signed_days", "provenance", "parameterization", "is_distribution"
    ]
    assert not {"weight", "probability", "rank", "winner", "selected"} & set(frame.columns)
