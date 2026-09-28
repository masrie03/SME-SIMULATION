"""Complete synthetic protected artifacts for Phase 4C automated tests."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from sme_sim.simulation.calibration_config import (
    build_calibration_regime_id,
    load_simulation_calibration_config,
)
from sme_sim.simulation.engine_config import ProtectedArtifactSpec, SimulationEngineConfig, load_simulation_engine_config


SYNTHETIC_ALPHAS = {
    "shifted_c7_m30": -6.3231201171875,
    "shifted_c14_m60": -5.6016845703125,
    "periodic_c7_i30": -6.3170166015625,
    "periodic_c14_i60": -5.6114501953125,
}
SYNTHETIC_COHORT_HASH = "c" * 64
SYNTHETIC_T0 = pd.Timestamp("2018-03-02 15:00:37")
CENTRAL_THETA = -0.003483469387952793


def synthetic_engine_config(tmp_path: Path) -> SimulationEngineConfig:
    base = load_simulation_engine_config("configs/simulation_engine.yaml")
    calibration_path = Path("configs/simulation_calibration.yaml").resolve()
    semantics_path = Path("configs/simulation_semantics.yaml").resolve()
    policy_path = Path("configs/behavioural_parameter_policy.yaml").resolve()
    calibration = load_simulation_calibration_config(calibration_path)

    baseline_path = tmp_path / "baseline.csv"
    pd.DataFrame(
        [
            {"opportunity_registry_id": member_id, "alpha": alpha}
            for member_id, alpha in SYNTHETIC_ALPHAS.items()
        ]
    ).to_csv(baseline_path, index=False)
    uncertainty_path = tmp_path / "uncertainty.csv"
    pd.DataFrame(
        [
            (-0.003483469387952793, "central_refit"),
            (-0.009421888140993323, "clustered_ci_lower"),
            (0.002454949365087737, "clustered_ci_upper"),
            (-0.0072800839121016, "T10"),
            (-0.0089930227920982, "T15"),
            (-0.0076869081114151, "T20"),
            (-0.0093104582479981, "T25"),
            (0.0, "zero_effect"),
        ],
        columns=["theta_delivery_signed_days", "provenance"],
    ).assign(
        parameterization="signed_delivery_difference_days",
        is_distribution=False,
    ).to_csv(uncertainty_path, index=False)

    regimes = []
    for member in calibration.opportunity_registry:
        regimes.append(
            {
                "opportunity_registry_id": member.member_id,
                "opportunity_family": member.family.value,
                "opportunity_role": member.role.value,
                "cooldown_days": float(member.cooldown_days),
                "post_cooldown_mean_wait_days": member.mean_wait_days,
                "interval_days": member.interval_days,
                "regime_id": build_calibration_regime_id(
                    config=calibration,
                    t0=SYNTHETIC_T0,
                    cohort_identity_hash=SYNTHETIC_COHORT_HASH,
                    opportunity_member=member,
                    reference_conditions=calibration.reference_conditions,
                    delivery_sensitivity_value=CENTRAL_THETA,
                    calibration_seeds=calibration.solver_controls.calibration_seeds,
                ),
                "cohort_identity_hash": SYNTHETIC_COHORT_HASH,
                "population_count": 2,
                "accepted": True,
                "converged": True,
                "theta_price_reference": 0.0,
                "simulation_baseline": {
                    "alpha": SYNTHETIC_ALPHAS[member.member_id],
                    "simulator_consumable": True,
                },
            }
        )
    manifest_path = tmp_path / "handoff.json"
    manifest_path.write_text(
        json.dumps(
            {
                "approved": True,
                "calibration_configuration": {
                    "configuration_sha256": sha256(calibration_path.read_bytes()).hexdigest(),
                    "t0": SYNTHETIC_T0.isoformat(),
                },
                "opportunity_regimes": regimes,
                "delivery_refit": {
                    "delivery_refit_intercept_simulator_consumable": False,
                    "theta_delivery_signed_days": CENTRAL_THETA,
                },
                "reference_price": {"theta_price": 0.0},
                "acceptance_flags": {"synthetic_contract_complete": True},
                "unresolved_fields": [],
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    placeholders: dict[str, Path] = {}
    for name in ("initialization", "delivery_reference", "delivery_refit"):
        path = tmp_path / f"{name}.txt"
        path.write_text(f"synthetic {name}\n", encoding="utf-8")
        placeholders[name] = path
    paths = {
        **placeholders,
        "baseline_calibration": baseline_path,
        "delivery_uncertainty": uncertainty_path,
        "handoff_manifest": manifest_path,
        "phase4a_semantics": semantics_path,
        "phase4b_config": calibration_path,
        "phase3d_policy": policy_path,
    }
    specs = {
        name: ProtectedArtifactSpec(name, str(path), sha256(path.read_bytes()).hexdigest())
        for name, path in paths.items()
    }
    return replace(base, protected_inputs=specs)
