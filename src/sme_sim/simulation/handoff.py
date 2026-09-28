"""Read-only validation and binding of approved Phase 4B engine inputs."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from typing import Iterable, Mapping

import pandas as pd

from sme_sim.simulation.calibration_config import (
    OpportunityFamily,
    OpportunityRole,
    build_calibration_regime_id,
    load_simulation_calibration_config,
)
from sme_sim.simulation.engine_config import SimulationEngineConfig


class HandoffValidationError(RuntimeError):
    """Raised when protected evidence cannot be bound without ambiguity."""


@dataclass(frozen=True)
class BoundOpportunityRegime:
    member_id: str
    family: OpportunityFamily
    role: OpportunityRole
    cooldown_days: float
    mean_wait_days: float | None
    interval_days: float | None
    regime_id: str
    alpha: float


@dataclass(frozen=True)
class BoundPriceSensitivity:
    registry_id: str
    theta_price: float
    provenance: str


@dataclass(frozen=True)
class BoundDeliverySensitivity:
    provenance: str
    theta_delivery: float
    parameterization: str


@dataclass(frozen=True)
class ValidatedSimulationHandoff:
    opportunity_regime: BoundOpportunityRegime
    price_sensitivity: BoundPriceSensitivity
    delivery_sensitivity: BoundDeliverySensitivity
    t0: pd.Timestamp
    cohort_identity_hash: str
    population_count: int
    protected_hashes: Mapping[str, str]
    delivery_refit_intercept_simulator_consumable: bool


def hash_protected_inputs(config: SimulationEngineConfig, repository_root: Path) -> Mapping[str, str]:
    observed: dict[str, str] = {}
    for name, spec in config.protected_inputs.items():
        path = _resolve(repository_root, spec.path)
        if not path.is_file():
            raise HandoffValidationError(f"protected input missing: {name}: {path}")
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != spec.sha256:
            raise HandoffValidationError(f"protected input hash mismatch: {name}")
        observed[name] = digest
    return observed


def validate_output_isolation(outputs: Iterable[Path], protected_inputs: Iterable[Path]) -> None:
    protected = [path.resolve() for path in protected_inputs]
    for output in outputs:
        candidate = output.resolve()
        for source in protected:
            same = candidate == source
            if not same and candidate.exists() and source.exists():
                try:
                    same = os.path.samefile(candidate, source)
                except OSError:
                    same = False
            if same:
                raise HandoffValidationError(f"output path aliases protected input: {output}")


def load_and_validate_handoff(
    config: SimulationEngineConfig,
    repository_root: Path,
    opportunity_registry_id: str,
    *,
    delivery_sensitivity_provenance: str = "central_refit",
) -> ValidatedSimulationHandoff:
    if opportunity_registry_id not in config.approved_opportunity_registry_ids:
        raise HandoffValidationError(f"unknown opportunity registry: {opportunity_registry_id}")
    hashes = hash_protected_inputs(config, repository_root)
    required = {"handoff_manifest", "phase4b_config", "delivery_uncertainty", "delivery_refit"}
    if not required.issubset(config.protected_inputs):
        raise HandoffValidationError("protected handoff provenance is incomplete")
    manifest_path = _resolve(repository_root, config.protected_inputs["handoff_manifest"].path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("approved") is not True or manifest.get("unresolved_fields") != []:
        raise HandoffValidationError("handoff is not fully approved")
    flags = manifest.get("acceptance_flags")
    if not isinstance(flags, dict) or not flags or not all(value is True for value in flags.values()):
        raise HandoffValidationError("handoff acceptance flags are incomplete")
    calibration_path = _resolve(repository_root, config.protected_inputs["phase4b_config"].path)
    calibration = load_simulation_calibration_config(calibration_path)
    config_hash = sha256(calibration_path.read_bytes()).hexdigest()
    if manifest["calibration_configuration"]["configuration_sha256"] != config_hash:
        raise HandoffValidationError("Phase 4B configuration hash mismatch")
    members = [member for member in calibration.opportunity_registry if member.member_id == opportunity_registry_id]
    records = [record for record in manifest.get("opportunity_regimes", []) if record.get("opportunity_registry_id") == opportunity_registry_id]
    if len(members) != 1 or len(records) != 1:
        raise HandoffValidationError("opportunity registry must match exactly once")
    member, record = members[0], records[0]
    _validate_regime_fields(member, record)
    baseline = record.get("simulation_baseline")
    if not isinstance(baseline, dict) or baseline.get("simulator_consumable") is not True:
        raise HandoffValidationError("alpha is not simulator-consumable")
    alpha = _finite(baseline.get("alpha"), "alpha")
    delivery = manifest.get("delivery_refit")
    if not isinstance(delivery, dict):
        raise HandoffValidationError("delivery refit provenance is missing")
    if delivery.get("delivery_refit_intercept_simulator_consumable") is not False:
        raise HandoffValidationError("nuisance delivery intercept cannot be simulator-consumable")
    theta_delivery = _finite(delivery.get("theta_delivery_signed_days"), "theta_delivery")
    uncertainty_path = _resolve(repository_root, config.protected_inputs["delivery_uncertainty"].path)
    uncertainty = pd.read_csv(uncertainty_path, float_precision="round_trip")
    approved_delivery_entries = {
        "central_refit", "clustered_ci_lower", "clustered_ci_upper",
        "T10", "T15", "T20", "T25", "zero_effect",
    }
    if delivery_sensitivity_provenance not in approved_delivery_entries:
        raise HandoffValidationError("delivery sensitivity provenance is not approved")
    if set(uncertainty["provenance"].astype(str)) != approved_delivery_entries:
        raise HandoffValidationError("protected delivery sensitivity registry differs from approval")
    if not uncertainty["parameterization"].eq("signed_delivery_difference_days").all():
        raise HandoffValidationError("delivery sensitivity parameterization is incompatible")
    if "is_distribution" not in uncertainty or uncertainty["is_distribution"].astype(bool).any():
        raise HandoffValidationError("delivery sensitivity registry cannot be a distribution")
    central = uncertainty.loc[uncertainty["provenance"].eq("central_refit")]
    if len(central) != 1 or not math.isclose(
        float(central.iloc[0]["theta_delivery_signed_days"]),
        theta_delivery,
        rel_tol=1e-15,
        abs_tol=1e-15,
    ):
        raise HandoffValidationError("central delivery sensitivity does not match named uncertainty entry")
    selected = uncertainty.loc[
        uncertainty["provenance"].eq(delivery_sensitivity_provenance)
    ]
    if len(selected) != 1:
        raise HandoffValidationError("delivery sensitivity provenance must match exactly once")
    selected_theta = _finite(
        selected.iloc[0]["theta_delivery_signed_days"], "selected theta_delivery"
    )
    t0 = pd.Timestamp(manifest["calibration_configuration"]["t0"])
    expected_regime_id = build_calibration_regime_id(
        config=calibration,
        t0=t0,
        cohort_identity_hash=str(record["cohort_identity_hash"]),
        opportunity_member=member,
        reference_conditions=calibration.reference_conditions,
        delivery_sensitivity_value=theta_delivery,
        calibration_seeds=calibration.solver_controls.calibration_seeds,  # type: ignore[union-attr]
    )
    if record.get("regime_id") != expected_regime_id:
        raise HandoffValidationError("regime identity mismatch; alpha cannot be substituted")
    baseline_path = _resolve(repository_root, config.protected_inputs["baseline_calibration"].path)
    baseline_rows = pd.read_csv(baseline_path)
    expected_alpha = baseline_rows.loc[
        baseline_rows["opportunity_registry_id"].eq(opportunity_registry_id), "alpha"
    ]
    if len(expected_alpha) != 1 or alpha != float(expected_alpha.iloc[0]):
        raise HandoffValidationError("alpha does not match the protected registry calibration")
    reference_price = manifest.get("reference_price")
    if not isinstance(reference_price, dict) or reference_price.get("theta_price") != 0.0:
        raise HandoffValidationError("nonzero or missing price reference")
    if config.price_sensitivity.theta_price != record.get("theta_price_reference"):
        raise HandoffValidationError("price reference mismatch")
    return ValidatedSimulationHandoff(
        opportunity_regime=BoundOpportunityRegime(
            member.member_id, member.family, member.role, member.cooldown_days,
            member.mean_wait_days, member.interval_days, expected_regime_id, alpha,
        ),
        price_sensitivity=BoundPriceSensitivity(
            config.price_sensitivity.registry_id,
            config.price_sensitivity.theta_price,
            config.price_sensitivity.provenance,
        ),
        delivery_sensitivity=BoundDeliverySensitivity(
            delivery_sensitivity_provenance,
            selected_theta,
            "signed_delivery_difference_days",
        ),
        t0=t0,
        cohort_identity_hash=str(record["cohort_identity_hash"]),
        population_count=int(record["population_count"]),
        protected_hashes=hashes,
        delivery_refit_intercept_simulator_consumable=False,
    )


def _validate_regime_fields(member: object, record: Mapping[str, object]) -> None:
    expected = {
        "opportunity_family": member.family.value,
        "opportunity_role": member.role.value,
        "cooldown_days": float(member.cooldown_days),
        "post_cooldown_mean_wait_days": member.mean_wait_days,
        "interval_days": member.interval_days,
    }
    for field, value in expected.items():
        actual = record.get(field)
        if actual is None and value is None:
            continue
        if actual != value:
            raise HandoffValidationError(f"opportunity regime parameter mismatch: {field}")
    if record.get("accepted") is not True or record.get("converged") is not True:
        raise HandoffValidationError("opportunity regime was not accepted")


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise HandoffValidationError(f"{name} must be finite")
    return float(value)
