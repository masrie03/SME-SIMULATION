"""Strict staged configuration for the Phase 4B calibration bridge."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import pandas as pd

from sme_sim.config import ConfigError, load_yaml_config


class CalibrationApprovalError(RuntimeError):
    """Raised when Stage C is requested without explicit frozen approval."""


class CalibrationStage(str, Enum):
    AUDIT_ONLY = "AUDIT_ONLY"
    CALIBRATION_APPROVED = "CALIBRATION_APPROVED"


class OpportunityFamily(str, Enum):
    SHIFTED_EXPONENTIAL = "shifted_exponential"
    DETERMINISTIC_PERIODIC = "deterministic_periodic"


class OpportunityRole(str, Enum):
    PRIMARY = "PRIMARY"
    OPPORTUNITY_SENSITIVITY = "OPPORTUNITY_SENSITIVITY"
    STRUCTURAL_SENSITIVITY = "STRUCTURAL_SENSITIVITY"


@dataclass(frozen=True)
class OpportunityMember:
    member_id: str
    family: OpportunityFamily
    role: OpportunityRole
    cooldown_days: float
    mean_wait_days: float | None
    interval_days: float | None


@dataclass(frozen=True)
class SolverControls:
    alpha_lower: float
    alpha_upper: float
    rate_tolerance: float
    alpha_tolerance: float
    verification_tolerance: float
    maximum_iterations: int
    stability_tolerance: float
    calibration_seeds: tuple[int, ...]
    verification_seeds: tuple[int, ...]


@dataclass(frozen=True)
class ResearcherApproval:
    approval_id: str
    approval_date: str


@dataclass(frozen=True)
class T0Policy:
    rule: str
    horizon_days: int
    approved_t0: pd.Timestamp | None
    approved_observation_end: pd.Timestamp | None
    expected_population_count: int | None
    expected_repeat_count: int | None
    expected_unresolved_exclusions: int | None


@dataclass(frozen=True)
class PopulationPolicy:
    primary_scope: str
    subset_requires_researcher_review: bool
    unresolved_latest_purchase_policy: str


@dataclass(frozen=True)
class ReferenceConditions:
    price_exposure: str
    delivery_process: str
    delivery_sensitivity: str
    horizon_days: int
    missing_delivery_contribution: str


@dataclass(frozen=True)
class DeliveryPolicy:
    pair_rule: str
    scenario_transform: str
    refit_formula: str
    refit_intercept_simulator_consumable: bool
    uncertainty_representation: str
    maximum_resampling_attempts: int | None


@dataclass(frozen=True)
class PricePolicy:
    behavioural_status: str
    reference_sensitivity: str
    input_transformation: str
    empirical_refit_permitted: bool


PROHIBITED_FITTED_KEYS = {
    "alpha",
    "coefficient",
    "beta",
    "odds_ratio",
    "fitted_value",
    "price_beta",
    "delivery_beta",
}

EXPECTED_FAMILIES = (
    OpportunityFamily.SHIFTED_EXPONENTIAL,
    OpportunityFamily.DETERMINISTIC_PERIODIC,
)


@dataclass(frozen=True)
class SimulationCalibrationConfig:
    schema_version: int
    stage: CalibrationStage
    t0: T0Policy
    population: PopulationPolicy
    permitted_opportunity_families: tuple[OpportunityFamily, ...]
    opportunity_registry: tuple[OpportunityMember, ...]
    researcher_approval: ResearcherApproval | None
    solver_controls: SolverControls | None
    reference_conditions: ReferenceConditions
    delivery: DeliveryPolicy
    price: PricePolicy
    protected_inputs: Mapping[str, str]
    outputs: Mapping[str, str]

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> "SimulationCalibrationConfig":
        prohibited = _find_prohibited_paths(raw)
        if prohibited:
            raise ConfigError(
                "Phase 4B configuration contains prohibited fitted fields: "
                + ", ".join(prohibited)
            )
        _exact_keys(
            raw,
            {
                "schema_version",
                "stage",
                "t0",
                "population",
                "permitted_opportunity_families",
                "opportunity_registry",
                "researcher_approval",
                "solver_controls",
                "reference_conditions",
                "delivery",
                "price",
                "protected_inputs",
                "outputs",
            },
            "simulation_calibration",
        )
        version = _integer(raw["schema_version"], "schema_version", minimum=1)
        if version != 1:
            raise ConfigError("schema_version must equal 1.")
        try:
            stage = CalibrationStage(_string(raw["stage"], "stage"))
        except ValueError as exc:
            raise ConfigError("stage is not permitted.") from exc
        families = _parse_families(raw["permitted_opportunity_families"])
        if families != EXPECTED_FAMILIES:
            raise ConfigError(
                "permitted_opportunity_families must contain only shifted_exponential "
                "then deterministic_periodic."
            )
        registry_value = raw["opportunity_registry"]
        if not isinstance(registry_value, list):
            raise ConfigError("opportunity_registry must be a list.")
        registry = tuple(_parse_member(value) for value in registry_value)
        identifiers = [item.member_id for item in registry]
        if len(identifiers) != len(set(identifiers)):
            raise ConfigError("opportunity_registry member_id values must be unique.")
        approval = _parse_approval(raw["researcher_approval"])
        controls = _parse_solver(raw["solver_controls"])
        config = cls(
            schema_version=version,
            stage=stage,
            t0=_parse_t0(_mapping(raw["t0"], "t0")),
            population=_parse_population(_mapping(raw["population"], "population")),
            permitted_opportunity_families=families,
            opportunity_registry=registry,
            researcher_approval=approval,
            solver_controls=controls,
            reference_conditions=_parse_reference(
                _mapping(raw["reference_conditions"], "reference_conditions")
            ),
            delivery=_parse_delivery(_mapping(raw["delivery"], "delivery")),
            price=_parse_price(_mapping(raw["price"], "price")),
            protected_inputs=_string_mapping(raw["protected_inputs"], "protected_inputs"),
            outputs=_string_mapping(raw["outputs"], "outputs"),
        )
        _validate_config(config)
        return config


def load_simulation_calibration_config(
    path: str | Path,
) -> SimulationCalibrationConfig:
    return SimulationCalibrationConfig.from_mapping(load_yaml_config(path))


def require_stage_c_approval(config: SimulationCalibrationConfig) -> None:
    if config.stage is not CalibrationStage.CALIBRATION_APPROVED:
        raise CalibrationApprovalError(
            "Stage C requires explicit researcher approval; configuration is AUDIT_ONLY."
        )
    if config.researcher_approval is None or config.solver_controls is None:
        raise CalibrationApprovalError(
            "Stage C requires researcher approval metadata and complete solver controls."
        )
    if not config.opportunity_registry:
        raise CalibrationApprovalError(
            "Stage C requires an explicitly approved numerical opportunity registry."
        )


def build_calibration_regime_id(
    *,
    config: SimulationCalibrationConfig,
    t0: pd.Timestamp,
    cohort_identity_hash: str,
    opportunity_member: OpportunityMember,
    reference_conditions: ReferenceConditions,
    delivery_sensitivity_value: float,
    calibration_seeds: tuple[int, ...],
) -> str:
    timestamp = pd.Timestamp(t0)
    if pd.isna(timestamp):
        raise ValueError("t0 must be a valid timestamp.")
    if not isinstance(cohort_identity_hash, str) or not cohort_identity_hash:
        raise ValueError("cohort_identity_hash must be non-empty.")
    if not math.isfinite(delivery_sensitivity_value):
        raise ValueError("delivery_sensitivity_value must be finite.")
    if not calibration_seeds or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in calibration_seeds):
        raise ValueError("calibration_seeds must be a non-empty integer tuple.")
    payload = {
        "schema_version": config.schema_version,
        "t0": timestamp.isoformat(),
        "cohort_identity_hash": cohort_identity_hash,
        "opportunity_member": _jsonable_dataclass(opportunity_member),
        "reference_conditions": _jsonable_dataclass(reference_conditions),
        "delivery_sensitivity_value": float(delivery_sensitivity_value),
        "calibration_seeds": list(calibration_seeds),
        "horizon_days": config.t0.horizon_days,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _jsonable_dataclass(value: object) -> dict[str, object]:
    data = dataclasses.asdict(value)
    return {
        key: nested.value if isinstance(nested, Enum) else nested
        for key, nested in data.items()
    }


def _validate_config(config: SimulationCalibrationConfig) -> None:
    if config.t0.rule != "latest_instant_at_or_before_observation_end_minus_horizon":
        raise ConfigError("t0.rule is frozen.")
    if config.t0.horizon_days != 180:
        raise ConfigError("t0.horizon_days must equal 180.")
    if config.population.primary_scope != "full_eligible_t0_cohort":
        raise ConfigError("population.primary_scope is frozen to the full cohort.")
    if not config.population.subset_requires_researcher_review:
        raise ConfigError("population subset substitution requires researcher review.")
    if config.population.unresolved_latest_purchase_policy != "exclude_without_backtracking":
        raise ConfigError("unresolved latest purchases must be excluded without backtracking.")
    if config.stage is CalibrationStage.AUDIT_ONLY:
        if config.opportunity_registry:
            raise ConfigError("AUDIT_ONLY requires an empty opportunity_registry.")
        if config.researcher_approval is not None or config.solver_controls is not None:
            raise ConfigError("AUDIT_ONLY cannot contain approval or solver controls.")
        if config.delivery.maximum_resampling_attempts is not None:
            raise ConfigError("AUDIT_ONLY requires unresolved delivery resampling attempts.")
        if any(value is not None for value in (
            config.t0.approved_t0, config.t0.approved_observation_end,
            config.t0.expected_population_count, config.t0.expected_repeat_count,
            config.t0.expected_unresolved_exclusions,
        )):
            raise ConfigError("AUDIT_ONLY cannot freeze Stage C snapshot values.")
    else:
        if not config.opportunity_registry:
            raise ConfigError("CALIBRATION_APPROVED requires a non-empty registry.")
        if config.researcher_approval is None or config.solver_controls is None:
            raise ConfigError("CALIBRATION_APPROVED requires approval and solver controls.")
        if config.delivery.maximum_resampling_attempts is None:
            raise ConfigError("CALIBRATION_APPROVED requires delivery resampling attempts.")
        if any(value is None for value in (
            config.t0.approved_t0, config.t0.approved_observation_end,
            config.t0.expected_population_count, config.t0.expected_repeat_count,
            config.t0.expected_unresolved_exclusions,
        )):
            raise ConfigError("CALIBRATION_APPROVED requires the approved snapshot invariants.")
    if config.reference_conditions.horizon_days != config.t0.horizon_days:
        raise ConfigError("reference horizon must match the T0 horizon.")
    if config.reference_conditions.price_exposure != "baseline_no_scenario_shift":
        raise ConfigError("reference price exposure is frozen.")
    if config.reference_conditions.missing_delivery_contribution != "zero_with_missing_indicator":
        raise ConfigError("missing delivery contribution policy is frozen.")
    if config.delivery.refit_intercept_simulator_consumable:
        raise ConfigError("delivery refit intercept cannot be simulator-consumable.")
    if config.price.behavioural_status != "SCENARIO_CONTROLLED":
        raise ConfigError("price behavioural status is frozen.")
    if config.price.input_transformation != "log1p_proportional_change":
        raise ConfigError("price input transformation is frozen.")
    if config.price.empirical_refit_permitted:
        raise ConfigError("empirical Olist price refit is prohibited.")


def _parse_member(value: object) -> OpportunityMember:
    raw = _mapping(value, "opportunity_registry item")
    _exact_keys(
        raw,
        {
            "member_id",
            "family",
            "role",
            "cooldown_days",
            "mean_wait_days",
            "interval_days",
        },
        "opportunity_registry item",
    )
    try:
        family = OpportunityFamily(_string(raw["family"], "family"))
    except ValueError as exc:
        raise ConfigError("opportunity family is not permitted.") from exc
    try:
        role = OpportunityRole(_string(raw["role"], "role"))
    except ValueError as exc:
        raise ConfigError("opportunity role is not permitted.") from exc
    cooldown = _finite_number(raw["cooldown_days"], "cooldown_days", positive=False)
    mean_wait = _optional_positive(raw["mean_wait_days"], "mean_wait_days")
    interval = _optional_positive(raw["interval_days"], "interval_days")
    if family is OpportunityFamily.SHIFTED_EXPONENTIAL:
        if mean_wait is None:
            raise ConfigError("shifted_exponential requires positive mean_wait_days.")
        if interval is not None:
            raise ConfigError("shifted_exponential interval_days must be null.")
    else:
        if interval is None:
            raise ConfigError("deterministic_periodic requires positive interval_days.")
        if mean_wait is not None:
            raise ConfigError("deterministic_periodic mean_wait_days must be null.")
    return OpportunityMember(
        member_id=_string(raw["member_id"], "member_id"),
        family=family,
        role=role,
        cooldown_days=cooldown,
        mean_wait_days=mean_wait,
        interval_days=interval,
    )


def _parse_solver(value: object) -> SolverControls | None:
    if value is None:
        return None
    raw = _mapping(value, "solver_controls")
    expected = {
        "alpha_lower",
        "alpha_upper",
        "rate_tolerance",
        "alpha_tolerance",
        "verification_tolerance",
        "maximum_iterations",
        "stability_tolerance",
        "calibration_seeds",
        "verification_seeds",
    }
    _exact_keys(raw, expected, "solver_controls")
    controls = SolverControls(
        alpha_lower=_finite_number(raw["alpha_lower"], "alpha_lower"),
        alpha_upper=_finite_number(raw["alpha_upper"], "alpha_upper"),
        rate_tolerance=_finite_number(raw["rate_tolerance"], "rate_tolerance", positive=True),
        alpha_tolerance=_finite_number(raw["alpha_tolerance"], "alpha_tolerance", positive=True),
        verification_tolerance=_finite_number(
            raw["verification_tolerance"], "verification_tolerance", positive=True
        ),
        maximum_iterations=_integer(raw["maximum_iterations"], "maximum_iterations", minimum=1),
        stability_tolerance=_finite_number(
            raw["stability_tolerance"], "stability_tolerance", positive=True
        ),
        calibration_seeds=_seed_tuple(raw["calibration_seeds"], "calibration_seeds"),
        verification_seeds=_seed_tuple(raw["verification_seeds"], "verification_seeds"),
    )
    if controls.alpha_lower >= controls.alpha_upper:
        raise ConfigError("alpha_lower must be below alpha_upper.")
    if set(controls.calibration_seeds) & set(controls.verification_seeds):
        raise ConfigError("calibration and verification seeds must be disjoint.")
    return controls


def _parse_approval(value: object) -> ResearcherApproval | None:
    if value is None:
        return None
    raw = _mapping(value, "researcher_approval")
    _exact_keys(raw, {"approval_id", "approval_date"}, "researcher_approval")
    return ResearcherApproval(
        approval_id=_string(raw["approval_id"], "approval_id"),
        approval_date=_string(raw["approval_date"], "approval_date"),
    )


def _parse_families(value: object) -> tuple[OpportunityFamily, ...]:
    if not isinstance(value, list):
        raise ConfigError("permitted_opportunity_families must be a list.")
    try:
        return tuple(OpportunityFamily(_string(item, "family")) for item in value)
    except ValueError as exc:
        raise ConfigError("permitted opportunity family is not valid.") from exc


def _parse_t0(raw: Mapping[str, object]) -> T0Policy:
    _exact_keys(raw, {
        "rule", "horizon_days", "approved_t0", "approved_observation_end",
        "expected_population_count", "expected_repeat_count",
        "expected_unresolved_exclusions",
    }, "t0")
    return T0Policy(
        rule=_string(raw["rule"], "t0.rule"),
        horizon_days=_integer(raw["horizon_days"], "t0.horizon_days", minimum=1),
        approved_t0=_optional_timestamp(raw["approved_t0"], "t0.approved_t0"),
        approved_observation_end=_optional_timestamp(
            raw["approved_observation_end"], "t0.approved_observation_end"
        ),
        expected_population_count=_optional_integer(
            raw["expected_population_count"], "t0.expected_population_count"
        ),
        expected_repeat_count=_optional_integer(
            raw["expected_repeat_count"], "t0.expected_repeat_count"
        ),
        expected_unresolved_exclusions=_optional_integer(
            raw["expected_unresolved_exclusions"], "t0.expected_unresolved_exclusions"
        ),
    )


def _parse_population(raw: Mapping[str, object]) -> PopulationPolicy:
    _exact_keys(
        raw,
        {
            "primary_scope",
            "subset_requires_researcher_review",
            "unresolved_latest_purchase_policy",
        },
        "population",
    )
    return PopulationPolicy(
        primary_scope=_string(raw["primary_scope"], "population.primary_scope"),
        subset_requires_researcher_review=_boolean(
            raw["subset_requires_researcher_review"],
            "population.subset_requires_researcher_review",
        ),
        unresolved_latest_purchase_policy=_string(
            raw["unresolved_latest_purchase_policy"],
            "population.unresolved_latest_purchase_policy",
        ),
    )


def _parse_reference(raw: Mapping[str, object]) -> ReferenceConditions:
    expected = {
        "price_exposure",
        "delivery_process",
        "delivery_sensitivity",
        "horizon_days",
        "missing_delivery_contribution",
    }
    _exact_keys(raw, expected, "reference_conditions")
    return ReferenceConditions(
        price_exposure=_string(raw["price_exposure"], "reference.price_exposure"),
        delivery_process=_string(raw["delivery_process"], "reference.delivery_process"),
        delivery_sensitivity=_string(
            raw["delivery_sensitivity"], "reference.delivery_sensitivity"
        ),
        horizon_days=_integer(raw["horizon_days"], "reference.horizon_days", minimum=1),
        missing_delivery_contribution=_string(
            raw["missing_delivery_contribution"],
            "reference.missing_delivery_contribution",
        ),
    )


def _parse_delivery(raw: Mapping[str, object]) -> DeliveryPolicy:
    expected = {
        "pair_rule",
        "scenario_transform",
        "refit_formula",
        "refit_intercept_simulator_consumable",
        "uncertainty_representation",
        "maximum_resampling_attempts",
    }
    _exact_keys(raw, expected, "delivery")
    return DeliveryPolicy(
        pair_rule=_string(raw["pair_rule"], "delivery.pair_rule"),
        scenario_transform=_string(raw["scenario_transform"], "delivery.scenario_transform"),
        refit_formula=_string(raw["refit_formula"], "delivery.refit_formula"),
        refit_intercept_simulator_consumable=_boolean(
            raw["refit_intercept_simulator_consumable"],
            "delivery.refit_intercept_simulator_consumable",
        ),
        uncertainty_representation=_string(
            raw["uncertainty_representation"], "delivery.uncertainty_representation"
        ),
        maximum_resampling_attempts=(
            None
            if raw["maximum_resampling_attempts"] is None
            else _integer(
                raw["maximum_resampling_attempts"],
                "delivery.maximum_resampling_attempts",
                minimum=1,
            )
        ),
    )


def _parse_price(raw: Mapping[str, object]) -> PricePolicy:
    expected = {
        "behavioural_status",
        "reference_sensitivity",
        "input_transformation",
        "empirical_refit_permitted",
    }
    _exact_keys(raw, expected, "price")
    return PricePolicy(
        behavioural_status=_string(raw["behavioural_status"], "price.behavioural_status"),
        reference_sensitivity=_string(raw["reference_sensitivity"], "price.reference_sensitivity"),
        input_transformation=_string(raw["input_transformation"], "price.input_transformation"),
        empirical_refit_permitted=_boolean(
            raw["empirical_refit_permitted"], "price.empirical_refit_permitted"
        ),
    )


def _find_prohibited_paths(value: object, path: tuple[str, ...] = ()) -> list[str]:
    found: list[str] = []
    if isinstance(value, Mapping):
        for key, nested in value.items():
            key_text = str(key)
            nested_path = (*path, key_text)
            if key_text.strip().lower() in PROHIBITED_FITTED_KEYS:
                found.append(".".join(nested_path))
            found.extend(_find_prohibited_paths(nested, nested_path))
    elif isinstance(value, list):
        for index, nested in enumerate(value):
            found.extend(_find_prohibited_paths(nested, (*path, str(index))))
    return found


def _mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{context} must be a mapping.")
    return MappingProxyType(dict(value))


def _exact_keys(raw: Mapping[str, object], expected: set[str], context: str) -> None:
    actual = set(raw)
    unknown = sorted(actual - expected)
    missing = sorted(expected - actual)
    if unknown:
        raise ConfigError(f"{context} contains unknown fields: {', '.join(unknown)}")
    if missing:
        raise ConfigError(f"{context} is missing required fields: {', '.join(missing)}")


def _string(value: object, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{context} must be a non-empty string.")
    return value


def _boolean(value: object, context: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{context} must be boolean.")
    return value


def _integer(value: object, context: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"{context} must be an integer >= {minimum}.")
    return value


def _optional_integer(value: object, context: str) -> int | None:
    return None if value is None else _integer(value, context, minimum=0)


def _optional_timestamp(value: object, context: str) -> pd.Timestamp | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{context} must be a timestamp string or null.")
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{context} must be a valid timestamp.") from exc
    if pd.isna(parsed):
        raise ConfigError(f"{context} must be a valid timestamp.")
    return parsed


def _finite_number(
    value: object, context: str, *, positive: bool | None = None
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{context} must be numeric and finite.")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ConfigError(f"{context} must be numeric and finite.")
    if positive is True and parsed <= 0:
        raise ConfigError(f"{context} must be positive.")
    if positive is False and parsed < 0:
        raise ConfigError(f"{context} must be non-negative.")
    return parsed


def _optional_positive(value: object, context: str) -> float | None:
    return None if value is None else _finite_number(value, context, positive=True)


def _seed_tuple(value: object, context: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{context} must be a non-empty integer list.")
    parsed = tuple(_integer(item, context, minimum=0) for item in value)
    if len(parsed) != len(set(parsed)):
        raise ConfigError(f"{context} must contain unique values.")
    return parsed


def _string_mapping(value: object, context: str) -> Mapping[str, str]:
    raw = _mapping(value, context)
    if not raw:
        raise ConfigError(f"{context} cannot be empty.")
    return MappingProxyType({key: _string(nested, f"{context}.{key}") for key, nested in raw.items()})
