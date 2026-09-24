"""Strict, non-numerical contracts for the frozen Phase 4A semantics."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from sme_sim.config import ConfigError, ExperimentConfig, load_yaml_config


class OpportunityProcessClass(str, Enum):
    """Permitted evidence classification for the opportunity mechanism."""

    SCENARIO_CONTROLLED_EMPIRICALLY_BOUNDED = (
        "SCENARIO_CONTROLLED_EMPIRICALLY_BOUNDED"
    )


class BaselinePolicyClass(str, Enum):
    """Permitted future conditional-baseline mapping policy."""

    SIMULATION_CALIBRATED_CONDITIONAL_BASELINE = (
        "SIMULATION_CALIBRATED_CONDITIONAL_BASELINE"
    )


class HistoryState(str, Enum):
    """Structural customer-history states."""

    FIRST_PURCHASE = "first_purchase"
    RETURNING = "returning"


class EventType(str, Enum):
    """The only event kinds represented by Phase 4A contracts."""

    DELIVERY_REALIZATION = "delivery_realization"
    PURCHASE_OPPORTUNITY = "purchase_opportunity"
    REPORTING_BOUNDARY = "reporting_boundary"


PROHIBITED_NUMERICAL_POLICY_KEYS = {
    "coefficient",
    "beta",
    "intercept",
    "odds_ratio",
    "opportunity_rate",
    "cooldown_days",
    "distribution_parameters",
    "delivery_distribution",
    "calibrated_probability",
    "fitted_value",
}


@dataclass(frozen=True)
class EvidenceBoundary:
    empirical_context: str
    target_context: str
    causal_claims: str
    malaysian_parameter_claims: str


@dataclass(frozen=True)
class ClockSemantics:
    event_time_unit: str
    reporting_interval_days: int
    reporting_creates_decision: bool


@dataclass(frozen=True)
class OpportunitySemantics:
    classification: OpportunityProcessClass
    stages: tuple[str, ...]
    observed_interpurchase_is_opportunity_wait: bool
    latent_fit_from_transactions_permitted: bool
    replaceable_process: bool


@dataclass(frozen=True)
class BaselineSemantics:
    classification: BaselinePolicyClass
    population_scope: str
    calibration_target: str
    calibration_horizon_days: int
    direct_time_conversion_permitted: bool
    recalibrate_after_material_opportunity_change: bool
    numerical_value_present: bool


@dataclass(frozen=True)
class InitializationSemantics:
    persistent_identity: str
    index_timestamp_field: str
    eligibility_field: str
    cutoff_symbol: str
    selection_rule: str
    one_agent_per_customer: bool
    random_row_selection: bool
    post_cutoff_information_permitted: bool


@dataclass(frozen=True)
class HistoryStateSemantics:
    values: tuple[HistoryState, ...]
    transition: str
    returning_is_absorbing: bool
    enters_primary_utility: bool
    alters_primary_opportunity_process: bool


@dataclass(frozen=True)
class DeliverySemantics:
    estimated_duration_symbol: str
    signed_deviation_symbol: str
    actual_duration_symbol: str
    identity: str
    actual_duration_strictly_positive: bool
    independent_incoherent_sampling_permitted: bool
    silent_clamping_permitted: bool


@dataclass(frozen=True)
class DecisionSemantics:
    opportunity_index_symbol: str
    reporting_time_symbol: str
    conditional_on_realised_eligible_opportunity: bool
    predictors: tuple[str, ...]
    history_state_predictor: bool


@dataclass(frozen=True)
class EventPriorities:
    delivery_realization: int
    purchase_opportunity: int
    reporting_boundary: int

    def for_type(self, event_type: EventType) -> int:
        return {
            EventType.DELIVERY_REALIZATION: self.delivery_realization,
            EventType.PURCHASE_OPPORTUNITY: self.purchase_opportunity,
            EventType.REPORTING_BOUNDARY: self.reporting_boundary,
        }[event_type]


@dataclass(frozen=True)
class SimulationSemantics:
    """Complete validated Phase 4A semantic contract."""

    semantics_version: int
    evidence_boundary: EvidenceBoundary
    clock: ClockSemantics
    opportunity: OpportunitySemantics
    baseline: BaselineSemantics
    initialization: InitializationSemantics
    history_state: HistoryStateSemantics
    delivery: DeliverySemantics
    decision: DecisionSemantics
    event_priorities: EventPriorities

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> "SimulationSemantics":
        prohibited = _find_prohibited_paths(raw)
        if prohibited:
            raise ConfigError(
                "Phase 4A configuration contains prohibited numerical fields: "
                + ", ".join(prohibited)
            )

        _require_exact_keys(
            raw,
            {
                "semantics_version",
                "evidence_boundary",
                "clock",
                "opportunity",
                "baseline",
                "initialization",
                "history_state",
                "delivery",
                "decision",
                "event_priorities",
            },
            "simulation semantics",
        )
        version = _require_int(raw, "semantics_version", "simulation semantics")
        if version != 1:
            raise ConfigError("semantics_version must equal 1.")

        evidence = _parse_evidence_boundary(_require_mapping(raw, "evidence_boundary"))
        clock = _parse_clock(_require_mapping(raw, "clock"))
        opportunity = _parse_opportunity(_require_mapping(raw, "opportunity"))
        baseline = _parse_baseline(_require_mapping(raw, "baseline"))
        initialization = _parse_initialization(_require_mapping(raw, "initialization"))
        history_state = _parse_history_state(_require_mapping(raw, "history_state"))
        delivery = _parse_delivery(_require_mapping(raw, "delivery"))
        decision = _parse_decision(_require_mapping(raw, "decision"))
        priorities = _parse_event_priorities(_require_mapping(raw, "event_priorities"))

        semantics = cls(
            semantics_version=version,
            evidence_boundary=evidence,
            clock=clock,
            opportunity=opportunity,
            baseline=baseline,
            initialization=initialization,
            history_state=history_state,
            delivery=delivery,
            decision=decision,
            event_priorities=priorities,
        )
        _validate_frozen_semantics(semantics)
        return semantics

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SimulationSemantics":
        return cls.from_mapping(load_yaml_config(path))


def load_simulation_semantics(path: str | Path) -> SimulationSemantics:
    """Load and validate a Phase 4A semantic YAML file."""

    return SimulationSemantics.from_yaml(path)


def validate_semantics_with_experiment(
    semantics: SimulationSemantics,
    experiment: ExperimentConfig,
) -> None:
    """Validate the separately configured reporting horizon."""

    if semantics.clock.reporting_interval_days != 7:
        raise ConfigError("Phase 4A reporting intervals must contain 7 days.")
    if experiment.periods != 52:
        raise ConfigError("Phase 4A requires exactly 52 reporting periods.")


def _find_prohibited_paths(value: object, path: tuple[str, ...] = ()) -> list[str]:
    found: list[str] = []
    if isinstance(value, Mapping):
        for key, nested in value.items():
            key_text = str(key)
            nested_path = (*path, key_text)
            normalized = key_text.strip().lower()
            if normalized in PROHIBITED_NUMERICAL_POLICY_KEYS:
                found.append(".".join(nested_path))
            found.extend(_find_prohibited_paths(nested, nested_path))
    elif isinstance(value, (list, tuple)):
        for index, nested in enumerate(value):
            found.extend(_find_prohibited_paths(nested, (*path, str(index))))
    return found


def _require_exact_keys(
    mapping: Mapping[str, object], expected: set[str], context: str
) -> None:
    actual = set(mapping)
    unknown = sorted(actual - expected)
    missing = sorted(expected - actual)
    if unknown:
        raise ConfigError(f"{context} contains unknown fields: {', '.join(unknown)}")
    if missing:
        raise ConfigError(f"{context} is missing required fields: {', '.join(missing)}")


def _require_mapping(mapping: Mapping[str, object], field: str) -> Mapping[str, object]:
    value = mapping[field]
    if not isinstance(value, Mapping):
        raise ConfigError(f"Configuration field '{field}' must be a mapping.")
    return MappingProxyType(dict(value))


def _require_string(mapping: Mapping[str, object], field: str, context: str) -> str:
    value = mapping[field]
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{context}.{field} must be a non-empty string.")
    return value


def _require_bool(mapping: Mapping[str, object], field: str, context: str) -> bool:
    value = mapping[field]
    if not isinstance(value, bool):
        raise ConfigError(f"{context}.{field} must be boolean.")
    return value


def _require_int(mapping: Mapping[str, object], field: str, context: str) -> int:
    value = mapping[field]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{context}.{field} must be an integer.")
    return value


def _require_string_list(
    mapping: Mapping[str, object], field: str, context: str
) -> tuple[str, ...]:
    value = mapping[field]
    if not isinstance(value, list) or not value or any(
        not isinstance(item, str) or not item for item in value
    ):
        raise ConfigError(f"{context}.{field} must be a non-empty string list.")
    return tuple(value)


def _parse_evidence_boundary(raw: Mapping[str, object]) -> EvidenceBoundary:
    expected = {
        "empirical_context",
        "target_context",
        "causal_claims",
        "malaysian_parameter_claims",
    }
    _require_exact_keys(raw, expected, "evidence_boundary")
    return EvidenceBoundary(**{key: _require_string(raw, key, "evidence_boundary") for key in expected})


def _parse_clock(raw: Mapping[str, object]) -> ClockSemantics:
    _require_exact_keys(
        raw,
        {"event_time_unit", "reporting_interval_days", "reporting_creates_decision"},
        "clock",
    )
    return ClockSemantics(
        event_time_unit=_require_string(raw, "event_time_unit", "clock"),
        reporting_interval_days=_require_int(raw, "reporting_interval_days", "clock"),
        reporting_creates_decision=_require_bool(raw, "reporting_creates_decision", "clock"),
    )


def _parse_opportunity(raw: Mapping[str, object]) -> OpportunitySemantics:
    expected = {
        "classification",
        "stages",
        "observed_interpurchase_is_opportunity_wait",
        "latent_fit_from_transactions_permitted",
        "replaceable_process",
    }
    _require_exact_keys(raw, expected, "opportunity")
    try:
        classification = OpportunityProcessClass(
            _require_string(raw, "classification", "opportunity")
        )
    except ValueError as exc:
        raise ConfigError("opportunity.classification is not permitted.") from exc
    return OpportunitySemantics(
        classification=classification,
        stages=_require_string_list(raw, "stages", "opportunity"),
        observed_interpurchase_is_opportunity_wait=_require_bool(
            raw, "observed_interpurchase_is_opportunity_wait", "opportunity"
        ),
        latent_fit_from_transactions_permitted=_require_bool(
            raw, "latent_fit_from_transactions_permitted", "opportunity"
        ),
        replaceable_process=_require_bool(raw, "replaceable_process", "opportunity"),
    )


def _parse_baseline(raw: Mapping[str, object]) -> BaselineSemantics:
    expected = {
        "classification",
        "population_scope",
        "calibration_target",
        "calibration_horizon_days",
        "direct_time_conversion_permitted",
        "recalibrate_after_material_opportunity_change",
        "numerical_value_present",
    }
    _require_exact_keys(raw, expected, "baseline")
    try:
        classification = BaselinePolicyClass(
            _require_string(raw, "classification", "baseline")
        )
    except ValueError as exc:
        raise ConfigError("baseline.classification is not permitted.") from exc
    return BaselineSemantics(
        classification=classification,
        population_scope=_require_string(raw, "population_scope", "baseline"),
        calibration_target=_require_string(raw, "calibration_target", "baseline"),
        calibration_horizon_days=_require_int(raw, "calibration_horizon_days", "baseline"),
        direct_time_conversion_permitted=_require_bool(
            raw, "direct_time_conversion_permitted", "baseline"
        ),
        recalibrate_after_material_opportunity_change=_require_bool(
            raw, "recalibrate_after_material_opportunity_change", "baseline"
        ),
        numerical_value_present=_require_bool(raw, "numerical_value_present", "baseline"),
    )


def _parse_initialization(raw: Mapping[str, object]) -> InitializationSemantics:
    expected = {
        "persistent_identity",
        "index_timestamp_field",
        "eligibility_field",
        "cutoff_symbol",
        "selection_rule",
        "one_agent_per_customer",
        "random_row_selection",
        "post_cutoff_information_permitted",
    }
    _require_exact_keys(raw, expected, "initialization")
    return InitializationSemantics(
        persistent_identity=_require_string(raw, "persistent_identity", "initialization"),
        index_timestamp_field=_require_string(raw, "index_timestamp_field", "initialization"),
        eligibility_field=_require_string(raw, "eligibility_field", "initialization"),
        cutoff_symbol=_require_string(raw, "cutoff_symbol", "initialization"),
        selection_rule=_require_string(raw, "selection_rule", "initialization"),
        one_agent_per_customer=_require_bool(raw, "one_agent_per_customer", "initialization"),
        random_row_selection=_require_bool(raw, "random_row_selection", "initialization"),
        post_cutoff_information_permitted=_require_bool(
            raw, "post_cutoff_information_permitted", "initialization"
        ),
    )


def _parse_history_state(raw: Mapping[str, object]) -> HistoryStateSemantics:
    expected = {
        "values",
        "transition",
        "returning_is_absorbing",
        "enters_primary_utility",
        "alters_primary_opportunity_process",
    }
    _require_exact_keys(raw, expected, "history_state")
    try:
        values = tuple(HistoryState(item) for item in _require_string_list(raw, "values", "history_state"))
    except ValueError as exc:
        raise ConfigError("history_state.values contains an invalid state.") from exc
    return HistoryStateSemantics(
        values=values,
        transition=_require_string(raw, "transition", "history_state"),
        returning_is_absorbing=_require_bool(raw, "returning_is_absorbing", "history_state"),
        enters_primary_utility=_require_bool(raw, "enters_primary_utility", "history_state"),
        alters_primary_opportunity_process=_require_bool(
            raw, "alters_primary_opportunity_process", "history_state"
        ),
    )


def _parse_delivery(raw: Mapping[str, object]) -> DeliverySemantics:
    expected = {
        "estimated_duration_symbol",
        "signed_deviation_symbol",
        "actual_duration_symbol",
        "identity",
        "actual_duration_strictly_positive",
        "independent_incoherent_sampling_permitted",
        "silent_clamping_permitted",
    }
    _require_exact_keys(raw, expected, "delivery")
    return DeliverySemantics(
        estimated_duration_symbol=_require_string(raw, "estimated_duration_symbol", "delivery"),
        signed_deviation_symbol=_require_string(raw, "signed_deviation_symbol", "delivery"),
        actual_duration_symbol=_require_string(raw, "actual_duration_symbol", "delivery"),
        identity=_require_string(raw, "identity", "delivery"),
        actual_duration_strictly_positive=_require_bool(
            raw, "actual_duration_strictly_positive", "delivery"
        ),
        independent_incoherent_sampling_permitted=_require_bool(
            raw, "independent_incoherent_sampling_permitted", "delivery"
        ),
        silent_clamping_permitted=_require_bool(raw, "silent_clamping_permitted", "delivery"),
    )


def _parse_decision(raw: Mapping[str, object]) -> DecisionSemantics:
    expected = {
        "opportunity_index_symbol",
        "reporting_time_symbol",
        "conditional_on_realised_eligible_opportunity",
        "predictors",
        "history_state_predictor",
    }
    _require_exact_keys(raw, expected, "decision")
    return DecisionSemantics(
        opportunity_index_symbol=_require_string(raw, "opportunity_index_symbol", "decision"),
        reporting_time_symbol=_require_string(raw, "reporting_time_symbol", "decision"),
        conditional_on_realised_eligible_opportunity=_require_bool(
            raw, "conditional_on_realised_eligible_opportunity", "decision"
        ),
        predictors=_require_string_list(raw, "predictors", "decision"),
        history_state_predictor=_require_bool(raw, "history_state_predictor", "decision"),
    )


def _parse_event_priorities(raw: Mapping[str, object]) -> EventPriorities:
    expected = {event.value for event in EventType}
    _require_exact_keys(raw, expected, "event_priorities")
    return EventPriorities(
        delivery_realization=_require_int(raw, "delivery_realization", "event_priorities"),
        purchase_opportunity=_require_int(raw, "purchase_opportunity", "event_priorities"),
        reporting_boundary=_require_int(raw, "reporting_boundary", "event_priorities"),
    )


def _validate_frozen_semantics(semantics: SimulationSemantics) -> None:
    if semantics.evidence_boundary.empirical_context != "brazilian_olist_proxy":
        raise ConfigError("evidence_boundary.empirical_context is frozen.")
    if semantics.evidence_boundary.causal_claims != "prohibited":
        raise ConfigError("evidence_boundary.causal_claims must be prohibited.")
    if semantics.evidence_boundary.malaysian_parameter_claims != "prohibited":
        raise ConfigError("evidence_boundary.malaysian_parameter_claims must be prohibited.")
    if semantics.clock.event_time_unit != "day":
        raise ConfigError("clock.event_time_unit must be day.")
    if semantics.clock.reporting_interval_days != 7:
        raise ConfigError("clock.reporting_interval_days must be 7.")
    if semantics.clock.reporting_creates_decision:
        raise ConfigError("clock.reporting_creates_decision must be false.")
    if semantics.opportunity.stages != (
        "eligibility",
        "opportunity",
        "conditional_purchase_decision",
    ):
        raise ConfigError("opportunity.stages must preserve the approved order.")
    if semantics.opportunity.observed_interpurchase_is_opportunity_wait:
        raise ConfigError("observed_interpurchase_is_opportunity_wait must be false.")
    if semantics.opportunity.latent_fit_from_transactions_permitted:
        raise ConfigError("latent_fit_from_transactions_permitted must be false.")
    if not semantics.opportunity.replaceable_process:
        raise ConfigError("opportunity.replaceable_process must be true.")
    if semantics.baseline.population_scope != "population_wide":
        raise ConfigError("baseline.population_scope must be population_wide.")
    if semantics.baseline.calibration_target != "repeat_within_180d":
        raise ConfigError("baseline.calibration_target must be repeat_within_180d.")
    if semantics.baseline.calibration_horizon_days != 180:
        raise ConfigError("baseline.calibration_horizon_days must be 180.")
    if semantics.baseline.direct_time_conversion_permitted:
        raise ConfigError("baseline.direct_time_conversion_permitted must be false.")
    if not semantics.baseline.recalibrate_after_material_opportunity_change:
        raise ConfigError(
            "baseline.recalibrate_after_material_opportunity_change must be true."
        )
    if semantics.baseline.numerical_value_present:
        raise ConfigError("baseline.numerical_value_present must be false.")
    initialization = semantics.initialization
    if initialization.persistent_identity != "customer_unique_id":
        raise ConfigError("initialization.persistent_identity must be customer_unique_id.")
    if initialization.selection_rule != "latest_eligible_at_or_before_cutoff":
        raise ConfigError("initialization.selection_rule is frozen.")
    if not initialization.one_agent_per_customer:
        raise ConfigError("initialization.one_agent_per_customer must be true.")
    if initialization.random_row_selection:
        raise ConfigError("initialization.random_row_selection must be false.")
    if initialization.post_cutoff_information_permitted:
        raise ConfigError("initialization.post_cutoff_information_permitted must be false.")
    if semantics.history_state.values != (
        HistoryState.FIRST_PURCHASE,
        HistoryState.RETURNING,
    ):
        raise ConfigError("history_state.values are frozen and ordered.")
    if not semantics.history_state.returning_is_absorbing:
        raise ConfigError("history_state.returning_is_absorbing must be true.")
    if semantics.history_state.enters_primary_utility:
        raise ConfigError("history_state.enters_primary_utility must be false.")
    if semantics.history_state.alters_primary_opportunity_process:
        raise ConfigError("history_state.alters_primary_opportunity_process must be false.")
    delivery = semantics.delivery
    if (delivery.estimated_duration_symbol, delivery.signed_deviation_symbol, delivery.actual_duration_symbol) != (
        "E",
        "D",
        "A",
    ) or delivery.identity != "A=E+D":
        raise ConfigError("delivery must preserve the A=E+D identity.")
    if not delivery.actual_duration_strictly_positive:
        raise ConfigError("delivery.actual_duration_strictly_positive must be true.")
    if delivery.independent_incoherent_sampling_permitted:
        raise ConfigError("delivery.independent_incoherent_sampling_permitted must be false.")
    if delivery.silent_clamping_permitted:
        raise ConfigError("delivery.silent_clamping_permitted must be false.")
    if semantics.decision.opportunity_index_symbol != "k":
        raise ConfigError("decision.opportunity_index_symbol must be k.")
    if semantics.decision.reporting_time_symbol != "t":
        raise ConfigError("decision.reporting_time_symbol must be t.")
    if not semantics.decision.conditional_on_realised_eligible_opportunity:
        raise ConfigError("decision must be conditional on a realised eligible opportunity.")
    if semantics.decision.predictors != ("price_exposure", "delivery_state"):
        raise ConfigError("decision.predictors must contain only price and delivery state.")
    if semantics.decision.history_state_predictor:
        raise ConfigError("decision.history_state_predictor must be false.")
    priorities = semantics.event_priorities
    values = (
        priorities.delivery_realization,
        priorities.purchase_opportunity,
        priorities.reporting_boundary,
    )
    if len(set(values)) != len(values):
        raise ConfigError("event priorities must be unique.")
    if not values[0] < values[1] < values[2]:
        raise ConfigError("delivery priority must precede opportunity and reporting priorities.")
