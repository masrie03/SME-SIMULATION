"""Phase 3D behavioural-parameter evidence policy and traceability."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import pandas as pd

from sme_sim.config import ConfigError, load_yaml_config


class EvidenceStatus(str, Enum):
    """Researcher-authored evidence statuses permitted by Phase 3D."""

    PROXY_CALIBRATED = "PROXY_CALIBRATED"
    UNCERTAINTY_BOUNDED_PROXY = "UNCERTAINTY_BOUNDED_PROXY"
    SCENARIO_CONTROLLED = "SCENARIO_CONTROLLED"
    EXCLUDED_BEHAVIOURAL_EFFECT = "EXCLUDED_BEHAVIOURAL_EFFECT"


ALLOWED_EVIDENCE_STATUSES = {status.value for status in EvidenceStatus}

FORBIDDEN_POLICY_KEYS = frozenset(
    {
        "coefficient",
        "beta",
        "estimate",
        "fitted_value",
        "odds_ratio",
        "lower_bound",
        "upper_bound",
        "sample_distribution",
        "score",
        "rank",
        "winner",
        "selected_model",
        "selected_parameter",
        "recommended_model",
        "automatic_threshold",
    }
)

PARAMETER_NAMES = (
    "baseline_propensity",
    "price_behavioural_effect",
    "delivery_behavioural_effect",
    "history_state_behavioural_effect",
)

ASSESSMENT_FIELDS = (
    "conceptual_alignment",
    "directional_consistency",
    "representation_robustness",
    "temporal_robustness",
    "horizon_robustness",
    "event_support",
    "uncertainty_summary",
    "holdout_stability",
)

TOP_LEVEL_FIELDS = {
    "policy_version",
    "evidence_boundary",
    "uncertainty_policy",
    "evidence_sources",
    "parameters",
    "structural_states",
}

EVIDENCE_BOUNDARY_FIELDS = {
    "empirical_context",
    "target_context",
    "causal_claims",
    "malaysian_parameter_claims",
}

UNCERTAINTY_POLICY_FIELDS = {
    "method",
    "representation",
    "coefficient_sampling_enabled",
    "incompatible_scale_pooling",
    "extrema_are_probability_distribution",
    "transferability_uncertainty",
}

EVIDENCE_SOURCE_FIELDS = {
    "phase3b_coefficients",
    "phase3b_metrics",
    "phase3b_report",
    "phase3c_price",
    "phase3c_delivery",
    "phase3c_horizon",
    "phase3c_temporal",
    "phase3c_report",
    "phase3c_design",
    "proposal",
}

COMMON_PARAMETER_FIELDS = {
    "evidence_status",
    "conceptual_role",
    "simulator_role",
    "full_data_refit_eligible",
    "full_data_refit_policy",
    "researcher_decision_required",
    "evidence_source_refs",
    "unit",
    "transferability_limit",
    "reasoning",
    "evidence_assessment",
}

PARAMETER_METADATA_FIELDS = {
    "baseline_propensity": {
        "simulator_readiness",
        "population_scope",
        "history_state_specific_baseline",
        "time_step_conversion",
    },
    "price_behavioural_effect": {
        "behavioural_sensitivity_source",
        "input_scenario_examples",
    },
    "delivery_behavioural_effect": {
        "primary_parameterization",
        "uncertainty_must_include_zero",
        "positive_values_must_remain_representable",
        "uncertainty_representation",
        "coefficient_sampling_enabled",
        "incompatible_representation_pooling",
        "external_directional_scenario",
    },
    "history_state_behavioural_effect": set(),
}

EXTERNAL_DIRECTIONAL_FIELDS = {
    "permitted_later",
    "evidence_label",
    "separate_from_empirical_olist_uncertainty",
    "may_modify_empirical_interval",
}

STRUCTURAL_STATE_FIELDS = {"enabled", "values", "behavioural_coefficient_enabled"}

EVIDENCE_MATRIX_COLUMNS = (
    "parameter",
    "conceptual_role",
    "candidate_status",
    "conceptual_alignment",
    "directional_consistency",
    "representation_robustness",
    "temporal_robustness",
    "horizon_robustness",
    "event_support",
    "uncertainty_summary",
    "holdout_stability",
    "transferability_limit",
    "full_data_refit_policy",
    "simulator_role",
    "reasoning",
    "researcher_decision_required",
)


def _as_mapping(value: object, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"Configuration field '{context}' must be a mapping.")
    return value


def _require_exact_keys(
    value: Mapping[str, Any], expected: set[str], context: str
) -> None:
    actual = set(value)
    missing = expected - actual
    unknown = actual - expected
    if missing:
        raise ConfigError(
            f"Configuration field '{context}' is missing keys: {', '.join(sorted(missing))}"
        )
    if unknown:
        raise ConfigError(
            f"Configuration field '{context}' has unknown keys: {', '.join(sorted(unknown))}"
        )


def _require_non_empty_string(value: object, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"Configuration field '{context}' must be a non-empty string.")
    return value


def _require_bool(value: object, context: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"Configuration field '{context}' must be boolean.")
    return value


def _require_string_sequence(value: object, context: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"Configuration field '{context}' must be a non-empty list.")
    return tuple(
        _require_non_empty_string(item, f"{context}[{index}]")
        for index, item in enumerate(value)
    )


def _freeze(value: object) -> object:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


@dataclass(frozen=True)
class ParameterPolicy:
    """One researcher-authored parameter evidence decision."""

    name: str
    evidence_status: EvidenceStatus
    conceptual_role: str
    simulator_role: str
    full_data_refit_eligible: bool
    full_data_refit_policy: str
    researcher_decision_required: bool
    evidence_source_refs: tuple[str, ...]
    unit: str
    transferability_limit: str
    reasoning: str
    evidence_assessment: Mapping[str, str]
    metadata: Mapping[str, object]


@dataclass(frozen=True)
class BehaviouralParameterPolicy:
    """Validated Phase 3D policy with no fitted numerical parameter values."""

    policy_version: int
    evidence_boundary: Mapping[str, str]
    uncertainty_policy: Mapping[str, object]
    evidence_sources: Mapping[str, str]
    parameters: Mapping[str, ParameterPolicy]
    structural_states: Mapping[str, object]

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> "BehaviouralParameterPolicy":
        forbidden = find_forbidden_policy_paths(raw)
        if forbidden:
            raise ConfigError("Forbidden policy fields: " + ", ".join(forbidden))
        policy = _parse_behavioural_parameter_policy(raw)
        validate_policy_semantics(policy)
        return policy

    @classmethod
    def from_yaml(cls, path: str | Path) -> "BehaviouralParameterPolicy":
        return cls.from_mapping(load_yaml_config(path))


@dataclass(frozen=True)
class Phase3DEvidenceBundle:
    """Read-only in-memory views of frozen Phase 3B/3C evidence."""

    phase3b_coefficients: pd.DataFrame
    phase3b_metrics: pd.DataFrame
    phase3c_price: pd.DataFrame
    phase3c_delivery: pd.DataFrame
    phase3c_horizon: pd.DataFrame
    phase3c_temporal: pd.DataFrame
    reports: Mapping[str, str]
    source_paths: Mapping[str, Path]


def _parse_parameter(name: str, raw: object) -> ParameterPolicy:
    mapping = _as_mapping(raw, f"parameters.{name}")
    metadata_fields = PARAMETER_METADATA_FIELDS[name]
    _require_exact_keys(
        mapping,
        COMMON_PARAMETER_FIELDS | metadata_fields,
        f"parameters.{name}",
    )

    try:
        status = EvidenceStatus(mapping["evidence_status"])
    except (TypeError, ValueError) as exc:
        raise ConfigError(
            f"Configuration field 'parameters.{name}.evidence_status' is invalid."
        ) from exc

    assessment = _as_mapping(
        mapping["evidence_assessment"], f"parameters.{name}.evidence_assessment"
    )
    _require_exact_keys(
        assessment,
        set(ASSESSMENT_FIELDS),
        f"parameters.{name}.evidence_assessment",
    )
    parsed_assessment = {
        field: _require_non_empty_string(
            assessment[field], f"parameters.{name}.evidence_assessment.{field}"
        )
        for field in ASSESSMENT_FIELDS
    }

    metadata = {field: mapping[field] for field in metadata_fields}
    for field in (
        "history_state_specific_baseline",
        "uncertainty_must_include_zero",
        "positive_values_must_remain_representable",
        "coefficient_sampling_enabled",
    ):
        if field in metadata:
            _require_bool(metadata[field], f"parameters.{name}.{field}")
    if "input_scenario_examples" in metadata:
        metadata["input_scenario_examples"] = _require_string_sequence(
            metadata["input_scenario_examples"],
            f"parameters.{name}.input_scenario_examples",
        )
    if "external_directional_scenario" in metadata:
        external = _as_mapping(
            metadata["external_directional_scenario"],
            f"parameters.{name}.external_directional_scenario",
        )
        _require_exact_keys(
            external,
            EXTERNAL_DIRECTIONAL_FIELDS,
            f"parameters.{name}.external_directional_scenario",
        )
        for field in (
            "permitted_later",
            "separate_from_empirical_olist_uncertainty",
            "may_modify_empirical_interval",
        ):
            _require_bool(external[field], f"parameters.{name}.{field}")
        _require_non_empty_string(
            external["evidence_label"], f"parameters.{name}.evidence_label"
        )

    return ParameterPolicy(
        name=name,
        evidence_status=status,
        conceptual_role=_require_non_empty_string(
            mapping["conceptual_role"], f"parameters.{name}.conceptual_role"
        ),
        simulator_role=_require_non_empty_string(
            mapping["simulator_role"], f"parameters.{name}.simulator_role"
        ),
        full_data_refit_eligible=_require_bool(
            mapping["full_data_refit_eligible"],
            f"parameters.{name}.full_data_refit_eligible",
        ),
        full_data_refit_policy=_require_non_empty_string(
            mapping["full_data_refit_policy"],
            f"parameters.{name}.full_data_refit_policy",
        ),
        researcher_decision_required=_require_bool(
            mapping["researcher_decision_required"],
            f"parameters.{name}.researcher_decision_required",
        ),
        evidence_source_refs=_require_string_sequence(
            mapping["evidence_source_refs"],
            f"parameters.{name}.evidence_source_refs",
        ),
        unit=_require_non_empty_string(mapping["unit"], f"parameters.{name}.unit"),
        transferability_limit=_require_non_empty_string(
            mapping["transferability_limit"],
            f"parameters.{name}.transferability_limit",
        ),
        reasoning=_require_non_empty_string(
            mapping["reasoning"], f"parameters.{name}.reasoning"
        ),
        evidence_assessment=MappingProxyType(parsed_assessment),
        metadata=_freeze(metadata),
    )


def _parse_behavioural_parameter_policy(
    raw: Mapping[str, object],
) -> BehaviouralParameterPolicy:
    mapping = _as_mapping(raw, "root")
    _require_exact_keys(mapping, TOP_LEVEL_FIELDS, "root")

    version = mapping["policy_version"]
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise ConfigError("Configuration field 'policy_version' must equal integer 1.")

    boundary = _as_mapping(mapping["evidence_boundary"], "evidence_boundary")
    _require_exact_keys(boundary, EVIDENCE_BOUNDARY_FIELDS, "evidence_boundary")
    parsed_boundary = {
        field: _require_non_empty_string(boundary[field], f"evidence_boundary.{field}")
        for field in EVIDENCE_BOUNDARY_FIELDS
    }

    uncertainty = _as_mapping(mapping["uncertainty_policy"], "uncertainty_policy")
    _require_exact_keys(uncertainty, UNCERTAINTY_POLICY_FIELDS, "uncertainty_policy")
    for field in ("coefficient_sampling_enabled", "extrema_are_probability_distribution"):
        _require_bool(uncertainty[field], f"uncertainty_policy.{field}")
    for field in UNCERTAINTY_POLICY_FIELDS - {
        "coefficient_sampling_enabled",
        "extrema_are_probability_distribution",
    }:
        _require_non_empty_string(uncertainty[field], f"uncertainty_policy.{field}")

    sources = _as_mapping(mapping["evidence_sources"], "evidence_sources")
    _require_exact_keys(sources, EVIDENCE_SOURCE_FIELDS, "evidence_sources")
    parsed_sources = {
        field: _require_non_empty_string(sources[field], f"evidence_sources.{field}")
        for field in EVIDENCE_SOURCE_FIELDS
    }

    parameters = _as_mapping(mapping["parameters"], "parameters")
    _require_exact_keys(parameters, set(PARAMETER_NAMES), "parameters")
    parsed_parameters = {
        name: _parse_parameter(name, parameters[name]) for name in PARAMETER_NAMES
    }
    for parameter in parsed_parameters.values():
        missing_sources = set(parameter.evidence_source_refs) - set(parsed_sources)
        if missing_sources:
            raise ConfigError(
                f"Parameter '{parameter.name}' references unknown evidence sources: "
                + ", ".join(sorted(missing_sources))
            )

    structural = _as_mapping(mapping["structural_states"], "structural_states")
    _require_exact_keys(structural, {"history_state"}, "structural_states")
    history_state = _as_mapping(
        structural["history_state"], "structural_states.history_state"
    )
    _require_exact_keys(
        history_state, STRUCTURAL_STATE_FIELDS, "structural_states.history_state"
    )
    _require_bool(history_state["enabled"], "structural_states.history_state.enabled")
    _require_bool(
        history_state["behavioural_coefficient_enabled"],
        "structural_states.history_state.behavioural_coefficient_enabled",
    )
    parsed_history_state = {
        "enabled": history_state["enabled"],
        "values": _require_string_sequence(
            history_state["values"], "structural_states.history_state.values"
        ),
        "behavioural_coefficient_enabled": history_state[
            "behavioural_coefficient_enabled"
        ],
    }

    return BehaviouralParameterPolicy(
        policy_version=version,
        evidence_boundary=MappingProxyType(parsed_boundary),
        uncertainty_policy=_freeze(uncertainty),
        evidence_sources=MappingProxyType(parsed_sources),
        parameters=MappingProxyType(parsed_parameters),
        structural_states=MappingProxyType(
            {"history_state": MappingProxyType(parsed_history_state)}
        ),
    )


def find_forbidden_policy_paths(
    raw: object, path: tuple[str, ...] = ()
) -> tuple[str, ...]:
    """Return recursively nested policy keys that imply fitted values or selection."""

    found: list[str] = []
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            normalized = str(key).strip().lower().replace("-", "_")
            next_path = (*path, str(key))
            if normalized in FORBIDDEN_POLICY_KEYS or normalized.startswith("selected_"):
                found.append(".".join(next_path))
            found.extend(find_forbidden_policy_paths(value, next_path))
    elif isinstance(raw, (list, tuple)):
        for index, value in enumerate(raw):
            found.extend(find_forbidden_policy_paths(value, (*path, str(index))))
    return tuple(found)


def _require_metadata(
    parameter: ParameterPolicy, field: str, expected: object
) -> None:
    actual = parameter.metadata.get(field)
    if actual != expected or type(actual) is not type(expected):
        raise ConfigError(
            f"Configuration field 'parameters.{parameter.name}.{field}' "
            f"must equal {expected!r}."
        )


def _require_status(parameter: ParameterPolicy, expected: EvidenceStatus) -> None:
    if parameter.evidence_status is not expected:
        raise ConfigError(
            f"Configuration field 'parameters.{parameter.name}.evidence_status' "
            f"must equal {expected.value}."
        )


def _require_refit(
    parameter: ParameterPolicy, eligible: bool, policy_name: str
) -> None:
    if parameter.full_data_refit_eligible is not eligible:
        raise ConfigError(
            f"Configuration field 'parameters.{parameter.name}.full_data_refit_eligible' "
            f"must equal {eligible!r}."
        )
    if parameter.full_data_refit_policy != policy_name:
        raise ConfigError(
            f"Configuration field 'parameters.{parameter.name}.full_data_refit_policy' "
            f"must equal {policy_name!r}."
        )


def validate_policy_semantics(policy: BehaviouralParameterPolicy) -> None:
    """Enforce the frozen researcher decisions without inferring any status."""

    expected_boundary = {
        "empirical_context": "brazilian_olist_proxy",
        "target_context": "malaysian_ecommerce_sme_exploratory_decision_support",
        "causal_claims": "prohibited",
        "malaysian_parameter_claims": "prohibited",
    }
    if dict(policy.evidence_boundary) != expected_boundary:
        raise ConfigError("Configuration field 'evidence_boundary' changed frozen semantics.")

    expected_uncertainty = {
        "method": "hybrid_researcher_declared_range",
        "representation": "scenario_sweep_range",
        "coefficient_sampling_enabled": False,
        "incompatible_scale_pooling": "prohibited",
        "extrema_are_probability_distribution": False,
        "transferability_uncertainty": "narrative_only",
    }
    if dict(policy.uncertainty_policy) != expected_uncertainty:
        changed = next(
            (
                field
                for field, expected in expected_uncertainty.items()
                if policy.uncertainty_policy.get(field) != expected
                or type(policy.uncertainty_policy.get(field)) is not type(expected)
            ),
            "uncertainty_policy",
        )
        raise ConfigError(
            f"Configuration field 'uncertainty_policy.{changed}' changed frozen semantics."
        )

    baseline = policy.parameters["baseline_propensity"]
    price = policy.parameters["price_behavioural_effect"]
    delivery = policy.parameters["delivery_behavioural_effect"]
    history = policy.parameters["history_state_behavioural_effect"]

    _require_status(baseline, EvidenceStatus.PROXY_CALIBRATED)
    _require_metadata(baseline, "population_scope", "population_wide")
    _require_metadata(baseline, "simulator_readiness", "NOT_YET_SIMULATOR_READY")
    _require_metadata(baseline, "history_state_specific_baseline", False)
    _require_metadata(baseline, "time_step_conversion", "prohibited_in_phase3d")
    _require_refit(
        baseline, True, "conditional_population_wide_baseline_only"
    )

    _require_status(price, EvidenceStatus.SCENARIO_CONTROLLED)
    _require_metadata(
        price,
        "behavioural_sensitivity_source",
        "external_evidence_or_researcher_assumption",
    )
    _require_metadata(
        price,
        "input_scenario_examples",
        (
            "minus_10_percent",
            "minus_5_percent",
            "zero_percent",
            "plus_5_percent",
            "plus_10_percent",
        ),
    )
    _require_refit(price, False, "prohibited_for_simulator_price_coefficient")

    _require_status(delivery, EvidenceStatus.UNCERTAINTY_BOUNDED_PROXY)
    _require_metadata(
        delivery, "primary_parameterization", "signed_delivery_difference_days"
    )
    _require_metadata(delivery, "uncertainty_must_include_zero", True)
    _require_metadata(delivery, "positive_values_must_remain_representable", True)
    _require_metadata(delivery, "uncertainty_representation", "scenario_sweep_range")
    _require_metadata(delivery, "coefficient_sampling_enabled", False)
    _require_metadata(delivery, "incompatible_representation_pooling", "prohibited")
    external = delivery.metadata["external_directional_scenario"]
    expected_external = {
        "permitted_later": True,
        "evidence_label": "external_assumption",
        "separate_from_empirical_olist_uncertainty": True,
        "may_modify_empirical_interval": False,
    }
    if not isinstance(external, Mapping) or dict(external) != expected_external:
        raise ConfigError(
            "Configuration field 'parameters.delivery_behavioural_effect."
            "external_directional_scenario' must remain separate from empirical uncertainty."
        )
    _require_refit(
        delivery, True, "eligible_for_central_signed_days_proxy_only"
    )

    _require_status(history, EvidenceStatus.EXCLUDED_BEHAVIOURAL_EFFECT)
    _require_refit(history, False, "prohibited_under_current_design")

    structural = policy.structural_states["history_state"]
    expected_structural = {
        "enabled": True,
        "values": ("first_purchase", "returning"),
        "behavioural_coefficient_enabled": False,
    }
    if dict(structural) != expected_structural:
        raise ConfigError(
            "Configuration field 'structural_states.history_state' changed frozen semantics."
        )


def load_behavioural_parameter_policy(
    path: str | Path,
) -> BehaviouralParameterPolicy:
    """Load and validate the researcher-authored Phase 3D policy."""

    return BehaviouralParameterPolicy.from_yaml(path)


ROBUSTNESS_REQUIRED_COLUMNS = {
    "dimension",
    "specification_id",
    "cohort_type",
    "is_anchor",
    "train_rows",
    "train_positives",
    "holdout_rows",
    "holdout_positives",
    "price_coefficient",
    "price_clustered_se",
    "price_ci_lower",
    "price_ci_upper",
    "delivery_coefficient",
    "delivery_clustered_se",
    "delivery_ci_lower",
    "delivery_ci_upper",
    "holdout_roc_auc",
    "holdout_average_precision",
    "fit_succeeded",
    "converged",
}


def _require_columns(frame: pd.DataFrame, required: set[str], context: str) -> None:
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"{context} is missing required columns: {', '.join(sorted(missing))}"
        )


def _validate_robustness_table(
    frame: pd.DataFrame,
    *,
    dimension: str,
    expected_identities: tuple[tuple[str, str], ...],
    anchor_identity: tuple[str, str],
) -> None:
    _require_columns(frame, ROBUSTNESS_REQUIRED_COLUMNS, f"Phase 3C {dimension}")
    if not frame["dimension"].eq(dimension).all():
        raise ValueError(f"Phase 3C {dimension} table contains another dimension")
    identities = list(
        frame.loc[:, ["specification_id", "cohort_type"]].itertuples(
            index=False, name=None
        )
    )
    if len(identities) != len(set(identities)):
        raise ValueError(f"Phase 3C {dimension} table contains duplicate identities")
    if tuple(identities) != expected_identities:
        expected = ", ".join(
            specification for specification, _ in expected_identities
        )
        raise ValueError(
            f"Phase 3C {dimension} identities must be exactly {expected}"
        )
    anchor_rows = frame.loc[frame["is_anchor"].eq(True)]
    anchor_identities = list(
        anchor_rows.loc[:, ["specification_id", "cohort_type"]].itertuples(
            index=False, name=None
        )
    )
    if anchor_identities != [anchor_identity]:
        raise ValueError(
            f"Phase 3C {dimension} anchor must be exactly {anchor_identity}"
        )


def validate_evidence_bundle(bundle: Phase3DEvidenceBundle) -> None:
    """Validate frozen evidence identities and schemas without classifying it."""

    _require_columns(
        bundle.phase3b_coefficients,
        {"model", "term", "coefficient", "clustered_se", "ci_lower", "ci_upper"},
        "Phase 3B coefficients",
    )
    coefficient_ids = list(
        bundle.phase3b_coefficients.loc[:, ["model", "term"]].itertuples(
            index=False, name=None
        )
    )
    expected_coefficients = [
        ("M0", "const"),
        ("M1", "const"),
        ("M1", "category_log_relative_price"),
        ("M1", "signed_delivery_difference_days"),
        ("M2", "const"),
        ("M2", "category_log_relative_price"),
        ("M2", "signed_delivery_difference_days"),
        ("M2", "history_state_returning"),
    ]
    if coefficient_ids != expected_coefficients:
        raise ValueError("Phase 3B coefficient term identities do not match M0/M1/M2")

    _require_columns(
        bundle.phase3b_metrics,
        {
            "model",
            "split",
            "n",
            "positives",
            "positive_rate",
            "roc_auc",
            "average_precision",
        },
        "Phase 3B metrics",
    )
    metric_ids = list(
        bundle.phase3b_metrics.loc[:, ["model", "split"]].itertuples(
            index=False, name=None
        )
    )
    if len(metric_ids) != len(set(metric_ids)):
        raise ValueError("Phase 3B metrics contain duplicate model/split identities")
    required_metrics = {
        ("M0", "train"),
        ("M0", "holdout"),
        ("M1", "train"),
        ("M1", "holdout"),
    }
    if not required_metrics.issubset(set(metric_ids)):
        raise ValueError("Phase 3B metrics must contain M0/M1 train and holdout rows")

    _validate_robustness_table(
        bundle.phase3c_price,
        dimension="price",
        expected_identities=(
            ("A0", "frozen_phase3b"),
            ("A1", "frozen_phase3b"),
            ("A2", "frozen_phase3b"),
        ),
        anchor_identity=("A0", "frozen_phase3b"),
    )
    _validate_robustness_table(
        bundle.phase3c_delivery,
        dimension="delivery",
        expected_identities=(
            ("B0", "frozen_phase3b"),
            ("B1", "frozen_phase3b"),
            ("B2", "frozen_phase3b"),
        ),
        anchor_identity=("B0", "frozen_phase3b"),
    )
    _validate_robustness_table(
        bundle.phase3c_horizon,
        dimension="horizon",
        expected_identities=(
            ("C90", "native"),
            ("C180", "native"),
            ("C270", "native"),
            ("C90", "common_270_observable"),
            ("C180", "common_270_observable"),
            ("C270", "common_270_observable"),
        ),
        anchor_identity=("C180", "native"),
    )
    _validate_robustness_table(
        bundle.phase3c_temporal,
        dimension="temporal",
        expected_identities=(
            ("T10", "frozen_phase3b"),
            ("T15", "frozen_phase3b"),
            ("T20", "frozen_phase3b"),
            ("T25", "frozen_phase3b"),
        ),
        anchor_identity=("T20", "frozen_phase3b"),
    )


def load_phase3d_evidence(
    policy: BehaviouralParameterPolicy,
    root: str | Path,
) -> Phase3DEvidenceBundle:
    """Load frozen Phase 3B/3C evidence without modifying source artifacts."""

    root_path = Path(root).resolve()
    paths = {
        name: (root_path / value).resolve()
        for name, value in policy.evidence_sources.items()
    }
    bundle = Phase3DEvidenceBundle(
        phase3b_coefficients=pd.read_csv(paths["phase3b_coefficients"]),
        phase3b_metrics=pd.read_csv(paths["phase3b_metrics"]),
        phase3c_price=pd.read_csv(paths["phase3c_price"]),
        phase3c_delivery=pd.read_csv(paths["phase3c_delivery"]),
        phase3c_horizon=pd.read_csv(paths["phase3c_horizon"]),
        phase3c_temporal=pd.read_csv(paths["phase3c_temporal"]),
        reports=MappingProxyType(
            {
                name: paths[name].read_text(encoding="utf-8")
                for name in ("phase3b_report", "phase3c_report", "phase3c_design")
            }
        ),
        source_paths=MappingProxyType(paths),
    )
    validate_evidence_bundle(bundle)
    return bundle


def _records(
    frame: pd.DataFrame, columns: tuple[str, ...]
) -> tuple[Mapping[str, object], ...]:
    selected = frame.loc[:, [column for column in columns if column in frame.columns]]
    return tuple(MappingProxyType(record) for record in selected.to_dict(orient="records"))


def summarize_frozen_evidence(
    evidence: Phase3DEvidenceBundle,
) -> Mapping[str, object]:
    """Return descriptive frozen evidence without an evidence-status decision."""

    metric_columns = (
        "model",
        "split",
        "n",
        "positives",
        "positive_rate",
        "roc_auc",
        "average_precision",
    )
    coefficient_columns = (
        "model",
        "term",
        "coefficient",
        "clustered_se",
        "ci_lower",
        "ci_upper",
    )
    robustness_columns = (
        "specification_id",
        "cohort_type",
        "train_rows",
        "train_positives",
        "holdout_rows",
        "holdout_positives",
        "price_coefficient",
        "price_clustered_se",
        "price_ci_lower",
        "price_ci_upper",
        "delivery_coefficient",
        "delivery_clustered_se",
        "delivery_ci_lower",
        "delivery_ci_upper",
        "holdout_roc_auc",
        "holdout_average_precision",
        "fit_succeeded",
        "converged",
    )
    return MappingProxyType(
        {
            "phase3b_coefficients": _records(
                evidence.phase3b_coefficients, coefficient_columns
            ),
            "phase3b_metrics": _records(evidence.phase3b_metrics, metric_columns),
            "phase3c_price": _records(evidence.phase3c_price, robustness_columns),
            "phase3c_delivery": _records(
                evidence.phase3c_delivery, robustness_columns
            ),
            "phase3c_horizon": _records(evidence.phase3c_horizon, robustness_columns),
            "phase3c_temporal": _records(
                evidence.phase3c_temporal, robustness_columns
            ),
        }
    )


def build_evidence_matrix(
    policy: BehaviouralParameterPolicy,
    evidence: Phase3DEvidenceBundle,
) -> pd.DataFrame:
    """Build the fixed researcher-authored matrix; empirical metrics cannot classify."""

    # Validate that the frozen evidence supplied to the presentation layer is complete.
    # The rows below intentionally copy classifications only from the policy.
    validate_evidence_bundle(evidence)
    rows: list[dict[str, object]] = []
    for name in PARAMETER_NAMES:
        parameter = policy.parameters[name]
        assessment = parameter.evidence_assessment
        rows.append(
            {
                "parameter": name,
                "conceptual_role": parameter.conceptual_role,
                "candidate_status": parameter.evidence_status.value,
                "conceptual_alignment": assessment["conceptual_alignment"],
                "directional_consistency": assessment["directional_consistency"],
                "representation_robustness": assessment[
                    "representation_robustness"
                ],
                "temporal_robustness": assessment["temporal_robustness"],
                "horizon_robustness": assessment["horizon_robustness"],
                "event_support": assessment["event_support"],
                "uncertainty_summary": assessment["uncertainty_summary"],
                "holdout_stability": assessment["holdout_stability"],
                "transferability_limit": parameter.transferability_limit,
                "full_data_refit_policy": parameter.full_data_refit_policy,
                "simulator_role": parameter.simulator_role,
                "reasoning": parameter.reasoning,
                "researcher_decision_required": parameter.researcher_decision_required,
            }
        )
    return pd.DataFrame(rows, columns=EVIDENCE_MATRIX_COLUMNS)
