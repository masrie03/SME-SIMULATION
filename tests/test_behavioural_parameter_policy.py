"""Deterministic tests for the Phase 3D behavioural-parameter policy."""

from copy import deepcopy
from dataclasses import replace
import os
from pathlib import Path

import pandas as pd
import pytest
import yaml

import sme_sim.data.behavioural_parameter_policy as policy_module

from sme_sim.config import ConfigError
from sme_sim.data.behavioural_parameter_policy import (
    ALLOWED_EVIDENCE_STATUSES,
    BehaviouralParameterPolicy,
    EVIDENCE_MATRIX_COLUMNS,
    EvidenceStatus,
    build_phase3d_result,
    build_evidence_matrix,
    find_forbidden_policy_paths,
    load_phase3d_evidence,
    render_phase3d_report,
    run_phase3d_policy,
)


ASSESSMENT = {
    "conceptual_alignment": "aligned",
    "directional_consistency": "descriptive",
    "representation_robustness": "bounded",
    "temporal_robustness": "bounded",
    "horizon_robustness": "limited",
    "event_support": "reported",
    "uncertainty_summary": "explicit",
    "holdout_stability": "reported",
}


def _common_parameter(status: str, role: str, simulator_role: str) -> dict:
    return {
        "evidence_status": status,
        "conceptual_role": role,
        "simulator_role": simulator_role,
        "full_data_refit_eligible": False,
        "full_data_refit_policy": "prohibited_under_current_design",
        "researcher_decision_required": True,
        "evidence_source_refs": ["phase3c_report"],
        "unit": "none",
        "transferability_limit": "olist_proxy_only",
        "reasoning": "Researcher-authored methodological decision.",
        "evidence_assessment": deepcopy(ASSESSMENT),
    }


def policy_mapping() -> dict:
    baseline = _common_parameter(
        "PROXY_CALIBRATED",
        "empirical_proxy_baseline_probability",
        "baseline_anchor_pending_mapping",
    )
    baseline.update(
        {
            "simulator_readiness": "NOT_YET_SIMULATOR_READY",
            "population_scope": "population_wide",
            "history_state_specific_baseline": False,
            "time_step_conversion": "prohibited_in_phase3d",
            "full_data_refit_eligible": True,
            "full_data_refit_policy": "conditional_population_wide_baseline_only",
            "evidence_source_refs": [
                "phase3b_coefficients",
                "phase3b_metrics",
                "phase3b_report",
            ],
            "unit": "probability_over_observable_180_day_horizon",
        }
    )
    price = _common_parameter(
        "SCENARIO_CONTROLLED",
        "price_change_to_purchase_utility",
        "configured_assumption_pending_later_design",
    )
    price.update(
        {
            "behavioural_sensitivity_source": "external_evidence_or_researcher_assumption",
            "input_scenario_examples": [
                "minus_10_percent",
                "minus_5_percent",
                "zero_percent",
                "plus_5_percent",
                "plus_10_percent",
            ],
            "full_data_refit_policy": "prohibited_for_simulator_price_coefficient",
            "evidence_source_refs": [
                "phase3c_price",
                "phase3c_temporal",
                "phase3c_horizon",
                "phase3c_report",
            ],
            "unit": "future_assumption_scale_not_selected",
        }
    )
    delivery = _common_parameter(
        "UNCERTAINTY_BOUNDED_PROXY",
        "signed_days_relative_to_promise",
        "bounded_proxy_pending_refit_and_range_approval",
    )
    delivery.update(
        {
            "primary_parameterization": "signed_delivery_difference_days",
            "full_data_refit_eligible": True,
            "full_data_refit_policy": "eligible_for_central_signed_days_proxy_only",
            "uncertainty_must_include_zero": True,
            "positive_values_must_remain_representable": True,
            "uncertainty_representation": "scenario_sweep_range",
            "coefficient_sampling_enabled": False,
            "incompatible_representation_pooling": "prohibited",
            "evidence_source_refs": [
                "phase3c_delivery",
                "phase3c_temporal",
                "phase3c_horizon",
                "phase3c_report",
            ],
            "unit": "log_odds_change_per_signed_delivery_day",
            "external_directional_scenario": {
                "permitted_later": True,
                "evidence_label": "external_assumption",
                "separate_from_empirical_olist_uncertainty": True,
                "may_modify_empirical_interval": False,
            },
        }
    )
    history = _common_parameter(
        "EXCLUDED_BEHAVIOURAL_EFFECT",
        "first_purchase_vs_returning_utility_shift",
        "none",
    )
    history["evidence_source_refs"] = ["phase3b_coefficients", "phase3b_report"]
    return {
        "policy_version": 1,
        "evidence_boundary": {
            "empirical_context": "brazilian_olist_proxy",
            "target_context": "malaysian_ecommerce_sme_exploratory_decision_support",
            "causal_claims": "prohibited",
            "malaysian_parameter_claims": "prohibited",
        },
        "uncertainty_policy": {
            "method": "hybrid_researcher_declared_range",
            "representation": "scenario_sweep_range",
            "coefficient_sampling_enabled": False,
            "incompatible_scale_pooling": "prohibited",
            "extrema_are_probability_distribution": False,
            "transferability_uncertainty": "narrative_only",
        },
        "evidence_sources": {
            "phase3b_coefficients": "outputs/calibration/phase3b_coefficients.csv",
            "phase3b_metrics": "outputs/calibration/phase3b_metrics.csv",
            "phase3b_report": "outputs/reports/olist_phase3b_logistic_calibration.md",
            "phase3c_price": "outputs/calibration/phase3c_price_robustness.csv",
            "phase3c_delivery": "outputs/calibration/phase3c_delivery_robustness.csv",
            "phase3c_horizon": "outputs/calibration/phase3c_horizon_robustness.csv",
            "phase3c_temporal": "outputs/calibration/phase3c_temporal_robustness.csv",
            "phase3c_report": "outputs/reports/olist_phase3c_robustness_analysis.md",
            "phase3c_design": "docs/superpowers/specs/phase3c.md",
            "proposal": "../Concept/proposal.docx",
        },
        "parameters": {
            "baseline_propensity": baseline,
            "price_behavioural_effect": price,
            "delivery_behavioural_effect": delivery,
            "history_state_behavioural_effect": history,
        },
        "structural_states": {
            "history_state": {
                "enabled": True,
                "values": ["first_purchase", "returning"],
                "behavioural_coefficient_enabled": False,
            }
        },
    }


def test_allowed_statuses_are_exact() -> None:
    assert ALLOWED_EVIDENCE_STATUSES == {
        "PROXY_CALIBRATED",
        "UNCERTAINTY_BOUNDED_PROXY",
        "SCENARIO_CONTROLLED",
        "EXCLUDED_BEHAVIOURAL_EFFECT",
    }
    assert {status.value for status in EvidenceStatus} == ALLOWED_EVIDENCE_STATUSES


def test_policy_rejects_invalid_status() -> None:
    values = policy_mapping()
    values["parameters"]["price_behavioural_effect"]["evidence_status"] = "LIKELY_VALID"
    with pytest.raises(ConfigError, match="evidence_status"):
        BehaviouralParameterPolicy.from_mapping(values)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("unexpected",), True),
        (("evidence_boundary", "unexpected"), "x"),
        (("parameters", "baseline_propensity", "unexpected"), "x"),
        (("parameters", "baseline_propensity", "evidence_assessment", "unexpected"), "x"),
        (("structural_states", "history_state", "unexpected"), "x"),
    ],
)
def test_policy_rejects_unknown_keys(path: tuple[str, ...], value: object) -> None:
    values = deepcopy(policy_mapping())
    target = values
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ConfigError, match="unknown"):
        BehaviouralParameterPolicy.from_mapping(values)


def test_policy_rejects_string_where_boolean_is_required() -> None:
    values = policy_mapping()
    values["uncertainty_policy"]["coefficient_sampling_enabled"] = "false"
    with pytest.raises(ConfigError, match="boolean"):
        BehaviouralParameterPolicy.from_mapping(values)


@pytest.mark.parametrize(
    ("parameter", "field", "invalid"),
    [
        ("baseline_propensity", "population_scope", "history_state_specific"),
        ("baseline_propensity", "simulator_readiness", "READY"),
        ("baseline_propensity", "history_state_specific_baseline", True),
        ("baseline_propensity", "time_step_conversion", "weekly_hazard"),
        ("price_behavioural_effect", "evidence_status", "PROXY_CALIBRATED"),
        (
            "price_behavioural_effect",
            "behavioural_sensitivity_source",
            "olist_sign_reversal",
        ),
        (
            "delivery_behavioural_effect",
            "primary_parameterization",
            "delivery_binary_late",
        ),
        ("delivery_behavioural_effect", "uncertainty_must_include_zero", False),
        (
            "delivery_behavioural_effect",
            "positive_values_must_remain_representable",
            False,
        ),
        ("delivery_behavioural_effect", "coefficient_sampling_enabled", True),
        ("history_state_behavioural_effect", "full_data_refit_eligible", True),
    ],
)
def test_policy_rejects_changed_frozen_decision(
    parameter: str, field: str, invalid: object
) -> None:
    values = policy_mapping()
    values["parameters"][parameter][field] = invalid
    with pytest.raises(ConfigError, match=field):
        BehaviouralParameterPolicy.from_mapping(values)


@pytest.mark.parametrize(
    ("parameter", "field", "invalid"),
    [
        ("baseline_propensity", "conceptual_role", "state_specific_baseline"),
        ("price_behavioural_effect", "simulator_role", "calibrated_price_utility"),
        ("delivery_behavioural_effect", "simulator_role", "fixed_delivery_utility"),
        (
            "history_state_behavioural_effect",
            "simulator_role",
            "calibrated_history_utility",
        ),
        ("baseline_propensity", "researcher_decision_required", False),
        ("price_behavioural_effect", "researcher_decision_required", False),
        ("delivery_behavioural_effect", "researcher_decision_required", False),
        (
            "history_state_behavioural_effect",
            "researcher_decision_required",
            False,
        ),
    ],
)
def test_policy_rejects_contradictory_roles_and_resolved_decision_flags(
    parameter: str, field: str, invalid: object
) -> None:
    values = policy_mapping()
    values["parameters"][parameter][field] = invalid
    with pytest.raises(ConfigError, match=field):
        BehaviouralParameterPolicy.from_mapping(values)


@pytest.mark.parametrize(
    "forbidden_key",
    [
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
    ],
)
def test_forbidden_fields_are_rejected_recursively(forbidden_key: str) -> None:
    nested = {"outer": [{"inner": {forbidden_key: 0.1}}]}
    assert find_forbidden_policy_paths(nested) == (
        f"outer.0.inner.{forbidden_key}",
    )


def test_forbidden_field_is_rejected_before_shape_validation() -> None:
    values = policy_mapping()
    values["parameters"]["delivery_behavioural_effect"][
        "external_directional_scenario"
    ]["coefficient"] = 0.1
    with pytest.raises(ConfigError, match="coefficient"):
        BehaviouralParameterPolicy.from_mapping(values)


def test_external_directional_scenario_cannot_rewrite_empirical_interval() -> None:
    values = policy_mapping()
    external = values["parameters"]["delivery_behavioural_effect"][
        "external_directional_scenario"
    ]
    external["separate_from_empirical_olist_uncertainty"] = False
    external["may_modify_empirical_interval"] = True
    with pytest.raises(ConfigError, match="external_directional_scenario"):
        BehaviouralParameterPolicy.from_mapping(values)


def _robustness_frame(
    dimension: str, identities: list[tuple[str, str, bool]]
) -> pd.DataFrame:
    rows = []
    for index, (specification_id, cohort_type, is_anchor) in enumerate(identities):
        rows.append(
            {
                "dimension": dimension,
                "specification_id": specification_id,
                "cohort_type": cohort_type,
                "is_anchor": is_anchor,
                "train_rows": 100 + index,
                "train_positives": 10 + index,
                "holdout_rows": 40 + index,
                "holdout_positives": 4 + index,
                "price_coefficient": 0.01 + index / 100,
                "price_clustered_se": 0.02,
                "price_ci_lower": -0.03,
                "price_ci_upper": 0.05,
                "delivery_coefficient": -0.01 - index / 100,
                "delivery_clustered_se": 0.02,
                "delivery_ci_lower": -0.05,
                "delivery_ci_upper": 0.03,
                "holdout_roc_auc": 0.5,
                "holdout_average_precision": 0.05,
                "fit_succeeded": True,
                "converged": True,
            }
        )
    return pd.DataFrame(rows)


def write_synthetic_policy_and_evidence(
    root: Path,
) -> tuple[BehaviouralParameterPolicy, dict[str, Path]]:
    values = policy_mapping()
    relative_paths = {
        "phase3b_coefficients": "evidence/phase3b_coefficients.csv",
        "phase3b_metrics": "evidence/phase3b_metrics.csv",
        "phase3b_report": "evidence/phase3b_report.md",
        "phase3c_price": "evidence/phase3c_price.csv",
        "phase3c_delivery": "evidence/phase3c_delivery.csv",
        "phase3c_horizon": "evidence/phase3c_horizon.csv",
        "phase3c_temporal": "evidence/phase3c_temporal.csv",
        "phase3c_report": "evidence/phase3c_report.md",
        "phase3c_design": "evidence/phase3c_design.md",
        "proposal": "evidence/proposal.docx",
    }
    values["evidence_sources"] = relative_paths
    policy = BehaviouralParameterPolicy.from_mapping(values)
    paths = {name: root / path for name, path in relative_paths.items()}
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        [
            ("M0", "const"),
            ("M1", "const"),
            ("M1", "category_log_relative_price"),
            ("M1", "signed_delivery_difference_days"),
            ("M2", "const"),
            ("M2", "category_log_relative_price"),
            ("M2", "signed_delivery_difference_days"),
            ("M2", "history_state_returning"),
        ],
        columns=["model", "term"],
    ).assign(
        coefficient=0.1,
        clustered_se=0.2,
        ci_lower=-0.3,
        ci_upper=0.5,
    ).to_csv(paths["phase3b_coefficients"], index=False)
    pd.DataFrame(
        [
            ("M0", "train"),
            ("M0", "holdout"),
            ("M1", "train"),
            ("M1", "holdout"),
            ("M2", "train"),
            ("M2", "holdout"),
        ],
        columns=["model", "split"],
    ).assign(
        n=100,
        positives=5,
        positive_rate=0.05,
        roc_auc=0.5,
        average_precision=0.05,
    ).to_csv(paths["phase3b_metrics"], index=False)
    _robustness_frame(
        "price",
        [("A0", "frozen_phase3b", True), ("A1", "frozen_phase3b", False), ("A2", "frozen_phase3b", False)],
    ).to_csv(paths["phase3c_price"], index=False)
    _robustness_frame(
        "delivery",
        [("B0", "frozen_phase3b", True), ("B1", "frozen_phase3b", False), ("B2", "frozen_phase3b", False)],
    ).to_csv(paths["phase3c_delivery"], index=False)
    _robustness_frame(
        "horizon",
        [
            ("C90", "native", False),
            ("C180", "native", True),
            ("C270", "native", False),
            ("C90", "common_270_observable", False),
            ("C180", "common_270_observable", False),
            ("C270", "common_270_observable", False),
        ],
    ).to_csv(paths["phase3c_horizon"], index=False)
    _robustness_frame(
        "temporal",
        [("T10", "frozen_phase3b", False), ("T15", "frozen_phase3b", False), ("T20", "frozen_phase3b", True), ("T25", "frozen_phase3b", False)],
    ).to_csv(paths["phase3c_temporal"], index=False)
    for name in ("phase3b_report", "phase3c_report", "phase3c_design"):
        paths[name].write_text(f"# Synthetic {name}\n", encoding="utf-8")
    paths["proposal"].write_bytes(b"synthetic proposal provenance")
    return policy, paths


def write_synthetic_runner_inputs(root: Path) -> tuple[Path, dict[str, Path]]:
    policy, paths = write_synthetic_policy_and_evidence(root)
    values = policy_mapping()
    values["evidence_sources"] = {
        name: str(path.relative_to(root)).replace("\\", "/")
        for name, path in paths.items()
    }
    policy_path = root / "behavioural_parameter_policy.yaml"
    policy_path.write_text(yaml.safe_dump(values, sort_keys=False), encoding="utf-8")
    # Ensure the serialized policy has the same approved semantics.
    assert BehaviouralParameterPolicy.from_yaml(policy_path) == policy
    return policy_path, paths


def test_load_evidence_requires_exact_phase3c_identities(tmp_path: Path) -> None:
    policy, paths = write_synthetic_policy_and_evidence(tmp_path)
    temporal = pd.read_csv(paths["phase3c_temporal"])
    temporal = temporal.loc[temporal["specification_id"] != "T25"]
    temporal.to_csv(paths["phase3c_temporal"], index=False)
    with pytest.raises(ValueError, match="T10.*T15.*T20.*T25"):
        load_phase3d_evidence(policy, tmp_path)


def test_load_evidence_rejects_duplicate_specification_rows(tmp_path: Path) -> None:
    policy, paths = write_synthetic_policy_and_evidence(tmp_path)
    price = pd.read_csv(paths["phase3c_price"])
    pd.concat([price, price.iloc[[0]]], ignore_index=True).to_csv(
        paths["phase3c_price"], index=False
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_phase3d_evidence(policy, tmp_path)


@pytest.mark.parametrize("mutation", ["unexpected", "missing_m2"])
def test_load_evidence_requires_exact_phase3b_metric_identities(
    tmp_path: Path, mutation: str
) -> None:
    policy, paths = write_synthetic_policy_and_evidence(tmp_path)
    metrics = pd.read_csv(paths["phase3b_metrics"])
    if mutation == "unexpected":
        metrics = pd.concat(
            [
                metrics,
                pd.DataFrame(
                    [
                        {
                            "model": "UNEXPECTED",
                            "split": "train",
                            "n": 100,
                            "positives": 5,
                            "positive_rate": 0.05,
                            "roc_auc": 0.5,
                            "average_precision": 0.05,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
    else:
        metrics = metrics.loc[metrics["model"] != "M2"]
    metrics.to_csv(paths["phase3b_metrics"], index=False)
    with pytest.raises(ValueError, match="exactly M0/M1/M2 train and holdout"):
        load_phase3d_evidence(policy, tmp_path)


def test_evidence_bundle_preserves_source_provenance(tmp_path: Path) -> None:
    policy, paths = write_synthetic_policy_and_evidence(tmp_path)
    bundle = load_phase3d_evidence(policy, tmp_path)
    assert bundle.source_paths["phase3c_price"] == paths["phase3c_price"].resolve()
    assert bundle.phase3c_price["specification_id"].tolist() == ["A0", "A1", "A2"]
    assert bundle.phase3c_delivery["specification_id"].tolist() == ["B0", "B1", "B2"]


EXPECTED_MATRIX_COLUMNS = (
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


def test_evidence_matrix_schema_and_rows_are_exact(tmp_path: Path) -> None:
    policy, _ = write_synthetic_policy_and_evidence(tmp_path)
    evidence = load_phase3d_evidence(policy, tmp_path)
    matrix = build_evidence_matrix(policy, evidence)
    assert tuple(matrix.columns) == EXPECTED_MATRIX_COLUMNS
    assert tuple(EVIDENCE_MATRIX_COLUMNS) == EXPECTED_MATRIX_COLUMNS
    assert matrix["parameter"].tolist() == [
        "baseline_propensity",
        "price_behavioural_effect",
        "delivery_behavioural_effect",
        "history_state_behavioural_effect",
    ]
    assert matrix["candidate_status"].tolist() == [
        "PROXY_CALIBRATED",
        "SCENARIO_CONTROLLED",
        "UNCERTAINTY_BOUNDED_PROXY",
        "EXCLUDED_BEHAVIOURAL_EFFECT",
    ]


def test_metric_mutation_cannot_change_researcher_authored_statuses(
    tmp_path: Path,
) -> None:
    policy, _ = write_synthetic_policy_and_evidence(tmp_path)
    evidence = load_phase3d_evidence(policy, tmp_path)
    first = build_evidence_matrix(policy, evidence)
    changed = replace(
        evidence,
        phase3c_price=evidence.phase3c_price.assign(
            price_coefficient=lambda frame: -frame["price_coefficient"],
            holdout_roc_auc=0.99,
        ),
    )
    second = build_evidence_matrix(policy, changed)
    pd.testing.assert_series_equal(
        first["candidate_status"], second["candidate_status"]
    )
    pd.testing.assert_series_equal(first["simulator_role"], second["simulator_role"])


def test_matrix_has_no_selection_or_numeric_parameter_fields(tmp_path: Path) -> None:
    policy, _ = write_synthetic_policy_and_evidence(tmp_path)
    evidence = load_phase3d_evidence(policy, tmp_path)
    matrix = build_evidence_matrix(policy, evidence)
    forbidden = {
        "score",
        "rank",
        "winner",
        "coefficient",
        "beta",
        "recommended_model",
    }
    assert forbidden.isdisjoint(matrix.columns)


def test_report_states_all_methodological_boundaries(tmp_path: Path) -> None:
    policy, _ = write_synthetic_policy_and_evidence(tmp_path)
    evidence = load_phase3d_evidence(policy, tmp_path)
    result = build_phase3d_result(policy, evidence)
    report = render_phase3d_report(result)
    required = [
        "researcher-authored",
        "No numerical simulator coefficient or uncertainty range is selected",
        "population-wide",
        "NOT_YET_SIMULATOR_READY",
        "Price input scenarios are distinct from price behavioural sensitivity",
        "zero and positive coefficient values remain representable",
        "external-assumption evidence",
        "does not establish Malaysian",
        "No model was fit in Phase 3D",
        "No full-data refit or simulation is performed",
        "No parameter distribution was created",
        "No Phase 4 simulation functionality was started",
    ]
    assert all(text in report for text in required)


def test_report_records_all_required_proposal_method_adjustments(tmp_path: Path) -> None:
    policy, _ = write_synthetic_policy_and_evidence(tmp_path)
    evidence = load_phase3d_evidence(policy, tmp_path)
    report = render_phase3d_report(build_phase3d_result(policy, evidence))
    required_adjustments = [
        "Classic RFM and segment interactions",
        "price behavioural effect becomes scenario-controlled",
        "positive-delay or late-only delivery",
        "covariance-based coefficient sampling",
        "penalized estimation",
    ]
    assert all(text in report for text in required_adjustments)


def test_runner_rejects_report_path_that_aliases_protected_input(
    tmp_path: Path,
) -> None:
    policy_path, paths = write_synthetic_runner_inputs(tmp_path)
    with pytest.raises(ValueError, match="aliases protected evidence"):
        run_phase3d_policy(
            policy_path=policy_path,
            repository_root=tmp_path,
            report_path=paths["phase3c_report"],
        )


def test_runner_rejects_hard_link_alias_of_protected_input(tmp_path: Path) -> None:
    policy_path, paths = write_synthetic_runner_inputs(tmp_path)
    report_alias = tmp_path / "phase3d-hard-link.md"
    os.link(paths["phase3c_report"], report_alias)
    with pytest.raises(ValueError, match="aliases protected evidence"):
        run_phase3d_policy(
            policy_path=policy_path,
            repository_root=tmp_path,
            report_path=report_alias,
        )


def test_runner_detects_mid_run_protected_evidence_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy_path, paths = write_synthetic_runner_inputs(tmp_path)
    original = policy_module.render_phase3d_report

    def mutate_then_render(result):
        paths["phase3c_price"].write_text("mutated", encoding="utf-8")
        return original(result)

    monkeypatch.setattr(policy_module, "render_phase3d_report", mutate_then_render)
    with pytest.raises(RuntimeError, match="changed during Phase 3D"):
        run_phase3d_policy(
            policy_path=policy_path,
            repository_root=tmp_path,
            report_path=tmp_path / "phase3d.md",
        )


def test_runner_detects_mutation_during_final_report_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy_path, paths = write_synthetic_runner_inputs(tmp_path)
    original = policy_module.render_phase3d_report

    def mutate_during_integrity_render(result):
        if result.input_integrity:
            paths["phase3c_price"].write_text("mutated", encoding="utf-8")
            raise ValueError("final rendering failed")
        return original(result)

    monkeypatch.setattr(
        policy_module, "render_phase3d_report", mutate_during_integrity_render
    )
    with pytest.raises(RuntimeError, match="changed during Phase 3D"):
        run_phase3d_policy(
            policy_path=policy_path,
            repository_root=tmp_path,
            report_path=tmp_path / "phase3d.md",
        )


def test_runner_does_not_call_any_model_fitter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy_path, _ = write_synthetic_runner_inputs(tmp_path)
    monkeypatch.setattr(
        "sme_sim.data.logistic_calibration.fit_model",
        lambda *args, **kwargs: pytest.fail("fit called"),
    )
    result = run_phase3d_policy(
        policy_path=policy_path,
        repository_root=tmp_path,
        report_path=tmp_path / "phase3d.md",
    )
    assert all(result.input_integrity.values())


def test_repository_documentation_records_verified_phase3d_policy() -> None:
    readme = Path("README.md").read_text(encoding="utf-8")
    assumptions = Path("docs/assumptions.md").read_text(encoding="utf-8")
    assert (
        "Phase 3D — Behavioural parameter evidence classification and uncertainty "
        "policy implemented"
    ) in readme
    assert "population-wide" in assumptions
    assert "NOT_YET_SIMULATOR_READY" in assumptions
    assert "SCENARIO_CONTROLLED" in assumptions
    assert "UNCERTAINTY_BOUNDED_PROXY" in assumptions
    assert "No fitted simulator coefficient" in assumptions
