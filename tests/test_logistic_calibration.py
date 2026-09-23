"""Deterministic tests for Phase 3B temporal logistic calibration."""

from hashlib import sha256
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pytest
import yaml

import sme_sim.data.logistic_calibration as calibration_module

from sme_sim.data.logistic_calibration import (
    CalibrationModelConfig,
    ModelFitError,
    PopulationExpectations,
    analyze_logistic_calibration,
    build_calibration_table,
    build_design_matrix,
    coefficient_to_odds_ratio,
    delivery_scenario_odds_multiplier,
    evaluate_probabilities,
    fit_model,
    fit_calibration_in_the_large,
    fit_calibration_slope,
    predict_probabilities,
    price_scenario_odds_multiplier,
    render_logistic_calibration_report,
    run_logistic_calibration,
    select_calibration_populations,
    validate_output_paths,
)


def valid_model_config() -> dict:
    return {
        "primary_model": "M1",
        "models": {
            "M0": {"features": []},
            "M1": {
                "features": [
                    "category_log_relative_price",
                    "signed_delivery_difference_days",
                ]
            },
            "M2": {
                "features": [
                    "category_log_relative_price",
                    "signed_delivery_difference_days",
                    "history_state_returning",
                ]
            },
        },
        "outcome": "repeat_within_180d",
        "training_split": "train",
        "evaluation_split": "holdout",
        "cluster_variable": "customer_unique_id",
        "estimator": "ordinary_mle_logit",
        "class_rebalancing": "none",
        "standardization": "none",
        "random_split": False,
        "threshold_tuning": "none",
        "interactions": "none",
        "full_data_refit": False,
    }


def valid_model_config_yaml() -> str:
    return yaml.safe_dump(valid_model_config(), sort_keys=False)


def test_model_config_accepts_only_frozen_hierarchy() -> None:
    config = CalibrationModelConfig.from_mapping(valid_model_config())
    assert config.primary_model == "M1"
    assert config.models["M0"].features == ()
    assert config.models["M1"].features == (
        "category_log_relative_price",
        "signed_delivery_difference_days",
    )
    assert config.models["M2"].features[-1] == "history_state_returning"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("class_rebalancing", "balanced"),
        ("random_split", True),
        ("standardization", "zscore"),
        ("full_data_refit", True),
    ],
)
def test_model_config_rejects_prohibited_strategy(field: str, value: object) -> None:
    values = valid_model_config()
    values[field] = value
    with pytest.raises(ValueError, match=field):
        CalibrationModelConfig.from_mapping(values)


def test_dependencies_are_declared_consistently() -> None:
    root = Path(__file__).parents[1]
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    requirements = (root / "requirements.txt").read_text(encoding="utf-8")
    for dependency in ("statsmodels", "scikit-learn"):
        assert dependency in pyproject
        assert dependency in requirements


@pytest.fixture
def model_frame() -> pd.DataFrame:
    rng = np.random.default_rng(321)
    n = 240
    price = rng.normal(0, 0.7, n)
    delivery = rng.normal(-8, 5, n)
    returning = np.tile([0, 0, 0, 1], 60)
    probability = 1 / (
        1 + np.exp(-(-2.2 - 0.35 * price + 0.025 * delivery + 0.5 * returning))
    )
    outcome = rng.binomial(1, probability)
    split = np.array(["train"] * 160 + ["purged"] * 30 + ["holdout"] * 50)
    return pd.DataFrame(
        {
            "customer_unique_id": [f"c{i // 2}" for i in range(n)],
            "category_log_relative_price": price,
            "signed_delivery_difference_days": delivery,
            "history_state_returning": returning,
            "repeat_within_180d": outcome,
            "temporal_split": split,
        }
    )


def synthetic_expectations_for(frame: pd.DataFrame) -> PopulationExpectations:
    train = frame.loc[frame["temporal_split"].eq("train")]
    holdout = frame.loc[frame["temporal_split"].eq("holdout")]
    returning = train.loc[train["history_state_returning"].eq(1)]
    return PopulationExpectations(
        train_rows=len(train),
        train_positives=int(train["repeat_within_180d"].sum()),
        holdout_rows=len(holdout),
        holdout_positives=int(holdout["repeat_within_180d"].sum()),
        returning_rows=len(returning),
        returning_positives=int(returning["repeat_within_180d"].sum()),
    )


def test_population_filter_isolates_train_holdout_and_purged(model_frame) -> None:
    populations = select_calibration_populations(
        model_frame, synthetic_expectations_for(model_frame)
    )
    assert populations.train["temporal_split"].eq("train").all()
    assert populations.holdout["temporal_split"].eq("holdout").all()
    assert populations.purged["temporal_split"].eq("purged").all()


def test_population_invariant_mismatch_reports_expected_and_actual(model_frame) -> None:
    expected = PopulationExpectations(13735, 271, 10377, 192, 171, 9)
    with pytest.raises(ValueError, match=r"train rows expected 13735, actual 160"):
        select_calibration_populations(model_frame, expected)


@pytest.mark.parametrize(
    ("model", "columns"),
    [
        ("M0", ["const"]),
        (
            "M1",
            [
                "const",
                "category_log_relative_price",
                "signed_delivery_difference_days",
            ],
        ),
        (
            "M2",
            [
                "const",
                "category_log_relative_price",
                "signed_delivery_difference_days",
                "history_state_returning",
            ],
        ),
    ],
)
def test_design_matrices_have_exact_columns(model_frame, model, columns) -> None:
    train = model_frame.loc[model_frame["temporal_split"].eq("train")]
    matrix = build_design_matrix(
        train, model, CalibrationModelConfig.from_mapping(valid_model_config())
    )
    assert list(matrix.columns) == columns
    assert matrix["const"].eq(1.0).all()


def test_design_matrix_rejects_non_train_rows_for_fitting(model_frame) -> None:
    mixed = model_frame.loc[
        model_frame["temporal_split"].isin(["train", "holdout"])
    ]
    with pytest.raises(ValueError, match="train rows only"):
        build_design_matrix(
            mixed,
            "M1",
            CalibrationModelConfig.from_mapping(valid_model_config()),
            for_fitting=True,
        )


def test_well_behaved_m1_fit_returns_clustered_inference(model_frame) -> None:
    train = model_frame.loc[model_frame["temporal_split"].eq("train")]
    fitted = fit_model(
        train, "M1", CalibrationModelConfig.from_mapping(valid_model_config())
    )
    assert fitted.model_name == "M1"
    assert fitted.n_observations == 160
    assert fitted.n_clusters == train["customer_unique_id"].nunique()
    assert fitted.converged is True
    assert set(fitted.coefficients) == {
        "const",
        "category_log_relative_price",
        "signed_delivery_difference_days",
    }
    assert all(
        item.clustered_se is not None and np.isfinite(item.clustered_se)
        for item in fitted.coefficients.values()
    )


def test_odds_ratio_and_scenario_transformations() -> None:
    beta = -0.4
    assert coefficient_to_odds_ratio(beta) == pytest.approx(np.exp(beta))
    assert price_scenario_odds_multiplier(beta, 0.10) == pytest.approx(
        np.exp(beta * np.log(1.10))
    )
    assert price_scenario_odds_multiplier(beta, -0.10) == pytest.approx(
        np.exp(beta * np.log(0.90))
    )
    assert delivery_scenario_odds_multiplier(0.02, 1) == pytest.approx(np.exp(0.02))
    assert delivery_scenario_odds_multiplier(0.02, 5) == pytest.approx(np.exp(0.10))


def test_m2_surfaces_sparse_returning_event_support(model_frame) -> None:
    train = model_frame.loc[model_frame["temporal_split"].eq("train")].copy()
    returning_indices = train.index[train["history_state_returning"].eq(1)]
    train.loc[returning_indices, "repeat_within_180d"] = 0
    train.loc[returning_indices[0], "repeat_within_180d"] = 1
    fitted = fit_model(
        train, "M2", CalibrationModelConfig.from_mapping(valid_model_config())
    )
    assert any("returning positive" in warning.lower() for warning in fitted.warnings)


def test_separation_is_surfaced_without_estimator_switch() -> None:
    frame = pd.DataFrame(
        {
            "customer_unique_id": [f"s{i}" for i in range(20)],
            "category_log_relative_price": [-2.0] * 10 + [2.0] * 10,
            "signed_delivery_difference_days": [
                -2.1,
                -0.8,
                0.2,
                1.1,
                2.2,
                -1.7,
                -0.4,
                0.7,
                1.6,
                2.5,
                -2.4,
                -1.2,
                -0.1,
                0.9,
                2.1,
                -1.9,
                -0.6,
                0.4,
                1.4,
                2.7,
            ],
            "history_state_returning": [0] * 20,
            "repeat_within_180d": [0] * 10 + [1] * 10,
            "temporal_split": ["train"] * 20,
        }
    )
    try:
        fitted = fit_model(
            frame, "M1", CalibrationModelConfig.from_mapping(valid_model_config())
        )
    except ModelFitError as error:
        assert error.estimator == "ordinary_mle_logit"
        assert error.diagnostics
    else:
        assert fitted.estimator == "ordinary_mle_logit"
        assert fitted.warnings
        assert fitted.used_fallback_estimator is False


def test_singular_design_fails_with_model_fit_error_and_diagnostics() -> None:
    frame = pd.DataFrame(
        {
            "customer_unique_id": [f"g{i}" for i in range(20)],
            "category_log_relative_price": [float(i - 10) for i in range(20)],
            "signed_delivery_difference_days": [0.0] * 20,
            "history_state_returning": [0] * 20,
            "repeat_within_180d": [i % 2 for i in range(20)],
            "temporal_split": ["train"] * 20,
        }
    )
    with pytest.raises(ModelFitError) as captured:
        fit_model(
            frame, "M1", CalibrationModelConfig.from_mapping(valid_model_config())
        )
    assert captured.value.estimator == "ordinary_mle_logit"
    assert captured.value.diagnostics
    assert any(
        marker in " ".join(captured.value.diagnostics).lower()
        for marker in ("singular", "rank", "zero variance", "hessian")
    )


def test_probability_metrics_match_known_values() -> None:
    outcome = pd.Series([0, 0, 1, 1])
    probability = pd.Series([0.1, 0.4, 0.35, 0.8])
    result = evaluate_probabilities(outcome, probability, epsilon=1e-15)
    assert result.brier_score == pytest.approx(np.mean((outcome - probability) ** 2))
    assert result.log_loss == pytest.approx(
        -np.mean(
            outcome * np.log(probability)
            + (1 - outcome) * np.log(1 - probability)
        )
    )
    assert result.roc_auc == pytest.approx(0.75)
    assert result.average_precision == pytest.approx(5 / 6)
    assert result.metric_labels["average_precision"] == "Average Precision (AP)"
    assert "PR-AUC" not in result.metric_labels.values()


def test_single_class_ranking_metrics_are_undefined_with_warning() -> None:
    result = evaluate_probabilities(pd.Series([0, 0]), pd.Series([0.1, 0.2]))
    assert result.roc_auc is None
    assert result.average_precision is None
    assert result.warnings


def test_train_fitted_model_predicts_holdout_only_after_fit(model_frame) -> None:
    config = CalibrationModelConfig.from_mapping(valid_model_config())
    train = model_frame.loc[model_frame["temporal_split"].eq("train")]
    holdout = model_frame.loc[model_frame["temporal_split"].eq("holdout")]
    fitted = fit_model(train, "M1", config)
    predictions = predict_probabilities(fitted, holdout, "holdout", config)
    assert len(predictions.values) == len(holdout)
    assert np.isfinite(predictions.values).all()
    assert predictions.values.between(0, 1).all()
    assert predictions.fit_rows_used == 160


def test_m0_predictions_equal_training_prevalence(model_frame) -> None:
    config = CalibrationModelConfig.from_mapping(valid_model_config())
    train = model_frame.loc[model_frame["temporal_split"].eq("train")]
    holdout = model_frame.loc[model_frame["temporal_split"].eq("holdout")]
    fitted = fit_model(train, "M0", config)
    predictions = predict_probabilities(fitted, holdout, "holdout", config)
    assert predictions.values.nunique() == 1
    assert predictions.values.iloc[0] == pytest.approx(
        train["repeat_within_180d"].mean()
    )


def test_prediction_rejects_purged_primary_evaluation(model_frame) -> None:
    config = CalibrationModelConfig.from_mapping(valid_model_config())
    fitted = fit_model(
        model_frame.loc[model_frame["temporal_split"].eq("train")], "M1", config
    )
    with pytest.raises(ValueError, match="purged rows are descriptive only"):
        predict_probabilities(
            fitted,
            model_frame.loc[model_frame["temporal_split"].eq("purged")],
            "purged",
            config,
        )


def test_calibration_table_reports_requested_and_actual_tied_bins() -> None:
    outcome = pd.Series([0, 1, 0, 1, 0, 0])
    probability = pd.Series([0.1, 0.1, 0.1, 0.2, 0.2, 0.2])
    table = build_calibration_table(outcome, probability, requested_groups=10)
    assert table.requested_groups == 10
    assert table.actual_groups == 2
    assert table.ties_reduced_groups is True
    assert table.rows[0]["row_count"] == 3
    assert sum(row["observed_positive_count"] for row in table.rows) == 2


def test_calibration_quantities_are_distinct_diagnostics() -> None:
    outcome = pd.Series([1 if index % 10 == 0 else 0 for index in range(100)])
    probability = pd.Series(np.linspace(0.02, 0.25, 100))
    original = probability.copy(deep=True)
    prevalence_difference = float(probability.mean() - outcome.mean())
    citl = fit_calibration_in_the_large(outcome, probability, epsilon=1e-12)
    slope = fit_calibration_slope(outcome, probability, epsilon=1e-12)
    assert prevalence_difference == pytest.approx(probability.mean() - 0.10)
    assert citl.kind == "offset_calibration_in_the_large"
    assert citl.slope_fixed_at == 1.0
    assert slope.kind == "joint_intercept_slope"
    assert slope.slope is not None
    assert citl.did_recalibrate_predictions is False
    assert slope.did_recalibrate_predictions is False
    pd.testing.assert_series_equal(probability, original)


def test_calibration_regressions_fail_gracefully_for_single_class() -> None:
    outcome = pd.Series([0, 0, 0])
    probability = pd.Series([0.01, 0.02, 0.03])
    for result in (
        fit_calibration_in_the_large(outcome, probability),
        fit_calibration_slope(outcome, probability),
    ):
        assert result.succeeded is False
        assert result.warnings


def test_calibration_slope_rejects_rank_deficient_constant_predictions() -> None:
    outcome = pd.Series(([0] * 18) + ([1] * 2))
    probability = pd.Series([0.1] * 20)
    result = fit_calibration_slope(outcome, probability)
    assert result.succeeded is False
    assert any("rank" in warning.lower() for warning in result.warnings)


def test_calibration_slope_rejects_perfect_separation() -> None:
    outcome = pd.Series(([0] * 10) + ([1] * 10))
    probability = pd.Series(np.linspace(0.05, 0.25, 10).tolist() + np.linspace(0.75, 0.95, 10).tolist())
    result = fit_calibration_slope(outcome, probability)
    assert result.succeeded is False
    assert any("separation" in warning.lower() for warning in result.warnings)


def test_calibration_regressions_reject_nonconvergence(monkeypatch) -> None:
    original_fit = calibration_module.sm.GLM.fit

    def fit_without_iterations(self, *args, **kwargs):
        kwargs["maxiter"] = 0
        return original_fit(self, *args, **kwargs)

    monkeypatch.setattr(calibration_module.sm.GLM, "fit", fit_without_iterations)
    outcome = pd.Series(([0] * 90) + ([1] * 10))
    probability = pd.Series(np.linspace(0.02, 0.25, 100))
    for result in (
        fit_calibration_in_the_large(outcome, probability),
        fit_calibration_slope(outcome, probability),
    ):
        assert result.succeeded is False
        assert any("converge" in warning.lower() for warning in result.warnings)


def test_fit_model_preserves_warning_emitted_before_exception(monkeypatch, model_frame) -> None:
    def warn_then_raise(self, *args, **kwargs):
        warnings.warn("specific Hessian diagnostic", RuntimeWarning)
        raise ValueError("forced fit failure")

    monkeypatch.setattr(calibration_module.sm.Logit, "fit", warn_then_raise)
    train = model_frame.loc[model_frame["temporal_split"].eq("train")]
    with pytest.raises(ModelFitError) as captured:
        fit_model(train, "M1", CalibrationModelConfig.from_mapping(valid_model_config()))
    joined = " ".join(captured.value.diagnostics)
    assert "specific Hessian diagnostic" in joined
    assert "forced fit failure" in joined


def test_calibration_preserves_warning_emitted_before_exception(monkeypatch) -> None:
    def warn_then_raise(self, *args, **kwargs):
        warnings.warn("specific separation diagnostic", RuntimeWarning)
        raise ValueError("forced calibration failure")

    monkeypatch.setattr(calibration_module.sm.GLM, "fit", warn_then_raise)
    result = fit_calibration_in_the_large(
        pd.Series([0, 0, 1, 1]), pd.Series([0.1, 0.2, 0.7, 0.8])
    )
    joined = " ".join(result.warnings)
    assert result.succeeded is False
    assert "specific separation diagnostic" in joined
    assert "forced calibration failure" in joined


def test_analysis_fits_exact_hierarchy_without_automatic_winner(model_frame) -> None:
    result = analyze_logistic_calibration(
        model_frame,
        CalibrationModelConfig.from_mapping(valid_model_config()),
        synthetic_expectations_for(model_frame),
    )
    assert tuple(result.models) == ("M0", "M1", "M2")
    assert result.primary_model == "M1"
    assert result.extended_model == "M2"
    assert result.selected_by_metrics is None
    assert result.populations["purged"]["descriptive_only"] is True
    assert set(result.metrics) == {
        ("M0", "train"),
        ("M0", "holdout"),
        ("M1", "train"),
        ("M1", "holdout"),
        ("M2", "train"),
        ("M2", "holdout"),
    }


def test_runner_hash_verifies_inputs_and_writes_outputs(tmp_path, model_frame) -> None:
    source = tmp_path / "olist_calibration_dataset.csv"
    design = tmp_path / "calibration_design.yaml"
    config = tmp_path / "calibration_model.yaml"
    report = tmp_path / "report.md"
    output = tmp_path / "calibration"
    model_frame.to_csv(source, index=False)
    design.write_text("protected: true\n", encoding="utf-8")
    config.write_text(valid_model_config_yaml(), encoding="utf-8")
    before = (
        sha256(source.read_bytes()).hexdigest(),
        sha256(design.read_bytes()).hexdigest(),
    )
    result = run_logistic_calibration(
        source,
        design,
        config,
        output,
        report,
        expectations=synthetic_expectations_for(model_frame),
    )
    after = (
        sha256(source.read_bytes()).hexdigest(),
        sha256(design.read_bytes()).hexdigest(),
    )
    assert before == after
    assert result.input_integrity == {
        "calibration_dataset_unchanged": True,
        "calibration_design_unchanged": True,
    }
    assert (output / "phase3b_coefficients.csv").exists()
    assert (output / "phase3b_metrics.csv").exists()
    assert (output / "phase3b_holdout_calibration.csv").exists()
    assert report.exists()


def test_writer_rejects_output_aliasing_protected_input(tmp_path) -> None:
    source = tmp_path / "source.csv"
    source.write_text("protected", encoding="utf-8")
    with pytest.raises(ValueError, match="protected Phase 3A input"):
        validate_output_paths([source], protected_paths=[source])


def test_report_contains_mandatory_methodological_statements(model_frame) -> None:
    result = analyze_logistic_calibration(
        model_frame,
        CalibrationModelConfig.from_mapping(valid_model_config()),
        synthetic_expectations_for(model_frame),
    )
    report = render_logistic_calibration_report(result)
    required = (
        "The models are estimated on the frozen temporally earlier training population and evaluated on the untouched later holdout population.",
        "No class rebalancing or random splitting is used.",
        "The price and delivery coefficients are associative proxy calibration parameters and are not causal effects.",
        "The Brazilian Olist dataset does not establish Malaysian behavioural coefficients.",
        "The history-state coefficient is interpreted cautiously because the training population contains only nine returning-state positive outcomes.",
        "No final full-data simulator coefficient refit is performed in Phase 3B.",
    )
    for sentence in required:
        assert sentence in report
    assert "Average Precision (AP)" in report
    assert "PR-AUC" not in report
    assert "offset" in report.lower()
    assert "Log-likelihood" in report
    assert "AIC" in report
    assert "BIC" in report


def test_phase3b_documentation_preserves_model_hierarchy_and_boundaries() -> None:
    root = Path(__file__).parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    assumptions = (root / "docs" / "assumptions.md").read_text(encoding="utf-8")
    assert "Phase 3B — Temporal logistic proxy calibration implemented" in readme
    assert "M1 is the primary behavioural model" in readme
    assert "M2 is an extended history-state specification" in readme
    assert "final full-data refit has not been performed" in readme
    assert "customer-clustered" in assumptions
    assert "nine returning" in assumptions
    assert "no class rebalancing" in assumptions.lower()
