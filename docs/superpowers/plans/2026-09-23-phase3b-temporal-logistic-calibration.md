# Phase 3B Temporal Logistic Calibration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fit the frozen M0/M1/M2 ordinary-MLE logistic models on Phase 3A train rows, obtain customer-clustered inference, and evaluate unchanged probabilities on the frozen holdout without model selection or recalibration.

**Architecture:** Add one focused `logistic_calibration.py` module following the existing phase-module pattern: validated configuration and populations flow into exact design matrices, train-only statsmodels fits, split-specific probability evaluation, diagnostic calibration models, structured results, and separate writers/renderers. A real-data runner hash-verifies both protected Phase 3A inputs before and after the run; generated model summaries remain Git-ignored.

**Tech Stack:** Python 3.11+, pandas, NumPy, PyYAML, statsmodels for estimation/inference, scikit-learn only for ROC-AUC and Average Precision (AP), pytest.

**Spec:** `docs/superpowers/specs/2026-09-23-phase3b-temporal-logistic-calibration-design.md`

## Global Constraints

- M1 is the pre-specified primary model; M2 is extended/sensitivity only and no metric may automatically replace M1.
- Fit only rows whose persisted `temporal_split` is `train`; holdout is prediction/evaluation only; purged is descriptive only.
- Use ordinary unpenalized statsmodels MLE coefficients with customer-clustered robust inference by `customer_unique_id`.
- Use scikit-learn only for ROC-AUC and `average_precision_score`; label the latter **Average Precision (AP)**, never literal trapezoidal PR-AUC.
- Keep predictors unstandardized and add no interactions, resampling, class weights, threshold tuning, random split, recalibration, full-data refit, or Phase 3C behavior.
- Treat prevalence difference, offset-based calibration-in-the-large intercept, and joint calibration intercept/slope as three distinct diagnostics.
- Surface convergence, separation, Hessian/covariance, singularity, and non-finite warnings without switching estimators.
- Hash-verify `data/processed/olist_calibration_dataset.csv` and `configs/calibration_design.yaml` before and after the real run.
- Preserve all existing user changes in the dirty working tree and do not rewrite Phase 1B–3A.1 methodology.

## File Structure

- Create `src/sme_sim/data/logistic_calibration.py`: configuration, population validation, design matrices, statsmodels fitting/inference, predictions, metrics, calibration diagnostics, interpretations, orchestration, writers, report renderer, CLI.
- Create `tests/test_logistic_calibration.py`: deterministic synthetic tests for every Phase 3B boundary and artifact.
- Create `configs/calibration_model.yaml`: frozen M0/M1/M2 specification and prohibited-strategy declarations; no coefficients.
- Modify `pyproject.toml` and `requirements.txt`: add matching `statsmodels` and `scikit-learn` runtime dependencies.
- Modify `README.md` and `docs/assumptions.md`: verified Phase 3B status and methodological assumptions.
- Leave `docs/data_dictionary.md` unchanged because Phase 3B produces summary artifacts, not new calibration-dataset fields.

## Review Focus

- A fitting caller supplies even one holdout or purged row: Task 2 adds a rejection test and validates every split label before building a design matrix.
- A configured predictor is missing, reordered, or extra: Tasks 1–2 add exact configuration and matrix-column tests.
- A synthetic fixture has one outcome class or perfect separation: Tasks 3–4 require surfaced diagnostics/undefined metrics, never silent estimator or numeric substitution.
- Tied predictions collapse calibration quantiles or clipped logits hit boundaries: Task 5 tests actual group counts, clipping metadata, and graceful calibration failure.
- A generated output path aliases a protected Phase 3A input or a run mutates it: Task 6 tests resolved-path rejection plus before/after SHA-256 equality.

---

### Task 1: Freeze dependencies and model configuration

**Files:**
- Create: `configs/calibration_model.yaml`
- Create: `tests/test_logistic_calibration.py`
- Create: `src/sme_sim/data/logistic_calibration.py`
- Modify: `pyproject.toml`
- Modify: `requirements.txt`

**Interfaces:**
- Produces: `ModelDefinition`, `CalibrationModelConfig.from_mapping()`, `CalibrationModelConfig.from_yaml()`, `MODEL_FEATURES`, `load_calibration_model_config(path)`.
- Consumes: `sme_sim.config.load_yaml_config` and the frozen predictor/outcome names from the approved spec.

- [ ] **Step 1: Add failing configuration and dependency-declaration tests**

```python
from pathlib import Path

import pytest
import yaml

from sme_sim.data.logistic_calibration import CalibrationModelConfig


def valid_model_config() -> dict:
    return {
        "primary_model": "M1",
        "models": {
            "M0": {"features": []},
            "M1": {"features": [
                "category_log_relative_price",
                "signed_delivery_difference_days",
            ]},
            "M2": {"features": [
                "category_log_relative_price",
                "signed_delivery_difference_days",
                "history_state_returning",
            ]},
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


def test_model_config_accepts_only_frozen_hierarchy():
    config = CalibrationModelConfig.from_mapping(valid_model_config())
    assert config.primary_model == "M1"
    assert config.models["M0"].features == ()
    assert config.models["M1"].features == (
        "category_log_relative_price", "signed_delivery_difference_days"
    )
    assert config.models["M2"].features[-1] == "history_state_returning"


@pytest.mark.parametrize(
    ("field", "value"),
    [("class_rebalancing", "balanced"), ("random_split", True),
     ("standardization", "zscore"), ("full_data_refit", True)],
)
def test_model_config_rejects_prohibited_strategy(field, value):
    values = valid_model_config()
    values[field] = value
    with pytest.raises(ValueError, match=field):
        CalibrationModelConfig.from_mapping(values)


def test_dependencies_are_declared_consistently():
    root = Path(__file__).parents[1]
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    requirements = (root / "requirements.txt").read_text(encoding="utf-8")
    for dependency in ("statsmodels", "scikit-learn"):
        assert dependency in pyproject
        assert dependency in requirements
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run: `python -m pytest tests/test_logistic_calibration.py -v`

Expected: collection fails because `sme_sim.data.logistic_calibration` does not exist.

- [ ] **Step 3: Declare dependencies and add exact YAML configuration**

Add `"statsmodels"` and `"scikit-learn"` to `[project].dependencies` in `pyproject.toml`, and add the same names to `requirements.txt`.

Create `configs/calibration_model.yaml`:

```yaml
primary_model: M1
models:
  M0:
    features: []
  M1:
    features:
      - category_log_relative_price
      - signed_delivery_difference_days
  M2:
    features:
      - category_log_relative_price
      - signed_delivery_difference_days
      - history_state_returning
outcome: repeat_within_180d
training_split: train
evaluation_split: holdout
cluster_variable: customer_unique_id
estimator: ordinary_mle_logit
class_rebalancing: none
standardization: none
random_split: false
threshold_tuning: none
interactions: none
full_data_refit: false
```

- [ ] **Step 4: Implement strict configuration types and validation**

In `logistic_calibration.py`, define frozen dataclasses and reject missing/extra keys and any value differing from the YAML above. Use these exact constants:

```python
MODEL_FEATURES = {
    "M0": (),
    "M1": ("category_log_relative_price", "signed_delivery_difference_days"),
    "M2": (
        "category_log_relative_price",
        "signed_delivery_difference_days",
        "history_state_returning",
    ),
}

@dataclass(frozen=True)
class ModelDefinition:
    features: tuple[str, ...]

@dataclass(frozen=True)
class CalibrationModelConfig:
    primary_model: str
    models: dict[str, ModelDefinition]
    outcome: str
    training_split: str
    evaluation_split: str
    cluster_variable: str
    estimator: str
    class_rebalancing: str
    standardization: str
    random_split: bool
    threshold_tuning: str
    interactions: str
    full_data_refit: bool

```

Add `from_mapping(cls, values: Mapping[str, Any]) -> CalibrationModelConfig` and `from_yaml(cls, path: str | Path) -> CalibrationModelConfig`. `from_mapping` must compare `set(values)` with the exact dataclass field names, build the three `ModelDefinition` objects, compare their feature tuples with `MODEL_FEATURES`, and accumulate every mismatched frozen value into one `ValueError`. `from_yaml` passes `load_yaml_config(path)` directly to `from_mapping`. Do not coerce truthy strings to booleans.

- [ ] **Step 5: Install the declared dependencies and run Task 1 tests GREEN**

Run: `python -m pip install -e ".[dev]"`

Run: `python -m pytest tests/test_logistic_calibration.py -v`

Expected: Task 1 tests pass.

- [ ] **Step 6: Commit Task 1**

```powershell
git add pyproject.toml requirements.txt configs/calibration_model.yaml src/sme_sim/data/logistic_calibration.py tests/test_logistic_calibration.py
git commit -m "build: add phase 3b model configuration"
```

### Task 2: Enforce population boundaries and exact design matrices

**Files:**
- Modify: `src/sme_sim/data/logistic_calibration.py`
- Modify: `tests/test_logistic_calibration.py`

**Interfaces:**
- Produces: `PopulationExpectations`, `CalibrationPopulations`, `select_calibration_populations(frame, expectations)`, `build_design_matrix(frame, model_name, config)`.
- Consumes: `CalibrationModelConfig`, `MODEL_FEATURES` from Task 1.

- [ ] **Step 1: Add deterministic synthetic fixture and failing population tests**

```python
import numpy as np
import pandas as pd


@pytest.fixture
def model_frame() -> pd.DataFrame:
    rng = np.random.default_rng(321)
    n = 240
    price = rng.normal(0, 0.7, n)
    delivery = rng.normal(-8, 5, n)
    returning = np.tile([0, 0, 0, 1], 60)
    probability = 1 / (1 + np.exp(-(-2.2 - .35 * price + .025 * delivery + .5 * returning)))
    outcome = rng.binomial(1, probability)
    split = np.array(["train"] * 160 + ["purged"] * 30 + ["holdout"] * 50)
    return pd.DataFrame({
        "customer_unique_id": [f"c{i // 2}" for i in range(n)],
        "category_log_relative_price": price,
        "signed_delivery_difference_days": delivery,
        "history_state_returning": returning,
        "repeat_within_180d": outcome,
        "temporal_split": split,
    })


def synthetic_expectations_for(frame: pd.DataFrame) -> PopulationExpectations:
    train = frame.loc[frame.temporal_split.eq("train")]
    holdout = frame.loc[frame.temporal_split.eq("holdout")]
    returning = train.loc[train.history_state_returning.eq(1)]
    return PopulationExpectations(
        train_rows=len(train),
        train_positives=int(train.repeat_within_180d.sum()),
        holdout_rows=len(holdout),
        holdout_positives=int(holdout.repeat_within_180d.sum()),
        returning_rows=len(returning),
        returning_positives=int(returning.repeat_within_180d.sum()),
    )


def test_population_filter_isolates_train_holdout_and_purged(model_frame):
    expected = PopulationExpectations(train_rows=160, train_positives=int(
        model_frame.iloc[:160].repeat_within_180d.sum()), holdout_rows=50,
        holdout_positives=int(model_frame.iloc[-50:].repeat_within_180d.sum()),
        returning_rows=int(model_frame.iloc[:160].history_state_returning.sum()),
        returning_positives=int(model_frame.iloc[:160].query(
            "history_state_returning == 1").repeat_within_180d.sum()))
    populations = select_calibration_populations(model_frame, expected)
    assert populations.train.temporal_split.eq("train").all()
    assert populations.holdout.temporal_split.eq("holdout").all()
    assert populations.purged.temporal_split.eq("purged").all()


def test_population_invariant_mismatch_reports_expected_and_actual(model_frame):
    expected = PopulationExpectations(13735, 271, 10377, 192, 171, 9)
    with pytest.raises(ValueError, match=r"train rows expected 13735, actual 160"):
        select_calibration_populations(model_frame, expected)
```

- [ ] **Step 2: Add failing exact matrix and split-rejection tests**

```python
@pytest.mark.parametrize(
    ("model", "columns"),
    [("M0", ["const"]),
     ("M1", ["const", "category_log_relative_price", "signed_delivery_difference_days"]),
     ("M2", ["const", "category_log_relative_price", "signed_delivery_difference_days", "history_state_returning"])],
)
def test_design_matrices_have_exact_columns(model_frame, model, columns):
    train = model_frame.query("temporal_split == 'train'")
    matrix = build_design_matrix(train, model, CalibrationModelConfig.from_mapping(valid_model_config()))
    assert list(matrix.columns) == columns
    assert matrix["const"].eq(1.0).all()


def test_design_matrix_rejects_non_train_rows_for_fitting(model_frame):
    mixed = model_frame.loc[model_frame.temporal_split.isin(["train", "holdout"])]
    with pytest.raises(ValueError, match="train rows only"):
        build_design_matrix(mixed, "M1", CalibrationModelConfig.from_mapping(valid_model_config()), for_fitting=True)
```

- [ ] **Step 3: Run Task 2 tests and verify RED**

Run: `python -m pytest tests/test_logistic_calibration.py -k "population or design_matrix" -v`

Expected: imports fail for the new interfaces.

- [ ] **Step 4: Implement strict population and matrix helpers**

Use frozen dataclasses:

```python
@dataclass(frozen=True)
class PopulationExpectations:
    train_rows: int
    train_positives: int
    holdout_rows: int
    holdout_positives: int
    returning_rows: int
    returning_positives: int

REAL_EXPECTATIONS = PopulationExpectations(13735, 271, 10377, 192, 171, 9)

@dataclass(frozen=True)
class CalibrationPopulations:
    train: pd.DataFrame
    purged: pd.DataFrame
    holdout: pd.DataFrame
    descriptive_counts: dict[str, dict[str, int | float]]
```

Validate required columns, exact split values, binary non-missing outcome, finite numeric predictors, and frozen counts. `build_design_matrix(frame, model_name, config, for_fitting=True)` rejects any non-train label; prediction mode accepts one explicitly requested split and verifies exact configured column order.

- [ ] **Step 5: Run Task 2 tests GREEN**

Run: `python -m pytest tests/test_logistic_calibration.py -k "population or design_matrix" -v`

Expected: all selected tests pass.

- [ ] **Step 6: Commit Task 2**

```powershell
git add src/sme_sim/data/logistic_calibration.py tests/test_logistic_calibration.py
git commit -m "feat: enforce phase 3b population boundaries"
```

### Task 3: Fit ordinary MLE and extract customer-clustered inference

**Files:**
- Modify: `src/sme_sim/data/logistic_calibration.py`
- Modify: `tests/test_logistic_calibration.py`

**Interfaces:**
- Produces: `FittedCalibrationModel`, `CoefficientResult`, `fit_model(train, model_name, config)`, `extract_clustered_coefficients(ordinary_result, groups)`, `coefficient_to_odds_ratio(beta)`, `price_scenario_odds_multiplier(beta, adjustment)`, `delivery_scenario_odds_multiplier(beta, days)`.
- Consumes: train-only design matrices from Task 2; statsmodels `Logit`.

- [ ] **Step 1: Add failing MLE, clustered inference, and transformation tests**

```python
def test_well_behaved_m1_fit_returns_clustered_inference(model_frame):
    train = model_frame.query("temporal_split == 'train'")
    fitted = fit_model(train, "M1", CalibrationModelConfig.from_mapping(valid_model_config()))
    assert fitted.model_name == "M1"
    assert fitted.n_observations == 160
    assert fitted.n_clusters == train.customer_unique_id.nunique()
    assert fitted.converged is True
    assert set(fitted.coefficients) == {"const", "category_log_relative_price", "signed_delivery_difference_days"}
    assert all(np.isfinite(item.clustered_se) for item in fitted.coefficients.values())


def test_odds_ratio_and_scenario_transformations():
    beta = -0.4
    assert coefficient_to_odds_ratio(beta) == pytest.approx(np.exp(beta))
    assert price_scenario_odds_multiplier(beta, .10) == pytest.approx(np.exp(beta * np.log(1.10)))
    assert price_scenario_odds_multiplier(beta, -.10) == pytest.approx(np.exp(beta * np.log(.90)))
    assert delivery_scenario_odds_multiplier(.02, 1) == pytest.approx(np.exp(.02))
    assert delivery_scenario_odds_multiplier(.02, 5) == pytest.approx(np.exp(.10))
```

- [ ] **Step 2: Add failing warning and sparse-support tests**

```python
def test_m2_always_surfaces_sparse_returning_event_support(model_frame):
    train = model_frame.query("temporal_split == 'train'").copy()
    train.loc[train.history_state_returning.eq(1), "repeat_within_180d"] = 0
    train.loc[train.index[3], "repeat_within_180d"] = 1
    fitted = fit_model(train, "M2", CalibrationModelConfig.from_mapping(valid_model_config()))
    assert any("returning positive" in warning.lower() for warning in fitted.warnings)


def test_separation_or_nonconvergence_is_surfaced_without_estimator_switch():
    frame = pd.DataFrame({
        "customer_unique_id": [f"s{i}" for i in range(20)],
        "category_log_relative_price": [-2.0] * 10 + [2.0] * 10,
        "signed_delivery_difference_days": [float((i % 5) - 2) for i in range(20)],
        "history_state_returning": [0] * 20,
        "repeat_within_180d": [0] * 10 + [1] * 10,
        "temporal_split": ["train"] * 20,
    })
    try:
        fitted = fit_model(frame, "M1", CalibrationModelConfig.from_mapping(valid_model_config()))
    except ModelFitError as error:
        assert error.estimator == "ordinary_mle_logit"
        assert error.diagnostics
    else:
        assert fitted.estimator == "ordinary_mle_logit"
        assert fitted.warnings
        assert fitted.used_fallback_estimator is False


def test_singular_design_fails_with_model_fit_error_and_diagnostics():
    frame = pd.DataFrame({
        "customer_unique_id": [f"g{i}" for i in range(20)],
        "category_log_relative_price": [float(i - 10) for i in range(20)],
        "signed_delivery_difference_days": [0.0] * 20,
        "history_state_returning": [0] * 20,
        "repeat_within_180d": [i % 2 for i in range(20)],
        "temporal_split": ["train"] * 20,
    })
    with pytest.raises(ModelFitError) as captured:
        fit_model(frame, "M1", CalibrationModelConfig.from_mapping(valid_model_config()))
    assert captured.value.estimator == "ordinary_mle_logit"
    assert captured.value.diagnostics
    assert any(
        marker in " ".join(captured.value.diagnostics).lower()
        for marker in ("singular", "rank", "zero variance", "hessian")
    )
```

- [ ] **Step 3: Run Task 3 tests and verify RED**

Run: `python -m pytest tests/test_logistic_calibration.py -k "fit or odds or scenario or separation or sparse" -v`

Expected: imports fail for fitting and interpretation helpers.

- [ ] **Step 4: Implement fit and warning capture**

Fit `statsmodels.api.Logit(y, X).fit(disp=False)` inside `warnings.catch_warnings(record=True)`. Derive robust inference without refitting coefficients by requesting cluster covariance from the fitted result using `cov_type="cluster"` and `cov_kwds={"groups": train[cluster_variable]}` through the supported statsmodels result API. Assert clustered coefficient values equal ordinary-MLE coefficient values.

Define:

```python
@dataclass(frozen=True)
class CoefficientResult:
    term: str
    coefficient: float
    clustered_se: float | None
    z: float | None
    p_value: float | None
    ci_lower: float | None
    ci_upper: float | None
    odds_ratio: float
    odds_ratio_ci_lower: float | None
    odds_ratio_ci_upper: float | None

@dataclass
class FittedCalibrationModel:
    model_name: str
    feature_names: tuple[str, ...]
    result: Any
    coefficients: dict[str, CoefficientResult]
    n_observations: int
    positives: int
    n_clusters: int
    converged: bool
    iterations: int | None
    log_likelihood: float | None
    aic: float | None
    bic: float | None
    warnings: list[str]
    estimator: str = "ordinary_mle_logit"
    used_fallback_estimator: bool = False
```

On separation/singularity that prevents a usable fit, return or raise a dedicated `ModelFitError` containing captured warnings; never invoke another estimator. Non-finite coefficient or SE checks append explicit warnings.

- [ ] **Step 5: Run Task 3 tests GREEN**

Run: `python -m pytest tests/test_logistic_calibration.py -k "fit or odds or scenario or separation or sparse" -v`

Expected: selected tests pass with surfaced warnings.

- [ ] **Step 6: Commit Task 3**

```powershell
git add src/sme_sim/data/logistic_calibration.py tests/test_logistic_calibration.py
git commit -m "feat: fit clustered phase 3b logistic models"
```

### Task 4: Generate probabilities and evaluate train/holdout metrics

**Files:**
- Modify: `src/sme_sim/data/logistic_calibration.py`
- Modify: `tests/test_logistic_calibration.py`

**Interfaces:**
- Produces: `PredictionDiagnostics`, `MetricResult`, `predict_probabilities(fitted, frame, split, config)`, `brier_score`, `safe_log_loss`, `evaluate_probabilities`.
- Consumes: train-fitted models from Task 3 and exact prediction matrices from Task 2.

- [ ] **Step 1: Add failing metric unit tests**

```python
def test_probability_metrics_match_known_values():
    y = pd.Series([0, 0, 1, 1])
    p = pd.Series([.1, .4, .35, .8])
    result = evaluate_probabilities(y, p, epsilon=1e-15)
    assert result.brier_score == pytest.approx(np.mean((y - p) ** 2))
    assert result.log_loss == pytest.approx(-np.mean(y*np.log(p) + (1-y)*np.log(1-p)))
    assert result.roc_auc == pytest.approx(.75)
    assert result.average_precision == pytest.approx(5/6)
    assert result.metric_labels["average_precision"] == "Average Precision (AP)"
    assert "PR-AUC" not in result.metric_labels.values()


def test_single_class_ranking_metrics_are_undefined_with_warning():
    result = evaluate_probabilities(pd.Series([0, 0]), pd.Series([.1, .2]))
    assert result.roc_auc is None
    assert result.average_precision is None
    assert result.warnings
```

- [ ] **Step 2: Add failing prediction-boundary tests**

```python
def test_train_fitted_model_predicts_train_and_holdout_only(model_frame):
    config = CalibrationModelConfig.from_mapping(valid_model_config())
    train = model_frame.query("temporal_split == 'train'")
    holdout = model_frame.query("temporal_split == 'holdout'")
    fitted = fit_model(train, "M1", config)
    predictions = predict_probabilities(fitted, holdout, "holdout", config)
    assert len(predictions.values) == len(holdout)
    assert np.isfinite(predictions.values).all()
    assert predictions.values.between(0, 1).all()
    assert predictions.fit_rows_used == 160


def test_prediction_rejects_purged_as_primary_evaluation(model_frame):
    config = CalibrationModelConfig.from_mapping(valid_model_config())
    fitted = fit_model(model_frame.query("temporal_split == 'train'"), "M1", config)
    with pytest.raises(ValueError, match="purged rows are descriptive only"):
        predict_probabilities(fitted, model_frame.query("temporal_split == 'purged'"), "purged", config)
```

- [ ] **Step 3: Run Task 4 tests and verify RED**

Run: `python -m pytest tests/test_logistic_calibration.py -k "metric or probability or predict" -v`

Expected: imports fail for evaluation helpers.

- [ ] **Step 4: Implement evaluation with strict sklearn ownership**

Import only:

```python
from sklearn.metrics import average_precision_score, roc_auc_score
```

Compute Brier and clipped log loss with NumPy. Store `epsilon`, boundary counts, prediction min/max, and warnings. Define `MetricResult` with `average_precision`—not `pr_auc`—and serialize the CSV column as `average_precision`. Verify source text and tests contain no numerical field named `pr_auc`.

- [ ] **Step 5: Run Task 4 tests GREEN**

Run: `python -m pytest tests/test_logistic_calibration.py -k "metric or probability or predict" -v`

Expected: selected tests pass.

- [ ] **Step 6: Commit Task 4**

```powershell
git add src/sme_sim/data/logistic_calibration.py tests/test_logistic_calibration.py
git commit -m "feat: evaluate phase 3b probability predictions"
```

### Task 5: Add calibration tables and separate calibration regressions

**Files:**
- Modify: `src/sme_sim/data/logistic_calibration.py`
- Modify: `tests/test_logistic_calibration.py`

**Interfaces:**
- Produces: `build_calibration_table`, `fit_calibration_in_the_large`, `fit_calibration_slope`, `CalibrationRegressionResult`.
- Consumes: unchanged holdout probabilities from Task 4; statsmodels GLM/Logit for diagnostics only.

- [ ] **Step 1: Add failing tied-bin tests**

```python
def test_calibration_table_reports_requested_and_actual_tied_bins():
    y = pd.Series([0, 1, 0, 1, 0, 0])
    p = pd.Series([.1, .1, .1, .2, .2, .2])
    table = build_calibration_table(y, p, requested_groups=10)
    assert table.requested_groups == 10
    assert table.actual_groups == 2
    assert table.ties_reduced_groups is True
    assert table.rows[0]["row_count"] == 3
    assert sum(row["observed_positive_count"] for row in table.rows) == 2
```

- [ ] **Step 2: Add failing distinction tests for all three calibration quantities**

```python
def test_calibration_quantities_are_distinct_diagnostics():
    y = pd.Series(([0] * 90) + ([1] * 10))
    p = pd.Series(np.linspace(.02, .25, 100))
    prevalence_difference = float(p.mean() - y.mean())
    citl = fit_calibration_in_the_large(y, p, epsilon=1e-12)
    slope = fit_calibration_slope(y, p, epsilon=1e-12)
    assert prevalence_difference == pytest.approx(p.mean() - .10)
    assert citl.kind == "offset_calibration_in_the_large"
    assert citl.slope_fixed_at == 1.0
    assert slope.kind == "joint_intercept_slope"
    assert slope.slope is not None
    assert citl.did_recalibrate_predictions is False
    assert slope.did_recalibrate_predictions is False


def test_calibration_regressions_fail_gracefully_for_single_class():
    y = pd.Series([0, 0, 0])
    p = pd.Series([.01, .02, .03])
    for result in (fit_calibration_in_the_large(y, p), fit_calibration_slope(y, p)):
        assert result.succeeded is False
        assert result.warnings
```

- [ ] **Step 3: Run Task 5 tests and verify RED**

Run: `python -m pytest tests/test_logistic_calibration.py -k "calibration" -v`

Expected: imports fail for calibration helpers.

- [ ] **Step 4: Implement calibration diagnostics without changing predictions**

For calibration-in-the-large, fit a binomial GLM with an intercept-only exogenous matrix and `offset=clipped_logit_prediction`; the offset coefficient is fixed at 1 by statsmodels. For slope, fit ordinary diagnostic Logit/GLM with columns `const` and `clipped_logit_prediction`. Capture warnings independently for both fits.

```python
@dataclass(frozen=True)
class CalibrationRegressionResult:
    kind: str
    succeeded: bool
    intercept: float | None
    intercept_se: float | None
    intercept_ci_lower: float | None
    intercept_ci_upper: float | None
    slope: float | None
    slope_se: float | None
    slope_ci_lower: float | None
    slope_ci_upper: float | None
    slope_fixed_at: float | None
    clipping_epsilon: float
    did_recalibrate_predictions: bool
    warnings: tuple[str, ...]
```

Ensure the input probability Series is byte-for-byte/equality unchanged after both helpers.

- [ ] **Step 5: Run Task 5 tests GREEN**

Run: `python -m pytest tests/test_logistic_calibration.py -k "calibration" -v`

Expected: selected tests pass.

- [ ] **Step 6: Commit Task 5**

```powershell
git add src/sme_sim/data/logistic_calibration.py tests/test_logistic_calibration.py
git commit -m "feat: add phase 3b calibration diagnostics"
```

### Task 6: Orchestrate models, write artifacts, and protect Phase 3A inputs

**Files:**
- Modify: `src/sme_sim/data/logistic_calibration.py`
- Modify: `tests/test_logistic_calibration.py`

**Interfaces:**
- Produces: `LogisticCalibrationResult`, `analyze_logistic_calibration`, `render_logistic_calibration_report`, `write_phase3b_artifacts`, `hash_protected_inputs`, `validate_output_paths`, `run_logistic_calibration`, CLI `main()`.
- Consumes: Tasks 1–5 interfaces; `hashlib.sha256`; Phase 3A CSV/config paths.

- [ ] **Step 1: Add failing orchestration tests**

```python
def test_analysis_fits_exact_hierarchy_without_automatic_winner(model_frame):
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
    assert set(result.metrics) == {("M0", "train"), ("M0", "holdout"),
                                   ("M1", "train"), ("M1", "holdout"),
                                   ("M2", "train"), ("M2", "holdout")}
```

- [ ] **Step 2: Add failing artifact and integrity tests**

```python
def test_runner_hash_verifies_protected_inputs_and_writes_outputs(tmp_path, model_frame):
    source = tmp_path / "olist_calibration_dataset.csv"
    design = tmp_path / "calibration_design.yaml"
    config = tmp_path / "calibration_model.yaml"
    model_frame.to_csv(source, index=False)
    design.write_text("protected: true\n", encoding="utf-8")
    config.write_text(valid_model_config_yaml(), encoding="utf-8")
    before = (sha256(source.read_bytes()).hexdigest(), sha256(design.read_bytes()).hexdigest())
    result = run_logistic_calibration(
        source, design, config, tmp_path / "calibration", tmp_path / "report.md",
        expectations=synthetic_expectations_for(model_frame),
    )
    after = (sha256(source.read_bytes()).hexdigest(), sha256(design.read_bytes()).hexdigest())
    assert before == after
    assert result.input_integrity == {
        "calibration_dataset_unchanged": True,
        "calibration_design_unchanged": True,
    }
    assert (tmp_path / "calibration" / "phase3b_coefficients.csv").exists()
    assert (tmp_path / "calibration" / "phase3b_metrics.csv").exists()
    assert (tmp_path / "calibration" / "phase3b_holdout_calibration.csv").exists()


def test_writer_rejects_output_aliasing_protected_input(tmp_path, model_frame):
    source = tmp_path / "source.csv"
    source.write_text("protected", encoding="utf-8")
    with pytest.raises(ValueError, match="protected Phase 3A input"):
        validate_output_paths([source], protected_paths=[source])
```

- [ ] **Step 3: Add failing report-content and CSV-schema tests**

```python
def test_report_contains_mandatory_methodological_statements(model_frame):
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
        "No final full-data simulator coefficient refit is performed in Phase 3B.",
    )
    for sentence in required:
        assert sentence in report
    assert "Average Precision (AP)" in report
    assert "PR-AUC" not in report
    assert "offset" in report.lower()
    assert "nine returning-state positive outcomes" in report
```

- [ ] **Step 4: Run Task 6 tests and verify RED**

Run: `python -m pytest tests/test_logistic_calibration.py -k "analysis or runner or writer or report or artifact" -v`

Expected: imports fail for orchestration/writer interfaces.

- [ ] **Step 5: Implement structured orchestration and writers**

Define `LogisticCalibrationResult` with population summaries, model summaries, coefficient rows, metrics keyed by model/split, M1 scenario interpretations, M1/M2 holdout calibration tables, both calibration-regression results per model, warnings, and integrity flags.

The runner sequence is exact:

```python
before = hash_protected_inputs(source_path, calibration_design_path)
validate_output_paths(output_paths, protected_paths=(source_path, calibration_design_path))
try:
    frame = pd.read_csv(source_path)
    config = CalibrationModelConfig.from_yaml(model_config_path)
    result = analyze_logistic_calibration(frame, config, expectations)
    write_phase3b_artifacts(result, output_directory, report_path)
finally:
    after = hash_protected_inputs(source_path, calibration_design_path)
    if before != after:
        raise RuntimeError("Protected Phase 3A artifact changed during Phase 3B")
result = replace(result, input_integrity={
    "calibration_dataset_unchanged": before["calibration_dataset"] == after["calibration_dataset"],
    "calibration_design_unchanged": before["calibration_design"] == after["calibration_design"],
})
report_path.write_text(render_logistic_calibration_report(result), encoding="utf-8")
return result
```

The first report write proves artifact generation; the second adds the verified integrity flags after the protected hashes are compared. CSV schemas must match the approved names and use `average_precision`, never `pr_auc`.

- [ ] **Step 6: Run Task 6 tests GREEN**

Run: `python -m pytest tests/test_logistic_calibration.py -k "analysis or runner or writer or report or artifact" -v`

Expected: selected tests pass and protected fixtures are unchanged.

- [ ] **Step 7: Run the entire new test module**

Run: `python -m pytest tests/test_logistic_calibration.py -v`

Expected: all Phase 3B synthetic tests pass.

- [ ] **Step 8: Commit Task 6**

```powershell
git add src/sme_sim/data/logistic_calibration.py tests/test_logistic_calibration.py
git commit -m "feat: generate phase 3b calibration audit artifacts"
```

### Task 7: Update documentation and run full synthetic regression verification

**Files:**
- Modify: `README.md`
- Modify: `docs/assumptions.md`
- Test: `tests/test_logistic_calibration.py`

**Interfaces:**
- Consumes: verified Phase 3B behavior and report language from Task 6.
- Produces: user-facing status and reproducible command documentation.

- [ ] **Step 1: Add failing documentation assertions**

```python
def test_phase3b_documentation_preserves_model_hierarchy_and_boundaries():
    root = Path(__file__).parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    assumptions = (root / "docs" / "assumptions.md").read_text(encoding="utf-8")
    assert "Phase 3B" in readme
    assert "M1" in readme and "primary" in readme
    assert "M2" in readme and "extended" in readme
    assert "full-data refit has not been performed" in readme
    assert "customer-clustered" in assumptions
    assert "nine returning" in assumptions
    assert "no class rebalancing" in assumptions.lower()
```

- [ ] **Step 2: Run the documentation test and verify RED**

Run: `python -m pytest tests/test_logistic_calibration.py -k documentation -v`

Expected: assertions fail because the project still reports Phase 3A status.

- [ ] **Step 3: Update README and assumptions**

Add the command:

```powershell
python -m sme_sim.data.logistic_calibration
```

State that M1 is primary, M2 is extended/sensitivity, the holdout is frozen and chronological, parameters are associative proxies, no class balancing/random split is used, and no full-data refit has occurred. In assumptions, record ordinary MLE, customer-clustered inference, natural predictor scales, AP terminology, separate diagnostic calibration quantities, and the nine-event M2 caveat.

- [ ] **Step 4: Run documentation and complete test suites GREEN**

Run: `python -m pytest tests/test_logistic_calibration.py -v`

Run: `python -m pytest -v`

Expected: all new tests and all previous 225 tests pass.

- [ ] **Step 5: Commit Task 7**

```powershell
git add README.md docs/assumptions.md tests/test_logistic_calibration.py
git commit -m "docs: document phase 3b proxy calibration"
```

### Task 8: Execute and verify the real frozen Phase 3B run

**Files:**
- Generate, Git-ignored: `outputs/calibration/phase3b_coefficients.csv`
- Generate, Git-ignored: `outputs/calibration/phase3b_metrics.csv`
- Generate, Git-ignored: `outputs/calibration/phase3b_holdout_calibration.csv`
- Generate, Git-ignored: `outputs/reports/olist_phase3b_logistic_calibration.md`

**Interfaces:**
- Consumes: all verified Phase 3B code/configuration and frozen Phase 3A artifacts.
- Produces: real-data coefficient, metric, calibration-table, and report evidence only; no serialized simulator model.

- [ ] **Step 1: Record protected input hashes independently**

Run:

```powershell
Get-FileHash data/processed/olist_calibration_dataset.csv -Algorithm SHA256
Get-FileHash configs/calibration_design.yaml -Algorithm SHA256
```

Save the displayed hashes in the execution log for comparison.

- [ ] **Step 2: Execute the Phase 3B CLI with the project interpreter**

Run: `.\.venv\Scripts\python.exe -m sme_sim.data.logistic_calibration`

If the sandbox cannot launch that interpreter, use the compatible bundled Python, report its exact version, and do not characterize the project `.venv` as broken.

Expected: invariants pass; M0/M1/M2 fit only train rows; ignored CSV/report artifacts are written; warnings are printed/reported without estimator switching.

- [ ] **Step 3: Recompute and compare protected hashes**

Run the same two `Get-FileHash` commands. Expected: both hashes exactly match Step 1 and the report records both integrity flags as true.

- [ ] **Step 4: Inspect generated schemas and mandatory report content**

Run:

```powershell
python -c "import pandas as pd; c=pd.read_csv('outputs/calibration/phase3b_coefficients.csv'); m=pd.read_csv('outputs/calibration/phase3b_metrics.csv'); h=pd.read_csv('outputs/calibration/phase3b_holdout_calibration.csv'); print(c.columns.tolist()); print(m.columns.tolist()); print(h.columns.tolist()); print(m[['model','split','n','positives','average_precision']].to_string(index=False))"
```

Confirm coefficient terms exactly match each configured model; metric rows exist only for train/holdout; calibration-bin rows exist only for M1/M2 holdout; AP is named correctly; no prediction, coefficient, or model-selection field was added to the Phase 3A CSV.

- [ ] **Step 5: Run final verification after the real-data run**

Run: `python -m pytest -v`

Run: `git status --short`

Expected: full suite passes; generated Phase 3B artifacts do not appear in Git status; protected Phase 3A files have no new modifications.

- [ ] **Step 6: Prepare the completion report without starting Phase 3C**

Report exact test counts, runtime, invariant counts, coefficients/clustered inference, M1 scenario odds multipliers, train/holdout metrics using **Average Precision (AP)** terminology, separate calibration difference/CITL/slope diagnostics, all numerical warnings, output paths, protected hashes, and explicit confirmations of no balancing, holdout fitting, full-data refit, or Phase 3C behavior.
