# Phase 3C Robustness and Coefficient-Stability Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the approved one-at-a-time Phase 3C robustness analysis around frozen Phase 3B M1 without model selection, upstream mutation, a full-data refit, or simulator parameter creation.

**Architecture:** A focused `calibration_robustness.py` orchestrator validates an exact whitelist of specifications, constructs frozen or horizon-specific in-memory cohorts through tested Phase 2C/3A helpers, and delegates ordinary-MLE fitting, clustered inference, prediction metrics, and calibration diagnostics to Phase 3B primitives. It writes four dimension-specific comparison tables and one report while hash-protecting upstream and Phase 3B evidence.

**Tech Stack:** Python 3.12, pandas, NumPy, PyYAML, statsmodels, scikit-learn metrics only, pytest.

**Spec:** `docs/superpowers/specs/2026-09-23-phase3c-robustness-coefficient-stability-design.md`

## Global Constraints

- Read and obey repository-root `AGENTS.md`; do not modify it for Phase 3C methodology.
- M1 A0/B0/C180/T20 remains the anchor regardless of metrics, significance, or coefficient direction.
- No field or concept named `selected_*`, `winner`, `rank`, `score`, or `recommended_model` may be introduced.
- Sensitivities change exactly one dimension; do not generate a Cartesian product.
- The A0 category reference is built from the exact historical item stream before any horizon filter.
- Fit train rows only; evaluate holdout rows only; keep purged rows descriptive only.
- Use ordinary unpenalized statsmodels MLE and customer-clustered inference; no fallback estimator.
- Preserve natural feature scales; no class weighting, resampling, random split, threshold tuning, interactions, or recalibration.
- Report `average_precision_score` as **Average Precision (AP)** and persist it as `average_precision`.
- Use log-loss epsilon `1e-15` and calibration-logit epsilon `1e-12`.
- Anchor identities/counts, term/schema, and fit/convergence/warning semantics require exact equality; numerical values require `rtol=1e-9`, `atol=1e-12` with no adaptive relaxation.
- Hash-protect Phase 3A inputs, horizon inputs, raw category inputs, and Phase 3B generated evidence.
- Generated Phase 3C CSV/report artifacts remain Git-ignored.
- No full-data refit, simulator coefficient selection, Phase 4 work, or mutation of earlier artifacts.

## Review Focus

- A 90-day native cohort must include eligible 90-day-observable rows even when they are not 180-day observable; Task 2 adds a fixture that proves this.
- Category-reference values must remain identical when the selected horizon changes; Task 2 compares A0 values before and after separate horizon filters.
- Timestamp ties at every diagnostic cutoff must remain together in holdout; Task 3 exercises duplicated cutoff timestamps at all four fractions.
- Warning equality must be semantic and deterministic even if warning emission order differs; Task 5 tests normalized warning signatures and rejects changed content.
- A partially failed pre-specified fit must remain a failed row without aborting unrelated fits or invoking a fallback; Task 4 tests a singular design alongside a successful independent specification.

---

## File structure

- Create `configs/robustness_design.yaml`: exact Phase 3C whitelist, invariants, clipping constants, and protected paths.
- Create `src/sme_sim/data/calibration_robustness.py`: configuration, cohort construction, fitting orchestration, stability tables, report, integrity runner, and CLI.
- Create `tests/test_calibration_robustness.py`: deterministic synthetic Phase 3C tests.
- Modify `README.md`: verified Phase 3C status and execution command after real-run verification.
- Modify `docs/assumptions.md`: cohort semantics, estimator/failure policy, clipping constants, and evidence boundary.
- Modify `docs/data_dictionary.md`: generated comparison-table columns and sign conventions only.
- Generate, do not commit: four `outputs/calibration/phase3c_*_robustness.csv` files and `outputs/reports/olist_phase3c_robustness_analysis.md`.

### Task 1: Freeze configuration and exact one-at-a-time registry

**Files:**
- Create: `configs/robustness_design.yaml`
- Create: `src/sme_sim/data/calibration_robustness.py`
- Create: `tests/test_calibration_robustness.py`

**Interfaces:**
- Consumes: `load_yaml_config(path)` from `sme_sim.config`.
- Produces: `SensitivitySpecification`, `RobustnessDesign`, `load_robustness_design(path)`, `build_specification_registry(design)`, and `validate_one_at_a_time(spec, anchor)`.

- [ ] **Step 1: Add failing configuration and registry tests**

Create `tests/test_calibration_robustness.py` with a `design_mapping()` fixture containing the exact A0/A1/A2, B0/B1/B2, C90/C180/C270, and T10/T15/T20/T25 values. Add tests equivalent to:

```python
def test_registry_is_exact_and_one_at_a_time():
    design = RobustnessDesign.from_mapping(design_mapping())
    registry = build_specification_registry(design)
    assert [spec.specification_id for spec in registry["price"]] == ["A0", "A1", "A2"]
    assert [spec.specification_id for spec in registry["delivery"]] == ["B0", "B1", "B2"]
    assert [(s.specification_id, s.cohort_type) for s in registry["horizon"]] == [
        ("C90", "native"), ("C180", "native"), ("C270", "native"),
        ("C90", "common_270_observable"),
        ("C180", "common_270_observable"),
        ("C270", "common_270_observable"),
    ]
    assert [spec.holdout_fraction for spec in registry["temporal"]] == [0.10, 0.15, 0.20, 0.25]
    assert all(validate_one_at_a_time(spec, design.anchor) for values in registry.values() for spec in values)

def test_registry_rejects_two_changed_dimensions():
    design = RobustnessDesign.from_mapping(design_mapping())
    invalid = replace(
        design.anchor,
        specification_id="INVALID",
        price_feature="log_index_episode_item_price_total",
        delivery_feature="delivery_binary_late",
    )
    with pytest.raises(ValueError, match="exactly one robustness dimension"):
        validate_one_at_a_time(invalid, design.anchor)

@pytest.mark.parametrize("forbidden", ["selected_model", "winner", "rank", "score", "recommended_model"])
def test_configuration_and_schema_names_exclude_selection_concepts(forbidden):
    assert forbidden not in APPROVED_OUTPUT_COLUMNS
    assert forbidden not in RobustnessDesign.__dataclass_fields__
```

- [ ] **Step 2: Run Task 1 tests and confirm RED**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_calibration_robustness.py -v
```

Expected: collection/import failure because `sme_sim.data.calibration_robustness` does not exist.

- [ ] **Step 3: Add the exact version-controlled YAML**

Create `configs/robustness_design.yaml` with this structure and exact values:

```yaml
anchor:
  specification_id: M1_A0_B0_C180_T20
  price_feature: category_log_relative_price
  delivery_feature: signed_delivery_difference_days
  outcome: repeat_within_180d
  outcome_horizon_days: 180
  holdout_fraction: 0.20

price_alternatives:
  A0: category_log_relative_price
  A1: log_index_episode_item_price_total
  A2: log_index_episode_total_paid_proxy

delivery_alternatives:
  B0: signed_delivery_difference_days
  B1: delivery_late_only_days
  B2: delivery_binary_late

outcome_horizons:
  C90: 90
  C180: 180
  C270: 270

horizon_cohorts:
  - native
  - common_270_observable

temporal_holdout_fractions:
  - 0.10
  - 0.15
  - 0.20
  - 0.25

cluster_variable: customer_unique_id
estimator: ordinary_mle_logit
class_rebalancing: none
standardization: none
random_split: false
threshold_tuning: none
interactions: none
full_data_refit: false
automatic_selection: false

numerics:
  log_loss_epsilon: 1.0e-15
  calibration_logit_epsilon: 1.0e-12
  anchor_rtol: 1.0e-9
  anchor_atol: 1.0e-12

protected_inputs:
  calibration_dataset: data/processed/olist_calibration_dataset.csv
  calibration_design: configs/calibration_design.yaml
  calibration_model: configs/calibration_model.yaml
  historical_feature_foundation: data/processed/olist_historical_feature_foundation.csv
  temporal_index: data/processed/olist_temporal_index.csv
  order_items: data/raw/olist_order_items_dataset.csv
  products: data/raw/olist_products_dataset.csv
  phase3b_coefficients: outputs/calibration/phase3b_coefficients.csv
  phase3b_metrics: outputs/calibration/phase3b_metrics.csv
  phase3b_holdout_calibration: outputs/calibration/phase3b_holdout_calibration.csv
  phase3b_report: outputs/reports/olist_phase3b_logistic_calibration.md
```

- [ ] **Step 4: Implement immutable configuration and registry types**

In `calibration_robustness.py`, add:

```python
@dataclass(frozen=True)
class SensitivitySpecification:
    dimension: str
    specification_id: str
    cohort_type: str
    price_feature: str
    delivery_feature: str
    outcome: str
    outcome_horizon_days: int
    holdout_fraction: float
    is_anchor: bool = False

@dataclass(frozen=True)
class RobustnessDesign:
    anchor: SensitivitySpecification
    price_alternatives: dict[str, str]
    delivery_alternatives: dict[str, str]
    outcome_horizons: dict[str, int]
    horizon_cohorts: tuple[str, ...]
    temporal_holdout_fractions: tuple[float, ...]
    cluster_variable: str
    estimator: str
    class_rebalancing: str
    standardization: str
    random_split: bool
    threshold_tuning: str
    interactions: str
    full_data_refit: bool
    automatic_selection: bool
    log_loss_epsilon: float
    calibration_logit_epsilon: float
    anchor_rtol: float
    anchor_atol: float
    protected_inputs: dict[str, str]
```

`from_mapping` must reject missing/unknown keys and enforce every Global Constraint value. `build_specification_registry` must enumerate exact lists, not use `itertools.product` or nested combination loops. `validate_one_at_a_time` compares `(price_feature, delivery_feature, outcome_horizon_days, holdout_fraction)` to the anchor and permits zero differences only for reference rows or exactly one difference for sensitivity rows.

- [ ] **Step 5: Run Task 1 tests and existing config tests**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_calibration_robustness.py tests/test_logistic_calibration.py::test_configuration_rejects_non_frozen_choices -v
```

Expected: PASS.

- [ ] **Step 6: Commit Task 1**

```powershell
git add configs/robustness_design.yaml src/sme_sim/data/calibration_robustness.py tests/test_calibration_robustness.py
git commit -m "feat: freeze phase 3c robustness registry"
```

### Task 2: Build leakage-safe horizon foundations and cohorts

**Files:**
- Modify: `src/sme_sim/data/calibration_robustness.py`
- Modify: `tests/test_calibration_robustness.py`

**Interfaces:**
- Consumes: `CalibrationDesign`, `build_production_category_features`, `build_calibration_candidates`, `derive_holdout_start`, `assign_temporal_split`, and `validate_temporal_split` from `calibration_dataset.py`.
- Produces: `RobustnessCohort`, `build_horizon_foundation(...)`, `build_native_horizon_cohort(...)`, `build_common_horizon_cohorts(...)`, and `verify_native_180_reproduction(...)`.

- [ ] **Step 1: Add failing historical-universe and cohort tests**

Add deterministic fixtures with rows that are 90-day observable but not 180-day observable, rows observable through 270 days, multiple item categories, same-timestamp items, and at least five strictly prior category observations. Add tests:

```python
def test_historical_category_reference_precedes_every_horizon_filter():
    foundation = build_horizon_foundation(features, category_items, calibration_design)
    native_90 = build_native_horizon_cohort(foundation, 90)
    native_270 = build_native_horizon_cohort(foundation, 270)
    shared = native_90.assigned.merge(
        native_270.assigned,
        on=["customer_unique_id", "episode_index"],
        suffixes=("_90", "_270"),
    )
    assert np.allclose(
        shared["category_log_relative_price_90"],
        shared["category_log_relative_price_270"],
        rtol=0,
        atol=0,
    )

def test_native_90_is_not_conditioned_on_180_day_observability():
    cohort = build_native_horizon_cohort(foundation, 90)
    assert "ninety_only" in set(cohort.assigned["customer_unique_id"])

def test_common_cohort_reuses_exact_rows_and_270_day_purge():
    cohorts = build_common_horizon_cohorts(foundation)
    identities = [
        set(zip(c.assigned.customer_unique_id, c.assigned.episode_index, c.assigned.temporal_split))
        for c in cohorts.values()
    ]
    assert identities[0] == identities[1] == identities[2]
    assert all(c.purge_horizon_days == 270 for c in cohorts.values())
```

Also test that category construction is called before horizon selection by monkeypatching `build_production_category_features` and asserting it receives the complete historical category-item frame.

- [ ] **Step 2: Run the focused cohort tests and confirm RED**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_calibration_robustness.py -k "horizon or common_cohort or category_reference" -v
```

Expected: FAIL because the horizon-foundation interfaces are absent.

- [ ] **Step 3: Implement the typed cohort structure**

Add:

```python
@dataclass(frozen=True)
class RobustnessCohort:
    specification_id: str
    cohort_type: str
    outcome: str
    outcome_horizon_days: int
    purge_horizon_days: int
    holdout_fraction: float
    holdout_start_timestamp: pd.Timestamp
    assigned: pd.DataFrame
    train: pd.DataFrame
    purged: pd.DataFrame
    holdout: pd.DataFrame
    safeguards: dict[str, bool]
```

`build_horizon_foundation` must call `build_production_category_features(category_items, minimum_prior=5)` once on the complete tested historical item stream, then call `build_calibration_candidates(historical_features, episode_features, minimum_prior=5)`. It must assert outcome columns equal the Phase 2A inputs before returning the in-memory frame.

- [ ] **Step 4: Implement native and common cohort construction**

`build_native_horizon_cohort` must:

```python
followup = f"full_followup_{horizon_days}d"
outcome = f"repeat_within_{horizon_days}d"
eligible = (
    foundation["primary_index_eligible"].eq(True)
    & foundation[followup].eq(True)
    & foundation[["category_log_relative_price", "signed_delivery_difference_days"]].notna().all(axis=1)
)
complete = foundation.loc[eligible].copy()
holdout_start = derive_holdout_start(complete["index_timestamp"], 0.20)
assigned = assign_temporal_split(complete, holdout_start, horizon_days)
```

The cutoff is derived without reading label values. Only after the cohort and split are fixed, assert the tested outcome is non-missing and binary, then use it for fitting/evaluation.

`build_common_horizon_cohorts` must build one complete 270-day-observable frame, derive one cutoff, assign once with a 270-day purge, then return three cohort views differing only in `outcome` metadata. Do not reassign rows per outcome.

- [ ] **Step 5: Implement native C180 production reproduction**

`verify_native_180_reproduction(native, production)` compares the sorted identity tuple `(customer_unique_id, episode_index, index_timestamp)` and `temporal_split` with exact equality. It also compares A0 and B0 values with `rtol=1e-9`, `atol=1e-12`. Any mismatch raises `AnchorReproductionError` and identifies the first differing key/field.

- [ ] **Step 6: Run cohort, Phase 2C, and Phase 3A regression tests**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_calibration_robustness.py tests/test_behavioural_feature_design.py tests/test_calibration_dataset.py -v
```

Expected: PASS.

- [ ] **Step 7: Commit Task 2**

```powershell
git add src/sme_sim/data/calibration_robustness.py tests/test_calibration_robustness.py
git commit -m "feat: construct phase 3c horizon cohorts"
```

### Task 3: Construct frozen-feature and diagnostic temporal cohorts

**Files:**
- Modify: `src/sme_sim/data/calibration_robustness.py`
- Modify: `tests/test_calibration_robustness.py`

**Interfaces:**
- Consumes: `SensitivitySpecification`, `RobustnessCohort`, and Phase 3A split helpers.
- Produces: `build_frozen_split_cohort(frame, spec)`, `build_temporal_cutoff_cohort(frame, spec)`, and `verify_t20_reproduction(diagnostic, production)`.

- [ ] **Step 1: Add failing tests for feature substitutions and timestamp cutoffs**

Add tests proving:

```python
def test_price_substitution_keeps_production_split_and_changes_only_price():
    cohort = build_frozen_split_cohort(calibration_frame, price_a1)
    assert cohort.assigned["temporal_split"].equals(calibration_frame["temporal_split"])
    assert cohort.outcome == "repeat_within_180d"
    assert price_a1.delivery_feature == "signed_delivery_difference_days"

def test_alternative_feature_missingness_drops_rows_without_imputation():
    calibration_frame.loc[3, "log_index_episode_item_price_total"] = np.nan
    cohort = build_frozen_split_cohort(calibration_frame, price_a1)
    assert 3 not in cohort.assigned.index

@pytest.mark.parametrize("fraction", [0.10, 0.15, 0.20, 0.25])
def test_temporal_cutoff_keeps_timestamp_ties_and_preserves_source(frame_with_ties, fraction):
    original = frame_with_ties.copy(deep=True)
    cohort = build_temporal_cutoff_cohort(frame_with_ties, temporal_spec(fraction))
    cutoff_rows = cohort.assigned.index_timestamp.eq(cohort.holdout_start_timestamp)
    assert cohort.assigned.loc[cutoff_rows, "temporal_split"].eq("holdout").all()
    pd.testing.assert_frame_equal(frame_with_ties, original)
```

Test all train rows satisfy `index_timestamp + 180 days <= holdout_start`, assignments are exhaustive/exclusive, and the outcome column does not influence cutoff derivation.

- [ ] **Step 2: Run Task 3 tests and confirm RED**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_calibration_robustness.py -k "substitution or cutoff or t20" -v
```

Expected: FAIL because the cohort functions do not exist.

- [ ] **Step 3: Implement frozen-split feature cohorts**

`build_frozen_split_cohort` copies the Phase 3A frame, requires finite values for the actual specification's price, delivery, and outcome, preserves existing `temporal_split`, and returns separate train/purged/holdout frames. It records exclusions by split, class, and feature but never imputes.

- [ ] **Step 4: Implement alternative temporal cohorts**

`build_temporal_cutoff_cohort` starts from the complete Phase 3A frame, derives the boundary with `derive_holdout_start`, assigns with `assign_temporal_split(..., outcome_horizon_days=180)`, validates with `validate_temporal_split`, and reports:

```python
support = {
    "train_returning_rows": len(train_returning),
    "train_returning_positives": int(train_returning[spec.outcome].sum()),
    "holdout_returning_rows": len(holdout_returning),
    "holdout_returning_positives": int(holdout_returning[spec.outcome].sum()),
}
```

`verify_t20_reproduction` requires exact identity and split equality against the production artifact.

- [ ] **Step 5: Run Task 3 and Phase 3A.1 regression tests**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_calibration_robustness.py tests/test_temporal_split_adequacy.py -v
```

Expected: PASS.

- [ ] **Step 6: Commit Task 3**

```powershell
git add src/sme_sim/data/calibration_robustness.py tests/test_calibration_robustness.py
git commit -m "feat: add phase 3c sensitivity cohorts"
```

### Task 4: Reuse ordinary MLE, clustered inference, and failure diagnostics

**Files:**
- Modify: `src/sme_sim/data/calibration_robustness.py`
- Modify: `tests/test_calibration_robustness.py`

**Interfaces:**
- Consumes: Phase 3B `CalibrationModelConfig`, `ModelDefinition`, `fit_model`, `predict_probabilities`, and `ModelFitError`.
- Produces: `SensitivityFitResult`, `make_phase3b_adapter(spec, design)`, and `fit_sensitivity_specification(cohort, spec, design)`.

- [ ] **Step 1: Add failing successful-fit and graceful-failure tests**

Use one well-behaved repeated-customer fixture and separate pathological fixtures:

```python
def test_sensitivity_fit_uses_ordinary_mle_and_clustered_inference():
    result = fit_sensitivity_specification(cohort, spec, design)
    assert result.fit_succeeded
    assert result.estimator == "ordinary_mle_logit"
    assert result.used_fallback_estimator is False
    assert result.coefficients[spec.price_feature].clustered_se is not None
    assert result.fit_row_ids == tuple(cohort.train.index)

def test_singular_fit_is_surfaced_without_fallback_and_other_fit_can_continue():
    failed = fit_sensitivity_specification(singular_cohort, spec, design)
    passed = fit_sensitivity_specification(well_behaved_cohort, other_spec, design)
    assert failed.fit_succeeded is False
    assert any("singular" in warning.lower() for warning in failed.warnings)
    assert failed.used_fallback_estimator is False
    assert passed.fit_succeeded is True
```

Add a varying, non-collinear separation fixture that accepts a warning-bearing MLE result or a documented failed result, never estimator substitution. Test that passing any holdout/purged row into fitting is rejected.

- [ ] **Step 2: Run fit tests and confirm RED**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_calibration_robustness.py -k "fit or singular or separation or clustered" -v
```

Expected: FAIL because the fitting adapter is absent.

- [ ] **Step 3: Implement the Phase 3B adapter without weakening its loader**

Create an in-memory `CalibrationModelConfig` directly:

```python
def make_phase3b_adapter(spec, design):
    return CalibrationModelConfig(
        primary_model=spec.specification_id,
        models={
            spec.specification_id: ModelDefinition(
                (spec.price_feature, spec.delivery_feature)
            )
        },
        outcome=spec.outcome,
        training_split="train",
        evaluation_split="holdout",
        cluster_variable=design.cluster_variable,
        estimator="ordinary_mle_logit",
        class_rebalancing="none",
        standardization="none",
        random_split=False,
        threshold_tuning="none",
        interactions="none",
        full_data_refit=False,
    )
```

Do not change `CalibrationModelConfig.from_mapping`; it must remain the strict Phase 3B M0/M1/M2 loader.

- [ ] **Step 4: Implement fit-result capture**

`SensitivityFitResult` stores the actual feature names, fit metadata, coefficient mapping, train index, warnings, and failure diagnostics. Catch only `ModelFitError` to create a failed row; re-raise methodology, data-integrity, and unexpected programming errors.

- [ ] **Step 5: Run Task 4 and Phase 3B model tests**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_calibration_robustness.py tests/test_logistic_calibration.py -v
```

Expected: PASS with no Phase 3B behavior change.

- [ ] **Step 6: Commit Task 4**

```powershell
git add src/sme_sim/data/calibration_robustness.py tests/test_calibration_robustness.py
git commit -m "feat: fit phase 3c sensitivity specifications"
```

### Task 5: Evaluate specifications and enforce frozen anchor reproduction

**Files:**
- Modify: `src/sme_sim/data/calibration_robustness.py`
- Modify: `tests/test_calibration_robustness.py`

**Interfaces:**
- Consumes: Phase 3B prediction, metric, and calibration helpers plus Task 4 fit results.
- Produces: `Phase3BAnchorSnapshot`, `evaluate_sensitivity_fit(...)`, `warning_signature(...)`, `verify_anchor_reproduction(...)`, `build_stability_row(...)`, and `analyze_robustness(...)`.

- [ ] **Step 1: Add failing metric/calibration and anchor tests**

Add tests:

```python
def test_metrics_keep_ap_and_calibration_quantities_distinct():
    evaluated = evaluate_sensitivity_fit(successful_fit, cohort, spec, design)
    assert evaluated.holdout_metrics.metric_labels["average_precision"] == "Average Precision (AP)"
    assert evaluated.holdout_metrics.clipping_epsilon == 1e-15
    assert evaluated.calibration_in_the_large.clipping_epsilon == 1e-12
    assert evaluated.calibration_in_the_large.slope_fixed_at == 1.0
    assert evaluated.calibration_slope.slope_fixed_at is None
    assert evaluated.calibration_in_the_large.did_recalibrate_predictions is False

def test_anchor_reproduction_uses_fixed_tolerances_and_exact_semantics():
    verify_anchor_reproduction(actual, expected, rtol=1e-9, atol=1e-12)
    changed = replace(actual, price_coefficient=actual.price_coefficient + 2e-9)
    with pytest.raises(AnchorReproductionError):
        verify_anchor_reproduction(changed, expected, rtol=1e-9, atol=1e-12)

def test_anchor_warning_semantics_are_order_independent_but_content_exact():
    assert warning_signature(["A: one", "B: two"]) == warning_signature(["B: two", "A: one"])
    assert warning_signature(["A: changed"]) != warning_signature(["A: one"])
```

Test exact row identity/count, coefficient term tuple, output schema tuple, fit success, convergence, normalized warning multiset, and calibration success state. Test that no function accepts a tolerance override different from the configured constants.

- [ ] **Step 2: Run Task 5 tests and confirm RED**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_calibration_robustness.py -k "metric or calibration or anchor or warning" -v
```

Expected: FAIL because evaluation and anchor checks are absent.

- [ ] **Step 3: Implement evaluation by direct Phase 3B reuse**

For successful fits, call `predict_probabilities` on train and holdout only, `evaluate_probabilities(..., epsilon=1e-15)`, `fit_calibration_in_the_large(..., epsilon=1e-12)`, and `fit_calibration_slope(..., epsilon=1e-12)`. Failed fits retain population metadata and undefined metrics/calibration with surfaced warnings.

- [ ] **Step 4: Implement exact anchor snapshot and comparison**

Build the canonical snapshot by calling the approved Phase 3B `analyze_logistic_calibration` on the protected Phase 3A dataset/config, then extract M1. Compare the Phase 3C anchor:

```python
np.testing.assert_allclose(actual_numeric, expected_numeric, rtol=1e-9, atol=1e-12)
assert actual.row_ids == expected.row_ids
assert actual.coefficient_terms == expected.coefficient_terms
assert actual.output_schema == expected.output_schema
assert actual.fit_succeeded == expected.fit_succeeded
assert actual.converged == expected.converged
assert warning_signature(actual.warnings) == warning_signature(expected.warnings)
```

Wrap any mismatch in `AnchorReproductionError`. Never retry with relaxed tolerances.

- [ ] **Step 5: Implement stability rows without selection fields**

`build_stability_row` returns the approved common schema with `is_anchor`, sign/zero/interval descriptors, population support, coefficients, holdout metrics, calibration diagnostics, and warnings. Define `APPROVED_OUTPUT_COLUMNS` as an exact tuple and assert none of the forbidden names/prefixes occur.

- [ ] **Step 6: Run Task 5 and Phase 3B metric/calibration tests**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_calibration_robustness.py tests/test_logistic_calibration.py -v
```

Expected: PASS.

- [ ] **Step 7: Commit Task 5**

```powershell
git add src/sme_sim/data/calibration_robustness.py tests/test_calibration_robustness.py
git commit -m "feat: evaluate phase 3c coefficient stability"
```

### Task 6: Add artifacts, report, protected-input runner, and CLI

**Files:**
- Modify: `src/sme_sim/data/calibration_robustness.py`
- Modify: `tests/test_calibration_robustness.py`

**Interfaces:**
- Consumes: `Phase3CRobustnessResult` and approved input paths.
- Produces: `render_phase3c_report(result)`, `write_phase3c_artifacts(...)`, `hash_protected_paths(paths)`, `validate_output_paths(...)`, `run_phase3c_robustness(...)`, and `main(argv=None)`.

- [ ] **Step 1: Add failing schema, report, and integrity tests**

Use temporary synthetic inputs and monkeypatched analysis to test:

```python
def test_writers_create_only_approved_phase3c_artifacts(tmp_path, result):
    write_phase3c_artifacts(result, tmp_path / "calibration", tmp_path / "report.md")
    assert sorted(p.name for p in (tmp_path / "calibration").iterdir()) == [
        "phase3c_delivery_robustness.csv",
        "phase3c_horizon_robustness.csv",
        "phase3c_price_robustness.csv",
        "phase3c_temporal_robustness.csv",
    ]
    for path in (tmp_path / "calibration").glob("*.csv"):
        assert tuple(pd.read_csv(path).columns) == APPROVED_OUTPUT_COLUMNS

def test_runner_hash_verifies_every_protected_input_before_and_after(tmp_path):
    result = run_phase3c_robustness(...)
    assert all(result.input_integrity.values())

def test_report_preserves_conflicting_results_without_recommendation(result):
    report = render_phase3c_report(result)
    assert "Average Precision (AP)" in report
    assert "No alternative is ranked or selected" in report
    assert not any(term in report.lower() for term in ["recommended_model", "winner"])
```

Test output-path alias rejection and deliberate protected-file mutation causing a hard failure. Test report sections for native/common cohorts, warnings, sparse M2 context, clipping constants, and deferred simulator decision.

- [ ] **Step 2: Run writer/runner tests and confirm RED**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_calibration_robustness.py -k "writer or report or hash or runner or output_path" -v
```

Expected: FAIL because writers and runner are absent.

- [ ] **Step 3: Implement four exact CSV writers**

Write one DataFrame per registry dimension using `APPROVED_OUTPUT_COLUMNS`, preserving failed rows. Do not write row-level cohorts, fitted model objects, recommendations, or final coefficient files.

- [ ] **Step 4: Implement the Markdown report**

Render all 16 approved report sections. Include exact methodological statements:

```text
M1 remains the frozen Phase 3B anchor; no alternative is ranked or selected.
Average Precision (AP) is reported from sklearn.metrics.average_precision_score and is not literal trapezoidal PR-AUC.
Calibration diagnostics do not alter or recalibrate predictions.
No final full-data refit or simulator coefficient selection is performed in Phase 3C.
The Brazilian Olist dataset does not establish Malaysian behavioural coefficients.
```

Report log-loss epsilon `1e-15`, calibration-logit epsilon `1e-12`, sign conventions, anchor tolerances, and every numerical warning/failure.

- [ ] **Step 5: Implement the protected runner and CLI**

Hash every protected path listed in the spec before loading. Validate output paths cannot alias a protected input. Run analysis and write outputs inside `try/finally`; hash again in `finally`; raise if any digest differs. The CLI defaults to repository paths and exits nonzero with a concrete error on integrity, anchor, cohort, or estimation hard-stop failures.

- [ ] **Step 6: Run Task 6 tests and Git-ignore checks**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_calibration_robustness.py -v
git check-ignore outputs/calibration/phase3c_price_robustness.csv outputs/reports/olist_phase3c_robustness_analysis.md
```

Expected: tests PASS; both generated paths are reported as ignored.

- [ ] **Step 7: Commit Task 6**

```powershell
git add src/sme_sim/data/calibration_robustness.py tests/test_calibration_robustness.py
git commit -m "feat: add phase 3c robustness artifacts"
```

### Task 7: Document Phase 3C and close the Phase 3B minor documentation item

**Files:**
- Modify: `README.md`
- Modify: `docs/assumptions.md`
- Modify: `docs/data_dictionary.md`
- Modify: `tests/test_calibration_robustness.py`

**Interfaces:**
- Consumes: verified module/config/output schemas from Tasks 1–6.
- Produces: user-facing status, run command, assumptions, generated-output dictionary, clipping constants, and sign conventions.

- [ ] **Step 1: Add failing documentation tests**

Add a test reading the three files and asserting:

```python
assert "Phase 3C" in readme
assert "one-at-a-time" in readme
assert "Average Precision (AP)" in assumptions
assert "1e-15" in assumptions
assert "1e-12" in assumptions
assert "phase3c_price_robustness.csv" in dictionary
assert "negative = early" in dictionary
assert "mean predicted probability minus observed positive rate" in dictionary
for forbidden in ("selected_model", "winner", "recommended_model"):
    assert forbidden not in readme + assumptions + dictionary
```

- [ ] **Step 2: Run documentation test and confirm RED**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_calibration_robustness.py -k documentation -v
```

Expected: FAIL because Phase 3C documentation is absent.

- [ ] **Step 3: Update README**

After implementation verification, state that Phase 3C performs pre-specified one-at-a-time robustness analysis, M1 remains the anchor, no alternative is selected, and no full-data refit/simulator parameter exists. Add:

```powershell
..\.venv\Scripts\python.exe -m sme_sim.data.calibration_robustness
```

- [ ] **Step 4: Update assumptions and data dictionary**

Document native versus common-cohort semantics, strictly-prior pre-filter category construction, ordinary MLE/no fallback, AP terminology, clipping epsilons, anchor tolerances, and proxy evidence limits. Add exact generated table columns and sign conventions without describing them as calibration-dataset production fields.

- [ ] **Step 5: Run documentation and focused Phase 3C tests**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_calibration_robustness.py -v
```

Expected: PASS.

- [ ] **Step 6: Commit Task 7**

```powershell
git add README.md docs/assumptions.md docs/data_dictionary.md tests/test_calibration_robustness.py
git commit -m "docs: document phase 3c robustness analysis"
```

### Task 8: Full verification, real-data execution, and independent final review

**Files:**
- Generate, Git-ignored: `outputs/calibration/phase3c_price_robustness.csv`
- Generate, Git-ignored: `outputs/calibration/phase3c_delivery_robustness.csv`
- Generate, Git-ignored: `outputs/calibration/phase3c_horizon_robustness.csv`
- Generate, Git-ignored: `outputs/calibration/phase3c_temporal_robustness.csv`
- Generate, Git-ignored: `outputs/reports/olist_phase3c_robustness_analysis.md`
- Modify only if a Critical/Important implementation defect is found: the owning source/test/documentation files, using a new RED→GREEN fix pass.

**Interfaces:**
- Consumes: all verified Phase 3C code/config/docs and protected upstream artifacts.
- Produces: verified generated evidence and a final review record; no additional production artifact.

- [ ] **Step 1: Capture fresh protected hashes and working-tree state**

Run PowerShell SHA-256 commands for every protected path from the specification and save the console output in the execution ledger. Run `git status --short` and identify the pre-existing user-owned `AGENTS.md` modification.

- [ ] **Step 2: Run the full test suite**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest -v
```

Expected: all existing and new tests PASS. If the sandbox cannot launch `.venv`, use the compatible bundled runtime with the established dependency path and record its exact Python version; do not claim `.venv` is broken.

- [ ] **Step 3: Execute the real Phase 3C CLI**

Run:

```powershell
..\.venv\Scripts\python.exe -m sme_sim.data.calibration_robustness
```

Expected: the anchor reproduces within fixed tolerances, all hard integrity checks pass, and exactly five Git-ignored Phase 3C outputs are written. Poor, unstable, conflicting, or failed sensitivity results are preserved rather than optimized away.

- [ ] **Step 4: Validate schemas and forbidden concepts**

Read all four CSVs with pandas; assert exact columns, expected row counts (3 price, 3 delivery, 6 horizon, 4 temporal), one anchor marker where applicable, and no forbidden field names. Confirm the report uses Average Precision (AP), distinguishes all three calibration quantities, lists all warnings, and makes no recommendation.

- [ ] **Step 5: Recompute and compare protected hashes**

Run the same SHA-256 commands. Require exact before/after equality. Confirm generated outputs do not appear in `git status --short` and no earlier artifact was modified.

- [ ] **Step 6: Perform independent whole-branch review**

Review implementation against repository `AGENTS.md`, the approved design specification, and this plan. Focus on leakage order, cohort identities, train/holdout/purged boundaries, one-at-a-time enforcement, ordinary MLE and clustering, fixed anchor tolerances, warning/failure handling, AP terminology, calibration distinctions, forbidden selection concepts, and protected hashes.

If review finds a Critical or Important defect, make one permitted focused fix using a new failing test, rerun focused and full suites, rerun the real analysis if results could change, and re-verify hashes. Record Minor findings without unnecessary code changes.

- [ ] **Step 7: Commit any review fix separately**

Only when a fix was required:

```powershell
git add -- src/sme_sim/data/calibration_robustness.py tests/test_calibration_robustness.py configs/robustness_design.yaml README.md docs/assumptions.md docs/data_dictionary.md
git commit -m "fix: harden phase 3c robustness analysis"
```

- [ ] **Step 8: Stop and report Phase 3C evidence**

Report exact test results, review severity, protected hashes, all table populations/event support, coefficient/CI/sign stability, holdout metrics, calibration diagnostics, numerical warnings, generated paths, and conflicting evidence. Confirm no automatic winner, full-data refit, simulator coefficient, class balancing, holdout fitting, or later-phase work occurred. Stop for researcher review.

---

## Plan self-review record

- Spec coverage: every scope, cohort, fitting, metric, calibration, integrity, artifact, testing, documentation, and deferral requirement maps to Tasks 1–8.
- Placeholder scan: no unresolved marker, unspecified error handling, or unnamed test instruction remains.
- Type consistency: `SensitivitySpecification`, `RobustnessDesign`, `RobustnessCohort`, and `SensitivityFitResult` are introduced before downstream use; all later function names match their producing task.
- Review-focus coverage: native 90-day inclusion and pre-filter A0 are tested in Task 2; cutoff ties in Task 3; warning semantics in Task 5; independent failed-fit continuation in Task 4.
- Phase boundary: the plan creates comparison evidence only and explicitly excludes full-data refitting and simulator parameter selection.

## Proposed execution approach

Use **Native execution** with `superpowers:executing-plans`. The eight tasks share a single sequential module and tightly coupled typed interfaces; one implementer minimizes interface drift and repeated context loading. Preserve a fresh independent whole-branch review after Task 8's real-data run. Do not pause between successful tasks unless a hard invariant, leakage issue, protected-artifact mutation, unusable estimation state, specification conflict, or destructive action requires researcher review.
