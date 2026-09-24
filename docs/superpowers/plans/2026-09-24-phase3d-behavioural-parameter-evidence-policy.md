# Phase 3D Behavioural Parameter Evidence Policy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a researcher-authored, strictly validated Phase 3D policy that classifies the permitted future role of baseline, price, delivery, and history-state evidence without fitting models or creating simulator coefficients.

**Architecture:** A version-controlled YAML file is the sole authority for the four researcher decisions. A focused `behavioural_parameter_policy.py` module validates that declarative policy, reads frozen Phase 3B/3C evidence without mutating it, builds a fixed-schema evidence matrix, and renders one Git-ignored methodological report under before/after hash protection. No function derives a status from empirical metrics; calculation is limited to evidence loading, schema checking, provenance, and report presentation.

**Tech Stack:** Python 3.12, pandas, PyYAML through `sme_sim.config.load_yaml_config`, standard-library dataclasses/enums/hashlib/pathlib/argparse, pytest.

**Spec:** `docs/superpowers/specs/2026-09-24-phase3d-behavioural-parameter-evidence-policy-design.md`

## Global Constraints

- Read and obey repository-root `AGENTS.md`; preserve its existing uncommitted user modification and never stage it in Phase 3D commits.
- Treat Phase 1B–3C methodology and Phase 3B/3C generated evidence as frozen, read-only inputs.
- Use exactly `PROXY_CALIBRATED`, `UNCERTAINTY_BOUNDED_PROXY`, `SCENARIO_CONTROLLED`, and `EXCLUDED_BEHAVIOURAL_EFFECT`; code validates researcher-authored statuses but never infers one.
- Do not add metric-driven decisions, evidence scores, ranks, winners, selection fields, automatic thresholds, or recommendations.
- Do not store fitted coefficients, odds ratios, confidence bounds, sampling distributions, or other fitted numerical parameter values in `configs/behavioural_parameter_policy.yaml`.
- Keep the primary baseline population-wide, with no history-state-specific baseline; mark it `NOT_YET_SIMULATOR_READY` and prohibit Phase 3D conversion of the 180-day probability to daily, weekly, annualised, hazard, or per-opportunity quantities.
- Keep price behavioural sensitivity `SCENARIO_CONTROLLED`; controlled price-input examples are not behavioural coefficients, and future response bands require separate external evidence or researcher assumptions.
- Keep delivery `UNCERTAINTY_BOUNDED_PROXY` on `signed_delivery_difference_days`; future uncertainty is a scenario/sweep range that retains zero and positive values and does not pool incompatible representations.
- Keep any future expert/literature directional delivery scenario provenance-separated from empirical Olist uncertainty and unable to rewrite the empirical interval.
- Keep history state structural while excluding the sparse history-state behavioural coefficient from the primary probability equation.
- Do not fit or refit a model, sample uncertainty, implement a utility equation, import a CustomerAgent, run a scenario, create simulator output, or begin Phase 4.
- Generated `outputs/reports/olist_phase3d_parameter_evidence.md` remains Git-ignored; configuration, source, tests, and verified documentation are version-controlled.
- Add no dependency; use the existing environment and report the compatible runtime if the project-local launcher is unavailable in the sandbox.

## Review Focus

- YAML implicit types and unknown nested keys must not bypass strict semantics; Task 1 tests boolean/string confusion and unknown keys at every policy level.
- Forbidden fitted/selection fields must be rejected recursively even when hidden inside evidence assessments or external-assumption metadata; Task 2 exercises nested bypass attempts.
- Frozen evidence tables with missing, duplicate, or unexpected specification identities must fail before report generation; Task 3 tests malformed Phase 3B/3C inputs.
- A report path must not alias a protected evidence path, and mid-run evidence mutation must be detected even when rendering fails; Task 5 tests both output aliasing and finally-block rehashing.
- Changing empirical metrics must never change configured statuses or policy roles; Task 4 builds two evidence bundles with opposite signs and verifies identical matrix classifications.

---

## File structure

- Create `configs/behavioural_parameter_policy.yaml`: version-controlled researcher decisions, evidence provenance, uncertainty policy, structural-state policy, and refit eligibility; no fitted numerical values.
- Create `src/sme_sim/data/behavioural_parameter_policy.py`: strict schema/semantic validation, frozen-evidence loading, evidence-matrix construction, report rendering, integrity runner, and CLI.
- Create `tests/test_behavioural_parameter_policy.py`: deterministic synthetic policy/evidence/report/integrity tests; no real Olist data.
- Modify `README.md`: verified Phase 3D status and report command only after implementation verification.
- Modify `docs/assumptions.md`: approved evidence classifications, population-wide baseline restriction, uncertainty policy, and deferred numerical mapping only after verification.
- Leave `docs/data_dictionary.md` unchanged because Phase 3D persists no production dataset field.
- Generate, do not commit, `outputs/reports/olist_phase3d_parameter_evidence.md`.

### Task 1: Add the declarative policy schema and strict loader

**Files:**
- Create: `configs/behavioural_parameter_policy.yaml`
- Create: `src/sme_sim/data/behavioural_parameter_policy.py`
- Create: `tests/test_behavioural_parameter_policy.py`

**Interfaces:**
- Consumes: `load_yaml_config(path)` and `ConfigError` from `sme_sim.config`.
- Produces: `EvidenceStatus`, `ParameterPolicy`, `BehaviouralParameterPolicy`, `load_behavioural_parameter_policy(path)`.

- [ ] **Step 1: Write failing status and strict-schema tests**

Create `tests/test_behavioural_parameter_policy.py` with a `policy_mapping()` fixture that contains the complete approved mapping. Start with these focused tests:

```python
from copy import deepcopy

import pytest

from sme_sim.config import ConfigError
from sme_sim.data.behavioural_parameter_policy import (
    ALLOWED_EVIDENCE_STATUSES,
    BehaviouralParameterPolicy,
    EvidenceStatus,
)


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
```

- [ ] **Step 2: Run Task 1 tests and confirm RED**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_behavioural_parameter_policy.py -v
```

Expected: collection fails because `sme_sim.data.behavioural_parameter_policy` does not exist. If the sandbox cannot launch that interpreter, use the established compatible Python 3.12 runtime and record the substitution without calling the project `.venv` broken.

- [ ] **Step 3: Create the approved YAML policy without fitted values**

Create `configs/behavioural_parameter_policy.yaml` with the exact decisions below. Narrative assessment strings may wrap in YAML, but their meaning and evidence boundary must remain unchanged.

```yaml
policy_version: 1

evidence_boundary:
  empirical_context: brazilian_olist_proxy
  target_context: malaysian_ecommerce_sme_exploratory_decision_support
  causal_claims: prohibited
  malaysian_parameter_claims: prohibited

uncertainty_policy:
  method: hybrid_researcher_declared_range
  representation: scenario_sweep_range
  coefficient_sampling_enabled: false
  incompatible_scale_pooling: prohibited
  extrema_are_probability_distribution: false
  transferability_uncertainty: narrative_only

evidence_sources:
  phase3b_coefficients: outputs/calibration/phase3b_coefficients.csv
  phase3b_metrics: outputs/calibration/phase3b_metrics.csv
  phase3b_report: outputs/reports/olist_phase3b_logistic_calibration.md
  phase3c_price: outputs/calibration/phase3c_price_robustness.csv
  phase3c_delivery: outputs/calibration/phase3c_delivery_robustness.csv
  phase3c_horizon: outputs/calibration/phase3c_horizon_robustness.csv
  phase3c_temporal: outputs/calibration/phase3c_temporal_robustness.csv
  phase3c_report: outputs/reports/olist_phase3c_robustness_analysis.md
  phase3c_design: docs/superpowers/specs/2026-09-23-phase3c-robustness-coefficient-stability-design.md
  proposal: ../Concept/Improved_Research_Proposal_TP143355_v2.docx

parameters:
  baseline_propensity:
    evidence_status: PROXY_CALIBRATED
    conceptual_role: empirical_proxy_baseline_probability
    simulator_role: baseline_anchor_pending_mapping
    simulator_readiness: NOT_YET_SIMULATOR_READY
    population_scope: population_wide
    history_state_specific_baseline: false
    time_step_conversion: prohibited_in_phase3d
    full_data_refit_eligible: true
    full_data_refit_policy: conditional_population_wide_baseline_only
    researcher_decision_required: true
    evidence_source_refs: [phase3b_coefficients, phase3b_metrics, phase3b_report]
    unit: probability_over_observable_180_day_horizon
    transferability_limit: olist_proxy_not_malaysian_baseline
    reasoning: Population prevalence is descriptively stable enough to anchor a later Olist proxy baseline, but simulator opportunity and time-step semantics remain undefined.
    evidence_assessment:
      conceptual_alignment: The 180-day prevalence is an Olist repeat-purchase baseline, but not yet a simulator opportunity probability.
      directional_consistency: Not applicable to a baseline level.
      representation_robustness: Population-wide prevalence is retained without a sparse history-state split.
      temporal_robustness: Train and holdout prevalence are close, while covariate ranking is unstable.
      horizon_robustness: Horizon-specific baselines differ and are not converted across time scales.
      event_support: The 180-day population has substantially more support than the returning-only state.
      uncertainty_summary: Later refitting may estimate an Olist proxy baseline, subject to unresolved mapping uncertainty.
      holdout_stability: Holdout prevalence is descriptively close to training prevalence.

  price_behavioural_effect:
    evidence_status: SCENARIO_CONTROLLED
    conceptual_role: price_change_to_purchase_utility
    simulator_role: configured_assumption_pending_later_design
    behavioural_sensitivity_source: external_evidence_or_researcher_assumption
    input_scenario_examples: [minus_10_percent, minus_5_percent, zero_percent, plus_5_percent, plus_10_percent]
    full_data_refit_eligible: false
    full_data_refit_policy: prohibited_for_simulator_price_coefficient
    researcher_decision_required: true
    evidence_source_refs: [phase3c_price, phase3c_temporal, phase3c_horizon, phase3c_report]
    unit: future_assumption_scale_not_selected
    transferability_limit: olist_does_not_establish_malaysian_price_sensitivity
    reasoning: Positive proxy estimates with intervals crossing zero do not justify sign reversal or a manufactured negative price penalty.
    evidence_assessment:
      conceptual_alignment: Relative price is scenario-relevant, but episode expenditure is not itself price sensitivity.
      directional_consistency: Pre-specified 180-day price point estimates are positive rather than the expected penalty direction.
      representation_robustness: A0, A1, and A2 share direction but represent different constructs and cannot be pooled.
      temporal_robustness: T10 through T25 retain positive point estimates with intervals crossing zero.
      horizon_robustness: Native and common-cohort horizon evidence is unstable and event-constrained.
      event_support: Primary 180-day fits have support, but longer-horizon training support becomes sparse.
      uncertainty_summary: Sampling and robustness evidence does not identify a defensible negative behavioural coefficient.
      holdout_stability: Later-period discrimination is approximately chance and Average Precision remains near prevalence.

  delivery_behavioural_effect:
    evidence_status: UNCERTAINTY_BOUNDED_PROXY
    conceptual_role: signed_days_relative_to_promise
    simulator_role: bounded_proxy_pending_refit_and_range_approval
    primary_parameterization: signed_delivery_difference_days
    full_data_refit_eligible: true
    full_data_refit_policy: eligible_for_central_signed_days_proxy_only
    uncertainty_must_include_zero: true
    positive_values_must_remain_representable: true
    uncertainty_representation: scenario_sweep_range
    coefficient_sampling_enabled: false
    incompatible_representation_pooling: prohibited
    researcher_decision_required: true
    evidence_source_refs: [phase3c_delivery, phase3c_temporal, phase3c_horizon, phase3c_report]
    unit: log_odds_change_per_signed_delivery_day
    transferability_limit: olist_proxy_not_malaysian_delivery_sensitivity
    reasoning: Direction is consistently negative but uncertainty crosses zero and magnitude is not stable enough for a fixed coefficient.
    evidence_assessment:
      conceptual_alignment: Signed days directly represent performance relative to the promised delivery date.
      directional_consistency: B0, B1, B2 and T10 through T25 have negative point estimates.
      representation_robustness: Direction is stable, but magnitudes and calibration vary across incompatible delivery representations.
      temporal_robustness: Same-scale signed-day estimates remain negative across chronological cutoffs with intervals crossing zero.
      horizon_robustness: Horizon results are unstable and the common 270-day cohort is severely event-constrained.
      event_support: Primary 180-day support is adequate for an anchor but not for a fixed transferable effect.
      uncertainty_summary: Customer-clustered and same-scale temporal uncertainty must retain negative, zero, and positive values.
      holdout_stability: Later-period discrimination is weak and calibration behavior varies.
    external_directional_scenario:
      permitted_later: true
      evidence_label: external_assumption
      separate_from_empirical_olist_uncertainty: true
      may_modify_empirical_interval: false

  history_state_behavioural_effect:
    evidence_status: EXCLUDED_BEHAVIOURAL_EFFECT
    conceptual_role: first_purchase_vs_returning_utility_shift
    simulator_role: none
    full_data_refit_eligible: false
    full_data_refit_policy: prohibited_under_current_design
    researcher_decision_required: true
    evidence_source_refs: [phase3b_coefficients, phase3b_report]
    unit: none
    transferability_limit: sparse_olist_training_support
    reasoning: Nine returning positive training events do not support direct use of the M2 coefficient.
    evidence_assessment:
      conceptual_alignment: First-purchase versus returning is a valid structural state distinction.
      directional_consistency: The sparse M2 coefficient is not sufficient for behavioural calibration.
      representation_robustness: No approved interaction or alternate behavioural representation was estimated.
      temporal_robustness: Returning-event support is too sparse for a stable temporal coefficient assessment.
      horizon_robustness: Horizon evidence does not establish a history-state behavioural effect.
      event_support: The frozen training split contains 171 returning rows and nine returning positives.
      uncertainty_summary: Sparse support prevents defensible direct coefficient use.
      holdout_stability: Structural state remains useful even though a behavioural coefficient is excluded.

structural_states:
  history_state:
    enabled: true
    values: [first_purchase, returning]
    behavioural_coefficient_enabled: false
```

- [ ] **Step 4: Implement immutable schema types and exact-key helpers**

In `behavioural_parameter_policy.py`, define the public types and strict parsing primitives:

```python
class EvidenceStatus(str, Enum):
    PROXY_CALIBRATED = "PROXY_CALIBRATED"
    UNCERTAINTY_BOUNDED_PROXY = "UNCERTAINTY_BOUNDED_PROXY"
    SCENARIO_CONTROLLED = "SCENARIO_CONTROLLED"
    EXCLUDED_BEHAVIOURAL_EFFECT = "EXCLUDED_BEHAVIOURAL_EFFECT"


ALLOWED_EVIDENCE_STATUSES = {status.value for status in EvidenceStatus}


@dataclass(frozen=True)
class ParameterPolicy:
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


def load_behavioural_parameter_policy(path: str | Path) -> BehaviouralParameterPolicy:
    return BehaviouralParameterPolicy.from_yaml(path)
```

Use `_require_exact_keys(mapping, expected, context)`, `_require_non_empty_string`, and `_require_bool` helpers. Parse exactly four parameter names. Convert metadata to `MappingProxyType` so callers cannot mutate the validated policy accidentally. Do not add a function that accepts metrics and returns a status.

- [ ] **Step 5: Run Task 1 tests and config regression tests**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_behavioural_parameter_policy.py tests/test_config.py -v
```

Expected: all selected tests pass.

- [ ] **Step 6: Commit Task 1**

```powershell
git add -- configs/behavioural_parameter_policy.yaml src/sme_sim/data/behavioural_parameter_policy.py tests/test_behavioural_parameter_policy.py
git commit -m "feat: add phase 3d parameter policy schema"
```

### Task 2: Enforce the frozen semantic policy and forbidden-field boundary

**Files:**
- Modify: `src/sme_sim/data/behavioural_parameter_policy.py`
- Modify: `tests/test_behavioural_parameter_policy.py`

**Interfaces:**
- Consumes: `BehaviouralParameterPolicy.from_mapping(raw)` from Task 1.
- Produces: `validate_policy_semantics(policy) -> None`, `find_forbidden_policy_paths(raw) -> tuple[str, ...]`.

- [ ] **Step 1: Add failing semantic and recursive-boundary tests**

Add tests that mutate one approved decision at a time:

```python
@pytest.mark.parametrize(
    ("parameter", "field", "invalid"),
    [
        ("baseline_propensity", "population_scope", "history_state_specific"),
        ("baseline_propensity", "simulator_readiness", "READY"),
        ("baseline_propensity", "history_state_specific_baseline", True),
        ("baseline_propensity", "time_step_conversion", "weekly_hazard"),
        ("price_behavioural_effect", "evidence_status", "PROXY_CALIBRATED"),
        ("price_behavioural_effect", "behavioural_sensitivity_source", "olist_sign_reversal"),
        ("delivery_behavioural_effect", "primary_parameterization", "delivery_binary_late"),
        ("delivery_behavioural_effect", "uncertainty_must_include_zero", False),
        ("delivery_behavioural_effect", "positive_values_must_remain_representable", False),
        ("delivery_behavioural_effect", "coefficient_sampling_enabled", True),
        ("history_state_behavioural_effect", "full_data_refit_eligible", True),
    ],
)
def test_policy_rejects_changed_frozen_decision(parameter, field, invalid) -> None:
    values = policy_mapping()
    values["parameters"][parameter][field] = invalid
    with pytest.raises(ConfigError, match=field):
        BehaviouralParameterPolicy.from_mapping(values)


@pytest.mark.parametrize(
    "forbidden_key",
    [
        "coefficient", "beta", "estimate", "odds_ratio", "lower_bound",
        "upper_bound", "sample_distribution", "score", "rank", "winner",
        "selected_model", "recommended_model", "automatic_threshold",
    ],
)
def test_forbidden_fields_are_rejected_recursively(forbidden_key: str) -> None:
    values = policy_mapping()
    values["parameters"]["delivery_behavioural_effect"]["external_directional_scenario"][forbidden_key] = 0.1
    with pytest.raises(ConfigError, match=forbidden_key):
        BehaviouralParameterPolicy.from_mapping(values)


def test_external_directional_scenario_cannot_rewrite_empirical_interval() -> None:
    values = policy_mapping()
    external = values["parameters"]["delivery_behavioural_effect"]["external_directional_scenario"]
    external["separate_from_empirical_olist_uncertainty"] = False
    external["may_modify_empirical_interval"] = True
    with pytest.raises(ConfigError, match="external_directional_scenario"):
        BehaviouralParameterPolicy.from_mapping(values)
```

- [ ] **Step 2: Run the new tests and confirm RED**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_behavioural_parameter_policy.py -k "frozen_decision or forbidden_fields or external_directional" -v
```

Expected: failures show that Task 1 only validates shape and allowed status values.

- [ ] **Step 3: Implement recursive forbidden-key scanning and exact semantics**

Add a canonical-key scan that normalizes case and hyphens but does not reject approved narrative text merely because it mentions a coefficient:

```python
FORBIDDEN_POLICY_KEYS = frozenset({
    "coefficient", "beta", "estimate", "odds_ratio", "lower_bound",
    "upper_bound", "sample_distribution", "score", "rank", "winner",
    "selected_model", "recommended_model", "automatic_threshold",
})


def find_forbidden_policy_paths(raw: object, path: tuple[str, ...] = ()) -> tuple[str, ...]:
    found: list[str] = []
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            normalized = str(key).strip().lower().replace("-", "_")
            next_path = (*path, str(key))
            if normalized in FORBIDDEN_POLICY_KEYS or normalized.startswith("selected_"):
                found.append(".".join(next_path))
            found.extend(find_forbidden_policy_paths(value, next_path))
    elif isinstance(raw, list):
        for index, value in enumerate(raw):
            found.extend(find_forbidden_policy_paths(value, (*path, str(index))))
    return tuple(found)
```

`validate_policy_semantics` must assert all frozen values from Global Constraints, including:

```python
def validate_policy_semantics(policy: BehaviouralParameterPolicy) -> None:
    baseline = policy.parameters["baseline_propensity"]
    price = policy.parameters["price_behavioural_effect"]
    delivery = policy.parameters["delivery_behavioural_effect"]
    history = policy.parameters["history_state_behavioural_effect"]

    _require_metadata(baseline, "population_scope", "population_wide")
    _require_metadata(baseline, "simulator_readiness", "NOT_YET_SIMULATOR_READY")
    _require_metadata(baseline, "history_state_specific_baseline", False)
    _require_metadata(baseline, "time_step_conversion", "prohibited_in_phase3d")
    _require_status(price, EvidenceStatus.SCENARIO_CONTROLLED)
    _require_metadata(price, "behavioural_sensitivity_source", "external_evidence_or_researcher_assumption")
    _require_status(delivery, EvidenceStatus.UNCERTAINTY_BOUNDED_PROXY)
    _require_metadata(delivery, "primary_parameterization", "signed_delivery_difference_days")
    _require_metadata(delivery, "uncertainty_must_include_zero", True)
    _require_metadata(delivery, "positive_values_must_remain_representable", True)
    _require_metadata(delivery, "coefficient_sampling_enabled", False)
    _require_status(history, EvidenceStatus.EXCLUDED_BEHAVIOURAL_EFFECT)
```

Also enforce exact refit eligibility, `uncertainty_policy.method == "hybrid_researcher_declared_range"`, `incompatible_scale_pooling == "prohibited"`, `extrema_are_probability_distribution is False`, the structural-state values, and `behavioural_coefficient_enabled is False`.

- [ ] **Step 4: Run Task 2 tests and the complete focused file**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_behavioural_parameter_policy.py -v
```

Expected: all policy-schema and semantic tests pass.

- [ ] **Step 5: Commit Task 2**

```powershell
git add -- src/sme_sim/data/behavioural_parameter_policy.py tests/test_behavioural_parameter_policy.py
git commit -m "feat: enforce phase 3d policy semantics"
```

### Task 3: Load frozen evidence with provenance and integrity validation

**Files:**
- Modify: `src/sme_sim/data/behavioural_parameter_policy.py`
- Modify: `tests/test_behavioural_parameter_policy.py`

**Interfaces:**
- Consumes: `policy.evidence_sources` from Tasks 1–2 and `hash_protected_paths(paths)` from `sme_sim.data.calibration_robustness`.
- Produces: `Phase3DEvidenceBundle`, `load_phase3d_evidence(policy, root)`, `validate_evidence_bundle(bundle)`.

- [ ] **Step 1: Add failing synthetic evidence fixtures and validation tests**

Use `tmp_path` to write small CSVs with the real schemas but synthetic values. The fixture must include M0/M1/M2 coefficient identities, M0/M1 train/holdout metrics, A0/A1/A2, B0/B1/B2, native/common C90/C180/C270, and T10/T15/T20/T25. Add:

```python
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
    pd.concat([price, price.iloc[[0]]], ignore_index=True).to_csv(paths["phase3c_price"], index=False)
    with pytest.raises(ValueError, match="duplicate"):
        load_phase3d_evidence(policy, tmp_path)


def test_evidence_bundle_preserves_source_provenance(tmp_path: Path) -> None:
    policy, paths = write_synthetic_policy_and_evidence(tmp_path)
    bundle = load_phase3d_evidence(policy, tmp_path)
    assert bundle.source_paths["phase3c_price"] == paths["phase3c_price"].resolve()
    assert bundle.phase3c_price["specification_id"].tolist() == ["A0", "A1", "A2"]
    assert bundle.phase3c_delivery["specification_id"].tolist() == ["B0", "B1", "B2"]
```

- [ ] **Step 2: Run Task 3 tests and confirm RED**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_behavioural_parameter_policy.py -k "evidence" -v
```

Expected: failures because the evidence bundle and loader are not defined.

- [ ] **Step 3: Implement read-only evidence loading and exact identity checks**

Add:

```python
@dataclass(frozen=True)
class Phase3DEvidenceBundle:
    phase3b_coefficients: pd.DataFrame
    phase3b_metrics: pd.DataFrame
    phase3c_price: pd.DataFrame
    phase3c_delivery: pd.DataFrame
    phase3c_horizon: pd.DataFrame
    phase3c_temporal: pd.DataFrame
    reports: Mapping[str, str]
    source_paths: Mapping[str, Path]


def load_phase3d_evidence(
    policy: BehaviouralParameterPolicy,
    root: str | Path,
) -> Phase3DEvidenceBundle:
    root_path = Path(root).resolve()
    paths = {
        name: (root_path / value).resolve()
        for name, value in policy.evidence_sources.items()
    }
    # Read CSV and Markdown sources only; the proposal is provenance metadata,
    # not a source of fitted values or an instruction parser.
    bundle = Phase3DEvidenceBundle(
        phase3b_coefficients=pd.read_csv(paths["phase3b_coefficients"]),
        phase3b_metrics=pd.read_csv(paths["phase3b_metrics"]),
        phase3c_price=pd.read_csv(paths["phase3c_price"]),
        phase3c_delivery=pd.read_csv(paths["phase3c_delivery"]),
        phase3c_horizon=pd.read_csv(paths["phase3c_horizon"]),
        phase3c_temporal=pd.read_csv(paths["phase3c_temporal"]),
        reports={
            name: paths[name].read_text(encoding="utf-8")
            for name in ("phase3b_report", "phase3c_report", "phase3c_design")
        },
        source_paths=MappingProxyType(paths),
    )
    validate_evidence_bundle(bundle)
    return bundle
```

`validate_evidence_bundle` must require exact identities and required columns. Permit repeated `C90/C180/C270` only when paired with the two exact `cohort_type` values. Validate `is_anchor` is true only on the appropriate A0/B0/native-C180/T20 rows. Do not calculate or alter statuses here.

- [ ] **Step 4: Run Task 3 tests and regression tests for Phase 3B/3C readers**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_behavioural_parameter_policy.py tests/test_logistic_calibration.py tests/test_calibration_robustness.py -v
```

Expected: all selected tests pass and no generated evidence file changes.

- [ ] **Step 5: Commit Task 3**

```powershell
git add -- src/sme_sim/data/behavioural_parameter_policy.py tests/test_behavioural_parameter_policy.py
git commit -m "feat: load frozen phase 3d evidence"
```

### Task 4: Build the fixed evidence matrix without automatic classification

**Files:**
- Modify: `src/sme_sim/data/behavioural_parameter_policy.py`
- Modify: `tests/test_behavioural_parameter_policy.py`

**Interfaces:**
- Consumes: `BehaviouralParameterPolicy` and `Phase3DEvidenceBundle`.
- Produces: `EVIDENCE_MATRIX_COLUMNS`, `build_evidence_matrix(policy, evidence) -> pd.DataFrame`, `summarize_frozen_evidence(evidence) -> Mapping[str, object]`.

- [ ] **Step 1: Add failing schema and non-inference tests**

Add:

```python
EXPECTED_MATRIX_COLUMNS = (
    "parameter", "conceptual_role", "candidate_status", "conceptual_alignment",
    "directional_consistency", "representation_robustness", "temporal_robustness",
    "horizon_robustness", "event_support", "uncertainty_summary",
    "holdout_stability", "transferability_limit", "full_data_refit_policy",
    "simulator_role", "reasoning", "researcher_decision_required",
)


def test_evidence_matrix_schema_and_rows_are_exact(policy, evidence) -> None:
    matrix = build_evidence_matrix(policy, evidence)
    assert tuple(matrix.columns) == EXPECTED_MATRIX_COLUMNS
    assert matrix["parameter"].tolist() == [
        "baseline_propensity", "price_behavioural_effect",
        "delivery_behavioural_effect", "history_state_behavioural_effect",
    ]
    assert matrix["candidate_status"].tolist() == [
        "PROXY_CALIBRATED", "SCENARIO_CONTROLLED",
        "UNCERTAINTY_BOUNDED_PROXY", "EXCLUDED_BEHAVIOURAL_EFFECT",
    ]


def test_metric_mutation_cannot_change_researcher_authored_statuses(policy, evidence) -> None:
    first = build_evidence_matrix(policy, evidence)
    changed = replace(
        evidence,
        phase3c_price=evidence.phase3c_price.assign(
            price_coefficient=lambda frame: -frame["price_coefficient"],
            holdout_roc_auc=0.99,
        ),
    )
    second = build_evidence_matrix(policy, changed)
    pd.testing.assert_series_equal(first["candidate_status"], second["candidate_status"])
    pd.testing.assert_series_equal(first["simulator_role"], second["simulator_role"])


def test_matrix_has_no_selection_or_numeric_parameter_fields(policy, evidence) -> None:
    matrix = build_evidence_matrix(policy, evidence)
    forbidden = {"score", "rank", "winner", "coefficient", "beta", "recommended_model"}
    assert forbidden.isdisjoint(matrix.columns)
```

- [ ] **Step 2: Run Task 4 tests and confirm RED**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_behavioural_parameter_policy.py -k "matrix or metric_mutation" -v
```

Expected: failures because matrix construction is not implemented.

- [ ] **Step 3: Implement the evidence summary and matrix as presentation logic**

Define the exact schema:

```python
EVIDENCE_MATRIX_COLUMNS = (
    "parameter", "conceptual_role", "candidate_status", "conceptual_alignment",
    "directional_consistency", "representation_robustness", "temporal_robustness",
    "horizon_robustness", "event_support", "uncertainty_summary",
    "holdout_stability", "transferability_limit", "full_data_refit_policy",
    "simulator_role", "reasoning", "researcher_decision_required",
)
```

`summarize_frozen_evidence` may calculate descriptive counts, coefficient/CI strings, and metric ranges from the frozen tables, but it must not return a status. `build_evidence_matrix` must copy `candidate_status`, roles, refit policy, reasoning, and all evidence-dimension narratives from the YAML. Frozen numerical evidence is rendered separately in the report; it must not overwrite the researcher-authored matrix assessment. Preserve sparse-support and horizon-instability facts even if synthetic coefficient signs change.

- [ ] **Step 4: Run Task 4 tests and full focused file**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_behavioural_parameter_policy.py -v
```

Expected: all focused tests pass.

- [ ] **Step 5: Commit Task 4**

```powershell
git add -- src/sme_sim/data/behavioural_parameter_policy.py tests/test_behavioural_parameter_policy.py
git commit -m "feat: build phase 3d evidence matrix"
```

### Task 5: Render the report and add a hash-protected runner and CLI

**Files:**
- Modify: `src/sme_sim/data/behavioural_parameter_policy.py`
- Modify: `tests/test_behavioural_parameter_policy.py`

**Interfaces:**
- Consumes: Task 4 matrix/summary and Phase 3C `hash_protected_paths` behavior.
- Produces: `Phase3DPolicyResult`, `render_phase3d_report(result)`, `validate_phase3d_output_path`, `run_phase3d_policy`, `main`.

- [ ] **Step 1: Add failing report, integrity, and prohibited-execution tests**

Add:

```python
def test_report_states_all_methodological_boundaries(policy, evidence) -> None:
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
        "No full-data refit or simulation is performed",
    ]
    assert all(text in report for text in required)


def test_runner_rejects_report_path_that_aliases_protected_input(tmp_path: Path) -> None:
    policy_path, paths = write_synthetic_policy_and_evidence(tmp_path)
    with pytest.raises(ValueError, match="aliases protected evidence"):
        run_phase3d_policy(
            policy_path=policy_path,
            repository_root=tmp_path,
            report_path=paths["phase3c_report"],
        )


def test_runner_detects_mid_run_protected_evidence_mutation(tmp_path: Path, monkeypatch) -> None:
    policy_path, paths = write_synthetic_policy_and_evidence(tmp_path)
    original = module.render_phase3d_report
    def mutate_then_render(result):
        paths["phase3c_price"].write_text("mutated", encoding="utf-8")
        return original(result)
    monkeypatch.setattr(module, "render_phase3d_report", mutate_then_render)
    with pytest.raises(RuntimeError, match="changed during Phase 3D"):
        run_phase3d_policy(
            policy_path=policy_path,
            repository_root=tmp_path,
            report_path=tmp_path / "phase3d.md",
        )


def test_runner_does_not_call_any_model_fitter(tmp_path: Path, monkeypatch) -> None:
    policy_path, _ = write_synthetic_policy_and_evidence(tmp_path)
    monkeypatch.setattr("sme_sim.data.logistic_calibration.fit_model", lambda *a, **k: pytest.fail("fit called"))
    run_phase3d_policy(
        policy_path=policy_path,
        repository_root=tmp_path,
        report_path=tmp_path / "phase3d.md",
    )
```

- [ ] **Step 2: Run Task 5 tests and confirm RED**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_behavioural_parameter_policy.py -k "report or runner" -v
```

Expected: failures because result rendering, path protection, and the runner are absent.

- [ ] **Step 3: Implement result/report rendering**

Add:

```python
@dataclass(frozen=True)
class Phase3DPolicyResult:
    policy: BehaviouralParameterPolicy
    evidence_summary: Mapping[str, object]
    evidence_matrix: pd.DataFrame
    protected_hashes_before: Mapping[str, str]
    protected_hashes_after: Mapping[str, str]
    input_integrity: Mapping[str, bool]


def build_phase3d_result(
    policy: BehaviouralParameterPolicy,
    evidence: Phase3DEvidenceBundle,
) -> Phase3DPolicyResult:
    return Phase3DPolicyResult(
        policy=policy,
        evidence_summary=summarize_frozen_evidence(evidence),
        evidence_matrix=build_evidence_matrix(policy, evidence),
        protected_hashes_before={},
        protected_hashes_after={},
        input_integrity={},
    )
```

`render_phase3d_report` must render all 15 specification sections, the fixed evidence matrix, the three uncertainty options and selected hybrid policy, final-refit eligibility, proposal refinements, unresolved numerical choices, and every required boundary statement. It must label Olist relationships associative and must not state that Phase 3D estimates Malaysian behavior.

- [ ] **Step 4: Implement output protection, finally-block hashing, and CLI**

Follow the proven Phase 3C integrity pattern:

```python
def run_phase3d_policy(
    *,
    policy_path: str | Path,
    repository_root: str | Path,
    report_path: str | Path,
) -> Phase3DPolicyResult:
    policy = load_behavioural_parameter_policy(policy_path)
    protected = resolve_protected_evidence_paths(policy, repository_root)
    validate_phase3d_output_path(report_path, protected)
    before = hash_protected_paths(protected)
    result: Phase3DPolicyResult | None = None
    caught: BaseException | None = None
    try:
        evidence = load_phase3d_evidence(policy, repository_root)
        result = build_phase3d_result(policy, evidence)
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_phase3d_report(result), encoding="utf-8")
    except BaseException as error:
        caught = error
    finally:
        after = hash_protected_paths(protected)
    changed = [name for name in before if before[name] != after[name]]
    if changed:
        raise RuntimeError("Protected evidence changed during Phase 3D: " + ", ".join(changed)) from caught
    if caught is not None:
        raise caught
    final = replace(
        result,
        protected_hashes_before=before,
        protected_hashes_after=after,
        input_integrity={name: before[name] == after[name] for name in before},
    )
    Path(report_path).write_text(render_phase3d_report(final), encoding="utf-8")
    return final
```

Hash Phase 3B/3C generated evidence and the Phase 3C design. Keep the proposal as cited provenance, not a generated Phase 3B/3C artifact to rewrite. `main(argv)` defaults to repository-root config/report paths and prints only the report destination and verified protected-input count.

- [ ] **Step 5: Run Task 5 tests and the focused module suite**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_behavioural_parameter_policy.py tests/test_calibration_robustness.py -v
```

Expected: all selected tests pass; synthetic protected files remain byte-identical.

- [ ] **Step 6: Commit Task 5**

```powershell
git add -- src/sme_sim/data/behavioural_parameter_policy.py tests/test_behavioural_parameter_policy.py
git commit -m "feat: render and protect phase 3d evidence report"
```

### Task 6: Verify real evidence, generate the Phase 3D report, and update documentation

**Files:**
- Modify: `README.md`
- Modify: `docs/assumptions.md`
- Verify unchanged: `docs/data_dictionary.md`
- Generate, do not commit: `outputs/reports/olist_phase3d_parameter_evidence.md`

**Interfaces:**
- Consumes: `python -m sme_sim.data.behavioural_parameter_policy` from Task 5.
- Produces: verified user documentation and one Git-ignored methodological report.

- [ ] **Step 1: Add failing documentation assertions**

Add to `tests/test_behavioural_parameter_policy.py`:

```python
def test_repository_documentation_records_verified_phase3d_policy() -> None:
    readme = Path("README.md").read_text(encoding="utf-8")
    assumptions = Path("docs/assumptions.md").read_text(encoding="utf-8")
    assert "Phase 3D — Behavioural parameter evidence classification and uncertainty policy implemented" in readme
    assert "population-wide" in assumptions
    assert "NOT_YET_SIMULATOR_READY" in assumptions
    assert "SCENARIO_CONTROLLED" in assumptions
    assert "UNCERTAINTY_BOUNDED_PROXY" in assumptions
    assert "No fitted simulator coefficient" in assumptions
```

- [ ] **Step 2: Run the documentation test and confirm RED**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_behavioural_parameter_policy.py::test_repository_documentation_records_verified_phase3d_policy -v
```

Expected: failure because documentation still reports Phase 3C as current.

- [ ] **Step 3: Run the real read-only Phase 3D policy report before documenting completion**

Capture hashes, run the CLI, and compare hashes without editing protected artifacts:

```powershell
..\.venv\Scripts\python.exe -m sme_sim.data.behavioural_parameter_policy --policy configs/behavioural_parameter_policy.yaml --report outputs/reports/olist_phase3d_parameter_evidence.md
```

Expected: the report is created; exact Phase 3B/3C identities validate; all protected before/after hashes match; no model is fitted.

- [ ] **Step 4: Update README and assumptions with verified functionality only**

In `README.md`, set current status to Phase 3D implemented and state:

- the policy is researcher-authored rather than metric-inferred;
- baseline is population-wide, Olist-proxy, and not simulator-ready;
- price sensitivity is scenario-controlled;
- signed-day delivery is an uncertainty-bounded proxy;
- history state remains structural while its coefficient is excluded;
- no fitted simulator coefficient, full-data refit, or simulator exists; and
- the report command is `python -m sme_sim.data.behavioural_parameter_policy`.

In `docs/assumptions.md`, record the same policy plus: no time-scale conversion, no Olist-derived negative price band, zero/positive delivery effects remain visible, external directional scenarios are provenance-separated, and future delivery uncertainty is a sweep rather than a distribution.

- [ ] **Step 5: Run documentation and focused tests**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_behavioural_parameter_policy.py -v
```

Expected: all Phase 3D tests pass.

- [ ] **Step 6: Confirm generated-report policy and no data-dictionary change**

Run:

```powershell
git check-ignore -v outputs/reports/olist_phase3d_parameter_evidence.md
git diff --exit-code -- docs/data_dictionary.md
git status --short
```

Expected: the report is ignored, `docs/data_dictionary.md` is unchanged, and only intended Phase 3D source/config/test/docs files plus the pre-existing user `AGENTS.md` change appear.

- [ ] **Step 7: Commit Task 6**

```powershell
git add -- README.md docs/assumptions.md tests/test_behavioural_parameter_policy.py
git commit -m "docs: record phase 3d evidence policy"
```

### Task 7: Full verification and independent whole-branch review

**Files:**
- Review: all Phase 3D files and commits
- Verify unchanged: `AGENTS.md`, Phase 3B/3C generated evidence, Phase 3A artifacts, `docs/data_dictionary.md`

**Interfaces:**
- Consumes: all Tasks 1–6.
- Produces: verified Phase 3D branch state and completion evidence; no new methodology.

- [ ] **Step 1: Run the complete test suite**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest -v
```

Expected: all existing 306 tests and all new Phase 3D tests pass. Report the observed total rather than assuming a count.

- [ ] **Step 2: Re-run the real report and verify protected evidence again**

Run:

```powershell
..\.venv\Scripts\python.exe -m sme_sim.data.behavioural_parameter_policy --policy configs/behavioural_parameter_policy.yaml --report outputs/reports/olist_phase3d_parameter_evidence.md
```

Expected: every protected before/after digest matches, the generated report passes required-statement checks, and no fitted artifact is produced.

- [ ] **Step 3: Audit the implementation boundary mechanically**

Run:

```powershell
rg -n "fit_model|Logit|GLM|full.?data.?refit|CustomerAgent|coefficient_sampling|sample_distribution|selected_|winner|recommended_model|evidence_score" src/sme_sim/data/behavioural_parameter_policy.py configs/behavioural_parameter_policy.yaml
git status --short
git diff --check d32bbca..HEAD
```

Expected: matches are limited to explicit prohibitions/metadata such as `coefficient_sampling_enabled: false`; there is no estimator, simulation import, selection logic, fitted value, or accidental staging of `AGENTS.md`.

- [ ] **Step 4: Perform the independent whole-branch review**

Review against `AGENTS.md`, the approved specification, and this plan. Check specifically:

- statuses are copied from YAML and never inferred;
- all policy keys and semantics are strict;
- baseline is population-wide and not time-converted;
- price response bands are not derived from Olist;
- delivery keeps zero/positive empirical uncertainty and external constraints separate;
- history state/effect separation is preserved;
- incompatible scales are not pooled;
- evidence identities and hashes are verified;
- report wording respects the proxy boundary; and
- no model, sampling, simulator, or later phase was added.

If a Critical or Important defect is found, add one focused failing test, observe RED, apply only the bounded fix, observe GREEN, rerun the full suite and real report, and repeat protected-hash checks. Record Minor findings without unnecessary code changes.

- [ ] **Step 5: Record final evidence and stop**

Capture:

```powershell
git log --oneline --decorate -8
git status --short
git rev-parse HEAD
```

Prepare the completion report with files, commits, exact pytest result, runtime, policy statuses, evidence provenance, protected hashes, generated report path, review findings/fixes, and explicit confirmations that no full-data refit, coefficient storage/sampling, CustomerAgent, simulator, or Phase 4 work occurred. Stop after Phase 3D.
