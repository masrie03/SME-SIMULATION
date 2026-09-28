# Phase 4B Simulation Calibration Bridge Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the leakage-safe Phase 4B audit and calibration bridge, stop at an explicit researcher gate for numerical opportunity assumptions, and only after later approval generate configuration-bound baseline, delivery, uncertainty, report, and Phase 4C handoff artifacts.

**Architecture:** Focused modules own strict staged configuration, T0/cohort construction, opportunity assumptions and plausibility, coherent delivery pairs, first-repeat alpha calibration, the delivery-only refit, and integrity-protected artifacts. Stage A implements and verifies generic machinery with synthetic data; Stage B performs a read-only real-data audit and stops for explicit numerical-registry approval; Stage C is locked until that approval and then runs the approved full-cohort calibration without implementing the production event loop.

**Tech Stack:** Python 3.12, pandas, NumPy, PyYAML, statsmodels through the existing ordinary-MLE adapter, standard-library dataclasses/enums/hashlib/json/pathlib, and pytest.

**Spec:** `docs/superpowers/specs/2026-09-28-phase4b-simulation-calibration-bridge-design.md`

## Global Constraints

- Read repository-root `AGENTS.md`, the final Phase 4B specification, and this plan before execution. The specification wins if this plan conflicts with it; record the ruling and stop if the conflict is methodological.
- Preserve the existing staged user modification to `AGENTS.md`; never modify, unstage, restore, overwrite, or include it in Phase 4B commits.
- Olist remains Brazilian proxy/methodological evidence only; never claim Malaysian opportunity timing, baseline propensity, price/delivery sensitivity, causality, or predictive validity.
- Preserve frozen Phase 1B–4A methodology and artifacts; use `customer_unique_id` as persistent identity and hash all protected inputs before/after real runs.
- Keep the continuous-day clock, weekly reporting-only semantics, and exact `eligibility -> opportunity -> conditional decision` separation.
- Only two opportunity families are permitted: shifted exponential primary and deterministic periodic sensitivity. Historical successful-purchase intervals are plausibility evidence, not observed opportunities.
- The actual latest purchase episode at/before T0 controls initialization. A customer whose latest pre-T0 episode is unresolved is excluded and counted; never backtrack to an older completed episode.
- Use the full eligible T0 cohort for primary calibration. If measured runtime makes it infeasible, stop and report; do not substitute a subset automatically.
- Missing delivery experience contributes zero utility while remaining missing with `has_lagged_delivery_experience=false`; observed zero-day delivery remains distinct.
- The snapshot-specific target is the proportion of the exact T0 cohort with at least one qualifying repeat in `(T0, T0 + 180 days]`; do not substitute the Phase 3 rate.
- The final central refit is `repeat_within_180d ~ const + signed_delivery_difference_days`, ordinary unpenalized MLE with customer-clustered inference. No price/history term, weighting, resampling, regularization, or fallback estimator.
- `delivery_refit_intercept` is nuisance output and can never alias or populate simulation `alpha`; only `theta_delivery_signed_days` is the approved central delivery result.
- Alpha is bound to the exact T0/cohort/opportunity/cooldown/arrival/horizon/reference-regime hash. Recalibrate on a material regime change, but hold alpha fixed during ordinary price/delivery coefficient and scenario sweeps.
- Delivery uncertainty is a finite named signed-days set, not a distribution. Do not average, rank, weight, sample, or mix binary-late/late-only coefficients.
- Price sensitivity remains scenario-controlled. Encode only `log1p(proportional_price_change)` and a zero-effect reference; perform no Olist price refit or invented band.
- Stage B is a hard human gate. Absence of objection is not approval. Stage C cannot begin without explicit approval of the numerical opportunity registry and required solver controls.
- Do not implement the Phase 4C production event loop, CustomerAgent experiment runner, scenario experiments, or any later phase.
- Use deterministic synthetic fixtures only in automated tests. Follow RED -> minimal implementation -> GREEN -> focused regression -> intended-files-only commit for each implementation task.

## Review Focus

- A later pre-T0 unresolved purchase must exclude the customer instead of allowing the older completed row to become current state; Task 2 pins this with explicit source episodes and an exclusion audit.
- Audit-only configuration must be unable to smuggle numerical opportunity assumptions or invoke real alpha calibration; Tasks 1 and 7 test exact schemas and the approval barrier.
- A delivery-refit intercept must never serialize under an alpha-like key or be simulator-consumable; Tasks 6 and 7 test typed artifact and manifest separation.
- Alpha regime hashing must change for T0/cohort/opportunity/cooldown/arrival/horizon/reference changes but remain unchanged for ordinary sweep values; Task 5 tests the exact dependency boundary.
- Scenario-shift rejection must never silently clamp `A = E + D` or loop forever when no pair is feasible; Task 4 tests attempt exhaustion and deterministic resampling.

---

## File structure

- Create `configs/simulation_calibration.yaml`: audit-only staged configuration initially; numerical opportunity registry remains empty until Stage C approval.
- Create `src/sme_sim/simulation/calibration_config.py`: exact schema, stage enum, approved opportunity-family types, numerical gate, and regime hashing.
- Modify `src/sme_sim/simulation/initialization.py`: Phase 4B actual-latest-purchase selection, exclusions, target, and initialization materialization without weakening Phase 4A contracts.
- Create `src/sme_sim/simulation/opportunity.py`: approved wait generators, candidate-table validation, first-repeat opportunity schedules, and plausibility summaries; no production event loop.
- Create `src/sme_sim/simulation/delivery_calibration.py`: coherent pair-library construction, keyed pair resampling, additive shifts, narrow refit adapter, and finite uncertainty set.
- Create `src/sme_sim/simulation/baseline_calibration.py`: calibration-only first-repeat evaluator, bisection, monotonicity/reachability/stability checks, and alpha provenance.
- Create `src/sme_sim/simulation/calibration_runner.py`: stage-aware loading, protected hashes, output isolation, audit/calibration orchestration, artifact writers, report, manifest, and CLI.
- Modify `src/sme_sim/simulation/__init__.py`: export only verified public Phase 4B contracts.
- Create `tests/test_simulation_calibration_config.py`.
- Extend `tests/test_simulation_initialization.py`.
- Create `tests/test_simulation_opportunity.py`.
- Create `tests/test_delivery_calibration.py`.
- Create `tests/test_baseline_calibration.py`.
- Create `tests/test_simulation_calibration_runner.py`.
- Modify `README.md`, `docs/assumptions.md`, and `docs/data_dictionary.md` only after Stage C succeeds; do not claim Phase 4B complete at Stage B.

# Stage A — Generic infrastructure and synthetic verification

### Task 1: Add strict staged calibration configuration and approval gate

**Files:**
- Create: `configs/simulation_calibration.yaml`
- Create: `src/sme_sim/simulation/calibration_config.py`
- Create: `tests/test_simulation_calibration_config.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: `load_yaml_config(path)` and `ConfigError` from `sme_sim.config`; frozen `SimulationSemantics`.
- Produces: `CalibrationStage`, `OpportunityFamily`, `OpportunityMember`, `SolverControls`, `ReferenceConditions`, `SimulationCalibrationConfig`, `load_simulation_calibration_config(path)`, `require_stage_c_approval(config)`, and `build_calibration_regime_id(...)`.

- [ ] **Step 1: Write failing exact-schema and gate tests**

Create tests asserting:

```python
def test_repository_config_is_audit_only_with_empty_registry() -> None:
    config = load_simulation_calibration_config(CONFIG_PATH)
    assert config.stage is CalibrationStage.AUDIT_ONLY
    assert config.opportunity_registry == ()
    assert config.researcher_approval is None

def test_audit_only_config_rejects_numerical_opportunity_values() -> None:
    values = audit_only_mapping()
    values["opportunity_registry"] = [shifted_member()]
    with pytest.raises(ConfigError, match="AUDIT_ONLY.*empty"):
        SimulationCalibrationConfig.from_mapping(values)

def test_stage_c_requires_explicit_approval_and_complete_controls() -> None:
    with pytest.raises(CalibrationApprovalError, match="researcher approval"):
        require_stage_c_approval(unapproved_config())
```

Also test exact keys, strict types, only `shifted_exponential`/`deterministic_periodic`, primary/sensitivity roles, no historical-interval family, positive finite parameters, disjoint calibration/verification seeds, and prohibition of fitted alpha/delivery/price values in the version-controlled config.

- [ ] **Step 2: Run Task 1 tests and confirm RED**

Run `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_calibration_config.py -v`.

Expected: collection fails because `calibration_config` does not exist. Use the established compatible Python 3.12 runtime if sandbox launcher limitations recur, and record the runtime without describing the project `.venv` as broken.

- [ ] **Step 3: Create the audit-only repository configuration**

Create `configs/simulation_calibration.yaml` with `schema_version: 1`, `stage: AUDIT_ONLY`, the frozen T0 rule/horizon, full-cohort policy, approved family names, empty `opportunity_registry`, empty researcher approval, reference-condition names, delivery/refit/uncertainty policies, price `log1p` transformation and zero-effect reference, protected paths, and output paths. Omit numerical cooldowns, arrival parameters, solver bounds/tolerances/seeds, fitted values, and scenario shifts.

- [ ] **Step 4: Implement immutable parsing, cross-field validation, and regime identity**

Implement strict frozen dataclasses and:

```python
def load_simulation_calibration_config(path: str | Path) -> SimulationCalibrationConfig: ...
def require_stage_c_approval(config: SimulationCalibrationConfig) -> None: ...
def build_calibration_regime_id(
    *, config: SimulationCalibrationConfig, t0: pd.Timestamp,
    cohort_identity_hash: str, opportunity_member: OpportunityMember,
    reference_conditions: ReferenceConditions,
) -> str: ...
```

Normalize a JSON payload and SHA-256 hash exact T0, cohort hash, family, cooldown, arrival parameters, horizon, and baseline reference conditions. Exclude delivery/price sweep values. Require explicit approval identifier/date and complete numerical solver controls only in `CALIBRATION_APPROVED` stage.

- [ ] **Step 5: Run focused and configuration regressions**

Run `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_calibration_config.py tests/test_simulation_semantics.py tests/test_config.py -v`.

Expected: all selected tests pass.

- [ ] **Step 6: Commit Task 1**

Commit only the four intended files with message `feat: add staged simulation calibration config`.

### Task 2: Correct T0 initialization selection and construct the snapshot target

**Files:**
- Modify: `src/sme_sim/simulation/initialization.py`
- Modify: `src/sme_sim/simulation/__init__.py`
- Modify: `tests/test_simulation_initialization.py`

**Interfaces:**
- Consumes: full temporal episode stream, historical feature rows, frozen semantics, rule-derived T0, and—only for final materialization—an approved cooldown.
- Produces: `T0PopulationAudit`, `InitializationExclusion`, `derive_t0`, `audit_initialization_population`, `build_snapshot_repeat_target`, and `materialize_initialization_records`.

- [ ] **Step 1: Add RED tests for actual-latest episode and no backtracking**

Add synthetic customers where an older delivered episode is followed by a pre-T0 episode completing after T0. Assert the customer is excluded, the older episode is never selected, and the exclusion identifies the later episode and `latest_pre_t0_delivery_unresolved`. Also test a later post-T0 purchase cannot affect the snapshot, an actual latest delivered episode is selected, exact episode-start ties fail, and state source timestamps are `<= T0`.

- [ ] **Step 2: Add RED tests for T0 arithmetic, target, and missing delivery semantics**

Assert `derive_t0(observation_end, 180)` uses timestamp arithmetic only; the target counts one customer once for episodes in `(T0, T0+180d]`, excludes purchases at T0 and after the endpoint, and never enters initialization rows. Assert missing signed delivery remains `NaN`/`None`, availability is false, and its utility input materializes as zero without relabelling the stored value. Assert `eligibility_not_before = last_purchase_time + cooldown` and initially ineligible customers remain present.

- [ ] **Step 3: Run focused tests and confirm RED for the new behavior**

Run `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_initialization.py -v`.

Expected: new unresolved-latest and target tests fail against the Phase 4A selector.

- [ ] **Step 4: Implement the Phase 4B audit and materialization functions**

Implement:

```python
def derive_t0(observation_end: pd.Timestamp, horizon_days: int) -> pd.Timestamp: ...
def audit_initialization_population(
    episodes: pd.DataFrame, features: pd.DataFrame, cutoff: pd.Timestamp,
    semantics: SimulationSemantics,
) -> T0PopulationAudit: ...
def build_snapshot_repeat_target(
    audit: T0PopulationAudit, episodes: pd.DataFrame, horizon_days: int,
) -> SnapshotTarget: ...
def materialize_initialization_records(
    audit: T0PopulationAudit, *, cooldown_days: float,
) -> pd.DataFrame: ...
```

Identify actual latest purchase by `episode_start_timestamp <= T0` before checking completion/index observability. Join the exact episode to features only after that choice. Exclude unresolved/missing required state rather than falling back. Preserve Phase 4A `select_initialization_snapshot` for its existing narrow contract but do not use it as the Phase 4B cohort constructor.

- [ ] **Step 5: Run initialization and upstream temporal regressions**

Run `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_initialization.py tests/test_temporal_design.py tests/test_historical_features.py -v`.

Expected: all selected tests pass and no upstream methodology changes.

- [ ] **Step 6: Commit Task 2**

Commit only initialization source/export/tests with message `feat: audit phase 4b initialization cohort`.

### Task 3: Implement the two-family opportunity contract and plausibility tooling

**Files:**
- Create: `src/sme_sim/simulation/opportunity.py`
- Create: `tests/test_simulation_opportunity.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: approved `OpportunityMember`, `RandomStreamKey`, eligibility time, horizon, and Phase 1 successful-interval reference summaries.
- Produces: `draw_next_opportunity_time`, `generate_first_repeat_opportunities`, `OpportunityPlausibilitySummary`, `summarize_opportunity_plausibility`, and `validate_candidate_assumption_table`.

- [ ] **Step 1: Write failing family, timing, and RNG tests**

Test shifted-exponential inverse-CDF draws are strictly after eligibility, deterministic-periodic times equal eligibility plus interval, no weekly boundary creates an opportunity, at most one next time is produced per sequence, reordered keyed requests reproduce values, and unapproved family names fail.

- [ ] **Step 2: Write failing plausibility/candidate tests**

Test summaries for opportunities/customer, zero-opportunity customers, time-to-first-repeat, 90/180/270 repeat proportions, successful interval quantiles, and short intervals. Assert candidate rows carry `assumption_not_empirically_identified=true`, provenance, family role, cooldown, arrival parameter, and never label historical purchase intervals as opportunity waits. Reject rankings, scores, winners, or more than the two families.

- [ ] **Step 3: Run Task 3 tests and confirm RED**

Run `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_opportunity.py -v`.

Expected: collection fails because `opportunity` does not exist.

- [ ] **Step 4: Implement only approved wait generation and descriptive summaries**

Implement exact public signatures from the Interfaces block. Shifted exponential must use a keyed uniform and inverse CDF; deterministic periodic uses no random draw. This module schedules calibration opportunities only and must not process purchases, deliveries, weekly reports, or a production event queue.

- [ ] **Step 5: Run opportunity, RNG, and Phase 4A decision regressions**

Run `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_opportunity.py tests/test_random_utils.py tests/test_simulation_decision.py tests/test_simulation_events.py -v`.

Expected: all selected tests pass.

- [ ] **Step 6: Commit Task 3**

Commit intended source/export/tests with message `feat: add bounded opportunity calibration tools`.

### Task 4: Build coherent delivery references and scenario transforms

**Files:**
- Create: `src/sme_sim/simulation/delivery_calibration.py`
- Create: `tests/test_delivery_calibration.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: frozen temporal episodes/order membership, raw delivered-order timestamps, keyed RNG, and additive signed-day shift.
- Produces: `DeliveryReferenceResult`, `build_delivery_pair_reference`, `sample_delivery_pair`, `transform_delivery_pair`, and `DeliveryTransformationError`.

- [ ] **Step 1: Write failing coherent-reference tests**

Use synthetic multi-order episodes to assert E/D/A timestamp calculations, `A = E + D > 0`, selection of the maximum-D constituent, stable `order_id` tie-break, exclusion/audit of incomplete triples, and no independent E/D recombination.

- [ ] **Step 2: Write failing sampling/transformation tests**

Assert keyed pair sampling is reproducible, additive shifts preserve E and modify D/A exactly, infeasible pairs are rejected rather than clamped, deterministic resampling advances an attempt key, and bounded attempt exhaustion raises with rejection diagnostics.

- [ ] **Step 3: Run Task 4 tests and confirm RED**

Run `..\.venv\Scripts\python.exe -m pytest tests/test_delivery_calibration.py -v`.

Expected: collection fails because `delivery_calibration` does not exist.

- [ ] **Step 4: Implement pair construction and bounded resampling**

Implement the interfaces using the tested temporal episode membership rather than duplicating episode construction. Reuse `build_delivery_plan` for coherence checks. Preserve source episode/order identifiers and report valid, excluded, rejection, and distortion summaries.

- [ ] **Step 5: Run delivery and historical-foundation regressions**

Run `..\.venv\Scripts\python.exe -m pytest tests/test_delivery_calibration.py tests/test_simulation_events.py tests/test_historical_features.py tests/test_behavioural_feature_design.py -v`.

Expected: all selected tests pass.

- [ ] **Step 6: Commit Task 4**

Commit intended source/export/tests with message `feat: add coherent delivery calibration references`.

### Task 5: Implement calibration-only first-repeat evaluation and alpha bisection

**Files:**
- Create: `src/sme_sim/simulation/baseline_calibration.py`
- Create: `tests/test_baseline_calibration.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: materialized full-cohort initialization, one approved opportunity member, central signed-days coefficient, frozen reference conditions, calibration/verification seeds, target rate, and solver controls.
- Produces: `AlphaEvaluation`, `AlphaCalibrationResult`, `evaluate_first_repeat_rate`, `check_monotonic_response`, `solve_alpha_bisection`, and `verify_alpha_stability`.

- [ ] **Step 1: Write RED tests for first-repeat evaluation**

Use a deterministic synthetic cohort and fixed keyed uniforms. Assert one customer contributes at most one target success, opportunities before eligibility are impossible, missing delivery contributes zero while availability remains false, price exposure is zero in the reference regime, and the result is deterministic under reordered rows.

- [ ] **Step 2: Write RED tests for bisection and failures**

Assert a monotone synthetic evaluator reaches a known root; lower/upper target failure raises; nonmonotone response raises; all-zero-opportunity configuration raises; both rate and alpha-bracket tolerances are required; maximum iterations surface failure; calibration/verification seeds are disjoint; untouched verification seeds are evaluated separately.

- [ ] **Step 3: Write RED tests for exact alpha dependency**

Assert regime ID changes for family, cooldown, arrival parameter, T0, cohort identity, horizon, or reference conditions. Assert changing delivery uncertainty value, price sensitivity sweep, delivery service scenario, or price scenario does not mutate the reference regime ID and `apply_sweep_with_fixed_alpha` returns the same alpha. Test no automatic recalibration path exists.

- [ ] **Step 4: Run Task 5 tests and confirm RED**

Run `..\.venv\Scripts\python.exe -m pytest tests/test_baseline_calibration.py -v`.

Expected: collection fails because `baseline_calibration` does not exist.

- [ ] **Step 5: Implement the narrow calibration kernel and solver**

Generate only the opportunities needed until first success or day 180; call the Phase 4A stable logistic/decision semantics without implementing later purchases, deliveries, weekly reporting, or a general event loop. Use common random numbers across alpha evaluations, explicit brackets, and immutable provenance.

- [ ] **Step 6: Run baseline, opportunity, decision, and RNG regressions**

Run `..\.venv\Scripts\python.exe -m pytest tests/test_baseline_calibration.py tests/test_simulation_opportunity.py tests/test_simulation_decision.py tests/test_random_utils.py -v`.

Expected: all selected tests pass.

- [ ] **Step 7: Commit Task 5**

Commit intended source/export/tests with message `feat: add conditional baseline calibration solver`.

### Task 6: Add the delivery-only refit and finite signed-days uncertainty set

**Files:**
- Modify: `src/sme_sim/simulation/delivery_calibration.py`
- Modify: `tests/test_delivery_calibration.py`

**Interfaces:**
- Consumes: the frozen 180-day observable population, existing `fit_model` ordinary-MLE primitive, and Phase 3C temporal robustness table.
- Produces: `DeliveryRefitResult`, `fit_central_delivery_proxy`, `DeliveryUncertaintyEntry`, and `build_delivery_uncertainty_set`.

- [ ] **Step 1: Write RED refit specification and inference tests**

Assert the design terms are exactly `const` and `signed_delivery_difference_days`; all valid observable rows enter; grouping uses `customer_unique_id`; ordinary MLE and clustered inference own estimation; no price/history/weight/resampling/fallback appears; warnings and `ModelFitError` propagate.

- [ ] **Step 2: Write RED intercept/alpha separation tests**

Assert serialized fields are `delivery_refit_intercept` and `theta_delivery_signed_days`, the intercept has `simulator_consumable=false`, no key named `alpha` exists in the refit record, and attempting to construct simulation-baseline metadata from the refit intercept raises.

- [ ] **Step 3: Write RED uncertainty tests**

Assert entries include central, clustered lower/upper, T10/T15/T20/T25 signed-days estimates, and explicit zero; preserve provenance labels; deduplicate only equivalent numeric values while retaining provenance; keep positive and zero entries; reject binary-late/late-only scales; and expose no probability, weight, rank, score, sample, distribution, or winner field.

- [ ] **Step 4: Run the focused tests and confirm RED**

Run `..\.venv\Scripts\python.exe -m pytest tests/test_delivery_calibration.py -v`.

Expected: new refit/uncertainty tests fail because the interfaces are absent.

- [ ] **Step 5: Implement the narrow adapter and uncertainty builder**

Wrap the existing `fit_model` primitive with an internally constructed delivery-only `CalibrationModelConfig` and a copied full-refit marker; do not modify the Phase 3B adapter. Extract and rename terms into the typed result. Filter the Phase 3C table to same-scale T10/T15/T20/T25 B0 rows only.

- [ ] **Step 6: Run refit and calibration regressions**

Run `..\.venv\Scripts\python.exe -m pytest tests/test_delivery_calibration.py tests/test_logistic_calibration.py tests/test_calibration_robustness.py -v`.

Expected: all selected tests pass.

- [ ] **Step 7: Commit Task 6**

Commit source/tests with message `feat: add signed delivery refit bridge`.

### Task 7: Add stage-aware runner, integrity, artifacts, and report rendering

**Files:**
- Create: `src/sme_sim/simulation/calibration_runner.py`
- Create: `tests/test_simulation_calibration_runner.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: Task 1–6 contracts plus configured protected/input/output paths.
- Produces: `Phase4BAuditResult`, `Phase4BCalibrationResult`, `run_phase4b_audit`, `run_phase4b_calibration`, `render_phase4b_report`, `write_phase4b_artifacts`, and `main(argv)`.

- [ ] **Step 1: Write RED audit-only runner and integrity tests**

Assert audit mode may generate only T0 audit, candidate-assumption table, initialization audit preview, delivery-reference audit, and draft report; hashes inputs before/after; rejects output/input aliasing; preserves source bytes; and cannot write baseline/refit/uncertainty/handoff artifacts.

- [ ] **Step 2: Write RED Stage B gate tests**

Assert `run_phase4b_calibration` with repository `AUDIT_ONLY` config raises `CalibrationApprovalError`; an empty or merely drafted candidate table is not approval; missing approval ID/date fails; and CLI exits nonzero with a clear “researcher review required before Stage C” message.

- [ ] **Step 3: Write RED artifact/manifest separation tests**

For an approved synthetic config, assert output schemas, exact regime hash propagation, snapshot target counts, fixed reference conditions, and distinct manifest sections:

```text
simulation_baseline.alpha                    simulator_consumable=true
delivery_refit.delivery_refit_intercept      simulator_consumable=false
delivery_refit.theta_delivery_signed_days    simulator_consumable=true
```

Assert no final manifest is approved when any acceptance flag fails or unresolved required Stage C field remains.

- [ ] **Step 4: Write RED report-boundary tests**

Assert the report labels Olist proxy evidence, opportunity assumptions, snapshot-specific target, full cohort, unresolved-purchase exclusions, configuration-bound alpha, nuisance refit intercept, finite non-distribution uncertainty, zero-effect price reference, fixed-alpha sweeps, calibration versus plausibility, and “no Phase 4C engine/scenario experiment implemented.”

- [ ] **Step 5: Run Task 7 tests and confirm RED**

Run `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_calibration_runner.py -v`.

Expected: collection fails because `calibration_runner` does not exist.

- [ ] **Step 6: Implement stage-aware orchestration and CLI**

Audit mode loads frozen artifacts read-only and writes only audit outputs. Calibration mode calls `require_stage_c_approval` before loading/running numerical calibration. Reuse upstream hash/output validators rather than mutating them. Write via temporary sibling files and atomic replacement only for new Phase 4B outputs.

- [ ] **Step 7: Run Stage A focused and full regression suites**

Run all Phase 4B synthetic tests, then `..\.venv\Scripts\python.exe -m pytest -v`.

Expected: all tests pass; no real Phase 4B calibration output is generated; protected input hashes remain unchanged.

- [ ] **Step 8: Commit Task 7**

Commit intended runner/export/tests with message `feat: add guarded phase 4b calibration runner`.

# Stage B — Real read-only audit and mandatory researcher gate

### Task 8: Run the real T0/opportunity audit and stop for review

**Files:**
- Generated only: `outputs/calibration/phase4b_t0_audit.csv`
- Generated only: `outputs/calibration/phase4b_opportunity_candidates.csv`
- Generated only: `outputs/reports/olist_phase4b_simulation_calibration.md` in audit/draft status
- Progress ledger: `.superpowers/sdd/2026-09-28-phase4b-simulation-calibration-bridge/progress.md`

**Interfaces:**
- Consumes: audit-only repository config and hash-protected real Phase 1–4A inputs.
- Produces: read-only evidence audit and a non-approved candidate table; no alpha/refit/uncertainty/handoff artifact.

- [ ] **Step 1: Record protected hashes and run audit mode**

Run the Phase 4B CLI explicitly in `audit` mode with the project-local interpreter where possible. Record the exact compatible runtime if sandbox limitations require the established alternative.

- [ ] **Step 2: Verify real T0 and cohort invariants**

Report the exact rule-derived T0, latest-purchase population, retained full cohort, unresolved-latest exclusions, history state, lagged-delivery availability, target denominator/numerator/rate, and full `(T0,T0+180d]` follow-up. Hard-stop on leakage, duplicate identity, backtracking, or invariant failure.

- [ ] **Step 3: Produce the small candidate opportunity-assumption table**

Create only shifted-exponential primary and deterministic-periodic sensitivity candidates. Label every numerical value as a proposed researcher/scenario assumption; include its provenance and Phase 1 plausibility context; do not rank, select, fit, or copy observed intervals as opportunities.

- [ ] **Step 4: Recheck hashes and confirm prohibited outputs are absent**

Verify protected hashes are identical and that baseline calibration, delivery refit, delivery uncertainty, and Phase 4C handoff artifacts do not exist from this run.

- [ ] **Step 5: STOP at the exact researcher gate**

Present the audit and candidate table. Request explicit approval of:

- every numerical cooldown;
- each shifted-exponential mean/rate;
- each deterministic-periodic interval;
- registry roles/IDs;
- alpha lower/upper bounds, rate/bracket/verification tolerances, calibration/verification seeds, maximum iterations, and stability criterion;
- any delivery scenario shifts/rejection thresholds needed for Stage C.

Do not modify `configs/simulation_calibration.yaml` to `CALIBRATION_APPROVED`, do not infer approval, and do not begin Task 9 in the same turn unless the researcher subsequently supplies explicit approval.

# Stage C — Approved real calibration and Phase 4C handoff

> **LOCKED:** Execute this stage only after the Task 8 researcher gate is explicitly approved. If approval changes the frozen methodology rather than only filling deferred values, update/review the specification and plan before proceeding.

### Task 9: Freeze approved numerical registry and run real Phase 4B calibration

**Files:**
- Modify after approval: `configs/simulation_calibration.yaml`
- Generated: `data/processed/olist_simulation_initialization.csv`
- Generated: `data/processed/olist_delivery_pair_reference.csv`
- Generated: `outputs/calibration/phase4b_baseline_calibration.csv`
- Generated: `outputs/calibration/phase4b_delivery_refit.csv`
- Generated: `outputs/calibration/phase4b_delivery_uncertainty.csv`
- Generated: `outputs/calibration/phase4b_handoff_manifest.json`
- Generated: `outputs/reports/olist_phase4b_simulation_calibration.md`

**Interfaces:**
- Consumes: explicitly approved numerical registry/controls and all Stage A/B verified contracts.
- Produces: complete, hash-bound Phase 4B calibration evidence and a reviewable—not automatically accepted—Phase 4C handoff.

- [ ] **Step 1: Update config with only explicitly approved values and commit it**

Set `stage: CALIBRATION_APPROVED`, add the approval ID/date, exact registry, solver controls, and approved scenario feasibility controls. Run config tests and commit only the config with message `config: freeze approved phase 4b calibration registry`.

- [ ] **Step 2: Run full-cohort feasibility pilot without substitution**

Measure runtime/memory using the approved full cohort. If infeasible, stop and report the measurement; do not sample or continue.

- [ ] **Step 3: Hash protected inputs and execute real calibration mode**

Generate initialization, delivery reference, separately calibrated alpha rows for each approved material opportunity member, delivery-only refit, finite uncertainty set, report, and manifest. Preserve all convergence/calibration/plausibility warnings.

- [ ] **Step 4: Verify acceptance and semantic boundaries**

Confirm target/cohort reconciliation, solver monotonicity/reachability/tolerances, verification-seed stability, exact regime hashes, E/D/A coherence, refit term/inference ownership, intercept/alpha separation, fixed-alpha sweep metadata, uncertainty scale/provenance, price zero-effect boundary, and absence of a production event loop.

- [ ] **Step 5: Verify protected hashes and Git-ignore policy**

Require exact before/after hash equality. Confirm all generated data/calibration/report artifacts are ignored and only config/source/tests/docs are version-controlled.

- [ ] **Step 6: Update documentation after verified real results**

Update README status, assumptions, and data dictionary with implemented/verified Phase 4B behavior and generated schemas. Do not document Phase 4C as complete or strengthen Olist claims.

- [ ] **Step 7: Run full suite and independent whole-branch review**

Run `..\.venv\Scripts\python.exe -m pytest -v`, then review specification compliance, gate evidence, no backtracking, full cohort, opportunity registry, alpha provenance, fixed-alpha sweeps, delivery refit/intercept separation, uncertainty semantics, price boundary, protected hashes, and absence of Phase 4C. Use a RED -> GREEN fix pass only for Critical/Important implementation defects.

- [ ] **Step 8: Commit verified Stage C documentation/source changes**

Commit only intended version-controlled files. Generated ignored artifacts remain uncommitted. Stop for researcher review of Phase 4B evidence and the handoff manifest; do not begin Phase 4C.

## Execution handoff

Recommended execution approach: **Native**, because Tasks 1–7 share tightly coupled interfaces and Stage B is an explicit in-thread methodological stop. Use `superpowers:executing-plans`, maintain the progress ledger, and obtain one independent whole-branch review after the unlocked Stage C run. If stronger task-by-task isolation is preferred, subagent-driven execution remains possible, but it must not bypass the Stage B human gate.
