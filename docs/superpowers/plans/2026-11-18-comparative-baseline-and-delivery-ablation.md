# Comparative Baseline and Delivery-State Ablation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a bounded, reproducible RO3 evaluation comparing protected Phase 5D full-model evidence with a scenario-inert cohort Bernoulli baseline and a field-specific delivery-state ablation, without changing production simulation behaviour or any frozen research evidence.

**Architecture:** Add a strict comparative-evaluation configuration and runner around existing Phase 5 population, Phase 5D reuse, and Phase 4C engine contracts. Refactor the engine behind a private delivery-state policy seam while keeping `run_simulation()` unchanged and exposing one explicit evaluation-only ablation entry point. Generate the cohort comparator independently, execute only the 150 ablation runs, persist them atomically and resumably, reconcile all representations, and render a bounded capability/evidence report.

**Tech Stack:** Python 3.12; standard-library `dataclasses`, `hashlib`, `json`, `math`, `pathlib`, `statistics`, and `time`; existing NumPy, pandas, PyYAML, pytest, Phase 4C event engine, Phase 5 execution context, atomic I/O, and lightweight Windows memory measurement; no new dependency.

**Spec:** `docs/superpowers/specs/2026-11-18-comparative-baseline-and-delivery-ablation-design.md`

## Global Constraints

- Repository-root `AGENTS.md` applies throughout implementation.
- The corrected specification is binding. If this plan conflicts with it, stop, record the conflict, and follow the specification only after the conflict is resolved transparently.
- Do not recalibrate alpha, refit any coefficient, change an approved parameter, modify Phase 4/5 evidence, execute Phase 5D/5E, select a model, begin expert assessment, or rewrite thesis chapters.
- Use exactly the 10,000-customer `phase5_research_population_v1`, 364-day horizon, five frozen scenarios, seeds 51001–51030, `shifted_c7_m30`, central theta_price `-2.5`, and `central_refit` delivery sensitivity.
- Reuse exactly 150 protected Phase 5D full-model rows. The comparative runner must have no fallback path that reruns a missing or incompatible full-model row.
- Use Bernoulli probability `0.022710` as a protected simulated reference, not as an empirical estimate or an exact per-seed incidence requirement. One deterministic customer-level vector is shared by the five scenario memberships within each seed; stochastic variation across seeds is expected and allowed, but no pairwise seed-difference requirement is imposed.
- The ablation may suppress only post-delivery updates to `lagged_delivery_difference_days` and `has_lagged_delivery_experience`. All validation, pending-delivery clearing, linkage, structural state, queue semantics, reporting, reconciliation, and trace emission remain normal.
- CRN equality is required only for corresponding logical events that exist in both production and ablation trajectories. Do not insert events or consume draws to force event-for-event equality after genuine behavioural divergence.
- Preserve the signature, default behaviour, identities, RNG construction, ordering, and outputs of production `run_simulation(prepared)`.
- Every task follows focused RED -> GREEN TDD, relevant regression verification, intended-files-only commit, and progress-ledger update.
- Generated evaluation outputs remain Git-ignored and are never added to commits.
- Hash all protected inputs before and after the real campaign. A mismatch is a hard stop.

## Review Focus

1. **Field-specific ablation leakage:** verify that only `lagged_delivery_difference_days` and `has_lagged_delivery_experience` can differ immediately after a paired delivery realization; any structural-field difference is a defect.
2. **False CRN claims:** compare RNG domain/key/value only for corresponding logical events, while explicitly permitting mechanism-driven downstream event divergence.
3. **Full-model fallback execution:** prove that incomplete or incompatible Phase 5D reuse fails before any attempt to invoke production `run_simulation()` for reference evidence.
4. **Cohort probability misinterpretation:** prove exact cross-scenario equality within seed, allow seed-to-seed realized-incidence variation, and never assert that every seed equals `0.022710`.
5. **Not-applicable metric corruption:** serialize cohort opportunity conversion as missing plus an explicit applicability flag, and preserve that distinction through CSV, summary, and report generation.

---

## File Structure

### New version-controlled configuration

- `configs/comparative_evaluation.yaml` — exact evaluation registry, simulated cohort reference, protected hashes, output declarations, and explicit prohibitions.

### New focused module

- `src/sme_sim/simulation/comparative_evaluation.py` — strict config loading, protected-input validation, cohort comparator, Phase 5D reuse reconciliation, ablation identity/persistence, campaign orchestration, analysis, manifest, and report rendering.

### Existing files modified

- `src/sme_sim/simulation/engine.py` — private delivery-state policy seam plus explicit evaluation-only ablation entry point; production public behaviour remains unchanged.
- `src/sme_sim/simulation/__init__.py` — export the named evaluation entry point and comparative runner interfaces after tests pass.
- `README.md` — concise execution and scope note after real evidence exists.
- `docs/assumptions.md` — bounded comparator provenance and claim boundary after real evidence exists.

### New tests

- `tests/test_comparative_evaluation_config.py`
- `tests/test_simulation_delivery_state_ablation.py`
- `tests/test_comparative_cohort_baseline.py`
- `tests/test_comparative_phase5d_reuse.py`
- `tests/test_comparative_ablation_runner.py`
- `tests/test_comparative_evaluation_reporting.py`

### Generated, Git-ignored evidence

- `outputs/evaluation/comparative_baseline_runs.csv`
- `outputs/evaluation/delivery_state_ablation_runs.csv`
- `outputs/evaluation/comparative_evaluation_summary.csv`
- `outputs/evaluation/capability_comparison.csv`
- `outputs/evaluation/runs/*.json`
- `outputs/evaluation/comparative_evaluation_manifest.json`
- `outputs/reports/comparative_baseline_and_ablation_evaluation.md`

---

## Task 1: Strict Evaluation Configuration and Protected-Input Contract

**Files:**

- Create: `configs/comparative_evaluation.yaml`
- Create: `src/sme_sim/simulation/comparative_evaluation.py`
- Create: `tests/test_comparative_evaluation_config.py`
- Create/update: `.superpowers/sdd/2026-11-18-comparative-baseline-and-delivery-ablation/progress.md`

**Interfaces:**

```python
@dataclass(frozen=True)
class ComparativeEvaluationConfig:
    schema_version: str
    population_id: str
    population_count: int
    population_path: Path
    population_hash: str
    horizon_days: int
    scenarios: tuple[ComparativeScenario, ...]
    seeds: tuple[int, ...]
    opportunity_regime_id: str
    theta_price_id: str
    theta_price_value: float
    delivery_sensitivity_id: str
    cohort_probability: float
    protected_inputs: tuple[ProtectedInput, ...]
    outputs: ComparativeOutputPaths

def load_comparative_evaluation_config(path: str | Path) -> ComparativeEvaluationConfig: ...
def validate_protected_inputs(root: Path, config: ComparativeEvaluationConfig) -> dict[str, str]: ...
def validate_output_isolation(root: Path, config: ComparativeEvaluationConfig) -> None: ...
```

- [ ] Write failing tests for the exact scenario order/values, seeds 51001–51030, population/horizon/regime/parameter bindings, comparator IDs, `0.022710` provenance, protected hashes, and output paths.
- [ ] Add rejection tests for an added scenario, seed 51031, wrong horizon, alternate population, changed alpha binding, changed parameter ID/value, cohort probability presented as empirical/calibrated, or a missing explicit no-fit/no-recalibration prohibition.
- [ ] Add resolved-path and hard-link output-alias rejection tests using temporary fixtures.
- [ ] Run RED: `pytest -q tests/test_comparative_evaluation_config.py --basetemp <writable-temp>/phase-comparative-task1-red` and confirm failure is missing config/interfaces rather than environment setup.
- [ ] Implement the frozen YAML and strict dataclass parser. Reject unknown/missing keys instead of accepting permissive extensions.
- [ ] Encode the exact expected SHA-256 hashes from the approved design review for Phase 5 population, Phase 5F canonical/report, Phase 5 config, Phase 5D manifest/runs, Phase 5E manifest, Phase 4C engine config, Phase 4B handoff, and Phase 4B calibration config.
- [ ] Implement pre-open resolved-path and same-file/hard-link isolation checks using the existing repository pattern.
- [ ] Run GREEN and relevant configuration/integrity regressions.
- [ ] Commit only Task 1 files: `git commit -m "feat(evaluation): freeze comparative evaluation contract" -- configs/comparative_evaluation.yaml src/sme_sim/simulation/comparative_evaluation.py tests/test_comparative_evaluation_config.py .superpowers/sdd/2026-11-18-comparative-baseline-and-delivery-ablation/progress.md`.

## Task 2: Field-Specific Delivery-State Ablation Seam

**Files:**

- Modify: `src/sme_sim/simulation/engine.py`
- Modify: `src/sme_sim/simulation/__init__.py`
- Create: `tests/test_simulation_delivery_state_ablation.py`
- Modify: `tests/test_simulation_engine.py`
- Update: `.superpowers/sdd/2026-11-18-comparative-baseline-and-delivery-ablation/progress.md`

**Interfaces:**

```python
def run_simulation(prepared: PreparedSimulationRun) -> SimulationResult: ...

def run_delivery_state_ablation(
    prepared: PreparedSimulationRun,
) -> SimulationResult: ...

def _execute_simulation(
    prepared: PreparedSimulationRun,
    *,
    update_behavioural_delivery_experience: bool,
) -> SimulationResult: ...
```

The private Boolean/policy name may be adapted to existing style, but callers must not be able to alter production `run_simulation()` and the evaluation entry point must be explicit.

- [ ] Characterize normal `realize_delivery_event()` on a state whose every field has a distinctive value; assert that its immediate customer-state difference is exactly `lagged_delivery_difference_days` and `has_lagged_delivery_experience` while pending delivery is consumed.
- [ ] Add a production golden-characterization test using the existing deterministic engine fixture. Pin the current run/trajectory identity and run metrics before refactoring.
- [ ] Add a failing paired-delivery test proving ablation performs normal validation, consumes pending delivery, records/ traces the delivery, installs every structural field from the valid candidate, but restores only the two behavioural delivery fields from pre-delivery state.
- [ ] Add tests that malformed/dangling delivery events fail identically in both entry points.
- [ ] Add a corresponding-logical-event CRN test that compares master seed, pairing identity, RNG domain, RNG key, and draw value where a pairing exists. Add a fixture where later event streams genuinely diverge and assert that divergence is permitted rather than padded.
- [ ] Add production-vs-ablation parity tests for non-delivery inputs, event priorities, queue ordering, opportunity scheduling before divergence, reporting/reconciliation at paired events, and trace emission.
- [ ] Run RED and confirm only the missing evaluation seam/field-specific behaviour fails.
- [ ] Refactor the existing loop once into `_execute_simulation`; make production `run_simulation(prepared)` call the normal path without adding a public switch.
- [ ] In the ablation delivery branch, call normal `realize_delivery_event()` first, then `dataclasses.replace(candidate, lagged_delivery_difference_days=prior.lagged_delivery_difference_days, has_lagged_delivery_experience=prior.has_lagged_delivery_experience)` before replacing the stored state. Do not retain the wholesale prior state.
- [ ] Preserve all existing result identities in production. Keep the protected CRN pairing identity in the evaluation result; do not modify RNG namespaces, keys, or consumption.
- [ ] Run GREEN: focused engine, state, delivery-runtime, replay, parity, and Phase 4C/4D/5 regression tests.
- [ ] Re-run the production golden fixture and require exact identity/metric equality.
- [ ] Commit only Task 2 files with `feat(evaluation): add field-specific delivery ablation seam`.

## Task 3: Deterministic Cohort Bernoulli Comparator

**Files:**

- Modify: `src/sme_sim/simulation/comparative_evaluation.py`
- Create: `tests/test_comparative_cohort_baseline.py`
- Update: `.superpowers/sdd/2026-11-18-comparative-baseline-and-delivery-ablation/progress.md`

**Interfaces:**

```python
COHORT_COMPARATOR_NAMESPACE = "comparative-cohort-bernoulli-v1"

def cohort_draw_identity(config: ComparativeEvaluationConfig, seed: int) -> str: ...
def draw_cohort_repeat_indicators(
    config: ComparativeEvaluationConfig,
    customer_ids: Sequence[str],
    seed: int,
) -> np.ndarray: ...
def build_cohort_comparator_rows(
    config: ComparativeEvaluationConfig,
    population: pd.DataFrame,
) -> pd.DataFrame: ...
```

- [ ] Write failing tests that the vector length is 10,000, values are Boolean, each customer contributes at most one repeat, and deterministic replay is exact across processes/input row order.
- [ ] Prove each seed has one draw identity and exact realized outcomes across all five scenarios; prove at least a bounded synthetic set of different seeds may realize different incidence, without asserting every seed must differ.
- [ ] Prove `p=0.022710` is used as Bernoulli probability and no assertion forces per-seed realized incidence to equal it.
- [ ] Prove total repeat purchases equal retained customers, purchases/customer equals realized incidence, and opportunity conversion is `NaN` with `opportunity_conversion_applicable=False`.
- [ ] Prove scenario ID is absent from seed derivation and that population ID/hash/customer ID/order canonicalization are included.
- [ ] Add a boundary test that imports/monkeypatches fitting and alpha-calibration entry points to fail if called.
- [ ] Run RED, implement SHA-256-derived deterministic NumPy seed and one canonical customer-ordered Bernoulli vector per seed, and materialize scenario memberships by reference/copy without redrawing.
- [ ] Run GREEN and deterministic fresh-process regression.
- [ ] Commit only Task 3 files with `feat(evaluation): add cohort Bernoulli comparator`.

## Task 4: Protected Phase 5D Reuse and Reconciliation

**Files:**

- Modify: `src/sme_sim/simulation/comparative_evaluation.py`
- Create: `tests/test_comparative_phase5d_reuse.py`
- Update: `.superpowers/sdd/2026-11-18-comparative-baseline-and-delivery-ablation/progress.md`

**Interfaces:**

```python
def load_full_model_reference_rows(
    root: Path,
    config: ComparativeEvaluationConfig,
) -> pd.DataFrame: ...

def reconcile_full_model_reference(
    rows: pd.DataFrame,
    *,
    canonical_results: pd.DataFrame,
    phase5d_manifest: Mapping[str, object],
) -> FullModelReuseAudit: ...
```

- [ ] Write failing tests for exactly 150 unique scenario-seed rows, exact five scenarios and 30 seeds, no missing/duplicate rows, exact population hash/count, horizon, regime/alpha, theta price ID/value/provenance, delivery sensitivity, engine/config identity, and complete/integrity status.
- [ ] Add reconciliation tests for P0_D0 mean against protected machine-readable Phase 5F evidence and for exact reused row metrics against the Phase 5D run matrix.
- [ ] Add one rejection test per identity family: scenario, seed, population, engine/config, regime/alpha, price, delivery, horizon, completeness, and source hash.
- [ ] Instrument `run_simulation()` to raise in reuse tests and prove success never invokes it; prove reconciliation failure raises a hard error rather than triggering fallback execution.
- [ ] Run RED, implement read-only filter/reconciliation, and retain per-row source artifact identity/hash and `execution_source=phase5d_reuse`.
- [ ] Run GREEN plus Phase 5D/5F synthesis regressions.
- [ ] Commit only Task 4 files with `feat(evaluation): reconcile protected full-model evidence`.

## Task 5: Atomic, Resumable Delivery-Ablation Campaign

**Files:**

- Modify: `src/sme_sim/simulation/comparative_evaluation.py`
- Create: `tests/test_comparative_ablation_runner.py`
- Update: `.superpowers/sdd/2026-11-18-comparative-baseline-and-delivery-ablation/progress.md`

**Interfaces:**

```python
def ablation_execution_identity(
    *,
    production_trajectory_identity: str,
    comparator_id: str,
    scenario_id: str,
    seed: int,
) -> str: ...

def validate_ablation_payload(
    payload: Mapping[str, object],
    expected: ExpectedAblationExecution,
) -> None: ...

def execute_ablation_run(
    context: Phase5CExecutionContext,
    scenario: ComparativeScenario,
    seed: int,
) -> Mapping[str, object]: ...

def run_ablation_campaign(
    root: Path,
    config: ComparativeEvaluationConfig,
    context: Phase5CExecutionContext,
) -> AblationCampaignResult: ...
```

- [ ] Write failing integration tests that prepare the existing protected population/config through the Phase 5 execution context and bind only the exact approved regime, alpha, theta price, delivery sensitivity, scenario, seed, horizon, trace `NONE`, and ablation comparator ID.
- [ ] Test the evaluation identity is deterministic and derived from protected production trajectory identity plus explicit comparator/scenario/seed, while pairing identity is preserved separately.
- [ ] Test complete matching JSON is resumed without engine invocation; partial, malformed, checksum-invalid, or identity-incompatible JSON is rejected and replaced only after a successful rerun.
- [ ] Test sibling-temporary atomic replacement preserves an existing valid destination on pre-replacement failure and cleans temporary files safely.
- [ ] Test successful rows contain primary/secondary metrics, reconciliation fields, runtime, available memory evidence, completion status, hashes, and explicit `delivery_state_update_policy=SUPPRESS_BEHAVIOURAL_EXPERIENCE_ONLY`.
- [ ] Test exactly 150 executions are planned, no unsupported scenario/seed can enter the campaign, and the production full-model entry point is never called by this campaign.
- [ ] Run RED, reuse `prepare_phase5c_execution`, existing atomic I/O, and existing Windows memory helper where available. Do not add psutil or another dependency.
- [ ] Call only the explicit evaluation-only `run_delivery_state_ablation(prepared)` entry point for new simulations. Persist each completed payload before advancing.
- [ ] Run GREEN plus Phase 5C/5D resume, atomic I/O, engine, and performance-helper regressions.
- [ ] Commit only Task 5 files with `feat(evaluation): add resumable delivery ablation campaign`.

## Task 6: Canonical Analysis, Capability Table, Manifest, and Report

**Files:**

- Modify: `src/sme_sim/simulation/comparative_evaluation.py`
- Modify: `src/sme_sim/simulation/__init__.py`
- Create: `tests/test_comparative_evaluation_reporting.py`
- Modify after real success only: `README.md`
- Modify after real success only: `docs/assumptions.md`
- Update: `.superpowers/sdd/2026-11-18-comparative-baseline-and-delivery-ablation/progress.md`

**Interfaces:**

```python
def summarize_comparative_rows(rows: pd.DataFrame) -> pd.DataFrame: ...
def build_capability_comparison() -> pd.DataFrame: ...
def render_comparative_report(evidence: ComparativeEvidence) -> str: ...
def run_comparative_evaluation(root: Path, config_path: Path) -> Mapping[str, object]: ...
def main(argv: Sequence[str] | None = None) -> int: ...
```

- [ ] Write failing tests for deterministic descriptive summaries by representation/scenario using the repository's Monte Carlo statistics and vocabulary.
- [ ] Test the cohort `NaN` opportunity conversion survives CSV round-trip with applicability false and renders as “not applicable,” not zero.
- [ ] Test the capability table has predeclared representation capabilities only and contains no score, rank, winner, recommendation, or accuracy claim.
- [ ] Test report text distinguishes protected simulated reference from empirical probability; full-model reuse from new execution; corresponding-event CRN from post-divergence equality; and null delivery-ablation evidence from universal delivery irrelevance.
- [ ] Test manifest includes exact row counts, execution counts, protected before/after hashes, configuration identity, source hashes, output hashes, runtime accounting, resume accounting, and explicit no-fit/no-recalibration/no-Phase5-rerun declarations.
- [ ] Test CLI refuses to write outputs until protected input, alignment, and full-reference reconciliation gates all pass.
- [ ] Run RED, implement deterministic assembly/writers/reporting using existing atomic text/CSV helpers, then run GREEN.
- [ ] Add the CLI command to README only after the real run succeeds; state that it reads protected Phase 5 evidence and executes only the evaluation ablation.
- [ ] Document `0.022710` as a protected 364-day simulated alignment reference and the two-field ablation boundary in `docs/assumptions.md`.
- [ ] Commit only Task 6 version-controlled files with `feat(evaluation): report comparative evidence`.

## Task 7: Real Bounded Evaluation, Full Verification, and Independent Review

**Files:**

- Generated only: `outputs/evaluation/**`
- Generated only: `outputs/reports/comparative_baseline_and_ablation_evaluation.md`
- Modify only if a reviewed implementation defect requires a narrow RED -> GREEN fix: Task 1–6 code/tests/docs
- Update: `.superpowers/sdd/2026-11-18-comparative-baseline-and-delivery-ablation/progress.md`

- [ ] Run all focused comparative tests and the relevant engine/Phase 5 regressions in the repository-approved environment.
- [ ] Compute and record protected before-hashes; compare them with the version-controlled expected registry before any simulation.
- [ ] Run the comparative CLI once. It must load 150 protected full-model rows, generate 30 cohort draw vectors/150 analytical memberships, and execute or resume exactly 150 ablation rows.
- [ ] Verify the cohort acceptance rule: within every seed all five scenarios have the same vector identity and realized outcomes; across seeds realized incidence is allowed to vary; no seed is required to equal `0.022710` exactly.
- [ ] Verify ablation artifacts have exact config/parameter/population identities, successful reconciliation, explicit evaluation identity, preserved pairing identity, and no production-reference execution.
- [ ] Verify generated row counts, unique keys, missing-value semantics, summary/report consistency, runtime accounting, and output hashes.
- [ ] Recompute protected after-hashes and require byte-identical equality for every protected input.
- [ ] Run the complete pytest suite with the repository-established Python 3.12 environment and writable explicit `--basetemp`; preserve any already-approved expected numerical warning as a warning rather than a new failure.
- [ ] Perform an independent scoped whole-branch review for field-specific state suppression, structural delivery effects, production identity parity, CRN wording/evidence, cohort draw semantics, full-reference no-rerun enforcement, atomic resume, NA metrics, hash protection, and claim boundaries.
- [ ] If a Critical/Important implementation defect is found, add a focused failing test, apply only the narrow fix, rerun affected evidence if outputs change, rerun full pytest and hashes, and repeat review. Stop if a fix would change frozen methodology.
- [ ] Commit only any required version-controlled fix/review documentation and the progress ledger. Do not commit generated real-data/evaluation outputs.

## Final Completion Evidence

The implementation completion report must include:

- files and commits;
- focused and full pytest results plus runtime/environment;
- protected before/after hash result;
- exact 150/150/150 analytical row accounting for full reuse, cohort memberships, and ablation results;
- zero full-model reruns;
- cohort probability provenance and within-seed/cross-seed acceptance evidence;
- field-specific ablation characterization/parity result;
- corresponding-event CRN result and documented downstream divergence policy;
- production engine identity/metric parity result;
- resume/failure/retry accounting;
- runtime and available memory evidence by representation;
- canonical summary, capability table, manifest, and report paths;
- independent review findings and any permitted fixes;
- confirmations that no alpha calibration, behavioural refit, parameter mutation, Phase 5 rerun, model selection, expert assessment, or thesis rewrite occurred.

STOP after this bounded comparative evaluation. Do not begin expert assessment or any subsequent thesis phase automatically.
