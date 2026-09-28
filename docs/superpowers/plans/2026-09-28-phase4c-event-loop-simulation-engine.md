# Phase 4C Event-Loop Microsimulation Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a deterministic, lightweight event-loop microsimulation engine that consumes the protected Phase 4B handoff, preserves Phase 4A semantics, and produces reproducible 52-week smoke-run results without calibration, scenario research, or later-phase verification.

**Architecture:** Use one global `heapq` min-heap ordered by `(event_time, event_priority, agent_id, event_sequence, event_id)`, immutable customer state, and exactly one live opportunity stream per customer. Bind every run to one approved Phase 4B opportunity member and its matching alpha, reuse a shared Phase 4B/4C opportunity-wait primitive, keep keyed RNG domains isolated, and aggregate exactly 52 half-open weekly bins without reporting events.

**Tech Stack:** Python 3.12, standard-library `dataclasses`, `enum`, `hashlib`, `heapq`, `json`, `math`, `pathlib`, and `typing`; existing NumPy, pandas, PyYAML, statsmodels artifacts, and pytest; no ABM framework or new dependency.

**Spec:** `docs/superpowers/specs/2026-09-28-phase4c-event-loop-simulation-engine-design.md`

## Global Constraints

- Repository-root `AGENTS.md` applies; preserve frozen Phase 1B–4B methodology, evidence boundaries, deterministic seeds, and protected user changes.
- Treat Phase 4A semantics, Phase 3D policy, and Phase 4B Stage C handoff/artifacts as read-only authorities; never refit, recalibrate, repair, or overwrite them.
- Production execution accepts only the four approved opportunity registry members and the alpha bound to that exact member.
- Production price sensitivity accepts only the approved named zero/reference entry until a separately approved nonzero price registry exists.
- Reuse/extract one approved opportunity-wait primitive so Phase 4B and Phase 4C cannot drift; exact parity is required for all four opportunity members.
- Use the behavioural interval `[T0, T0 + 364 days)` and materialize exactly 52 bins `[0,7)`, ..., `[357,364)`; an event at day `364.0` is excluded.
- Production heap events are limited to `DELIVERY_REALIZATION` and `PURCHASE_OPPORTUNITY`; reporting creates no event or behavioural decision.
- At equal timestamps, all deliveries precede opportunities; same-agent deliveries use originating purchase sequence then stable purchase identity.
- Maintain exactly one live future opportunity stream per customer and reject stale, duplicate, overlapping, or ineligible opportunity events before any Bernoulli draw.
- Preserve missing delivery experience as distinct from observed zero; its utility contribution is zero only while the availability flag remains false.
- Keep `A = E + D`, require `A > 0`, resample deterministically up to the approved 100 attempts, and never clamp.
- Keep the population closed; use `customer_unique_id` as persistent identity and do not add acquisition, churn removal, or competitor behaviour.
- Use natural unstandardized inputs and named, protected behavioural values only; no hidden model fitting, alpha calibration, parameter selection, or nonzero price assumption.
- Generated smoke outputs remain Git-ignored and may not directly alias or hard-link any protected input.
- Phase 4C stops at implementation, normal correctness tests, and deterministic smoke evidence; no Phase 4D stress campaign, Phase 5 matrix, 30-seed research experiment, or automatic regime selection.
- Preserve the existing staged `AGENTS.md` user modification: do not edit, restore, unstage, or include it in any Phase 4C commit.
- Execute every task with focused RED → GREEN TDD, relevant regressions, an intended-files-only commit, and a progress-ledger update.

## Review Focus

1. **Protected-path aliases:** reject both direct path equality and hard-link/same-file aliases before any output is opened; Task 1 pins both cases.
2. **Floating endpoint precision:** admit every event with `0.0 <= t < 364.0`, reject exactly `364.0`, and map accepted events to weeks 1–52 without a week 53; Tasks 7 and 9 pin boundary-adjacent values.
3. **Same-agent delivery collisions:** stable purchase-sequence/purchase-ID order must determine the final lagged state before a same-time opportunity; Tasks 3 and 6 pin insertion-order independence.
4. **Opportunity-process drift:** the production scheduler must exactly match the shared Phase 4B reference scheduling path for all four regimes and renewal branches; Task 4 pins sequence parity.
5. **Observability settings affecting randomness:** trace level, output path, and aggregation settings must not alter trajectory/pairing identities or draws; Task 8 pins cross-setting replay equality.

---

## File Structure

### New production modules

- `src/sme_sim/simulation/engine_config.py` — strict Phase 4C configuration, clock, trace, price gate, and protected-path declarations.
- `src/sme_sim/simulation/handoff.py` — read-only hash validation and immutable binding of one approved Phase 4B regime, alpha, delivery sensitivity, and cohort.
- `src/sme_sim/simulation/runtime_state.py` — compact runtime agent store, initialization conversion, purchase records, and deterministic purchase identity.
- `src/sme_sim/simulation/event_queue.py` — global deterministic heap and one-live-opportunity bookkeeping.
- `src/sme_sim/simulation/opportunity_scheduler.py` — initial/successor opportunity scheduling over the shared wait primitive.
- `src/sme_sim/simulation/decision_runtime.py` — opportunity validation, probability evaluation, keyed Bernoulli decision, and successful-repeat transition.
- `src/sme_sim/simulation/delivery_runtime.py` — coherent pair selection, scenario transformation, pending-delivery linkage, and realization.
- `src/sme_sim/simulation/results.py` — immutable weekly/run/result types and schema validation.
- `src/sme_sim/simulation/reporting.py` — behavioural-neutral 52-week accumulation and canonical denominator calculations.
- `src/sme_sim/simulation/engine_rng.py` — run identities and isolated keyed RNG-domain facade.
- `src/sme_sim/simulation/trace.py` — optional bounded traces that cannot affect trajectory.
- `src/sme_sim/simulation/engine.py` — orchestration of initialization, queue dispatch, state transitions, and result assembly.
- `src/sme_sim/simulation/engine_runner.py` — protected smoke-run entry point and generated-artifact writer.

### Existing production modules modified

- `src/sme_sim/simulation/opportunity.py` — extract the shared wait-duration primitive without changing Phase 4B observable behaviour.
- `src/sme_sim/simulation/__init__.py` — export only stable Phase 4C public interfaces after they exist.
- `README.md`, `docs/assumptions.md`, `docs/data_dictionary.md` — document implemented Phase 4C behaviour and boundaries after verification.

### New version-controlled configuration

- `configs/simulation_engine.yaml` — exact 364-day clock, trace defaults, protected input paths/hashes, allowed registry IDs, zero-price gate, and smoke-output paths; no copied fitted values.

### New tests

- `tests/test_simulation_engine_config.py`
- `tests/test_simulation_handoff.py`
- `tests/test_simulation_runtime_state.py`
- `tests/test_simulation_event_queue.py`
- `tests/test_simulation_opportunity_scheduler.py`
- `tests/test_simulation_decision_runtime.py`
- `tests/test_simulation_delivery_runtime.py`
- `tests/test_simulation_reporting.py`
- `tests/test_simulation_reproducibility.py`
- `tests/test_simulation_trace.py`
- `tests/test_simulation_engine.py`
- `tests/test_simulation_engine_runner.py`

## Task 1: Production Configuration, Protected Handoff, and Regime Binding

**Files:**
- Create: `configs/simulation_engine.yaml`
- Create: `src/sme_sim/simulation/engine_config.py`
- Create: `src/sme_sim/simulation/handoff.py`
- Create: `tests/test_simulation_engine_config.py`
- Create: `tests/test_simulation_handoff.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: `load_simulation_semantics(path)`, `load_simulation_calibration_config(path)`, the Phase 3D policy, Phase 4B handoff manifest, and protected artifact bytes.
- Produces: `TraceLevel`, `SimulationEngineConfig`, `BoundOpportunityRegime`, `BoundPriceSensitivity`, `BoundDeliverySensitivity`, `ValidatedSimulationHandoff`, `load_simulation_engine_config(path)`, `load_and_validate_handoff(config, repository_root)`, `hash_protected_inputs(paths)`, and `validate_output_isolation(outputs, protected_inputs)`.

- [ ] **Step 1: Write failing strict-configuration tests**

  Add tests proving the committed config validates only: version 1; 364 half-open days; 7-day bins; 52 periods; `global_min_heap`; the exact four registry IDs; named zero/reference price sensitivity; declared trace limits; and protected/generated paths. Assert unknown fields, 365 days, reporting events, a fifth regime, and arbitrary nonzero production `theta_price` raise `SimulationEngineConfigError`.

- [ ] **Step 2: Run configuration tests and verify RED**

  Run: `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_engine_config.py -v`

  Expected: FAIL because `engine_config` and the configuration file do not exist.

- [ ] **Step 3: Implement the immutable configuration contract**

  Define:

  ```python
  class TraceLevel(str, Enum): ...
  @dataclass(frozen=True)
  class ClockConfig: ...
  @dataclass(frozen=True)
  class TraceConfig: ...
  @dataclass(frozen=True)
  class ProtectedArtifactSpec: ...
  @dataclass(frozen=True)
  class PriceSensitivitySpec: ...
  @dataclass(frozen=True)
  class SimulationEngineConfig: ...
  def load_simulation_engine_config(path: str | Path) -> SimulationEngineConfig: ...
  ```

  Store paths and expected SHA-256 values, not copied alphas or delivery coefficients. Production price validation accepts exactly `theta_price = 0.0` with the approved zero/reference registry identity and provenance.

- [ ] **Step 4: Write failing handoff/integrity tests**

  Cover: hash mismatch; direct output alias; hard-link alias (`os.path.samefile`); unresolved handoff; wrong cohort ID/count/T0; alpha/member mismatch; nearest-member substitution attempt; nuisance refit intercept offered as alpha; delivery coefficient not matching named `central_refit`; and accepted exact binding for each approved registry member.

- [ ] **Step 5: Run handoff tests and verify RED**

  Run: `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_handoff.py -v`

  Expected: FAIL because `handoff` interfaces do not exist.

- [ ] **Step 6: Implement read-only binding and integrity checks**

  Define immutable bindings and functions:

  ```python
  @dataclass(frozen=True)
  class BoundOpportunityRegime: ...
  @dataclass(frozen=True)
  class BoundPriceSensitivity: ...
  @dataclass(frozen=True)
  class BoundDeliverySensitivity: ...
  @dataclass(frozen=True)
  class ValidatedSimulationHandoff: ...
  def hash_protected_inputs(paths: Iterable[Path]) -> Mapping[Path, str]: ...
  def validate_output_isolation(outputs: Iterable[Path], protected_inputs: Iterable[Path]) -> None: ...
  def load_and_validate_handoff(config: SimulationEngineConfig, repository_root: Path) -> ValidatedSimulationHandoff: ...
  ```

  Bind alpha only from the chosen handoff record, retain the full-precision artifact value, require Stage C acceptance flags, and reject all silent repair/default paths.

- [ ] **Step 7: Run Task 1 tests and relevant upstream regressions**

  Run: `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_engine_config.py tests/test_simulation_handoff.py tests/test_simulation_semantics.py tests/test_simulation_calibration.py -v`

  Expected: PASS; upstream Phase 4A/4B tests unchanged.

- [ ] **Step 8: Commit intended files only and update the ledger**

  Commit message: `feat: bind phase4c engine configuration and handoff`

## Task 2: Runtime Agent Store, Initialization, and Purchase Identity

**Files:**
- Create: `src/sme_sim/simulation/runtime_state.py`
- Create: `tests/test_simulation_runtime_state.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: `ValidatedSimulationHandoff`, `BoundOpportunityRegime`, existing immutable `CustomerState`, and `state_from_initialization_row` where semantics match.
- Produces: `AgentStore`, `InitializedPopulation`, `PurchaseRecord`, `initialize_population(frame, handoff, regime)`, and `make_purchase_id(run_identity, agent_id, repeat_sequence)`.

- [ ] **Step 1: Write failing initialization tests**

  Assert exact T0 conversion to day `0.0`, negative historical times retained, regime-specific eligibility chosen, initial opportunity sequence/repeat count zero, unique `customer_unique_id`, exact cohort/hash/count agreement, finite lagged delivery iff available, and rejection of post-T0/label fields or malformed state.

- [ ] **Step 2: Write failing deterministic purchase-ID tests**

  Assert identical inputs replay exactly, a changed run identity/agent/sequence changes the ID, and IDs sort consistently with the integer originating purchase sequence used for same-time delivery ordering.

- [ ] **Step 3: Run tests and verify RED**

  Run: `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_runtime_state.py -v`

  Expected: FAIL because runtime state interfaces do not exist.

- [ ] **Step 4: Implement compact state storage and one-way initialization**

  Define:

  ```python
  @dataclass(frozen=True)
  class PurchaseRecord: ...
  @dataclass(frozen=True)
  class InitializedPopulation: ...
  class AgentStore:
      def get(self, agent_id: str) -> CustomerState: ...
      def replace(self, state: CustomerState) -> None: ...
      def __len__(self) -> int: ...
  def initialize_population(frame: pd.DataFrame, handoff: ValidatedSimulationHandoff, regime: BoundOpportunityRegime) -> InitializedPopulation: ...
  def make_purchase_id(run_identity: str, agent_id: str, repeat_sequence: int) -> str: ...
  ```

  Keep pandas outside the event loop after initialization; do not reconstruct the cohort or read outcomes.

- [ ] **Step 5: Run Task 2 and state-transition regressions**

  Run: `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_runtime_state.py tests/test_simulation_state.py -v`

  Expected: PASS.

- [ ] **Step 6: Commit intended files only and update the ledger**

  Commit message: `feat: initialize phase4c runtime agents`

## Task 3: Global Priority Queue and Deterministic Event Ordering

**Files:**
- Create: `src/sme_sim/simulation/event_queue.py`
- Create: `tests/test_simulation_event_queue.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: existing `SimulationEvent`, `EventType`, and frozen event priorities.
- Produces: `GlobalEventQueue`, `LiveOpportunityError`, `schedule_opportunity(event)`, `schedule_delivery(event)`, `pop()`, `peek()`, `clear_live_opportunity(event)`, and queue diagnostics.

- [ ] **Step 1: Write failing heap-order tests**

  Assert ordering by the full frozen key, delivery before opportunity at equal time, same-agent delivery order by originating purchase sequence then stable purchase ID regardless of insertion order, and exclusion of reporting-boundary events from the production queue.

- [ ] **Step 2: Write failing one-live-stream tests**

  Assert a second live opportunity for one customer raises, stale event IDs raise on pop/clear, successful clear permits exactly one successor, and delivery events do not alter the live-opportunity registry.

- [ ] **Step 3: Run tests and verify RED**

  Run: `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_event_queue.py -v`

  Expected: FAIL because `GlobalEventQueue` does not exist.

- [ ] **Step 4: Implement the production heap wrapper**

  Define:

  ```python
  class GlobalEventQueue:
      def schedule_opportunity(self, event: SimulationEvent) -> None: ...
      def schedule_delivery(self, event: SimulationEvent) -> None: ...
      def pop(self) -> SimulationEvent: ...
      def peek(self) -> SimulationEvent | None: ...
      def clear_live_opportunity(self, event: SimulationEvent) -> None: ...
      def __len__(self) -> int: ...
  ```

  Use `heapq`; do not depend on insertion order, mutable payload ordering, or Python object identity.

- [ ] **Step 5: Run Task 3 and existing event-contract regressions**

  Run: `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_event_queue.py tests/test_simulation_events.py -v`

  Expected: PASS.

- [ ] **Step 6: Commit intended files only and update the ledger**

  Commit message: `feat: add deterministic phase4c event queue`

## Task 4: Opportunity Scheduling and Exact Phase 4B Parity

**Files:**
- Modify: `src/sme_sim/simulation/opportunity.py`
- Create: `src/sme_sim/simulation/opportunity_scheduler.py`
- Create: `tests/test_simulation_opportunity_scheduler.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: `BoundOpportunityRegime`, `GlobalEventQueue`, `CustomerState`, `RandomStreamKey`, and the existing Phase 4B `draw_next_opportunity_time` reference path.
- Produces: shared `draw_opportunity_wait_days(member, key)`, unchanged public `draw_next_opportunity_time(member, eligibility_time, key)`, and `OpportunityScheduler` methods for initial/no-purchase/post-purchase scheduling.

- [ ] **Step 1: Write failing shared-primitive characterization tests**

  Freeze the current `draw_next_opportunity_time` outputs for shifted and periodic fixtures, including strictly positive shifted waits. Assert extracting the primitive cannot alter existing Phase 4B results.

- [ ] **Step 2: Write failing scheduler semantics tests**

  Assert initial base `max(0.0, eligibility_not_before)`, no-purchase renewal from current opportunity time without cooldown, purchase renewal from `purchase_time + cooldown`, no opportunity before eligibility, and one successor stream.

- [ ] **Step 3: Write failing exact parity tests for all four registry members**

  Parameterize `shifted_c7_m30`, `shifted_c14_m60`, `periodic_c7_i30`, and `periodic_c14_i60`. With identical agent/seed/domain/sequence/base, compare raw opportunity timestamps from the Phase 4B reference loop and Phase 4C scheduler exactly; separately compare endpoint-filtered fixtures with no event exactly at the boundary.

- [ ] **Step 4: Run tests and verify RED**

  Run: `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_opportunity_scheduler.py -v`

  Expected: FAIL because the shared primitive and scheduler do not exist.

- [ ] **Step 5: Extract the common wait primitive without changing Phase 4B semantics**

  Define:

  ```python
  def draw_opportunity_wait_days(member: OpportunityMember, key: RandomStreamKey) -> float: ...
  ```

  Refactor `draw_next_opportunity_time` to add this exact wait to its timestamp. Preserve the inverse-CDF expression, float epsilon rule, periodic interval, draw key, and errors.

- [ ] **Step 6: Implement the production scheduler wrapper**

  Define:

  ```python
  class OpportunityScheduler:
      def schedule_initial(self, state: CustomerState) -> SimulationEvent: ...
      def schedule_after_no_purchase(self, state: CustomerState, event_time: float) -> SimulationEvent: ...
      def schedule_after_purchase(self, state: CustomerState, purchase_time: float) -> SimulationEvent: ...
  ```

  Convert days-from-T0 only at the wrapper boundary and use the same `RandomStreamKey` semantics as the approved reference.

- [ ] **Step 7: Run Task 4 plus all Phase 4B opportunity/calibration tests**

  Run: `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_opportunity_scheduler.py tests/test_simulation_opportunity.py tests/test_simulation_baseline_calibration.py -v`

  Expected: PASS with characterization fixtures unchanged.

- [ ] **Step 8: Commit intended files only and update the ledger**

  Commit message: `feat: preserve calibrated opportunity scheduling semantics`

## Task 5: Conditional Purchase Execution and State Transitions

**Files:**
- Create: `src/sme_sim/simulation/decision_runtime.py`
- Create: `tests/test_simulation_decision_runtime.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: `CustomerState`, `SimulationEvent`, bound alpha/price/delivery values, existing `evaluate_conditional_decision_probability`, state transitions, scheduler, and keyed RNG.
- Produces: immutable `ScenarioInputs`, `OpportunityOutcome`, and `process_opportunity_event(...)`.

- [ ] **Step 1: Write failing validation and no-draw tests**

  Assert wrong type/agent/sequence/live ID, event before eligibility, non-finite utility, or event outside `[0,364)` fails before purchase RNG is called. Use a counting RNG seam to prove zero Bernoulli draws for invalid/ineligible events.

- [ ] **Step 2: Write failing probability and transition tests**

  Assert one eligible event makes exactly one keyed purchase draw, missing delivery contributes zero without becoming observed zero, named scenario price exposure is immutable, failure leaves repeat/history/purchase eligibility unchanged, and success increments repeat count, transitions first purchase to returning, records deterministic purchase ID, and resets cooldown eligibility.

- [ ] **Step 3: Run tests and verify RED**

  Run: `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_decision_runtime.py -v`

  Expected: FAIL because runtime decision interfaces do not exist.

- [ ] **Step 4: Implement one-opportunity processing**

  Define:

  ```python
  @dataclass(frozen=True)
  class ScenarioInputs: ...
  @dataclass(frozen=True)
  class OpportunityOutcome: ...
  def process_opportunity_event(
      event: SimulationEvent,
      state: CustomerState,
      *,
      regime: BoundOpportunityRegime,
      scenario: ScenarioInputs,
      run_identity: str,
  ) -> OpportunityOutcome: ...
  ```

  Keep scheduling orchestration outside the pure processor; return the updated state and optional `PurchaseRecord` so Tasks 6/9 can schedule delivery and the successor opportunity exactly once.

- [ ] **Step 5: Run Task 5 and existing decision/state regressions**

  Run: `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_decision_runtime.py tests/test_simulation_decision.py tests/test_simulation_state.py -v`

  Expected: PASS.

- [ ] **Step 6: Commit intended files only and update the ledger**

  Commit message: `feat: execute conditional purchase opportunities`

## Task 6: Delivery Scheduling, Pending Deliveries, and Realization

**Files:**
- Create: `src/sme_sim/simulation/delivery_runtime.py`
- Create: `tests/test_simulation_delivery_runtime.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: `PurchaseRecord`, Phase 4B coherent delivery-reference rows/sampler/transformer, `SimulationEvent`, `CustomerState`, and keyed RNG.
- Produces: `PendingDeliveryRegistry`, `DeliveryScheduler`, `schedule_delivery_for_purchase(...)`, and `realize_delivery_event(...)`.

- [ ] **Step 1: Write failing generation tests**

  Assert successful purchase samples a whole historical `(E,D)` pair, applies the scenario transform, preserves `A=E+D`, requires `A>0`, uses deterministic attempt-specific keys, stops after 100 failed attempts, never clamps, and links event/payload to the deterministic purchase ID and sequence.

- [ ] **Step 2: Write failing pending/realization tests**

  Assert multiple pending deliveries coexist, no delivery value leaks into state before realization, unknown/duplicate realization fails, and realization updates only the signed lagged state and availability while reconciling the exact purchase.

- [ ] **Step 3: Write failing same-time collision tests**

  Insert two or more deliveries for one customer in every permutation plus an opportunity at the same timestamp. Assert deliveries execute in originating purchase-sequence/purchase-ID order, the final delivery defines lagged state, and only then does the opportunity observe it.

- [ ] **Step 4: Run tests and verify RED**

  Run: `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_delivery_runtime.py -v`

  Expected: FAIL because runtime delivery interfaces do not exist.

- [ ] **Step 5: Implement delivery scheduling and reconciliation**

  Define:

  ```python
  class PendingDeliveryRegistry: ...
  class DeliveryScheduler: ...
  def schedule_delivery_for_purchase(purchase: PurchaseRecord, ...) -> SimulationEvent: ...
  def realize_delivery_event(event: SimulationEvent, state: CustomerState, pending: PendingDeliveryRegistry) -> CustomerState: ...
  ```

  Keep the immutable payload minimal and validate source purchase ID/time/sequence on both insertion and realization.

- [ ] **Step 6: Run Task 6 and Phase 4A/4B delivery regressions**

  Run: `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_delivery_runtime.py tests/test_simulation_events.py tests/test_simulation_delivery_calibration.py -v`

  Expected: PASS.

- [ ] **Step 7: Commit intended files only and update the ledger**

  Commit message: `feat: schedule and realize simulated deliveries`

## Task 7: Weekly Aggregation, Canonical Metrics, and SimulationResult

**Files:**
- Create: `src/sme_sim/simulation/results.py`
- Create: `src/sme_sim/simulation/reporting.py`
- Create: `tests/test_simulation_reporting.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: accepted opportunity outcomes, purchase records, delivery events, population count, protected/run identities, and invariant diagnostics.
- Produces: `WeeklyMetrics`, `RunMetrics`, `SimulationDiagnostics`, `SimulationResult`, and `WeeklyAccumulator`.

- [ ] **Step 1: Write failing half-open horizon tests**

  Assert `0.0` and `6.999...` map to week 1, `7.0` to week 2, `363.999...` to week 52, and exactly `364.0` is rejected. Assert exactly 52 rows materialize even when weeks are empty and no week 53 can be produced.

- [ ] **Step 2: Write failing denominator/metric tests**

  Assert opportunity count is realized eligible opportunities, purchase count is successful repeats, retention is unique retained initial customers divided by initial customers, `opportunity_to_purchase_conversion_rate` is purchases/opportunities, and purchases per customer is purchases/initial customers. Assert zero denominators yield the specified undefined/null representation rather than conflation.

- [ ] **Step 3: Write failing schema and conservation tests**

  Assert immutable result metadata includes run/trajectory/pairing identities, regime/cohort/artifact provenance, 52 weekly rows, aggregate metrics, warnings, invariant summary, and no historical outcomes or fitted nuisance intercept.

- [ ] **Step 4: Run tests and verify RED**

  Run: `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_reporting.py -v`

  Expected: FAIL because reporting/result interfaces do not exist.

- [ ] **Step 5: Implement compact accumulation and typed results**

  Define:

  ```python
  @dataclass(frozen=True)
  class WeeklyMetrics: ...
  @dataclass(frozen=True)
  class RunMetrics: ...
  @dataclass(frozen=True)
  class SimulationDiagnostics: ...
  @dataclass(frozen=True)
  class SimulationResult: ...
  class WeeklyAccumulator:
      def record_opportunity(self, agent_id: str, event_time: float, purchased: bool) -> None: ...
      def record_delivery(self, event_time: float) -> None: ...
      def finalize(self, ...) -> tuple[tuple[WeeklyMetrics, ...], RunMetrics]: ...
  ```

  Do not call the existing inclusive-horizon `summarize_trace` as the production boundary authority.

- [ ] **Step 6: Run Task 7 and existing verification regressions**

  Run: `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_reporting.py tests/test_simulation_verification.py -v`

  Expected: PASS; prior inclusive helper remains unchanged and the new half-open production contract is explicit.

- [ ] **Step 7: Commit intended files only and update the ledger**

  Commit message: `feat: aggregate phase4c weekly simulation results`

## Task 8: RNG Domains, Run Identities, Trace Levels, and Replay

**Files:**
- Create: `src/sme_sim/simulation/engine_rng.py`
- Create: `src/sme_sim/simulation/trace.py`
- Create: `tests/test_simulation_reproducibility.py`
- Create: `tests/test_simulation_trace.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: repository keyed RNG utilities, validated configuration/handoff/scenario metadata, and processed engine events/outcomes.
- Produces: `RunIdentities`, `derive_run_identities(...)`, `EngineRandomService`, `TraceRecord`, and `TraceCollector`.

- [ ] **Step 1: Write failing run-identity tests**

  Assert identical behavioural inputs reproduce run, trajectory, and pairing IDs; a seed/regime/behavioural scenario changes trajectory identity; a scenario lever changes trajectory but preserves pairing identity where CRN pairing is intended; wall-clock time, output path, trace level, trace cap, and formatting do not change trajectory or pairing identity.

- [ ] **Step 2: Write failing RNG-domain tests**

  Assert separate deterministic domains for opportunity wait, purchase decision, delivery-reference selection, and delivery-resample attempt; adding a draw in one domain does not alter another; keys include agent and appropriate sequence/purchase identity; exact replay returns identical draws.

- [ ] **Step 3: Write failing trace-invariance tests**

  Compare `NONE`, `SUMMARY`, `DEBUG_SAMPLE`, and bounded `FULL` on the same synthetic run. Assert identical trajectories/aggregates and only observability differs; assert debug sampling is deterministic and full trace enforces its configured cap explicitly.

- [ ] **Step 4: Run tests and verify RED**

  Run: `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_reproducibility.py tests/test_simulation_trace.py -v`

  Expected: FAIL because RNG facade and trace interfaces do not exist.

- [ ] **Step 5: Implement hash-based identities and domain facade**

  Define:

  ```python
  @dataclass(frozen=True)
  class RunIdentities: ...
  def derive_run_identities(...) -> RunIdentities: ...
  class EngineRandomService: ...
  ```

  Canonicalize immutable inputs before hashing and never use process hash randomization or wall-clock timestamps.

- [ ] **Step 6: Implement behavioural-neutral traces**

  Define:

  ```python
  @dataclass(frozen=True)
  class TraceRecord: ...
  class TraceCollector:
      def record(self, record: TraceRecord) -> None: ...
      def records(self) -> tuple[TraceRecord, ...]: ...
  ```

  Trace code receives already-determined events/outcomes and cannot request random numbers or mutate state.

- [ ] **Step 7: Run Task 8 and random-utility regressions**

  Run: `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_reproducibility.py tests/test_simulation_trace.py tests/test_random_utils.py -v`

  Expected: PASS.

- [ ] **Step 8: Commit intended files only and update the ledger**

  Commit message: `feat: isolate phase4c randomness and traces`

## Task 9: Integrated Smoke Engine, Guarded Runner, and Documentation

**Files:**
- Create: `src/sme_sim/simulation/engine.py`
- Create: `src/sme_sim/simulation/engine_runner.py`
- Create: `tests/test_simulation_engine.py`
- Create: `tests/test_simulation_engine_runner.py`
- Modify: `src/sme_sim/simulation/__init__.py`
- Modify: `README.md`
- Modify: `docs/assumptions.md`
- Modify: `docs/data_dictionary.md`

**Interfaces:**
- Consumes: every Task 1–8 public interface.
- Produces: `PreparedSimulationRun`, `prepare_simulation_run(...)`, `run_simulation(prepared)`, runner `main(argv=None)`, and generated smoke-result/report artifacts.

- [ ] **Step 1: Write failing integrated event-loop tests**

  Cover a small synthetic cohort with: initial scheduling; failed and successful opportunities; one-live-stream preservation; delivery scheduling/realization; multiple pending deliveries; same-time delivery/opportunity precedence; history transition; closed-population conservation; no future-delivery leakage; day-364 exclusion; and exactly 52 weekly rows.

- [ ] **Step 2: Write failing replay and no-hidden-calibration tests**

  Assert exact replay of result and trace for the same prepared run, different seed changes stochastic trajectory, trace/output settings do not, no statsmodels/fitting/alpha-solver entry point is called, and the engine never reads outcome columns.

- [ ] **Step 3: Write failing runner and integrity tests**

  Assert preparation validates hashes before loading mutable outputs, runner checks hashes again afterward, output aliases/hard links are rejected, only tiny deterministic smoke execution is allowed, all four regimes can be selected explicitly without ranking, nonzero production price sensitivity is rejected, and no Phase 5 matrix/30-seed loop exists.

- [ ] **Step 4: Run tests and verify RED**

  Run: `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_engine.py tests/test_simulation_engine_runner.py -v`

  Expected: FAIL because engine and runner do not exist.

- [ ] **Step 5: Implement the prepared-run API**

  Define:

  ```python
  @dataclass(frozen=True)
  class PreparedSimulationRun: ...
  def prepare_simulation_run(
      *,
      config: SimulationEngineConfig,
      handoff: ValidatedSimulationHandoff,
      initialization: InitializedPopulation,
      delivery_reference: object,
      scenario: ScenarioInputs,
      master_seed: int,
  ) -> PreparedSimulationRun: ...
  def run_simulation(prepared: PreparedSimulationRun) -> SimulationResult: ...
  ```

  The loop pops only while `peek().event_time < 364.0`; delivery dispatch reconciles pending purchase, opportunity dispatch clears liveness before decision, and every valid opportunity schedules exactly one successor even if that successor lies beyond the horizon.

- [ ] **Step 6: Implement the guarded smoke runner**

  Define `main(argv: Sequence[str] | None = None) -> int`. Load config/handoff/initialization/reference read-only, prepare one explicitly requested approved regime/seed/scenario, run the engine, write compact generated outputs, and verify protected hashes afterward. Do not expose scenario-grid, calibration, refit, ranking, or automatic member-selection modes.

- [ ] **Step 7: Run integrated tests and all Phase 4 simulation regressions**

  Run: `..\.venv\Scripts\python.exe -m pytest tests/test_simulation_engine.py tests/test_simulation_engine_runner.py tests/test_simulation_*.py -v`

  Expected: PASS.

- [ ] **Step 8: Execute one deterministic smoke run and inspect outputs**

  Run the runner with its documented synthetic/tiny-smoke flag and one approved registry member. Verify 52 weekly rows, the half-open endpoint, invariant summary, canonical metric names, protected before/after hashes, and no production research comparison.

- [ ] **Step 9: Update documentation only for verified Phase 4C behaviour**

  Record the global heap, continuous-day half-open clock, shared opportunity primitive/parity, same-time ordering, closed population, conditional decision semantics, metric definitions, protected inputs, typed API, zero-price gate, smoke-only status, proxy evidence boundary, and explicit deferral of Phase 4D/5.

- [ ] **Step 10: Run the complete regression suite**

  Run: `..\.venv\Scripts\python.exe -m pytest -v`

  Expected: all existing and new tests PASS. If the project-local launcher is unavailable because of the known sandbox/base-interpreter limitation, use the established compatible Python 3.12 runtime and report it without describing the user's `.venv` as broken.

- [ ] **Step 11: Perform verification-before-completion and an independent whole-branch review**

  Verify the branch against `AGENTS.md`, the Phase 4C specification, this plan, hash integrity, API/schema, one-live-stream invariant, all four parity cases, same-time collision semantics, half-open 364-day boundary, RNG/trace isolation, and absence of Phase 4D/5 work. Only Critical/Important implementation defects receive a focused RED → GREEN fix pass and rerun.

- [ ] **Step 12: Commit intended files only and update the ledger**

  Commit message: `feat: integrate phase4c event-loop simulation engine`

## Expected Public API at Phase 4C Completion

The stable caller-facing surface is:

```python
config = load_simulation_engine_config(config_path)
handoff = load_and_validate_handoff(config, repository_root)
population = initialize_population(initialization_frame, handoff, handoff.opportunity_regime)
scenario = ScenarioInputs(
    price_adjustment=0.0,
    price_sensitivity=handoff.price_sensitivity,
    delivery_sensitivity=handoff.delivery_sensitivity,
    delivery_shift_days=0.0,
)
prepared = prepare_simulation_run(
    config=config,
    handoff=handoff,
    initialization=population,
    delivery_reference=delivery_reference,
    scenario=scenario,
    master_seed=seed,
)
result: SimulationResult = run_simulation(prepared)
```

Callers choose one already-approved regime explicitly. The API does not fit, recalibrate, rank, search, or infer research parameters.

## Execution Boundary and Handoff

Implementation of this plan ends when the engine, ordinary deterministic tests, one guarded smoke run, documentation, full regression suite, protected-hash checks, and independent code review pass. It must not execute the Phase 4D stress/verification programme or any Phase 5 research experiment.

The recommended execution approach is **Native execution** because the nine tasks share tightly coupled typed interfaces and the critical invariants cross queue, scheduler, RNG, delivery, and reporting boundaries; sequential ownership minimizes interface drift, followed by one independent whole-branch review.

Before execution, review this plan and confirm the chosen approach. No implementation is authorized by creation of this plan alone.
