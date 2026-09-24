# Phase 4A Formal Simulation Semantics Infrastructure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Encode the approved Phase 4A simulation semantics as immutable configuration, typed state/event contracts, leakage-safe initialization, and deterministic verification scaffolding without calibrating or running the future simulator.

**Architecture:** A strict version-controlled semantic configuration records classifications and invariants but contains no fitted or Phase 4B numerical choices. Focused modules separately own initialization, customer-state transitions, event/delivery contracts, conditional-decision semantics, and deterministic trace verification. The implementation deliberately stops before opportunity generation, baseline calibration, delivery-process estimation, scenario execution, and a simulation engine.

**Tech Stack:** Python 3.12, standard-library dataclasses/enums/datetime/hashlib/heapq/math, pandas, NumPy through the existing RNG utilities, PyYAML through `sme_sim.config.load_yaml_config`, pytest.

**Spec:** `docs/superpowers/specs/2026-09-24-phase4a-formal-simulation-semantics-design.md`

## Global Constraints

- Read and obey repository-root `AGENTS.md`; preserve its existing staged user modification and never modify, unstage, restore, or include it in Phase 4A commits.
- The Brazilian Olist dataset remains proxy/methodological evidence only and does not establish Malaysian opportunity timing, baseline probability, behavioural coefficients, causal effects, or predictive validity.
- Preserve all Phase 1B–3D methodology and artifacts; Phase 4A creates no replacement data, calibration, coefficient, or empirical report.
- Keep eligibility, opportunity realization, and the conditional purchase decision as three separate contracts; eligibility and weekly reporting never create a purchase trial automatically.
- Use `k` for realised eligible opportunity index and `t` for continuous/reporting time; weekly reporting is aggregation only.
- Keep the opportunity process `SCENARIO_CONTROLLED_EMPIRICALLY_BOUNDED`; do not fit or encode a numerical opportunity distribution, cooldown, rate, or latent exposure process.
- Keep the baseline `SIMULATION_CALIBRATED_CONDITIONAL_BASELINE`; do not store a numerical intercept or convert the 180-day target to a daily, weekly, hazard, or per-opportunity probability.
- Require material opportunity-process changes to invalidate the future conditional baseline and require recalibration.
- Initialize at a caller-supplied fixed `T0` from the latest eligible row at/before `T0`, using `customer_unique_id`, exactly one row per customer, no post-`T0` information, and no random row choice.
- Preserve joint delivery coherence with `A = E + D > 0`; reject impossible plans and never silently clamp them.
- Keep `history_state` structural only; `first_purchase -> returning` after the first successful simulated repeat, with no reverse transition and no utility/opportunity effect.
- Add no fitted values, opportunity parameters, delivery distribution, price sensitivity, baseline solver, simulation engine, completed scenario experiment, Phase 4B calibration, or Phase 5 functionality.
- Add no dependency; extend the repository's `numpy.random.SeedSequence` policy only through deterministic, stable-key seed derivation.
- Keep `configs/experiment.yaml` as the single source of the existing 52-period experiment scale; the new semantic config defines continuous-day event time and seven-day reporting boundaries without duplicating the period count. Treat the legacy Phase 0 `configs/model.yaml: time_unit: week` as reporting metadata, not as authorization for automatic weekly decisions, and leave it unchanged.
- Use deterministic synthetic tests only; no real Olist file may enter automated tests.
- Each task follows RED -> minimum implementation -> GREEN -> focused regression -> intended-files-only commit.

## Review Focus

- Duplicate latest rows for one `customer_unique_id` at the same `index_timestamp` must fail rather than be resolved by input order; Task 2 tests exact-timestamp ambiguity.
- YAML implicit values and unknown nested keys must not weaken semantic classifications or insert numerical Phase 4B choices; Task 1 tests strict types, exact keys, and prohibited numeric fields.
- Floating-point delivery arithmetic near zero must never permit `A <= 0` or silently mutate `D`; Task 4 tests zero, negative, non-finite, and internally inconsistent durations.
- Same-time events must remain deterministic across insertion orders and delivery realization must precede opportunity processing; Task 4 tests total ordering and stable tie-breaks.
- Branch-dependent execution must not desynchronise comparable random draws; Task 6 tests stable keyed seeds across reordered requests and scenario identifiers.

---

## File structure

- Create `configs/simulation_semantics.yaml`: declarative Phase 4A classifications, frozen non-numerical rules, clock/reporting semantics, and event priorities; no Phase 4B parameters.
- Create `src/sme_sim/simulation/semantics.py`: exact-schema loader, semantic enums/dataclasses, and cross-field validation.
- Create `src/sme_sim/simulation/initialization.py`: fixed-`T0`, latest-eligible-row-per-`customer_unique_id` selection and provenance records.
- Create `src/sme_sim/simulation/state.py`: immutable customer state and approved irreversible state transitions.
- Create `src/sme_sim/simulation/events.py`: event types/order, coherent delivery plans, and queue-level validation primitives; no event loop.
- Create `src/sme_sim/simulation/decision.py`: conditional utility/probability calculation for an already-realised eligible opportunity; no scheduling or coefficient defaults.
- Create `src/sme_sim/simulation/verification.py`: trace records and invariant/reconciliation checks; no stochastic simulation runner.
- Modify `src/sme_sim/random_utils.py`: deterministic stable-key child seed/RNG helpers compatible with existing `SeedSequence` conventions.
- Modify `src/sme_sim/simulation/__init__.py`: export only the verified public semantic contracts.
- Create `tests/test_simulation_semantics.py`: configuration and phase-boundary tests.
- Create `tests/test_simulation_initialization.py`: fixed-`T0` and persistent-identity tests.
- Create `tests/test_simulation_state.py`: state transition and structural-only tests.
- Create `tests/test_simulation_events.py`: delivery coherence and deterministic ordering tests.
- Create `tests/test_simulation_decision.py`: eligibility/opportunity/decision separation and probability tests.
- Create `tests/test_simulation_verification.py`: trace conservation and output-definition tests.
- Modify `tests/test_random_utils.py`: keyed-seed reproducibility/isolation tests.
- Modify `README.md` and `docs/assumptions.md` only after implementation verification; leave `docs/data_dictionary.md` unchanged because Phase 4A creates no production dataset field.

### Task 1: Add the strict Phase 4A semantic configuration contract

**Files:**
- Create: `configs/simulation_semantics.yaml`
- Create: `src/sme_sim/simulation/semantics.py`
- Create: `tests/test_simulation_semantics.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: `load_yaml_config(path)` and `ConfigError` from `sme_sim.config`.
- Produces: `OpportunityProcessClass`, `BaselinePolicyClass`, `HistoryState`, `EventType`, `SimulationSemantics`, `load_simulation_semantics(path)`, and `validate_semantics_with_experiment(semantics, experiment)`.

- [ ] **Step 1: Write failing exact-schema and frozen-value tests**

Create `tests/test_simulation_semantics.py` with a complete `semantic_mapping()` fixture and these first tests:

```python
from copy import deepcopy

import pytest

from sme_sim.config import ConfigError
from sme_sim.simulation.semantics import (
    BaselinePolicyClass,
    OpportunityProcessClass,
    SimulationSemantics,
)


def test_frozen_classifications_are_exact() -> None:
    semantics = SimulationSemantics.from_mapping(semantic_mapping())
    assert semantics.opportunity.classification is OpportunityProcessClass.SCENARIO_CONTROLLED_EMPIRICALLY_BOUNDED
    assert semantics.baseline.classification is BaselinePolicyClass.SIMULATION_CALIBRATED_CONDITIONAL_BASELINE
    assert semantics.baseline.calibration_horizon_days == 180
    assert semantics.clock.reporting_interval_days == 7


def test_unknown_nested_key_is_rejected() -> None:
    values = deepcopy(semantic_mapping())
    values["delivery"]["opportunity_rate"] = 0.2
    with pytest.raises(ConfigError, match="unknown"):
        SimulationSemantics.from_mapping(values)


@pytest.mark.parametrize("field", ["coefficient", "intercept", "opportunity_rate", "cooldown_days", "delivery_distribution"])
def test_phase4b_numerical_choices_are_rejected_recursively(field: str) -> None:
    values = deepcopy(semantic_mapping())
    values["metadata"] = {field: 1.0}
    with pytest.raises(ConfigError, match="prohibited"):
        SimulationSemantics.from_mapping(values)
```

Also test that string booleans are rejected, the opportunity stages are exactly `eligibility`, `opportunity`, `conditional_purchase_decision`, event priorities are unique, and a history-state utility/opportunity flag set to true fails.

- [ ] **Step 2: Run Task 1 tests and confirm RED**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_simulation_semantics.py -v
```

Expected: collection fails because `sme_sim.simulation.semantics` does not exist. If the sandbox cannot launch the project interpreter, use the already established compatible Python 3.12 runtime and record the substitution without describing the user's `.venv` as broken.

- [ ] **Step 3: Create the non-numerical semantic YAML**

Create `configs/simulation_semantics.yaml` with this exact structure:

```yaml
semantics_version: 1

evidence_boundary:
  empirical_context: brazilian_olist_proxy
  target_context: malaysian_ecommerce_sme_exploratory_decision_support
  causal_claims: prohibited
  malaysian_parameter_claims: prohibited

clock:
  event_time_unit: day
  reporting_interval_days: 7
  reporting_creates_decision: false

opportunity:
  classification: SCENARIO_CONTROLLED_EMPIRICALLY_BOUNDED
  stages: [eligibility, opportunity, conditional_purchase_decision]
  observed_interpurchase_is_opportunity_wait: false
  latent_fit_from_transactions_permitted: false
  replaceable_process: true

baseline:
  classification: SIMULATION_CALIBRATED_CONDITIONAL_BASELINE
  population_scope: population_wide
  calibration_target: repeat_within_180d
  calibration_horizon_days: 180
  direct_time_conversion_permitted: false
  recalibrate_after_material_opportunity_change: true
  numerical_value_present: false

initialization:
  persistent_identity: customer_unique_id
  index_timestamp_field: index_timestamp
  eligibility_field: primary_index_eligible
  cutoff_symbol: T0
  selection_rule: latest_eligible_at_or_before_cutoff
  one_agent_per_customer: true
  random_row_selection: false
  post_cutoff_information_permitted: false

history_state:
  values: [first_purchase, returning]
  transition: first_successful_simulated_repeat
  returning_is_absorbing: true
  enters_primary_utility: false
  alters_primary_opportunity_process: false

delivery:
  estimated_duration_symbol: E
  signed_deviation_symbol: D
  actual_duration_symbol: A
  identity: A=E+D
  actual_duration_strictly_positive: true
  independent_incoherent_sampling_permitted: false
  silent_clamping_permitted: false

decision:
  opportunity_index_symbol: k
  reporting_time_symbol: t
  conditional_on_realised_eligible_opportunity: true
  predictors: [price_exposure, delivery_state]
  history_state_predictor: false

event_priorities:
  delivery_realization: 10
  purchase_opportunity: 20
  reporting_boundary: 30
```

Do not add opportunity, baseline, price-sensitivity, or delivery-distribution numbers.

- [ ] **Step 4: Implement exact immutable parsing and semantic validation**

In `semantics.py`, define `str` enums for classifications/state/event type and frozen dataclasses for every YAML section. `SimulationSemantics.from_mapping` must use `_require_exact_keys`, strict `_require_bool`, `_require_int`, `_require_non_empty_string`, and recursive prohibited-key detection. The public entry point is:

```python
def load_simulation_semantics(path: str | Path) -> SimulationSemantics:
    return SimulationSemantics.from_mapping(load_yaml_config(path))
```

Reject keys whose normalized name contains any of:

```python
PROHIBITED_NUMERICAL_POLICY_KEYS = {
    "coefficient", "beta", "intercept", "odds_ratio", "opportunity_rate",
    "cooldown_days", "distribution_parameters", "delivery_distribution",
    "calibrated_probability", "fitted_value",
}
```

Cross-field validation must enforce the exact frozen classifications, 7-day reporting contract, 180-day target, ordered three-stage mechanism, no history-state behavioural path, `A=E+D`, no clamping, and unique event priorities. `validate_semantics_with_experiment` must require `ExperimentConfig.periods == 52` without copying that value into `simulation_semantics.yaml`; test both the repository value and a synthetic non-52 rejection.

- [ ] **Step 5: Run Task 1 tests and configuration regressions**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_simulation_semantics.py tests/test_config.py -v
```

Expected: all selected tests pass.

- [ ] **Step 6: Commit Task 1**

```powershell
git add -- configs/simulation_semantics.yaml src/sme_sim/simulation/semantics.py src/sme_sim/simulation/__init__.py tests/test_simulation_semantics.py
git commit -m "feat: add phase 4a semantic contract"
```

### Task 2: Implement fixed-`T0` leakage-safe initialization selection

**Files:**
- Create: `src/sme_sim/simulation/initialization.py`
- Create: `tests/test_simulation_initialization.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: a pandas `DataFrame`, caller-supplied `pd.Timestamp T0`, and the configured identity/timestamp/eligibility field names.
- Produces: `InitializationProvenance`, `InitializationSnapshot`, and `select_initialization_snapshot(frame, cutoff, semantics)`.

- [ ] **Step 1: Write failing snapshot-selection tests**

Create deterministic synthetic rows for customers A–D and assert:

```python
def test_selects_latest_eligible_row_at_or_before_t0() -> None:
    snapshot = select_initialization_snapshot(frame, pd.Timestamp("2020-02-01"), semantics)
    selected = snapshot.rows.set_index("customer_unique_id")
    assert selected.loc["A", "episode_index"] == 2
    assert selected.loc["B", "episode_index"] == 1
    assert snapshot.rows["customer_unique_id"].is_unique


def test_post_t0_mutation_cannot_change_snapshot() -> None:
    before = select_initialization_snapshot(frame, cutoff, semantics).rows
    changed = frame.copy()
    changed.loc[changed["index_timestamp"] > cutoff, "prior_episode_count"] = 999
    after = select_initialization_snapshot(changed, cutoff, semantics).rows
    pd.testing.assert_frame_equal(before, after)


def test_duplicate_latest_timestamp_for_customer_is_rejected() -> None:
    duplicated = pd.concat([frame, frame.iloc[[1]]], ignore_index=True)
    with pytest.raises(InitializationError, match="ambiguous latest eligible row"):
        select_initialization_snapshot(duplicated, cutoff, semantics)
```

Also test: `customer_id` cannot substitute for `customer_unique_id`; ineligible rows are ignored; a customer with no eligible pre-`T0` row is absent; timezone-naive/aware mismatch fails clearly; missing/non-boolean eligibility fails; changing row order produces identical output; and provenance contains `T0`, source row count, eligible pre-cutoff count, selected customer count, and source row identifiers.

- [ ] **Step 2: Run Task 2 tests and confirm RED**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_simulation_initialization.py -v
```

Expected: collection fails because `sme_sim.simulation.initialization` does not exist.

- [ ] **Step 3: Implement deterministic selection and provenance**

Implement the public dataclasses below and the exact function signature `select_initialization_snapshot(frame: pd.DataFrame, cutoff: pd.Timestamp, semantics: SimulationSemantics) -> InitializationSnapshot`:

```python
@dataclass(frozen=True)
class InitializationProvenance:
    cutoff: pd.Timestamp
    identity_field: str
    timestamp_field: str
    eligibility_field: str
    source_row_count: int
    eligible_pre_cutoff_count: int
    selected_customer_count: int
    source_row_ids: tuple[int, ...]


@dataclass(frozen=True)
class InitializationSnapshot:
    rows: pd.DataFrame
    provenance: InitializationProvenance
```

The function must copy input, add a stable original-row identifier, validate timestamp/cutoff timezone compatibility, filter exact-boolean eligibility and `timestamp <= T0`, calculate each identity's maximum timestamp, detect more than one source row at that maximum, sort by identity/timestamp/source row only after ambiguity checks, select one latest row per identity, assert uniqueness, and return another copy. It must never read outcome columns and must not use randomness.

- [ ] **Step 4: Run Task 2 tests and prior temporal-feature tests**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_simulation_initialization.py tests/test_historical_features.py tests/test_temporal_design.py -v
```

Expected: all selected tests pass and prior methodology remains unchanged.

- [ ] **Step 5: Commit Task 2**

```powershell
git add -- src/sme_sim/simulation/initialization.py src/sme_sim/simulation/__init__.py tests/test_simulation_initialization.py
git commit -m "feat: add leakage-safe simulation initialization"
```

### Task 3: Add immutable customer state and structural-only transitions

**Files:**
- Create: `src/sme_sim/simulation/state.py`
- Create: `tests/test_simulation_state.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: one selected initialization row from Task 2 and `HistoryState` from Task 1.
- Produces: `CustomerState`, `state_from_initialization_row`, `transition_history_state`, `record_successful_repeat`, and `realize_delivery_state`.

- [ ] **Step 1: Write failing state tests**

Add focused tests for construction and transitions:

```python
def test_first_successful_repeat_transitions_to_returning() -> None:
    initial = make_state(history_state=HistoryState.FIRST_PURCHASE, repeat_count=0)
    updated = record_successful_repeat(initial, purchase_time=10.0)
    assert updated.history_state is HistoryState.RETURNING
    assert updated.simulated_repeat_count == 1
    assert updated.last_purchase_time == 10.0
    assert initial.history_state is HistoryState.FIRST_PURCHASE


def test_returning_state_is_irreversible() -> None:
    state = make_state(history_state=HistoryState.RETURNING, repeat_count=2)
    assert record_successful_repeat(state, 12.0).history_state is HistoryState.RETURNING
    with pytest.raises(StateTransitionError, match="cannot transition"):
        transition_history_state(state, HistoryState.FIRST_PURCHASE)
```

Also test unique/non-empty agent identity, monotonic purchase time, monotonic repeat count, explicit missing delivery (`has_lagged_delivery_experience=False`, value `None`), observed zero distinguished from missing, delivery realization cannot move backward in time, initialization derives history state only from `prior_episode_count == 0` versus `>=1`, and modifying a copied scenario state cannot mutate its baseline or sibling scenario copy.

- [ ] **Step 2: Run Task 3 tests and confirm RED**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_simulation_state.py -v
```

Expected: collection fails because `sme_sim.simulation.state` does not exist.

- [ ] **Step 3: Implement the minimal frozen state contract**

Use an immutable dataclass:

```python
@dataclass(frozen=True)
class CustomerState:
    agent_id: str
    source_customer_unique_id: str
    history_state: HistoryState
    simulated_repeat_count: int
    last_purchase_time: float
    eligibility_not_before: float
    next_opportunity_sequence: int
    lagged_delivery_difference_days: float | None
    has_lagged_delivery_experience: bool
    last_delivery_realization_time: float | None
```

Validate finite times and consistency between delivery value/availability. Transition functions return `dataclasses.replace(...)` copies. Do not add opportunity-rate, utility, coefficient, segment-specific baseline, or random generator fields.

- [ ] **Step 4: Prove history state cannot enter behavioural inputs**

Add an introspection test that checks `CustomerState` contains structural state but Task 5's planned decision input names are reserved here as forbidden state attributes:

```python
def test_customer_state_contains_no_behavioural_parameter_or_opportunity_rate() -> None:
    names = {field.name for field in dataclasses.fields(CustomerState)}
    assert names.isdisjoint({"alpha", "theta_price", "theta_delivery", "opportunity_rate", "purchase_probability"})
```

- [ ] **Step 5: Run Task 3 tests**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_simulation_state.py tests/test_simulation_initialization.py -v
```

Expected: all selected tests pass.

- [ ] **Step 6: Commit Task 3**

```powershell
git add -- src/sme_sim/simulation/state.py src/sme_sim/simulation/__init__.py tests/test_simulation_state.py
git commit -m "feat: add structural customer state contracts"
```

### Task 4: Add deterministic event ordering and coherent delivery contracts

**Files:**
- Create: `src/sme_sim/simulation/events.py`
- Create: `tests/test_simulation_events.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: `EventType`, configured event priorities, and immutable customer identifiers.
- Produces: `SimulationEvent`, `DeliveryPlan`, `build_delivery_plan`, `validate_event_order`, and `ordered_events`.

- [ ] **Step 1: Write failing delivery-coherence tests**

Add:

```python
def test_delivery_plan_preserves_joint_identity() -> None:
    plan = build_delivery_plan(purchase_time=100.0, estimated_duration_days=8.0, signed_deviation_days=-2.0)
    assert plan.actual_duration_days == 6.0
    assert plan.estimated_delivery_time == 108.0
    assert plan.actual_delivery_time == 106.0


@pytest.mark.parametrize(("estimated", "deviation"), [(2.0, -2.0), (2.0, -3.0)])
def test_nonpositive_actual_duration_is_rejected_without_clamping(estimated: float, deviation: float) -> None:
    with pytest.raises(DeliveryCoherenceError, match="strictly positive"):
        build_delivery_plan(100.0, estimated, deviation)
```

Also test non-finite inputs, non-positive estimated duration, no mutation of the supplied deviation, and explicit rejection of a manually constructed inconsistent `actual_duration_days`.

- [ ] **Step 2: Write failing event-order tests**

Test that `(event_time, priority, agent_id, event_sequence, event_id)` defines a total order, delivery precedes opportunity at the same time, reporting follows both, insertion order cannot change ordering, new events require `event_time > triggering_time`, a delivery references an earlier purchase, duplicate/stale opportunity identities fail, and a newly scheduled delivery cannot be processed in its originating decision.

- [ ] **Step 3: Run Task 4 tests and confirm RED**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_simulation_events.py -v
```

Expected: collection fails because `sme_sim.simulation.events` does not exist.

- [ ] **Step 4: Implement immutable event/delivery types without an engine**

Implement:

```python
@dataclass(frozen=True)
class DeliveryPlan:
    purchase_time: float
    estimated_duration_days: float
    signed_deviation_days: float
    actual_duration_days: float
    estimated_delivery_time: float
    actual_delivery_time: float


@dataclass(frozen=True, order=True)
class SimulationEvent:
    sort_key: tuple[float, int, str, int, str] = field(init=False, repr=False)
    event_time: float
    priority: int
    agent_id: str
    event_sequence: int
    event_id: str
    event_type: EventType = field(compare=False)
    originating_purchase_id: str | None = field(default=None, compare=False)
    payload: Mapping[str, object] = field(default_factory=dict, compare=False)
```

Copy payloads into `MappingProxyType`, validate exact priority for event type, and expose `ordered_events(events)` as `tuple(sorted(events))`. Do not implement opportunity scheduling, a heap-processing loop, delivery sampling, or scenario transformation.

- [ ] **Step 5: Run Task 4 and state regressions**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_simulation_events.py tests/test_simulation_state.py -v
```

Expected: all selected tests pass.

- [ ] **Step 6: Commit Task 4**

```powershell
git add -- src/sme_sim/simulation/events.py src/sme_sim/simulation/__init__.py tests/test_simulation_events.py
git commit -m "feat: add phase 4a event and delivery contracts"
```

### Task 5: Encode conditional decision semantics and three-stage guards

**Files:**
- Create: `src/sme_sim/simulation/decision.py`
- Create: `tests/test_simulation_decision.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: an already-realised `PURCHASE_OPPORTUNITY` event, `CustomerState`, and caller-supplied finite coefficients/scenario exposure.
- Produces: `DecisionInputs`, `ConditionalDecision`, `price_exposure_from_adjustment`, `evaluate_conditional_decision_probability`, and `validate_opportunity_for_decision`.

- [ ] **Step 1: Write failing separation and equation tests**

Add:

```python
def test_probability_is_conditional_on_realised_eligible_opportunity() -> None:
    event = opportunity_event(time=10.0, sequence=3)
    state = make_state(eligibility_not_before=9.0, next_opportunity_sequence=3)
    decision = evaluate_conditional_decision_probability(
        event=event,
        state=state,
        alpha=0.0,
        theta_price=-0.5,
        theta_delivery=-0.1,
        price_exposure=math.log1p(0.10),
        delivery_state_days=2.0,
    )
    assert decision.opportunity_index == 3
    assert decision.utility == pytest.approx(-0.5 * math.log1p(0.10) - 0.2)
    assert decision.probability == pytest.approx(1.0 / (1.0 + math.exp(-decision.utility)))


def test_ineligible_opportunity_cannot_invoke_equation() -> None:
    with pytest.raises(DecisionContractError, match="ineligible"):
        evaluate_conditional_decision_probability(
            event=opportunity_event(time=8.0, sequence=3),
            state=make_state(eligibility_not_before=9.0, next_opportunity_sequence=3),
            alpha=0.0,
            theta_price=0.0,
            theta_delivery=0.0,
            price_exposure=0.0,
            delivery_state_days=0.0,
        )
```

Also test wrong event type, stale/duplicate sequence, non-finite coefficient/utility, stable logistic at extreme finite utility, `price_adjustment <= -1` rejection, explicit missing delivery contributing neutral zero while retaining the missing flag, and no weekly/reporting-boundary input accepted.

- [ ] **Step 2: Run Task 5 tests and confirm RED**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_simulation_decision.py -v
```

Expected: collection fails because `sme_sim.simulation.decision` does not exist.

- [ ] **Step 3: Implement pure conditional probability scaffolding**

Use frozen result types:

```python
@dataclass(frozen=True)
class DecisionInputs:
    opportunity_index: int
    opportunity_time: float
    price_exposure: float
    delivery_state_days: float
    delivery_state_available: bool


@dataclass(frozen=True)
class ConditionalDecision:
    inputs: DecisionInputs
    utility: float
    probability: float
```

Compute utility only after `validate_opportunity_for_decision` passes. The function receives coefficients explicitly and has no defaults, config lookup, fitted-value lookup, Bernoulli draw, or state mutation. Its signature must contain no `history_state` term. Use a numerically stable logistic implementation and reject non-finite inputs/results.

- [ ] **Step 4: Add a mechanical history-state exclusion test**

```python
def test_primary_equation_has_no_history_state_argument() -> None:
    parameters = inspect.signature(evaluate_conditional_decision_probability).parameters
    assert "history_state" not in parameters
    assert "history_state_returning" not in parameters
```

Assert separately that identical non-history inputs produce identical probabilities for first-purchase and returning states.

- [ ] **Step 5: Run Task 5 and contract regressions**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_simulation_decision.py tests/test_simulation_semantics.py tests/test_simulation_state.py -v
```

Expected: all selected tests pass.

- [ ] **Step 6: Commit Task 5**

```powershell
git add -- src/sme_sim/simulation/decision.py src/sme_sim/simulation/__init__.py tests/test_simulation_decision.py
git commit -m "feat: encode conditional decision semantics"
```

### Task 6: Add deterministic keyed RNG and trace invariant verification

**Files:**
- Modify: `src/sme_sim/random_utils.py`
- Modify: `tests/test_random_utils.py`
- Create: `src/sme_sim/simulation/verification.py`
- Create: `tests/test_simulation_verification.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: existing `create_rng`, stable run/agent/opportunity/draw identifiers, typed events/decisions/states.
- Produces: `RandomStreamKey`, `derive_keyed_seed`, `create_keyed_rng`, `OpportunityTrace`, `TraceSummary`, `validate_opportunity_trace`, and `summarize_trace`.

- [ ] **Step 1: Write failing stable-key RNG tests**

Extend `tests/test_random_utils.py`:

```python
def test_keyed_rng_is_stable_across_request_order() -> None:
    keys = [
        RandomStreamKey(42, 1, "A", 1, "purchase"),
        RandomStreamKey(42, 1, "B", 1, "purchase"),
    ]
    forward = {key: create_keyed_rng(key).random() for key in keys}
    reverse = {key: create_keyed_rng(key).random() for key in reversed(keys)}
    assert forward == reverse


def test_draw_domains_are_isolated() -> None:
    purchase = RandomStreamKey(42, 1, "A", 1, "purchase")
    delivery = RandomStreamKey(42, 1, "A", 1, "delivery")
    assert derive_keyed_seed(purchase) != derive_keyed_seed(delivery)
```

Test invalid negative seed/run/opportunity and empty identifiers. For cross-process stability, invoke a short `subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)` twice in fresh interpreters, where `script` imports `derive_keyed_seed`, constructs `RandomStreamKey(42, 1, "A", 1, "purchase")`, and prints the result; assert the two outputs are identical and non-empty.

- [ ] **Step 2: Write failing trace and reconciliation tests**

Create `tests/test_simulation_verification.py` and test: no decision without an opportunity; one probability and draw per opportunity; at most one purchase; ineligible opportunities invalid; duplicate opportunity identity invalid; purchase count monotonic; pending deliveries equal scheduled minus realised; delivery outcome cannot be observed before realization; chronological event times; unknown agent IDs are rejected to conserve the closed baseline population; retained-by-horizon uses purchase time; opportunity rate, customer retention, churn proxy, repeat count, and opportunity count remain distinct; and events after horizon do not change in-horizon summaries.

- [ ] **Step 3: Run Task 6 tests and confirm RED**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_random_utils.py tests/test_simulation_verification.py -v
```

Expected: import/attribute failures for the new keyed RNG and verification interfaces.

- [ ] **Step 4: Implement stable-key seed derivation**

Add:

```python
@dataclass(frozen=True)
class RandomStreamKey:
    master_seed: int
    run_id: int
    agent_id: str
    opportunity_index: int
    draw_type: str
    scenario_scope: str = "common"


def derive_keyed_seed(key: RandomStreamKey) -> int:
    encoded = json.dumps(dataclasses.asdict(key), sort_keys=True, separators=(",", ":")).encode("utf-8")
    words = np.frombuffer(hashlib.sha256(encoded).digest(), dtype="<u4")
    sequence = np.random.SeedSequence([key.master_seed, *map(int, words)])
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def create_keyed_rng(key: RandomStreamKey) -> np.random.Generator:
    return create_rng(derive_keyed_seed(key))
```

Validate every component and retain existing `create_rng`/`create_child_seeds` behavior unchanged. `scenario_scope="common"` supplies common random numbers; scenario-specific delivery draws use an explicit scenario scope rather than global ordering.

- [ ] **Step 5: Implement trace verification without a simulation loop**

Define immutable trace records carrying agent, opportunity index/time, eligibility, probability-evaluated flag, draw count, purchase flag, and created delivery ID. `validate_opportunity_trace` raises `TraceInvariantError` on any violation. `summarize_trace` accepts a fixed baseline-agent set, horizon, validated opportunity traces, and delivery events, then returns distinct named counts/rates without changing state or generating events.

- [ ] **Step 6: Run Task 6 tests and all Phase 4A focused tests**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_random_utils.py tests/test_simulation_semantics.py tests/test_simulation_initialization.py tests/test_simulation_state.py tests/test_simulation_events.py tests/test_simulation_decision.py tests/test_simulation_verification.py -v
```

Expected: all selected tests pass.

- [ ] **Step 7: Commit Task 6**

```powershell
git add -- src/sme_sim/random_utils.py src/sme_sim/simulation/verification.py src/sme_sim/simulation/__init__.py tests/test_random_utils.py tests/test_simulation_verification.py
git commit -m "feat: add deterministic simulation verification scaffolding"
```

### Task 7: Verify boundaries and document implemented semantics

**Files:**
- Modify: `README.md`
- Modify: `docs/assumptions.md`
- Create: `.superpowers/sdd/2026-09-24-phase4a-formal-simulation-semantics/progress.md` during execution and keep it uncommitted if repository convention treats ledgers as local execution state.
- Verify unchanged: `docs/data_dictionary.md`, all Phase 1–3 configs/artifacts, and `AGENTS.md`.

**Interfaces:**
- Consumes: Tasks 1–6 and the complete regression suite.
- Produces: verified documentation of implemented semantic infrastructure and final review evidence; no simulator output.

- [ ] **Step 1: Add failing documentation assertions**

Add to `tests/test_simulation_semantics.py`:

```python
def test_repository_documentation_records_phase4a_semantic_infrastructure() -> None:
    readme = Path("README.md").read_text(encoding="utf-8")
    assumptions = Path("docs/assumptions.md").read_text(encoding="utf-8")
    assert "Phase 4A — formal simulation semantics infrastructure implemented" in readme
    assert "SCENARIO_CONTROLLED_EMPIRICALLY_BOUNDED" in assumptions
    assert "SIMULATION_CALIBRATED_CONDITIONAL_BASELINE" in assumptions
    assert "latest eligible" in assumptions
    assert "A = E + D > 0" in assumptions
    assert "No opportunity process or conditional baseline has been calibrated" in assumptions
```

- [ ] **Step 2: Run the documentation test and confirm RED**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_simulation_semantics.py::test_repository_documentation_records_phase4a_semantic_infrastructure -v
```

Expected: failure because Phase 4A is not yet documented as implemented.

- [ ] **Step 3: Run the full test suite before declaring documentation status**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest -v
```

Expected: every prior test and all new Phase 4A tests pass. Record the observed total rather than assuming a count.

- [ ] **Step 4: Update README and assumptions with verified scope only**

In `README.md`, state that Phase 4A formal semantics infrastructure is implemented: strict semantic configuration, fixed-`T0` selection, state/event/delivery/decision contracts, keyed RNG, and verification scaffolding. Explicitly state that no opportunity distribution, conditional baseline, delivery generator/refit, behavioural coefficient, event-loop simulator, or scenario experiment is implemented.

In `docs/assumptions.md`, record the seven frozen researcher decisions verbatim in substance, including the exact conditional-baseline label, recalibration dependency, structural-only history state, `k` versus `t`, and the no-clamping delivery rule. List the remaining Phase 4B numerical decisions. Leave `docs/data_dictionary.md` unchanged because no production column is persisted.

- [ ] **Step 5: Run documentation and full regressions again**

Run:

```powershell
..\.venv\Scripts\python.exe -m pytest tests/test_simulation_semantics.py -v
..\.venv\Scripts\python.exe -m pytest -v
```

Expected: both commands pass; record exact totals and runtime.

- [ ] **Step 6: Mechanically audit the Phase 4A boundary**

Run:

```powershell
rg -n "Logit|GLM|fit_model|full.?data.?refit|opportunity_rate|cooldown_days|calibrated_probability|CustomerAgent|run_simulation|scenario_experiment|theta_price:|theta_delivery:|alpha:" configs/simulation_semantics.yaml src/sme_sim/simulation src/sme_sim/random_utils.py
git diff --exit-code -- docs/data_dictionary.md
git diff --check 9f7221f..HEAD
git status --short
```

Expected: matches are limited to explicit prohibited-key validation or documentation, not implemented calibration/engine values; the data dictionary is unchanged; `AGENTS.md` remains the pre-existing staged user modification and is absent from Phase 4A commits.

- [ ] **Step 7: Commit Task 7 documentation**

```powershell
git add -- README.md docs/assumptions.md tests/test_simulation_semantics.py
git commit --only -m "docs: record phase 4a semantic infrastructure" -- README.md docs/assumptions.md tests/test_simulation_semantics.py
```

- [ ] **Step 8: Perform the independent whole-branch review**

Review against `AGENTS.md`, the corrected specification, and this plan. Check specifically: strict semantic config; no Phase 4B numbers; exact three-stage separation; `k`/`t` semantics; fixed-`T0` persistent identity; structural-only history state; coherent `E,D,A`; deterministic event ordering; keyed RNG; no automatic weekly decisions; no baseline conversion; no simulator/calibration/experiment code; no upstream artifact mutation; and no inclusion of `AGENTS.md`.

If a Critical or Important implementation defect is found, add one focused failing test, observe RED, make the narrow correction, observe GREEN, rerun the focused and full suites, and repeat the boundary audit. Record Minor findings without unnecessary code changes.

- [ ] **Step 9: Capture completion evidence and stop**

Run:

```powershell
git log --oneline --decorate -12
git status --short
git rev-parse HEAD
```

Report files/commits, exact pytest result, runtime, semantic contract checks, initialization/event/delivery/decision/RNG verification, final-review findings, and explicit confirmations that no opportunity calibration, conditional-baseline calibration, full-data delivery refit, price coefficient, simulation engine, scenario experiment, Phase 4B, or Phase 5 functionality was implemented. Stop after Phase 4A.

## Exact implementation boundary

Phase 4A implementation ends at validated, deterministic semantic infrastructure. It may parse the frozen contract, select a leakage-safe initialization snapshot, construct immutable customer/event/delivery/decision records, evaluate a conditional probability only when explicit caller-supplied values are provided, derive stable random streams, and verify synthetic traces. It may not generate opportunities, estimate or sample delivery processes, solve an intercept, supply behavioural values, process an event calendar, execute a scenario, or produce simulation research results.

## Deferred specifically to Phase 4B

- Numerical `T0`, population size, and any resampling design after one-row-per-customer selection.
- Eligibility cooldown and the replaceable scenario-controlled opportunity-time family, parameters, and sensitivity bounds.
- Phase 1-based plausibility criteria for rejecting unrealistic opportunity assumptions.
- Conditional-baseline calibration solver, tolerance, seeds/repetitions, convergence/acceptance diagnostics, and numerical result.
- Material-change definition that triggers baseline recalibration.
- Joint historical `E,D` generator, feasibility-preserving scenario transform/resampling rule, and resampling diagnostics.
- Eligible signed-days delivery central refit and same-scale uncertainty sweep retaining zero/positive values.
- Separately justified price-sensitivity assumptions.
- Experiment seed count/pilot stability rule and any later engine/experiment implementation.
