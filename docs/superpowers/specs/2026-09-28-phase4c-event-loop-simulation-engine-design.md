# Phase 4C Event-Loop Microsimulation Engine Design

## 1. Status and scope

This specification defines the production architecture and behavioural contracts for the Phase 4C event-loop microsimulation engine. It converts the frozen Phase 4A simulation semantics and approved Phase 4B calibration handoff into an executable, lightweight, deterministic customer microsimulation.

Phase 4C implements the engine and ordinary correctness tests only. It does not refit a model, recalibrate an intercept, select an opportunity regime, invent a nonzero price sensitivity, execute the final research scenario matrix, perform the deeper Phase 4D verification programme, or begin Phase 5.

The repository-root `AGENTS.md` is the applicable project-wide instruction layer. No more-specific `AGENTS.md` applies beneath `G:\Research\sme-microsimulation`. This design therefore preserves the frozen methodology, temporal evidence boundary, configuration-driven decisions, deterministic seeds, lightweight dependency policy, read-only treatment of generated evidence, and explicit stop at the Phase 4C boundary.

The Brazilian Olist data remain proxy calibration and methodological-demonstration evidence. Engine execution does not turn the calibrated quantities into Malaysian behavioural parameters, causal effects, or forecasts.

## 2. Binding upstream authority

Phase 4C is subordinate to, and must not reinterpret:

1. the final Phase 4A formal simulation-semantics specification and `configs/simulation_semantics.yaml`;
2. the approved Phase 4B calibration-bridge specification and `configs/simulation_calibration.yaml`;
3. the approved Phase 4B Stage C report and handoff manifest;
4. the generated Phase 4B initialization, delivery-reference, baseline-calibration, delivery-refit, and delivery-uncertainty artifacts;
5. the Phase 3D behavioural-parameter policy; and
6. the improved research proposal's evidence boundary, lightweight-engine objective, repeated-seed protocol, and separation of verification from validation.

If a later implementation plan conflicts with this specification, this specification wins and the ruling must be recorded. If a Phase 4A or Phase 4B inconsistency is discovered, implementation stops for review rather than silently changing prior methodology.

## 3. Frozen simulator inputs

### 3.1 Initialization and clock origin

The engine consumes `data/processed/olist_simulation_initialization.csv` as the sole production initialization source. It does not reconstruct the T0 cohort from raw or historical data.

The approved origin is:

```text
T0 = 2018-03-02 15:00:37
```

The approved cohort contains 52,230 unique customers and carries cohort identity:

```text
80f18545842b88c992f3e63f2ea298453cce652491582f4941441d896abd8396
```

These values are validated against the handoff rather than copied as unverified defaults.

### 3.2 Behavioural parameters

The engine obtains all numerical parameters through the approved handoff and named artifacts. It must not duplicate rounded values in engine source or silently fall back to defaults.

- `alpha` comes only from the selected handoff opportunity-regime record's `simulation_baseline.alpha`.
- the primary delivery coefficient comes from the named `central_refit` signed-days uncertainty entry and must equal the handoff's `theta_delivery_signed_days`;
- the current approved price coefficient is the named zero-effect reference, `theta_price = 0`; and
- the nuisance `delivery_refit_intercept` is explicitly non-consumable and can never populate `alpha`.

For the primary reference run, the selected opportunity member is `shifted_c7_m30`. The manifest value, including its full floating-point precision, is authoritative. The rounded value shown in research prose is descriptive only.

### 3.3 Approved opportunity members

The engine supports exactly the four approved members, without ranking or automatic selection:

| Registry ID | Family | Role |
| --- | --- | --- |
| `shifted_c7_m30` | shifted exponential | primary |
| `shifted_c14_m60` | shifted exponential | opportunity sensitivity |
| `periodic_c7_i30` | deterministic periodic | structural sensitivity |
| `periodic_c14_i60` | deterministic periodic | structural sensitivity |

Each member consumes only its own manifest-bound `alpha`. Adding a family or member is a methodology change requiring separate approval.

## 4. Architectures considered

| Architecture | Correctness and ordering | Complexity and debugging | Performance | Suitability |
| --- | --- | --- | --- | --- |
| A. One global deterministic priority queue | Directly represents the complete chronological order. Frozen same-time priority is one comparison key. | Smallest conceptual surface; traces correspond to heap pops. | `O(log E)` insertion/removal with modest Python overhead. At most one live opportunity per agent bounds the queue; delivery events add only after purchases. | Best balance for roughly 10,000 to 52,230 agents and thesis explainability. |
| B. Separate opportunity and delivery queues merged at runtime | Correct if queue heads are merged carefully, but same-time domain precedence and stale-event checks are duplicated. | More branches and reconciliation logic; harder to inspect a single total order. | May reduce comparisons within each queue, but the expected event volume does not justify the extra mechanism. | Technically feasible but needlessly increases defect risk. |
| C. Bucketed calendar with exact ordering inside buckets | Can be correct only if exact timestamps remain authoritative inside every bucket. | Highest complexity; bucket boundaries invite accidental weekly discretization. | Potentially faster at very high event volumes, but requires tuning and more memory bookkeeping. | Premature for the approved scale and conflicts with the emphasis on transparent continuous event time. |

### Recommendation

Use **Architecture A: one global deterministic min-heap**, implemented with Python `heapq` and the existing immutable event ordering contract.

The event key remains:

```text
(event_time, priority, agent_id, event_sequence, event_id)
```

This is the most auditable representation of the frozen chronology, requires no coarse time buckets, and is adequate for the intended scale. Phase 4D will measure runtime and memory before any internal storage optimization is considered.

## 5. Engine decomposition

The implementation should remain a small set of focused modules under `src/sme_sim/simulation/`:

- a strict Phase 4C engine-configuration and handoff loader;
- an initializer that maps approved artifact rows to `CustomerState`;
- a scheduler and global event queue;
- an engine loop that dispatches opportunity and delivery events;
- a run-level keyed RNG facade;
- a compact reporting accumulator and renderer; and
- a guarded Phase 4C smoke runner.

Phase 4C reuses the existing `CustomerState`, `SimulationEvent`, decision equation, opportunity-family definitions, delivery-pair logic, and random-key derivation wherever their contracts match. It does not duplicate Phase 4A state transitions or Phase 4B calibration logic.

The production engine must not import fitting code, invoke statsmodels, read historical outcome labels, or call the alpha solver.

## 6. Customer state and engine-owned state

### 6.1 Persisted customer state

The engine uses the frozen `CustomerState` fields only:

- `agent_id`;
- `history_state`;
- `simulated_repeat_count`;
- `last_purchase_time`;
- `eligibility_not_before`;
- `next_opportunity_sequence`;
- `lagged_delivery_difference_days`; and
- `has_lagged_delivery_experience`.

State remains immutable and is replaced through tested transition functions. History state is structural: `first_purchase` becomes `returning` after the first successful simulated repeat and never changes back. It does not alter utility, alpha, opportunity timing, cooldown, or sensitivities.

### 6.2 Derived or engine-owned structures

The following do not become duplicated customer fields:

- live opportunity-event identity;
- pending delivery events and originating-purchase linkage;
- current event time and reporting week;
- time since last purchase;
- retained-by-horizon state;
- opportunity and delivery counts; and
- run/scenario metadata.

These are derived from the event queue, state map, compact reporting accumulators, and run configuration. Engine-owned maps may enforce one live opportunity per agent and pending-purchase reconciliation without changing the CustomerState schema.

## 7. Initialization contract

The initializer performs a one-way, read-only conversion from the approved Phase 4B CSV into engine state.

It must verify:

1. the initialization file hash and handoff approval;
2. exactly 52,230 rows and unique `customer_unique_id` values;
3. one common cohort identity matching the manifest;
4. one exact `initialization_t0` matching the approved T0;
5. valid `first_purchase` or `returning` history states;
6. `last_purchase_time <= T0`;
7. the selected regime's `eligibility_not_before__<registry_id>` and `initially_eligible__<registry_id>` fields are internally consistent;
8. finite lagged delivery values if and only if `has_lagged_delivery_experience` is true; and
9. no outcome label, post-T0 state, duplicated customer, or hidden cohort reconstruction enters initialization.

Because the artifact is a closed, non-cloned customer cohort, `agent_id` is the unchanged string `customer_unique_id`. Source timestamps are converted deterministically to continuous days relative to T0, where T0 is day `0.0`. Initial `simulated_repeat_count` and `next_opportunity_sequence` are zero.

For the selected regime:

```text
last_purchase_time = (historical last purchase timestamp - T0) in days
eligibility_not_before = (regime-specific eligibility timestamp - T0) in days
```

An eligibility time after zero leaves the agent ineligible until that time. An eligibility time before zero is retained as historical state, but the first simulated opportunity is based on `max(0, eligibility_not_before)`.

## 8. Strict handoff and regime binding

### 8.1 Bound regime object

The loader creates one immutable `BoundOpportunityRegime` by selecting a single approved manifest record. The engine configuration supplies a registry ID and expected regime identity, not a loose alpha. The loader obtains the alpha and parameters from the same manifest record.

The bound object includes:

- registry ID, family, role, cooldown, mean wait or interval;
- manifest `regime_id`;
- full-precision alpha and its simulator-consumable flag;
- cohort identity and population count;
- calibration horizon and reference conditions;
- Phase 4B configuration hash;
- calibration/verification acceptance flags; and
- handoff/artifact hashes.

### 8.2 Required equality checks

A run fails before event scheduling unless:

- the handoff is approved and has no unresolved required fields;
- all acceptance flags are true;
- the selected registry ID exists exactly once;
- its family and numerical parameters equal the approved Stage C configuration;
- its `regime_id` matches the approved manifest record;
- alpha comes from that same record and is simulator-consumable;
- cohort identity and row count match initialization;
- the Phase 4B configuration hash matches the protected configuration bytes;
- reference price, delivery, missing-state, horizon, and seed metadata are present; and
- the refit nuisance intercept remains non-consumable.

No default alpha, nearest regime, automatic parameter repair, or cross-regime substitution is permitted.

The 180-day calibration horizon in provenance remains distinct from the 364-day experiment horizon. Reusing the regime-bound conditional alpha over 364 days is an explicit model projection, not a claim that 364-day retention was calibrated.

## 9. Production event taxonomy

Only two domain events are placed on the production heap:

1. `PURCHASE_OPPORTUNITY`;
2. `DELIVERY_REALIZATION`.

A purchase is the atomic result of processing an opportunity, not a separately queued event. Initialization is an engine setup step. Reporting boundaries are not placed on the heap under the recommended reporting design.

The existing `REPORTING_BOUNDARY` type and priority remain part of the frozen Phase 4A contract for testing or a future alternate reporter, but the Phase 4C production path does not schedule it.

Each event carries:

- exact event time in continuous days from T0;
- frozen event-type priority;
- agent ID;
- deterministic per-agent event sequence;
- deterministic event ID;
- originating purchase ID and time for deliveries; and
- an immutable minimal payload.

Event payload cannot expose a delivery outcome to customer state before delivery realization.

## 10. Same-timestamp order

The frozen priorities are:

```text
delivery_realization = 10
purchase_opportunity = 20
reporting_boundary = 30
```

At one timestamp the engine therefore:

1. realizes every earlier-purchase delivery in deterministic event-key order;
2. updates the affected lagged delivery states;
3. processes opportunities in deterministic event-key order;
4. validates each event's agent, sequence, liveness, and eligibility;
5. reads immutable scenario inputs;
6. evaluates finite conditional probability;
7. performs exactly one purchase draw;
8. applies any state transition;
9. schedules a delivery for a purchase;
10. schedules exactly one successor opportunity;
11. records compact outputs or optional trace; and
12. updates reporting aggregates without creating a behavioural event.

For multiple deliveries for one agent at the same time, ascending originating simulated-purchase sequence and then stable purchase identity are the deterministic tie-breaks. The engine must not depend on heap insertion order, Python object identity, dictionary order, or queue-construction order. After every same-time delivery for that customer has executed, the final deterministic realization supplies `lagged_delivery_difference_days`, and `has_lagged_delivery_experience` is true. Only then may an opportunity at that timestamp read the lagged state. A delivery created by an opportunity always has strictly positive duration and cannot realize at its purchase timestamp.

## 11. Opportunity scheduling semantics

### 11.1 Calibration-engine semantic equivalence

The production scheduler must preserve the exact renewal semantics under which each Phase 4B alpha was calibrated. Conceptual similarity or independently reimplementing the same-looking formula is insufficient.

The Phase 4B `draw_next_opportunity_time` contract and its underlying approved wait-generation logic are the shared authority. Phase 4C should extract or reuse a common low-level wait primitive from `sme_sim.simulation.opportunity` so both the Phase 4B reference evaluator and production scheduler call the same implementation. A production wrapper may translate between timestamps and days-from-T0, but it cannot change the draw key, inverse-CDF calculation, strict-positive wait rule, periodic interval, or renewal base.

The optimized prepared Phase 4B evaluator remains a calibration-only common-random-number implementation. Phase 4C does not copy its cohort-vectorized storage pattern into the agent engine. Event-level parity is established against the approved Phase 4B reference scheduling path and shared primitive.

Parity tests must cover `shifted_c7_m30`, `shifted_c14_m60`, `periodic_c7_i30`, and `periodic_c14_i60`. Given the same registry, parameters, agent identity, seed, draw domain, sequence, start time, eligibility boundary, and comparison horizon, the Phase 4B reference loop and Phase 4C scheduler must generate exactly equal opportunity timestamps and equivalent renewal sequences. A mismatch is a hard failure because alpha is regime-bound to that process.

Horizon admission is a separate consumer rule. Phase 4B retains its frozen 180-day calibration-target convention; Phase 4C uses the half-open 364-day experiment interval in Section 17. Parity tests compare the generated renewal sequence before phase-specific endpoint filtering and additionally compare admitted sequences on fixtures with no event exactly at the endpoint. This explicit separation preserves the prior calibration result while preventing schedule-formula drift.

### 11.2 One-live-event invariant

Each agent has at most one live next-opportunity event. The engine-owned live-event map must match the queued event identity. On pop, the live identity is cleared before the event is processed; exactly one successor is then scheduled if its time is representable, even when it falls after the horizon.

Stale, duplicated, or overlapping opportunity streams are hard failures.

### 11.3 Initial opportunity

Let:

```text
base_time = max(0.0, eligibility_not_before)
```

The first opportunity is:

- `base_time + Exp(mean_wait)` for shifted exponential; or
- `base_time + interval` for deterministic periodic.

The added wait is strictly positive. This reproduces the approved Phase 4B first-repeat timing rule.

### 11.4 Successor after no purchase

A failed opportunity does not reset the purchase cooldown. The successor renewal starts at the current opportunity time:

- shifted exponential: `next_time = current_opportunity_time + Exp(mean_wait)`;
- periodic: `next_time = current_opportunity_time + interval`.

### 11.5 Successor after purchase

A successful opportunity resets purchase eligibility:

```text
eligibility_not_before = purchase_time + cooldown
```

The successor then uses the same opportunity family after that boundary:

- shifted exponential: `next_time = eligibility_not_before + Exp(mean_wait)`;
- periodic: `next_time = eligibility_not_before + interval`.

Thus every realized opportunity produces one successor stream, while purchase alone inserts the approved cooldown before the next renewal wait. Cooldown is not re-applied after a non-purchase.

### 11.6 Eligibility enforcement

The scheduler never intentionally creates an opportunity before `eligibility_not_before`. The decision layer nevertheless revalidates eligibility, liveness, sequence, agent identity, and event type when the event is processed. An invalid event raises; it is not counted and does not receive a Bernoulli draw.

This combines clean scheduling with defence-in-depth and preserves the frozen rule that eligibility alone does not create a decision.

## 12. Conditional purchase decision

For realized eligible opportunity `k`:

```text
U(i,k) = alpha_regime
       + theta_price * price_exposure
       + theta_delivery * delivery_state_for_decision(i,k)

p(i,k) = logistic(U(i,k))
Y(i,k) ~ Bernoulli(p(i,k))
```

The engine calls the existing pure decision contract and supplies:

- alpha from the bound regime;
- immutable scenario price exposure;
- the explicitly selected named price sensitivity;
- current named signed-days delivery sensitivity; and
- the latest realized delivery state.

No historical label or post-T0 Olist event is read. No coefficient is fitted, selected, standardized, or recalibrated in the engine.

If delivery experience is unavailable, its utility contribution is zero while the value remains missing and the availability flag remains false. This is not an observed on-time delivery. After the first simulated delivery realizes, the signed value and availability flag update normally.

## 13. Price scenario interface

The immutable scenario expresses proportional price adjustment `r`, requiring `r > -1`:

```text
price_exposure = log(1 + r)
```

The Phase 4C reference uses `r = 0`, exposure `0`, and the approved named zero-effect `theta_price`. Zero is an assumption boundary, not evidence that real price has no effect.

The typed interface may later accept a separately approved, provenance-labelled nonzero value without changing engine code. Production/research configuration validation is stricter than numeric validation: until a version-controlled researcher-approved price registry exists, only the exact zero reference and approved zero/reference provenance are valid. Any nonzero value, unknown registry identity, or mismatched provenance is rejected even if finite. Synthetic unit tests may use clearly marked nonzero fixture values to verify equation arithmetic, but those fixtures cannot pass the real configuration loader. The engine does not contain an Olist price coefficient or sign reversal.

## 14. Delivery generation and realization

### 14.1 Joint reference sampling

For each successful purchase, the engine samples one whole row from the protected Phase 4B delivery-pair reference, with replacement, using a keyed uniform over a stable `source_order_id` ordering. It preserves the row's coherent:

```text
E = estimated duration
D = signed delivery difference
A = E + D > 0
```

The immutable delivery scenario adds signed-day shift `s`:

```text
D_s = D + s
A_s = E + D_s
```

The Phase 4C reference has `s = 0`. If `A_s <= 0`, the engine deterministically resamples using a separate attempt key, up to the approved 100-attempt limit. It never clamps. Exhaustion is a hard scenario-feasibility failure.

### 14.2 Scheduling

The deterministic simulated purchase ID is created first. The delivery event then records that ID, purchase time, transformed `D_s`, and sufficient source-reference provenance, and is scheduled at:

```text
delivery_time = purchase_time + A_s
```

The event may fall beyond the simulation horizon. It remains a pending delivery for end-of-horizon reconciliation and cannot affect in-horizon behaviour.

### 14.3 Multiple pending deliveries

Pending deliveries do not block opportunities. Each delivery is an independent queued event linked to exactly one earlier purchase. Realization chronology, not purchase chronology, determines the lagged state. Every realization replaces the current lagged delivery difference. When several deliveries for one customer share a timestamp, they execute by stable originating-purchase sequence and purchase identity; after the final one, its signed difference is the current lagged value and availability is true. The delivery priority guarantees that an opportunity at that timestamp observes only this final state.

## 15. Deterministic purchase identity

Every simulated purchase receives an ID derived from the canonical tuple:

```text
(trajectory_run_identity, agent_id, simulated_repeat_sequence)
```

The production representation should use a readable prefix plus a SHA-256 digest of canonical UTF-8 JSON. Random UUIDs and process-dependent object hashes are prohibited. The same run and trajectory therefore reproduce the same purchase IDs, and every delivery can reconcile to one originating purchase.

## 16. Closed population and state transitions

The population size is constant. There is no acquisition, deletion, replacement, or cloning inside the engine.

On a successful opportunity:

1. increment `simulated_repeat_count` exactly once;
2. update `last_purchase_time` to the opportunity time;
3. set `eligibility_not_before` to purchase time plus regime cooldown;
4. transition `first_purchase` to `returning`, leaving `returning` unchanged;
5. create the deterministic purchase ID;
6. schedule one coherent delivery; and
7. schedule one successor opportunity after the new eligibility boundary.

On a failed opportunity, purchase-related state is unchanged and only one successor opportunity is scheduled from the current opportunity time.

## 17. Simulation horizon and endpoint

The internal clock is continuous days relative to T0.

```text
simulation_start = 0.0 days at T0
reporting_interval = 7 days
reporting_periods = 52
simulation_end = 364.0 days at T0 + 364 days
```

The engine processes domain events satisfying:

```text
0.0 <= event_time < 364.0
```

The production behavioural interval is exactly `[T0, T0 + 364 days)`. An event exactly at day 364 is outside the experiment. Events at or after day 364 cannot alter behaviour or metrics inside the horizon. The initializer itself defines day zero and is not a purchase opportunity; approved opportunity waits remain strictly positive, so an ordinary initial opportunity does not occur at day zero.

Weekly interval `w`, for `w = 1..52`, is half-open:

```text
[7 * (w - 1), 7 * w)
```

Week 1 is `[0, 7)`, week 2 is `[7, 14)`, and week 52 is `[357, 364)`. An event exactly on an internal weekly boundary belongs to the later week. The engine emits no week 53, must not substitute 365 days, and never converts the 180-day calibration target into a weekly probability.

No existing version-controlled experiment configuration freezes a contrary production endpoint: `configs/experiment.yaml` declares 52 periods but no inclusion rule. The earlier generic Phase 4A `summarize_trace` helper currently uses an inclusive numeric horizon and therefore must not be reused unchanged as the Phase 4C production boundary authority. Phase 4C should add an explicit half-open engine/reporting boundary contract while preserving the earlier helper's tested behaviour unless a separately reviewed refactor makes the boundary policy explicit.

## 18. Reporting architecture

Three reporting designs were considered:

| Design | Assessment |
| --- | --- |
| Explicit reporting events | Makes boundaries visible but adds 52 non-behavioural heap events and another route by which reporting could accidentally influence order. |
| Full post-hoc event aggregation | Clean separation, but requires retaining a full event fact table even when production tracing is disabled. |
| Compact online accumulation with post-run materialization | Uses fixed 52-bin counters and first-repeat timing while processing domain events, then produces all weekly rows after the loop. It requires no reporting events or full trace. |

Use **compact online accumulation with post-run materialization**. Each processed event maps to one week bin for counting only. Aggregation is side-effect-free with respect to customer state, scheduling, decisions, and RNG. Cumulative weekly retention is derived from each customer's first simulated purchase week.

All 52 weekly rows are emitted, including zero-event weeks. Because rows are materialized after the event loop, a domain event on an internal boundary is assigned to the later half-open week without a reporting event competing in the heap. All same-time domain ordering is resolved before aggregation reads the compact counters.

## 19. Output terminology and metrics

The run-level and weekly schemas use unambiguous names and denominators.

| Metric | Definition |
| --- | --- |
| `realised_opportunity_count` | Number of valid opportunity events processed within the horizon. Invalid events hard-fail and are not counted. |
| `repeat_purchase_count` | Number of successful simulated purchase decisions within the horizon. |
| `retained_customer_count` | Number of initial customers with at least one simulated repeat purchase within 364 days. |
| `retention_rate` | `retained_customer_count / initial_customer_count`. |
| `opportunity_to_purchase_conversion_rate` | `repeat_purchase_count / realised_opportunity_count`. |
| `purchases_per_customer` | `repeat_purchase_count / initial_customer_count`; this is an event-count intensity, not retention. |
| `customers_with_zero_opportunities` | Initial customers with no realized eligible opportunity within the horizon. |
| `realised_delivery_count` | Simulated deliveries realized within the horizon. |
| `pending_delivery_count_at_end` | In-horizon purchases whose deliveries are scheduled after the horizon. |
| delivery summaries | Count and transparent distribution summaries of realized signed delivery difference, with missing/availability kept explicit. |

The schema does not emit an unqualified `repeat_purchase_rate`. The Phase 4A phrase **opportunity repeat-purchase rate** denotes the same ratio, but Phase 4C freezes the production field name `opportunity_to_purchase_conversion_rate`. It must not be called retention or confused with purchases per customer.

Weekly output contains at minimum week index, exact half-open start/end, opportunity count, purchase count, realized delivery count, weekly opportunity-to-purchase conversion, weekly purchases per initial customer, cumulative retained-customer count, cumulative retention rate, and cumulative purchases per customer. Division-by-zero results are explicitly undefined/null rather than forced to zero.

The 364-day retention result is distinct from the Phase 4B 180-day calibration target. The latter calibrates alpha; the former is an experiment-horizon outcome.

## 20. Trace levels

Use configurable trace levels that never change behavioural computation:

| Level | Persisted event detail | Intended use |
| --- | --- | --- |
| `NONE` | No per-event trace; aggregate metrics and invariant summary only. | Performance runs. |
| `SUMMARY` | Aggregate metrics plus compact diagnostic/reconciliation counts. | Default smoke and ordinary runs. |
| `DEBUG_SAMPLE` | Summary plus full events for an explicitly configured, deterministically ordered agent-ID sample. | Debugging and explanation traces. |
| `FULL` | Every processed event and decision input/output. | Synthetic or explicitly size-capped verification only. |

`FULL` requires an explicit event cap and fails rather than silently truncating. Debug sampling is configured before the run and cannot depend on outcomes. Trace level, output path, and human timestamp are operational metadata and do not enter behavioural RNG identity.

Final customer states are held by the engine during execution. `SimulationResult` includes them only when `emit_final_states=true`; otherwise it returns no state table and releases the state map after summary construction. This keeps production output bounded without weakening internal invariant checks.

## 21. RNG domains and common-random-number capability

### 21.1 Stable keys

The engine extends the existing keyed SHA-256/`SeedSequence` architecture. Every draw is a pure function of stable identifiers and never of request order or a global RNG:

```text
(master_seed, rng_pairing_identity, agent_id, event_sequence,
 draw_domain, subdraw_index, scenario_scope)
```

The RNG facade may encode `subdraw_index` into the existing `draw_type` field, but must preserve collision-free canonical keys.

### 21.2 Separate domains

Required domains are:

- `opportunity_wait`;
- `purchase_bernoulli`;
- `delivery_reference`;
- `delivery_resample_attempt`.

Changing delivery resampling cannot perturb opportunity or purchase draws. Attempt `j` has its own key and cannot collide with another purchase's initial delivery draw.

### 21.3 Run and pairing identities

Two hashes have distinct purposes:

- **trajectory run identity:** uniquely identifies the full behavioural run, including scenario values and selected parameter provenance;
- **RNG pairing identity:** identifies the common baseline population, opportunity regime, seed, and randomization protocol while excluding the single scenario lever intentionally varied in a paired comparison.

The trajectory identity is used in output provenance and deterministic purchase IDs. The pairing identity is used for common random numbers. Different opportunity regimes use different pairing identities; one-at-a-time price or delivery comparisons within one regime may share scenario-invariant uniforms.

This separation prevents trace/output settings from changing trajectories and preserves future paired-scenario comparisons without making distinct scenario runs share an output identity.

## 22. Run identity and immutable scenario configuration

`run_identity` is the SHA-256 digest of canonical JSON containing at least:

- engine/semantic version and behavioural configuration hash;
- protected handoff manifest hash;
- initialization cohort and file hashes;
- selected registry ID and regime ID;
- full-precision bound alpha provenance;
- named price-sensitivity provenance and proportional price change;
- named delivery-sensitivity provenance and delivery shift;
- horizon and endpoint convention;
- seed; and
- RNG algorithm/version.

Keys are sorted, numbers use a canonical serialization, and no wall-clock timestamp is included. Human-readable timestamps may be separate metadata.

`ScenarioConfig` is frozen/immutable and contains named provenance rather than loose scalars. No agent or event handler can mutate price adjustment, delivery shift, sensitivities, opportunity regime, horizon, or seed.

## 23. Sensitivity support without selection

One run selects exactly:

- one approved opportunity registry member and its own alpha;
- one named delivery-sensitivity entry from the finite Phase 4B signed-days set;
- one provenance-labelled price-sensitivity entry; and
- one immutable price and delivery scenario input.

The permitted delivery provenance entries are exactly `central_refit`, `clustered_ci_lower`, `clustered_ci_upper`, `T10`, `T15`, `T20`, `T25`, and `zero_effect`, subject to exact validation against the protected uncertainty artifact. The set is finite and unweighted. The engine never samples, ranks, averages, assigns probabilities to, or fits a distribution over its entries. Binary-late and late-only coefficients are unsupported because they are incompatible with the signed-days equation.

The current approved price entry is `zero_effect`. A future nonzero entry must carry external or researcher-assumption approval metadata. Phase 4C does not authorize one.

Ordinary sweeps over price sensitivity, delivery sensitivity, price input, or delivery service hold the regime-bound alpha fixed. A material opportunity-process or initialization-regime change is represented only by another separately calibrated approved handoff regime; the engine never recalibrates in response to a scenario change.

## 24. Engine API and typed results

Use a narrow two-step interface:

```python
prepared = prepare_simulation_run(
    engine_config=engine_config,
    scenario_config=scenario_config,
    seed=seed,
)

result = run_simulation(prepared)
```

`prepare_simulation_run` loads and validates the protected handoff, artifacts, bound regime, immutable scenario, initialized states, delivery reference, and hashes. `run_simulation` accepts one immutable `PreparedSimulationRun`, not dozens of loose scalar arguments.

`SimulationResult` is an immutable typed object containing:

- run and RNG-pairing identities;
- all relevant config, artifact, cohort, regime, and parameter provenance hashes;
- seed and exact horizon metadata;
- aggregate metrics;
- exactly 52 weekly metric records;
- final customer states or an optional emitted-state reference;
- trace metadata/reference when enabled;
- queue and delivery reconciliation diagnostics;
- rejection/resampling diagnostics;
- invariant-check summary; and
- runtime and peak-memory diagnostics when profiling is enabled.

Generated CSV/JSON records derive from this typed result rather than recomputing metrics independently.

## 25. Required invariants

The implementation enforces all Phase 4A invariants plus the following engine-specific conditions:

1. event-processing keys never decrease;
2. every processed opportunity is the one live current opportunity for that agent;
3. scheduling an opportunity advances the expected sequence exactly once;
4. every processed opportunity performs exactly one probability evaluation and one keyed Bernoulli draw;
5. no purchase exists without its originating valid opportunity;
6. at most one purchase is created per opportunity;
7. every purchase ID is unique and deterministic;
8. every delivery references exactly one earlier simulated purchase;
9. each purchase has exactly one scheduled delivery;
10. every delivery plan preserves `A = E + D > 0`;
11. processed deliveries plus end-of-horizon pending deliveries reconcile to purchases;
12. a delivery affects only decisions at the same timestamp after its own realization or later;
13. at most one live opportunity is queued per agent;
14. population identity and count remain constant;
15. repeat counts and cumulative reporting metrics never decrease;
16. history state is irreversible and never enters utility or opportunity timing;
17. week-bin totals reconcile exactly to run totals;
18. reporting and trace levels do not change trajectories;
19. identical protected inputs, config, and seed reproduce event order, decisions, purchase IDs, states, and outputs;
20. alpha and opportunity regime identities match exactly;
21. no model fit, alpha solver, hidden calibration, or historical target lookup is reachable from the engine path; and
22. no event at or after day 364 changes an in-horizon metric;
23. the Phase 4C opportunity scheduler is event-level parity-tested against the shared Phase 4B scheduling primitive for all four approved regimes; and
24. same-time multiple deliveries for one customer resolve by stable purchase sequence/identity before an opportunity can observe state.

## 26. Failure policy

The engine hard-fails with explicit contextual diagnostics for:

- protected hash mutation or mismatch;
- unapproved/incomplete handoff;
- cohort, T0, population, or initialization-schema mismatch;
- duplicate or invalid agent IDs;
- regime ID, parameters, alpha provenance, reference metadata, or cohort binding mismatch;
- unsupported opportunity family/member;
- unsupported or unapproved uncertainty/price entry;
- invalid price adjustment;
- stale, duplicated, overlapping, backward-time, or ineligible opportunity events;
- non-finite utility or probability outside `[0,1]`;
- duplicate purchase ID or dangling delivery reference;
- incoherent delivery pair or exhausted 100-attempt resampling;
- event-time regression or same-time priority violation;
- reporting/run reconciliation failure;
- trace-cap violation; and
- any attempt to write over or alias a protected input.

The engine does not silently repair data, clamp delivery duration, expand a parameter registry, substitute alpha, choose another sensitivity entry, or drop an invalid customer during a run.

## 27. Performance strategy

The proposal's approximate target remains a target, not a promise:

```text
10,000 agents x 52 weeks x at least 30 seeds
under 60 seconds per declared baseline workload
under 2 GB peak memory on reported hardware
```

The engine must also accept the full 52,230-customer cohort without an internal downsampling path. Phase 5 may later use a separately approved deterministic experiment cohort.

Initial implementation choices are:

- Python `heapq` for the global queue;
- immutable/slotted event records where compatible with the existing contract;
- a dictionary from agent ID to immutable `CustomerState`;
- vectorized pandas only for artifact loading/validation and final table construction;
- no pandas operations in the event loop;
- fixed-size NumPy or Python arrays for 52 weekly counters;
- engine-owned sets/maps for live opportunities, purchases, and pending deliveries;
- aggregate-only default output and optional traces; and
- no heavyweight ABM, distributed-computing, or database dependency.

Object-per-agent state is preferred initially for clarity and transition reuse. If Phase 4D profiling shows a measured failure, compact arrays or internal mutable storage may be considered behind the same semantic/API boundary, with equivalence tests and researcher review. Performance is never improved by changing opportunity or behavioural semantics.

## 28. Testing strategy for eventual implementation

Phase 4C implementation must follow RED-to-GREEN TDD with deterministic synthetic fixtures. No automated unit test uses real Olist data.

### Initialization and binding

- approved handoff and all hashes load;
- exact T0, cohort, one-row-per-agent, state, and selected eligibility column validate;
- future timestamp, duplicate identity, unavailable/mismatched delivery state, and cohort mismatch fail;
- alpha/regime cross-pairing and nuisance-intercept use fail;
- each approved regime binds only to its own alpha.
- finite but nonzero price sensitivity with no approved registry provenance fails in the real configuration loader.

### Queue, opportunity, and eligibility

- global order is stable across insertion orders and processes;
- deliveries precede opportunities at equal time;
- the first opportunity starts after `max(T0, eligibility)`;
- no-purchase schedules from the current event time without cooldown reset;
- purchase schedules after cooldown plus family wait;
- shifted and periodic families follow exact contracts;
- all four approved regimes reproduce the shared Phase 4B scheduling primitive's opportunity timestamps and renewal sequence under identical keys;
- at most one live opportunity exists;
- ineligible, stale, duplicated, or backward events fail without a draw.

### Decision and state

- direct equation and engine probabilities match;
- one keyed purchase draw occurs per valid opportunity;
- missing delivery contributes neutral zero but remains unavailable;
- price transformation is `log1p` and zero sensitivity is invariant;
- repeat count, last-purchase time, eligibility, and history transition update exactly;
- history state never changes utility or scheduling.

### Delivery and pending events

- whole coherent triples are sampled and transformed;
- purchase IDs and delivery links reconcile;
- infeasible pairs resample by independent attempt keys and exhaust explicitly;
- purchase while an earlier delivery is pending works;
- multiple same-time deliveries for one customer resolve by originating-purchase sequence/identity, leave the final realization as lagged state, and all precede a same-time opportunity;
- delivery after horizon remains pending and cannot affect in-horizon decisions.

### RNG and scenario isolation

- exact replay across fresh processes;
- separate draw-domain changes do not perturb other domains;
- trace/report options do not perturb trajectories;
- paired scenarios preserve common random numbers where declared;
- different regimes and seeds have distinct identities;
- deterministic purchase IDs reproduce.

### Reporting and boundaries

- all 52 half-open weekly rows appear and no week 53 is created;
- internal-boundary events belong to the later week;
- events at day 364 and later are excluded;
- week/run opportunity, purchase, retention, delivery, and pending totals reconcile;
- zero-denominator conversion is null;
- retention, purchases per customer, and opportunity repeat-purchase rate are not conflated;
- weekly aggregation creates no decision or state transition.

### Phase boundaries

- no fitting or alpha-calibration dependency is called;
- no Olist price beta or unapproved price assumption is available;
- no production experiment grid, automatic winner, Phase 4D stress suite, or Phase 5 analysis exists.

Small manually solvable integration traces are appropriate in Phase 4C. Large invariant stress tests, cross-process replay matrices, ablations, performance certification, and research-scale sensitivity checks belong to Phase 4D.

## 29. Artifact architecture

### 29.1 Version-controlled artifacts

Phase 4C should add:

- `configs/simulation_engine.yaml` for engine schema/version, clock, endpoint convention, trace policy, approved protected paths/hashes, and allowed named parameter sources;
- focused engine source modules and exports;
- deterministic synthetic tests; and
- documentation updates after verified implementation.

The config selects no winning opportunity member and contains no research scenario matrix. Numerical alpha and central delivery values remain consumed from protected Phase 4B artifacts, not copied into the engine config.

### 29.2 Generated Git-ignored smoke artifacts

Recommended generated paths are:

- `outputs/simulation/phase4c_smoke/run_summary.json`;
- `outputs/simulation/phase4c_smoke/weekly_metrics.csv`;
- optional `outputs/simulation/phase4c_smoke/final_states.csv`;
- optional `outputs/simulation/phase4c_smoke/trace.jsonl`; and
- `outputs/reports/phase4c_engine_smoke_verification.md`.

These are implementation/smoke evidence only, not Phase 5 research results. A synthetic or explicitly tiny deterministic fixture is sufficient. Phase 4C does not run the 30-seed scenario matrix.

## 30. Protected-input strategy

At minimum protect, byte-for-byte:

- `data/processed/olist_simulation_initialization.csv`;
- `data/processed/olist_delivery_pair_reference.csv`;
- `outputs/calibration/phase4b_baseline_calibration.csv`;
- `outputs/calibration/phase4b_delivery_refit.csv`;
- `outputs/calibration/phase4b_delivery_uncertainty.csv`;
- `outputs/calibration/phase4b_handoff_manifest.json`;
- `configs/simulation_semantics.yaml`;
- `configs/simulation_calibration.yaml`; and
- `configs/behavioural_parameter_policy.yaml`.

The version-controlled Phase 4C engine config records the expected SHA-256 for each protected file or references a separately version-controlled protected-input manifest. The runner hashes before loading and after output generation, compares with both expected and before-run values, and fails on any mismatch.

Output paths must be distinct from protected paths and must be checked for resolved-path and existing-file alias/hard-link collisions. Writes use new Phase 4C paths and atomic replacement. The engine never rewrites a Phase 4A/4B artifact.

## 31. Phase 4D and Phase 5 boundaries

Phase 4D will conduct the deeper research-grade verification programme, including invariant stress testing, manually solved traces, independent-process replay, extreme parameters, ablations, opportunity-regime sanity checks, reconciliation audits, and measured performance profiling.

Phase 5 will freeze and execute the research experiment design, including the experiment population, seed count, price/delivery scenario grid, uncertainty sweeps, comparative analyses, and thesis result tables.

Phase 4C may run only synthetic or tiny deterministic smoke executions needed to verify the engine. It must not run baseline-versus-scenario research comparisons, 30-plus seeds, delivery improvement/adverse experiments, a full uncertainty matrix, or inferential result tables.

## 32. Thesis traceability

Later thesis material should use Phase 4C evidence as follows:

### Methodology

- deterministic global event queue and continuous-day clock;
- persistent CustomerState and structural history transition;
- eligibility/opportunity/decision separation;
- renewal scheduling and post-purchase cooldown reset;
- conditional logistic decision equation;
- coherent delivery realization and pending deliveries;
- keyed RNG domains and paired-scenario capability; and
- weekly aggregation definitions.

### Implementation

- typed configuration and handoff binding;
- deterministic event/purchase identities;
- queue, state, reporting, trace, and integrity architecture;
- reproducibility metadata; and
- lightweight dependency and storage choices.

### Results

Phase 4C contributes only smoke/correctness evidence. Research scenario outcomes are not Phase 4C results.

### Discussion

Later phases may discuss the trade-off between a transparent heap engine and more optimized calendars, the conditional nature of alpha, proxy transfer limits, unresolved price sensitivity, and measured computational limits.

## 33. Decisions deliberately deferred

Phase 4C deliberately does not decide:

- any nonzero price sensitivity or its external evidence source;
- delivery improvement/adverse shift values;
- which noncentral delivery uncertainty entries enter the final experiment;
- a final Phase 5 population or deterministic 10,000-agent subset;
- final experiment seed count and pilot stability rule;
- a production scenario grid or factorial design;
- operational churn by a fixed number of opportunities;
- whether full final-state exports are required for every Phase 5 run;
- any competitor, acquisition, revenue, cancellation, or non-delivery mechanism;
- performance-driven replacement of the heap architecture before Phase 4D measurement; or
- any Phase 4D/5 result interpretation.

## 34. Acceptance criteria

The Phase 4C design is acceptable only if:

1. it uses the frozen Phase 4A semantics and approved Phase 4B handoff without refitting;
2. one deterministic global heap preserves delivery-before-opportunity order;
3. production event types are limited to opportunity and delivery realization;
4. reporting is aggregation-only and creates no event-time decision;
5. initialization consumes the approved CSV, T0, cohort, and regime-specific eligibility without reconstruction;
6. every alpha is inseparably bound to its exact opportunity regime and reference provenance;
7. the primary reference reads full-precision alpha and delivery sensitivity from protected artifacts;
8. the delivery-refit intercept cannot be consumed as alpha;
9. initial, failed, and successful opportunity scheduling rules are explicit and maintain one live stream;
10. ineligible opportunities cannot reach probability evaluation or RNG;
11. missing delivery experience remains distinct from observed zero;
12. delivery generation samples coherent pairs, resamples without clamping, and supports multiple pending deliveries;
13. deterministic purchase IDs reconcile deliveries and traces;
14. history state remains structural and the population remains closed;
15. the behavioural interval is exactly `[T0, T0 + 364 days)`, events at the endpoint are excluded, and exactly 52 half-open weekly rows are emitted;
16. output denominators distinguish retention, opportunity conversion, and purchases per customer;
17. trace levels preserve trajectories and avoid mandatory full-event persistence;
18. RNG domains are collision-free, keyed, reproducible, and suitable for future common-random-number comparisons;
19. run identity is hash-based and independent of wall-clock timestamps;
20. all four approved regimes and finite signed-days entries are explicit choices, never ranked or sampled;
21. the API uses immutable typed inputs and returns a typed result with provenance and invariant summaries;
22. failures are explicit and research inputs are never silently repaired;
23. the implementation strategy is lightweight, avoids pandas in the event loop, and does not downsample internally;
24. tests are synthetic and cover normal, boundary, replay, and failure paths;
25. all protected Phase 3D/4A/4B inputs remain hash-identical and output paths cannot alias them;
26. Phase 4C produces only implementation/smoke evidence; and
27. no Phase 4D verification campaign, Phase 5 experiment, simulator recalibration, or automatic scenario selection is performed.
28. the production opportunity scheduler shares the approved Phase 4B wait-generation primitive and passes exact parity tests for all four regimes.
29. multiple same-time deliveries use stable originating-purchase order and finish before a same-time opportunity reads state.
30. real configuration accepts only the approved zero price sensitivity until a separately approved price registry exists.

## 35. Questions requiring researcher review before implementation planning

The engine methodology proposed here resolves queue choice, reporting, endpoint, and opportunity renewal semantics. The following later-study choices remain intentionally unresolved but do not block an implementation plan for the engine:

1. Which external evidence or declared assumption, if any, will authorize nonzero `theta_price` values?
2. Which delivery shifts and named signed-days sensitivity entries will form the Phase 5 grid?
3. Will Phase 5 use the full 52,230-agent cohort or a separately approved deterministic approximately 10,000-agent cohort?
4. What Phase 5 seed count and pilot stability criterion will be frozen?
5. Which trace/final-state retention settings will be required for final research runs rather than smoke verification?
6. Will an opportunity-count churn threshold be added as a secondary output, and if so, what separately approved threshold will define it?

None of these questions authorizes a Phase 4C implementation to invent values or begin Phase 5.
