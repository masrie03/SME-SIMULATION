# Phase 4D Research Grade Engine Verification and Performance Certification Design

## 1. Status and scope

This specification defines the research-grade verification, stress-testing, reproducibility, and performance-certification programme for the completed Phase 4C event-loop microsimulation engine. Phase 4D determines whether the frozen engine implements the approved Phase 4A semantics and Phase 4B handoff faithfully, remains deterministic and internally consistent under demanding conditions, and satisfies or approaches the proposal's lightweight-computation targets.

Phase 4D is an engine-certification phase. It does not recalibrate alpha, refit behavioural coefficients, introduce a nonzero production price sensitivity, add behavioural mechanisms, select a preferred opportunity regime, execute a research scenario matrix, or begin Phase 5.

The repository-root `AGENTS.md` is the applicable project-wide instruction layer. No more-specific instruction file applies beneath `G:\Research\sme-microsimulation`. This design preserves frozen methodology, explicit proxy-data boundaries, deterministic seeded execution, protected upstream evidence, minimal dependencies, and the stop before Phase 5.

## 2. Binding evidence and implementation baseline

Phase 4D treats the following as frozen authorities unless verification demonstrates a concrete defect:

1. `configs/simulation_semantics.yaml` and the final Phase 4A semantics specification;
2. `configs/simulation_calibration.yaml`, the Phase 4B Stage C artifacts, and the approved handoff manifest;
3. `configs/behavioural_parameter_policy.yaml` and its evidence classifications;
4. `configs/simulation_engine.yaml`, the final Phase 4C design and implementation plan;
5. the Phase 4C production engine and its completed test suite;
6. the deterministic Phase 4C smoke outputs and progress ledger; and
7. the improved proposal's evidence boundary, verification/validation distinction, repeated-seed protocol, output definitions, and computational-lightness criteria.

The Phase 4C acceptance baseline is 624 passing tests, exact protected-input hashes, exact opportunity-scheduling parity across all four approved regimes, and a deterministic 256-agent smoke run with 3,164 opportunities, 8 purchases, 7 realised deliveries, one pending delivery, and exactly 52 weekly rows. The final independent review found no Critical or Important defects. Its one Minor finding was non-atomic replacement of the regenerable smoke JSON/CSV outputs.

The Brazilian Olist artifacts remain proxy calibration and methodological evidence. Passing Phase 4D certifies implementation consistency and measured computational properties; it does not validate Malaysian behavioural coefficients, causal effects, predictive accuracy, or scenario recommendations.

## 3. Verification architectures considered

### 3.1 Option A — layered certification

Use six evidence layers:

1. hand-computable micro-traces;
2. invariant and reconciliation audits;
3. edge, stress, and failure-injection cases;
4. cross-process replay, RNG isolation, and CRN checks;
5. controlled runtime, memory, and trace-cost benchmarks; and
6. one full-cohort feasibility run.

This architecture localises failures, preserves evidence provenance, maps naturally to thesis methodology/results, and keeps correctness gates separate from performance targets. Its cost is a larger but explicit artifact set and a staged runner.

### 3.2 Option B — monolithic large stress run

Run one high-volume engine exercise and inspect aggregate invariants, replay, and resource use together. This is operationally simple, but a failure is hard to diagnose, small ordering errors may be hidden by aggregates, and one large run cannot prove exact micro-semantics. It also encourages a misleading equation of volume with correctness.

### 3.3 Option C — randomized/property-heavy verification

Generate many seeded synthetic populations and parameter combinations, asserting general properties. This explores a broad state space, but it is less transparent, increases shrink/reproduction complexity, and can drift into unapproved parameter search. It is useful as a supporting stress layer, not as the primary evidence structure.

### 3.4 Recommendation

Adopt **Option A, layered certification**, with a bounded deterministic property/stress layer borrowed from Option C. Every layer emits independently interpretable evidence. Exact semantic failures stop the campaign; resource limitations are reported without changing behavioural semantics.

## 4. Certification components

The implementation should remain focused under `src/sme_sim/simulation/` and reuse Phase 4C rather than duplicate it. Proposed components are:

- `verification_config.py`: strict Phase 4D configuration and campaign schema;
- `microtrace_verification.py`: deterministic fixture definitions, independent expected records, and comparison;
- `invariant_audit.py`: run/trace/state accounting and semantic audits;
- `replay_verification.py`: fresh-process replay, RNG-domain, CRN, and artifact comparison;
- `performance_verification.py`: isolated subprocess timing, memory, scaling, and trace-cost measurement;
- `verification_runner.py`: staged orchestration, hash guards, atomic evidence writing, and certification decision; and
- `configs/simulation_verification.yaml`: version-controlled protocol, protected inputs, workload tiers, seed registry, safety ceilings, output paths, and certification gates.

The exact file split may be consolidated during implementation planning if interfaces remain focused. Production engine functions remain the sole behavioural execution path.

## 5. Evidence classes

Phase 4D distinguishes three types of executable evidence:

| Evidence type | Purpose | Runtime/data boundary |
| --- | --- | --- |
| Unit regression | Pin one local contract or permitted robustness fix. | Fast synthetic pytest; no real Olist artifacts. |
| Certification test | Exercise integrated semantic/reproducibility contracts and emit auditable pass/fail records. | Deterministic synthetic or protected read-only fixtures; run by the Phase 4D campaign. |
| Performance benchmark | Measure runtime, memory, throughput, scaling, and output cost without asserting machine-independent speed in pytest. | Isolated subprocesses; explicit hardware/runtime metadata. |

Existing Phase 4C unit tests remain safeguards. Phase 4D adds higher-level or independent-oracle evidence rather than copying the same assertions under new names.

## 6. Manually solvable micro-trace catalogue

Each fixture has a versioned fixture ID, explicit initial state, exact event inputs, deterministic draw values or keyed seed, expected ordered event ledger, expected weekly counters, exact final state, and expected terminal queue/pending state. Periodic regimes are preferred for hand arithmetic; shifted-exponential fixtures use fixed keys with expected waits recorded independently as constants and cross-checked against the inverse-CDF equation.

| ID | Fixture | Exact evidence |
| --- | --- | --- |
| `MT_A_NO_PURCHASE` | One eligible agent, one periodic opportunity, scripted uniform above probability. | One opportunity, no purchase/delivery, unchanged purchase state, one successor queued. |
| `MT_B_PURCHASE_DELIVERY` | One agent purchases and receives one positive-duration delivery. | Utility, probability, purchase ID, delivery link/time, delivery state, counts, and queue state. |
| `MT_C_COOLDOWN_RENEWAL` | Purchase followed by cooldown and the next periodic opportunity. | Next opportunity equals purchase time + cooldown + interval; no duplicate stream. |
| `MT_D_INTERLEAVED_AGENTS` | Two agents with interleaved opportunities and one delivery. | Global order independent of initial row and insertion order. |
| `MT_E_PENDING_DELIVERIES` | One agent buys again before an earlier delivery; both remain pending temporarily. | Two unique purchase links, independent pending membership, chronological realization. |
| `MT_F_EQUAL_TIME_COLLISION` | Two same-agent deliveries and one opportunity share a timestamp. | Deliveries sort by originating purchase sequence/ID, both precede the opportunity, final delivery state enters utility. |
| `MT_G_HORIZON_ENDPOINT` | Events just before, exactly at, and after day 364. | Only the pre-endpoint event is processed and counted; exactly 52 weeks. |
| `MT_H_MISSING_DELIVERY` | Initial delivery unavailable. | Delivery utility contribution is zero while availability remains false; observed zero remains distinguishable. |
| `MT_I_PERIODIC_SEQUENCE` | Several purchase/no-purchase branches under a periodic member. | Exact renewal bases and timestamps through mixed branches. |
| `MT_J_SHIFTED_SEQUENCE` | Fixed shifted-exponential keys over several renewals. | Exact inverse-CDF waits and Phase 4B/4C timestamp equality. |

Where a purchase/no-purchase result must be forced for hand calculation, tests use a verification-only scripted draw seam at the already-existing pure decision boundary. The production configuration and CLI cannot expose that seam. Integrated keyed-RNG traces use precomputed deterministic uniforms rather than redefining probability semantics.

Every expected record is authored independently of `SimulationResult` rendering. The oracle must not call the production function it is checking to compute the expected value.

## 7. Event-order certification

Certification constructs every permutation of a bounded event set and requires one identical popped sequence and final state. Cases cover:

- multiple agents at one timestamp;
- multiple deliveries for one agent;
- deliveries for different agents;
- delivery/opportunity collision;
- stable originating-purchase sequence and purchase-ID ties;
- shuffled initialization and delivery-reference row orders; and
- repeated queue construction in fresh processes.

The frozen order remains `(event_time, priority, agent_id, event_sequence, event_id)`, with delivery priority 10 before opportunity priority 20. Phase 4D may not change this rule to satisfy a test.

## 8. Opportunity-stream and scheduling certification

The campaign audits the live-opportunity registry after every microtrace event and at sampled points in stress runs. It verifies:

- one live opportunity after initialization for each agent with a representable successor;
- clearing before processing and exactly one successor after purchase or non-purchase;
- cooldown only after purchase;
- periodic and shifted-exponential renewal bases;
- horizon truncation without inserting a second stream;
- explicit rejection of stale, duplicate, overlapping, or mismatched events; and
- no inflated opportunity count under shuffled construction or stress load.

For all four approved members, an independent parity matrix compares Phase 4B reference and Phase 4C production renewal sequences across multiple agents, at least three seeds, initial/no-purchase/post-purchase branches, and at least twelve renewals per branch where the horizon permits. Raw timestamps must be exactly equal when generated by the shared primitive. Phase-specific endpoint admission is checked separately.

This is semantic certification, not alpha recalibration.

## 9. Alpha and regime-binding stress

Each approved member is loaded from the protected handoff and must consume only its own full-precision alpha. Tests deliberately alter one field at a time:

- alpha;
- cooldown;
- mean wait or periodic interval;
- member ID;
- regime ID;
- provenance/acceptance metadata; and
- unknown or missing registry membership.

Every alteration must fail before scheduling. The test matrix does not compare model quality or select a regime.

## 10. Conditional-decision numerical extremes

Synthetic arithmetic-only fixtures cover finite but demanding values without approving them for production research:

- very negative utility;
- utility near the approved alpha upper region;
- each of the eight protected signed-days delivery sensitivities;
- missing and observed-zero delivery states;
- large finite early/late delivery states;
- zero price exposure and zero production price sensitivity; and
- a clearly marked synthetic nonzero price coefficient only at the pure equation unit boundary.

The stable logistic calculation must return finite probabilities in `[0,1]`, approach rather than cross numerical boundaries, and never overflow into invalid values. Real configuration loading must continue to reject nonzero production `theta_price`.

## 11. Delivery stress certification

Delivery cases verify:

- one prior purchase per delivery and unique reconciliation;
- `delivery_time > purchase_time` and coherent `A = E + D > 0`;
- many simultaneous and pending deliveries;
- very short positive actual duration;
- delivery beyond the horizon remaining pending;
- post-horizon delivery never influencing an earlier decision;
- deterministic infeasible-pair rejection and attempt-specific resampling;
- accurate rejected-draw diagnostics;
- hard failure after 100 infeasible attempts; and
- no silent clamping.

The campaign uses all eight approved signed-days provenance labels only to prove binding, finite execution, and replay. It never ranks, weights, pools, or interprets them as a probability distribution.

## 12. Closed-population and identity certification

For every completed verification run:

```text
initial_customer_count = final_customer_count
```

Agent IDs must be unique and unchanged, and no acquisition, deletion, replacement, or cloning may occur. This is checked for zero-purchase, high-purchase synthetic, many-pending-delivery, and all four opportunity-regime fixtures. Deterministic purchase IDs must be unique within a run and reproduce exactly across identical runs.

## 13. Reconciliation identities

The invariant auditor evaluates exact identities appropriate to the frozen engine:

```text
processed_event_count
  = realised_opportunity_count + realised_delivery_count

repeat_purchase_count
  = count(unique generated purchase IDs)

realised_delivery_count + pending_delivery_count_at_end
  = repeat_purchase_count

sum(weekly opportunities) = run opportunities
sum(weekly purchases) = run purchases
sum(weekly realised deliveries) = run realised deliveries

retained_customer_count
  = count(final states with simulated_repeat_count >= 1)

final-state total repeat count
  = repeat_purchase_count
```

The auditor also checks monotonic cumulative weekly retention/purchase fields, exact denominators, queue liveness, pending-purchase membership, and absence of duplicate event/purchase IDs. If final states or full traces are intentionally omitted, the artifact marks which identities were checked online versus independently reconstructed; it never reports an unavailable check as passed.

## 14. Horizon and reporting-edge catalogue

Explicit values are tested at day `0`, the next representable positive value, `7`, `14`, `357`, the preceding representable float below `364`, exactly `364`, and a value above `364`.

The expected interval is `[0,364)`. Internal boundary events enter the later week, day 364 never enters week 53, and materialization always yields exactly 52 rows. Initialization at day zero does not itself create a behavioural event.

## 15. Cross-process reproducibility

Replay occurs in fresh Python processes with explicit `PYTHONHASHSEED` variants and identical repository/configuration inputs. The campaign distinguishes:

- **byte-identical:** canonical behavioural JSON, weekly CSV, and deterministic trace files whose schema excludes runtime, absolute path, process ID, and wall-clock metadata;
- **numerically identical:** typed metrics, event times, probabilities, final states, and diagnostics where a format may differ but values must match exactly; and
- **semantically identical:** resource/timing records, which may vary but must reference the same run identity and behavioural digest.

Canonical output serialization fixes UTF-8, newline, key order, column order, and float representation. Fresh-process replay covers at least one periodic and one shifted regime, multiple seeds, and trace NONE/FULL on bounded fixtures. Process-local hash randomization or input row ordering must not change behavioural evidence.

## 16. RNG-domain isolation

The four approved keyed domains remain:

- opportunity timing;
- purchase Bernoulli;
- delivery-reference selection; and
- delivery-resampling attempts.

Tests add or suppress requests in exactly one domain and compare recorded keys/draws in the other domains. Extra trace observation, diagnostic calculation, no-op output rendering, or an unused resampling branch cannot shift unrelated draws.

The isolation oracle compares complete `(domain, agent, sequence, subdraw, pairing identity, value)` records on bounded synthetic runs. It does not depend on call order.

## 17. Common-random-number pairing

Paired verification distinguishes ex ante shared randomness from causally downstream divergence:

1. a nonzero price-input shift with approved `theta_price = 0` must produce identical opportunity times, purchase uniforms/results, delivery selections, states, metrics, and behavioural digest;
2. changing only delivery sensitivity keeps opportunity-wait and delivery-reference keys aligned until differing purchases create genuinely different downstream event histories;
3. changing only delivery service shifts retains initial opportunity and Bernoulli keys; delivery outcomes may change later state and then later purchase paths;
4. changing trace/output settings changes no behavioural key or result; and
5. changing opportunity regime changes pairing identity and is not presented as CRN-aligned.

The audit reports the first permitted divergence point. It must not demand identical downstream trajectories after a genuine behavioural difference.

## 18. Trace invariance and cost

NONE, SUMMARY, DEBUG_SAMPLE, and FULL are run from identical prepared inputs on a bounded fixture. Purchases, opportunities, deliveries, final states, weekly metrics, run metrics, run/trajectory/pairing identities, and invariant results must be identical. Only trace records, storage, and performance may differ.

The frozen Phase 4D trace policy is:

- `NONE` for performance benchmarks and the full-cohort run;
- `SUMMARY` for verification runs that require aggregate diagnostics; and
- `FULL` only for microtraces and bounded small verification fixtures.

A retained FULL trace is limited to at most 256 agents and 50,000 events. A request exceeding either bound is rejected before execution; it is never silently truncated and represented as complete. Trace-cost measurements record runtime, primary peak memory, Python peak allocations, persisted bytes, records, and bytes per processed event. Larger-scale FULL cost may be estimated linearly from bounded bytes/event evidence and clearly labelled as an estimate, not executed merely to create a large file.

## 19. Failure-injection catalogue

Each case changes one intended fault and expects a specific exception before protected evidence can be mutated:

- corrupted protected hash;
- initialization file/cohort hash mismatch;
- alpha/regime or initialization/regime mismatch;
- duplicate customer identity;
- malformed history state or delivery-availability pair;
- invalid eligibility boundary;
- missing/incoherent delivery reference;
- unsupported delivery uncertainty label;
- unapproved nonzero production price sensitivity;
- event chronology regression;
- dangling/duplicate delivery realization;
- duplicate/stale live opportunity;
- resampling exhaustion;
- direct output alias;
- hard-link/same-file output alias; and
- invalid horizon/period/bin configuration.

Failures must be loud and contextual. Tests cannot silently repair, skip a customer, select another regime, expand a bracket, clamp a delivery, or substitute a parameter.

## 20. Opportunity-regime and uncertainty-entry sanity runs

Small and medium deterministic verification runs exercise all four opportunity members and all eight signed-days entries. Their purposes are limited to:

- successful protected binding;
- finite calculations;
- expected broad opportunity-count ordering from the declared waits;
- exact replay;
- invariant conservation; and
- rough reproduction of Phase 4B 180-day baseline behaviour only when the complete Phase 4B reference population, horizon, conditions, and seed policy are intentionally reconstructed.

These are implementation-consistency checks. They do not select a best regime, rank uncertainty entries, attach weights, or create scenario findings. A Phase 4B target-reproduction check remains verification because that target calibrated alpha; it is not independent validation.

## 21. Mechanism ablation checks

Bounded synthetic checks compare:

- zero versus central delivery sensitivity;
- unavailable versus observed delivery experience;
- periodic versus shifted opportunity timing;
- trace NONE versus FULL; and
- zero delivery shift versus one clearly synthetic feasibility-test shift.

They verify that a mechanism activates or deactivates where expected. They are not the proposal's Phase 5 substantive ablation study and produce no research ranking or scenario conclusion.

## 22. Extreme valid load tests

Synthetic stress profiles include:

- all agents initially eligible;
- high opportunity frequency;
- extremely low purchase probability;
- high but finite purchase probability;
- many purchases and pending deliveries;
- large same-time event groups;
- intentionally large heap occupancy; and
- delivery plans mostly beyond the horizon.

Every profile has a bounded agent/event ceiling and explicit expected invariants. A failure that indicates a semantic defect stops certification. Resource exhaustion is recorded as a performance limitation, not repaired by changing the model.

## 23. Benchmark workload design

### 23.1 Reference conditions

The reference benchmark uses:

- the Phase 4B approved full initialization state or a deterministic benchmark-only prefix selected by SHA-256 rank of `customer_unique_id`;
- `shifted_c7_m30` with its own protected alpha;
- central signed-days delivery sensitivity;
- price adjustment zero and `theta_price = 0`;
- delivery shift zero and the protected coherent delivery reference;
- 364 half-open days;
- trace NONE;
- no final-state persistence; and
- no scenario comparison or behavioural interpretation.

Subset cohorts are computational fixtures only. Rank the approved persistent customers by SHA-256 of the UTF-8 encoding of `phase4d-benchmark-v1` concatenated with `customer_unique_id`, using an unambiguous delimiter fixed in configuration. Select the first `N` ranked identities for each size. The resulting 256, 1,000, 5,000, 10,000, and 25,000 cohorts are nested subsets of the full 52,230-customer cohort. Python's process-randomized `hash()` is prohibited.

Their identities include the namespace, delimiter rule, subset size, ordered customer-identity digest, and source-cohort hash. They are described as **deterministic benchmark subsets**, not statistically representative samples. They do not become Phase 5 populations and their outcomes are not reported as research findings.

### 23.2 Dedicated certification seeds

The frozen Phase 4D seed registry is:

```text
44001
44002
44003
44004
44005
```

Stable seed assignments are recorded in configuration and every generated evidence row. These seeds remain distinct from Phase 4B calibration seeds `410xx`, Phase 4B verification seeds `420xx`, and the Phase 4C smoke seed `43001`. They are certification/benchmark seeds only and do not select the Phase 5 research seed registry.

### 23.3 Scale progression

Use the progression:

```text
256 -> 1,000 -> 5,000 -> 10,000 -> 25,000 -> 52,230 agents
```

Use one unreported 256-agent instrument warm-up before the ladder and one unreported 10,000-agent warm-up before the primary timing measurements. Prefer five measured repetitions at the primary 10,000-agent size using the five dedicated seeds when execution cost remains reasonable. Fewer repetitions are permitted for larger cohorts under the declared protocol: three at 25,000 when prior safety gates pass and one required full-cohort seed. Every primary size must receive an explicit evidence status even if a later repetition is stopped for safety. A second full-cohort run is optional and permitted only to diagnose anomalous runtime, incomplete memory measurement, unexpected reconciliation, material environmental noise, or near-ceiling behaviour; its reason must be recorded.

Each row reports preparation, engine-only, serialization, and end-to-end wall time; primary/secondary memory measures; processed events; opportunities; purchases; deliveries; maximum queue size; events/second; and agents/second. Results include hardware, OS, CPU count, Python/package versions, commit, configuration hash, seed, trace level, and measurement method.

### 23.4 Warm-up and noise

Retain every repetition and report the individual measurements, median, minimum, maximum, and median absolute deviation rather than only a mean. Record background-system caveats. Benchmarks run in fresh subprocesses so memory and process state are isolated. The median end-to-end wall time is the primary timing statistic.

Wall time uses `time.perf_counter_ns`. CPU time may be reported as context but does not replace wall time.

## 24. Interpreting the proposal's lightweight target

The proposal states both:

- a baseline demonstration of 10,000 agents over 52 weekly periods and at least 30 independent seeds; and
- that a singular complete baseline scenario run should finish within 60 seconds, with peak memory below 2 GB for the baseline configuration.

The text does not explicitly say that all 30 seeds together must finish within 60 seconds. For operational verification, the researcher freezes the following interpretation while retaining the ambiguity in the historical proposal wording:

1. **single-run target:** one complete 10,000-agent, 364-day baseline run, including preparation, simulation, aggregation, and compact output, has median end-to-end wall time below 60 seconds and primary peak process memory below 2 GB on reported hardware;
2. **30-seed evidence:** Phase 4D is not required to execute a complete production 30-seed batch. Calculate `projected_sequential_30_seed_runtime = 30 * measured_median_single_seed_runtime` from the repeated 10,000-agent benchmark and label it explicitly `PROJECTED`;
3. **no unstated batch target:** the projected 30-seed batch receives no invented 60-second pass threshold and is never reported as observed runtime. A bounded multi-seed orchestration check may verify execution plumbing but is not a Phase 5 experiment;
4. **no Phase 5 inference:** baseline benchmark outcomes are discarded or retained only as technical digests and are never analysed as scenario results.

The later requirement for at least 30 research seeds remains a Phase 5 experiment-design requirement. This Phase 4D interpretation does not freeze Phase 5's seed registry or final experiment population.

## 25. Memory measurement

Use two complementary standard-library measurements rather than add a heavyweight profiler:

1. **primary certification measure:** process peak working set/RSS, including Python, NumPy/pandas native allocations, heap, loaded artifacts, and output buffers. On Windows, a small `ctypes` wrapper around `GetProcessMemoryInfo` records `PeakWorkingSetSize` from the isolated child. A POSIX implementation may use `resource.getrusage` with platform units documented.
2. **secondary diagnostic measure:** `tracemalloc` peak Python-managed allocations, useful for locating Python object pressure but explicitly incomplete for native allocations.

If the primary Windows whole-process measurement cannot be verified, an already-installed `psutil` may be used only as a documented fallback; adding it as a dependency requires a separate explicit dependency decision. Phase 4D must not add a heavyweight profiler. The report names the exact method and reports working set and `tracemalloc` separately without implying that they measure the same thing.

For the projected sequential 30-seed cost, report the resource interpretation separately. Do not multiply or sum per-seed peak memory as if all seeds ran concurrently.

## 26. Scaling analysis

Report observed runtime and memory against both agents and processed events. Include:

- raw scale table;
- runtime per agent and per event;
- events/second;
- maximum queue size per agent;
- adjacent-size runtime ratios; and
- a simple descriptive least-squares line of runtime versus processed events, with residuals and no claim that it proves asymptotic complexity.

Implementation-level expectation (`heapq` operations and event volume) remains separate from empirical scaling. No benchmark is used to select an opportunity member.

## 27. Full-cohort feasibility protocol

Run one actual production-engine seed on the complete 52,230-customer approved cohort using `shifted_c7_m30`, its approved regime-bound alpha, central signed-days delivery sensitivity, `theta_price = 0`, delivery shift zero, and trace NONE. Use the dedicated Phase 4D seed fixed by the implementation plan, omit final-state persistence, preserve compact weekly/run metrics, and hash-protect all inputs before and after.

The full-cohort run is a feasibility/performance check only. It records wall time, peak working set, Python peak allocation, processed events, queue peak, throughput, invariants, and canonical behavioural digest. It does not establish the Phase 5 population.

The approved full-cohort abort/safety ceilings are 15 minutes wall-clock time and 4 GB process working set. They are not performance-pass thresholds. Crossing, or being demonstrably about to cross, either ceiling must terminate the isolated child cleanly where possible, preserve available diagnostics, and record a full-cohort performance limitation. It never triggers silent subset substitution, altered semantics, or a smaller replacement run. Only one successful full-cohort run is required; any optional diagnostic repetition follows the rules in Section 23.3.

## 28. Evidence concerning a 10,000-agent Phase 5 population

Phase 4D reports whether 10,000 agents are computationally necessary, convenient, or unnecessary relative to the measured full cohort. It does not choose the Phase 5 population.

The report must distinguish:

- full cohort feasible within practical resource limits;
- full cohort feasible but materially slower/heavier than 10,000;
- full cohort infeasible under approved safety ceilings; and
- insufficient evidence because a benchmark could not complete.

Any later choice must also consider statistical precision, scenario design, and researcher approval, which are Phase 5 matters.

## 29. Output and trace cost

Measure compact result JSON/CSV bytes and, on a bounded workload, SUMMARY, DEBUG_SAMPLE, and FULL trace bytes within the Section 18 limits. Report bytes per agent and per processed event, runtime ratio versus NONE, and memory difference. Large-scale trace sizes may be estimated from measured bytes/event with an explicit linearity caveat.

The Phase 4D verification trace policy is frozen in Section 18 but does not freeze the Phase 5 trace level.

## 30. Atomic-output decision

Phase 4D will implement the approved narrow robustness improvement deferred by the Phase 4C review: create a temporary sibling file, write and validate complete content, flush/close it as required, and replace the destination with `os.replace`. Validate output isolation before creating the temporary file and remove orphaned temporary files on handled failure where safe.

This fix is semantics-preserving, follows the existing Phase 4B atomic-writer pattern, and ensures cross-process byte-equality evidence cannot be confused by interrupted partial output. It requires focused RED-to-GREEN tests proving successful replacement, preservation of an existing destination after a pre-replacement write failure, unchanged behavioural outputs, cleanup where safe, and no mutation of protected direct/hard-link aliases. It does not alter engine behaviour or previous smoke evidence.

## 31. Generated evidence artifacts

Generated artifacts remain Git-ignored:

| Path | Purpose |
| --- | --- |
| `outputs/verification/phase4d_microtrace_results.csv` | One row per exact trace and expected/actual digest. |
| `outputs/verification/phase4d_invariant_audit.csv` | Run-level invariant and reconciliation evidence. |
| `outputs/verification/phase4d_replay_audit.csv` | Fresh-process, RNG-domain, CRN, and trace-invariance comparisons. |
| `outputs/verification/phase4d_stress_results.csv` | Edge/load/failure-injection outcomes and diagnostics. |
| `outputs/verification/phase4d_performance.csv` | Repetition-level timing, throughput, environment, and workload data. |
| `outputs/verification/phase4d_memory.csv` | Working-set and Python-allocation measurements with method metadata. |
| `outputs/verification/phase4d_trace_cost.csv` | Trace mode behavior digest, runtime, memory, records, and bytes. |
| `outputs/verification/phase4d_full_cohort.csv` | One-row full-cohort feasibility outcome and safety status. |
| `outputs/verification/phase4d_certification.json` | Gate outcomes, overall certification, hashes, configuration identity, and unresolved limitations. |
| `outputs/reports/olist_phase4d_engine_verification.md` | Human-readable evidence, limitations, and thesis-ready traceability. |

Machine-readable tables contain no scenario ranking, behavioural conclusion, or automatic Phase 5 population choice. Large temporary FULL traces may be deleted after their digest/size/reconciliation is recorded if the configuration declares that retention policy.

## 32. Protected-input and source-integrity strategy

Hash before and after every real certification/performance stage:

- Phase 3D policy;
- Phase 4A semantic config;
- Phase 4B initialization and delivery reference;
- Phase 4B baseline calibration, delivery refit, delivery uncertainty, handoff manifest, and calibration config;
- Phase 4C engine config; and
- the version-controlled Phase 4D verification config.

Record the Git commit and a digest of the Phase 4C production source modules used by the campaign. Generated outputs must be path-distinct and checked for resolved-path and hard-link aliasing before opening. A protected mutation, source/config change during a campaign, or mixed commit across benchmark rows is a correctness hard failure.

The Phase 4D runner reads upstream evidence and does not rewrite Phase 4A–4C artifacts.

## 33. Staged execution and hard-stop policy

The eventual runner should execute in this order:

1. validate configuration, environment, clean source identity, and protected hashes;
2. run microtraces, invariant/reconciliation, parity, binding, edge, and failure-injection certification;
3. run fresh-process replay, RNG isolation, CRN, and trace invariance;
4. stop immediately if any correctness gate fails;
5. run bounded stress profiles;
6. run the scale progression under safety ceilings;
7. run the 10,000-agent repeated performance protocol;
8. run the full-cohort feasibility check if prior resource gates permit;
9. verify hashes again, render evidence atomically, and assign certification statuses; and
10. stop for researcher review before Phase 5.

Weak speed, high memory, or inconvenient scaling does not justify a behaviour change. A detected semantic defect stops and is reported before any fix. A narrow fix requires RED-to-GREEN evidence, exact replay/parity re-certification, a full regression suite, regenerated affected Phase 4D evidence, and independent review.

## 34. Certification gates and statuses

### 34.1 Frozen gates

| Gate | Pass condition |
| --- | --- |
| G1 Manual semantic correctness | All ten approved microtraces match their independent event/state/accounting oracles. |
| G2 Invariants/reconciliation | Zero unresolved conservation, identity, queue, delivery, weekly, or accounting failures. |
| G3 Deterministic reproducibility | Required fresh-process replay, RNG-domain isolation, CRN boundaries, ordering/boundaries, trace invariance, and explicit failure behaviour pass. |
| G4 Cross-phase parity | Phase 4B/4C opportunity scheduling parity remains exact for all four approved regimes, and alpha/provenance binding succeeds. |
| G5 Integrity | All protected hashes and campaign source/config identities remain unchanged. |
| G6 Performance status | The 10,000-agent one-seed runtime and memory results are measured and reported against the approved target; this gate determines performance status rather than scientific correctness. |

Any unresolved failure in G1–G5 yields overall `FAIL`. G6 cannot override correctness and a G6 target miss alone cannot produce `FAIL`.

### 34.2 Performance status

Performance is recorded separately:

- `TARGET_MET`: the approved 10,000-agent single-run runtime and memory targets pass;
- `TARGET_NOT_MET`: measurement completes but one or both targets fail;
- `FULL_COHORT_LIMITATION`: correctness passes but the full cohort crosses an approved safety/resource limit; or
- `NOT_MEASURED`: measurement could not be completed for a documented external reason.

### 34.3 Overall certification

- `PASS`: G1–G5 pass, the primary 10,000-agent target passes, and full-cohort feasibility has an evidence status;
- `PASS_WITH_PERFORMANCE_LIMITATION`: G1–G5 pass, but one or more declared performance targets or the full-cohort feasibility protocol has a measured limitation; and
- `FAIL`: any unresolved failure exists in G1–G5 or a required correctness layer is not completed.

`NOT_MEASURED` cannot produce an unconditional `PASS`; it requires researcher review and a qualified outcome. Certification logic is deterministic from gate records, not a weighted score.

## 35. Performance-limitation and optimization policy

If a target is missed:

1. preserve the failing measurement and environment metadata;
2. profile by phase, processed events, queue size, and allocation category;
3. propose only a semantics-preserving optimization;
4. obtain approval when the change affects a public/internal contract beyond the narrow Phase 4D allowance;
5. add exact before/after behavioral-digest parity tests;
6. rerun the affected benchmark and every correctness gate that could be influenced; and
7. report both pre- and post-optimization evidence.

Permitted candidates include reducing object allocation, avoiding repeated DataFrame construction, compacting internal state/event records, and batching post-processing. Prohibited shortcuts include coarsening time, removing events, changing opportunity processes or RNG keys, dropping customers, altering output definitions, or selecting a faster regime.

No optimization is implemented merely because it appears theoretically faster. Measurement must show a meaningful bottleneck.

## 36. Reporting design

The Markdown report should include:

1. purpose and evidence boundary;
2. frozen engine and protected-input identity;
3. verification architecture and distinction from validation;
4. microtrace pass table;
5. ordering, opportunity-stream, parity, and binding results;
6. delivery, horizon, conservation, and reconciliation results;
7. replay, RNG-domain, CRN, and trace-invariance evidence;
8. failure-injection outcomes;
9. bounded regime/uncertainty/mechanism sanity evidence;
10. load-stress evidence;
11. runtime and memory protocol/environment;
12. scale and trace-cost tables;
13. 10,000-agent target status and separate 30-seed evidence;
14. full-cohort feasibility;
15. correctness and performance certifications;
16. limitations and any semantics-preserving fixes;
17. implications for later Phase 5 design; and
18. explicitly deferred research decisions.

The report must state that engine verification is not independent behavioural validation and that performance/sanity runs are not scenario-result evidence.

## 37. Testing strategy

Implementation uses RED-to-GREEN TDD for new harness behavior and the atomic-output fix. Required tests include:

- strict configuration and campaign-stage validation;
- independent-oracle microtrace schemas and comparisons;
- complete invariant/reconciliation coverage and unavailable-check handling;
- order permutation and same-time collisions;
- one-live-opportunity audit under mixed branches;
- multi-agent/multi-seed parity for all four regimes;
- regime/alpha/provenance corruption;
- logistic and delivery extremes;
- horizon edge values;
- cross-process canonical equality under varied `PYTHONHASHSEED`;
- RNG-domain and CRN causal-divergence boundaries;
- trace behavior digest equality;
- failure injection, including hard links where the platform supports them;
- benchmark metric/schema calculations using a fake clock/memory provider;
- Windows working-set and `tracemalloc` metadata contracts;
- scaling/trace-size calculations without machine-speed assertions in pytest;
- protected hashes, source/config identity, and output isolation;
- atomic output interruption/replacement;
- deterministic certification-state calculation; and
- explicit absence of Phase 5 matrix, calibration, fitting, ranking, and automatic population selection.

Normal pytest remains synthetic and deterministic. Real Olist/full-cohort certification runs occur only through the guarded Phase 4D runner and are not prerequisites for ordinary unit-test collection.

## 38. Thesis traceability

### Methodology

- layered verification architecture;
- independent hand-computable traces and formal invariants;
- deterministic replay, keyed RNG isolation, and CRN rules;
- performance, memory, scaling, and trace-cost protocols;
- separation of implementation verification from validation; and
- correctness versus performance certification.

### Results

- gate-level pass/fail evidence;
- replay/parity/integrity results;
- runtime and memory tables;
- 10,000-agent target and separate 30-seed evidence;
- full-cohort feasibility;
- scaling and trace overhead; and
- documented defects/fixes or limitations.

### Discussion

- limits of verification as evidence of behavioural credibility;
- computational trade-offs of the global heap;
- whether full-cohort execution is practical;
- whether a 10,000-agent population is only computationally convenient;
- implications of trace overhead; and
- any performance limitation without hidden downsampling or changed semantics.

Phase 4D does not write thesis chapters.

## 39. Frozen Phase 4D researcher decisions and remaining deferrals

The researcher has approved the operational one-seed target interpretation, projected rather than required observed 30-seed cost, seeds `44001`–`44005`, the `phase4d-benchmark-v1` nested SHA-256 subsets, one required full-cohort run, 15-minute/4-GB abort ceilings, bounded FULL traces, native Windows plus `tracemalloc` memory evidence, and the atomic smoke-output fix. These are frozen Phase 4D verification decisions.

Still deferred to Phase 5 are the final experiment population, research seed registry/count beyond the proposal minimum, scenario matrix, nonzero price sensitivity assumptions, delivery shifts, uncertainty combinations, final trace policy, and substantive statistical summaries. Phase 4D evidence may inform but cannot automatically determine them.

## 40. Phase 5 boundary

Phase 5 alone will determine the final experiment population, experiment seeds, scenario matrix, price-sensitivity assumptions, delivery shifts, uncertainty combinations, comparative/ablation analyses, and research-result summaries. Phase 4D performance evidence informs those decisions but cannot make them automatically.

No Phase 4D table may contain a winner, preferred regime, recommended scenario, behavioural ranking, or research-effect conclusion.

## 41. Acceptance criteria for this design

The Phase 4D design is acceptable only if it:

1. preserves Phase 4A semantics, Phase 4B handoff/calibration, Phase 3D policy, and Phase 4C engine behaviour;
2. recommends layered certification rather than treating one large run as proof;
3. defines independent, hand-computable microtraces with exact expected records;
4. certifies ordering, one-live-stream behavior, four-regime parity, alpha binding, decision arithmetic, delivery chronology, conservation, reconciliation, and horizon edges;
5. defines fresh-process replay and exact byte/numeric/semantic equality categories;
6. tests isolated RNG domains and causally precise CRN divergence;
7. proves trace observability cannot change behavior;
8. defines explicit one-fault-at-a-time failure injection;
9. treats regime, uncertainty, and ablation runs as sanity evidence only;
10. defines bounded synthetic load tests without new research assumptions;
11. measures end-to-end and engine-only runtime, total-process and Python memory, throughput, scaling, and trace cost;
12. reports the 10,000-agent one-seed target separately from 30-seed batch evidence;
13. defines a guarded full-cohort production-engine feasibility protocol without choosing the Phase 5 population;
14. recommends atomic replacement as a narrow robustness fix;
15. separates correctness certification from performance status using `PASS`, `PASS_WITH_PERFORMANCE_LIMITATION`, and `FAIL`;
16. prohibits semantic changes, downsampling, or regime selection to meet performance targets;
17. protects all upstream artifacts and records source/config identity;
18. produces only generated verification evidence and a report, not research scenario results;
19. defines TDD and distinguishes unit, certification, and benchmark evidence;
20. maps evidence to thesis methodology/results/discussion without writing chapters;
21. leaves Phase 5 decisions explicitly deferred; and
22. performs no verification campaign, calibration, refit, scenario experiment, or Phase 5 work during this design task.

