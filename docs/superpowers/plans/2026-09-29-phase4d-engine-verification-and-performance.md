# Phase 4D Engine Verification and Performance Certification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Certify the frozen Phase 4C event-loop engine through independent semantic oracles, invariant and replay evidence, guarded stress tests, and reproducible runtime/memory benchmarks without changing behavioural methodology or beginning Phase 5.

**Architecture:** Add a layered verification package around the existing production engine: strict protocol configuration, independent microtrace and invariant auditors, fresh-process replay and stress harnesses, deterministic benchmark cohorts, and an isolated performance worker monitored by a parent runner. Correctness gates complete before machine-dependent performance work; generated evidence is atomic, hash-guarded, Git-ignored, and summarized by a deterministic certification decision that keeps scientific correctness separate from performance status.

**Tech Stack:** Python 3.12; standard-library `dataclasses`, `enum`, `hashlib`, `heapq`, `json`, `math`, `os`, `pathlib`, `statistics`, `subprocess`, `tempfile`, `time`, `tracemalloc`, and Windows `ctypes`; existing pandas, NumPy, PyYAML, and pytest; no new profiler or ABM dependency.

**Spec:** `docs/superpowers/specs/2026-09-29-phase4d-engine-verification-and-performance-design.md`

## Global Constraints

- Repository-root `AGENTS.md` applies. Preserve the existing staged `AGENTS.md` user modification: do not edit, restore, unstage, or include it in any Phase 4D commit.
- Phase 4A semantics, Phase 4B calibration/handoff, Phase 3D policy, and Phase 4C production behaviour are frozen read-only authorities. A verified semantic conflict or protected-hash mutation is a hard stop, not an invitation to rewrite methodology.
- Do not recalibrate alpha, refit coefficients, introduce nonzero production `theta_price`, add behavioural mechanisms, rank regimes, execute the Phase 5 scenario matrix, or choose the Phase 5 population.
- Use only opportunity members `shifted_c7_m30`, `shifted_c14_m60`, `periodic_c7_i30`, and `periodic_c14_i60`, each with its own protected alpha.
- Use Phase 4D seeds `44001`, `44002`, `44003`, `44004`, and `44005`; they are not Phase 5 research seeds.
- The primary measured target is one 10,000-agent, 52-period, one-seed run: median end-to-end wall time `< 60` seconds and peak process working set `< 2 GiB`. Report the 30-seed sequential time only as `PROJECTED = 30 * median_single_seed_seconds`.
- Build nested deterministic benchmark subsets at 256, 1,000, 5,000, 10,000, and 25,000 agents with SHA-256 over `b"phase4d-benchmark-v1" + b"\x00" + customer_unique_id.encode("utf-8")`; freeze the NUL separator in configuration as hexadecimal `00`. Never use Python `hash()` or call the cohorts statistically representative.
- The required full-cohort run uses all 52,230 approved customers, `shifted_c7_m30`, central signed-days delivery sensitivity, zero price sensitivity, zero delivery shift, trace `NONE`, seed `44005`, a 15-minute wall ceiling, and a 4-GiB working-set abort ceiling.
- Trace policy is `NONE` for performance/full cohort, `SUMMARY` for aggregate verification, and `FULL` only for at most 256 agents and 50,000 retained events. Oversized FULL requests fail before execution and are never silently truncated.
- Primary memory evidence is Windows `PeakWorkingSetSize`; secondary evidence is `tracemalloc`. `psutil` is only a documented fallback if already available or separately approved; do not add it automatically.
- Every implementation task follows focused RED → GREEN TDD, relevant regressions, intended-files-only commit, and progress-ledger update. Real certification/benchmark steps run only after correctness gates pass.
- Generated Phase 4D evidence remains Git-ignored. Reject resolved-path and hard-link aliasing with protected artifacts before opening outputs.

## Review Focus

1. **Monitor races at safety ceilings:** the parent must terminate a benchmark child cleanly when wall or working-set limits are reached and preserve a structured limitation record rather than losing evidence; Task 9 pins timeout and memory-abort paths with fake providers and a bounded child.
2. **Subset identity ambiguity:** Unicode/customer IDs and input-row permutations must produce the same nested SHA-256 order with no duplicate identities; Task 8 pins canonical encoding, uniqueness, nesting, and process independence.
3. **False replay equality:** comparison must distinguish behavioural bytes/numbers from legitimately variable environment metadata, and must fail when a trajectory changes behind unchanged metadata; Task 5 pins all three equality classes and digest mismatch.
4. **Trace-bound bypass:** FULL trace limits must be checked against both requested agents and retained-event cap before a large run starts; Tasks 1 and 5 pin configuration and runtime enforcement.
5. **Partial artifact replacement:** a serializer failure must leave an existing smoke/evidence destination byte-identical and remove its temporary sibling safely; Task 2 pins pre-replacement failure and protected hard-link isolation.

---

## File Structure

### New version-controlled configuration

- `configs/simulation_verification.yaml` — frozen Phase 4D seeds, SHA-256 subset namespace, trace bounds, benchmark repetitions, targets, full-cohort conditions/safety ceilings, protected inputs, outputs, and certification gates.

### New focused modules

- `src/sme_sim/simulation/verification_config.py` — strict protocol schema, enums, protected inputs, and output declarations.
- `src/sme_sim/simulation/atomic_io.py` — sibling-temporary atomic text/CSV replacement shared by smoke and Phase 4D writers.
- `src/sme_sim/simulation/microtrace_verification.py` — ten independent-oracle microtrace definitions and result records.
- `src/sme_sim/simulation/invariant_audit.py` — closed-population, queue, delivery, weekly, and run-level reconciliation records.
- `src/sme_sim/simulation/replay_verification.py` — canonical behavioural payload/digest, fresh-process comparison, RNG/CRN, and trace equivalence.
- `src/sme_sim/simulation/stress_verification.py` — bounded boundary/extreme/failure-injection and mechanism-certification cases.
- `src/sme_sim/simulation/benchmark_subsets.py` — deterministic nested SHA-256 benchmark cohort construction.
- `src/sme_sim/simulation/performance_verification.py` — isolated workload request/result contracts, Windows peak-working-set monitor, `tracemalloc`, and descriptive scaling calculations.
- `src/sme_sim/simulation/verification_runner.py` — guarded staged campaign CLI, protected hashes, evidence writers, gate decision, and report rendering.

### Existing files modified

- `src/sme_sim/simulation/engine_runner.py` — use atomic output replacement without changing smoke schemas or engine behaviour.
- `src/sme_sim/simulation/__init__.py` — export stable Phase 4D interfaces only after their tests pass.
- `README.md`, `docs/assumptions.md`, `docs/data_dictionary.md` — document completed certification only in Task 12 after real evidence exists.

### New tests

- `tests/test_simulation_verification_config.py`
- `tests/test_simulation_atomic_io.py`
- `tests/test_simulation_microtraces.py`
- `tests/test_simulation_invariant_audit.py`
- `tests/test_simulation_replay_certification.py`
- `tests/test_simulation_stress_certification.py`
- `tests/test_simulation_mechanism_certification.py`
- `tests/test_simulation_benchmark_subsets.py`
- `tests/test_simulation_performance_verification.py`
- `tests/test_simulation_verification_runner.py`

## Evidence-Class Boundary

- **UNIT TEST:** fast deterministic pytest of one contract or permitted robustness fix; synthetic data only.
- **CERTIFICATION TEST:** integrated semantic/replay/integrity evidence run by the guarded Phase 4D campaign; may read protected artifacts but never mutates them.
- **PERFORMANCE BENCHMARK:** isolated real workload with hardware/runtime metadata and safety monitoring; it is not asserted against machine speed in pytest.

---

### Task 1: Verification Configuration, Evidence Schemas, and Protected Inputs

**Files:**
- Create: `configs/simulation_verification.yaml`
- Create: `src/sme_sim/simulation/verification_config.py`
- Create: `tests/test_simulation_verification_config.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: `SimulationEngineConfig`, Phase 4D spec constants, protected artifact paths/hashes.
- Produces: `CertificationStatus`, `PerformanceStatus`, `TracePolicy`, `BenchmarkProtocol`, `FullCohortProtocol`, `Phase4DVerificationConfig`, and `load_phase4d_verification_config(path)`.

- [ ] **Step 1: Write failing strict-protocol tests (UNIT TEST)**

  Add tests named `test_committed_phase4d_protocol_matches_frozen_researcher_decisions`, `test_unknown_or_changed_protocol_value_is_rejected`, `test_full_trace_bounds_are_both_enforced`, and `test_outputs_cannot_alias_protected_inputs`. Assert exact seeds `(44001, ..., 44005)`, namespace `phase4d-benchmark-v1`, sizes `(256,1000,5000,10000,25000,52230)`, 10k target `(60 seconds, 2 GiB)`, full-cohort `(900 seconds, 4 GiB, seed 44005)`, FULL `(256 agents, 50000 events)`, exact four regimes, exact output paths, and exact certification gate names.

- [ ] **Step 2: Run the focused test and verify RED**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_simulation_verification_config.py -v`

  Expected: FAIL because the config/module do not exist.

- [ ] **Step 3: Implement the immutable protocol schema**

  Define strict dataclasses/enums and:

  ```python
  def load_phase4d_verification_config(path: str | Path) -> Phase4DVerificationConfig: ...
  def validate_trace_request(config: Phase4DVerificationConfig, *, level: TraceLevel, agents: int, retained_events: int | None) -> None: ...
  def phase4d_protected_paths(config: Phase4DVerificationConfig, repository_root: Path) -> tuple[Path, ...]: ...
  ```

  Reject unknown keys, duplicate seeds/sizes, nonnested size order, wrong regimes/reference conditions, altered target/ceilings, any Phase 5 scenario/selection field, and output aliases. Store no behavioural coefficient copies; reference protected Phase 4B/4C sources.

- [ ] **Step 4: Run Task 1 GREEN and config regressions**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_simulation_verification_config.py tests/test_simulation_engine_config.py tests/test_simulation_handoff.py -v`

  Expected: PASS.

- [ ] **Step 5: Commit intended files and update the ledger**

  Commit: `feat: define phase4d certification protocol`

---

### Task 2: Atomic Smoke and Evidence Output Replacement

**Files:**
- Create: `src/sme_sim/simulation/atomic_io.py`
- Create: `tests/test_simulation_atomic_io.py`
- Modify: `src/sme_sim/simulation/engine_runner.py`
- Modify: `tests/test_simulation_engine_runner.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: serialized UTF-8 text or a DataFrame, destination path, existing output-isolation checks.
- Produces: `atomic_write_text(path, text, *, validator=None)` and `atomic_write_dataframe_csv(path, frame, *, validator=None)`.

- [ ] **Step 1: Write failing atomicity tests (UNIT TEST)**

  Add `test_atomic_writer_replaces_complete_destination`, `test_failed_pre_replace_write_preserves_existing_destination`, `test_atomic_csv_is_canonical_and_complete`, `test_temporary_file_is_removed_after_handled_failure`, and extend the smoke test with `test_atomic_smoke_writer_preserves_behavioural_payload`. Simulate serializer/validator failure before `os.replace`; assert prior bytes are unchanged. Cover direct and hard-link protected aliases before any temporary file is opened.

- [ ] **Step 2: Run the focused tests and verify RED**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_simulation_atomic_io.py tests/test_simulation_engine_runner.py -v`

  Expected: FAIL because atomic helpers are absent and the smoke writer writes destinations directly.

- [ ] **Step 3: Implement sibling-temporary replacement and adopt it in smoke output**

  Write within the destination directory, flush and `os.fsync` the file where supported, close, validate, then call `os.replace`. Clean the temporary sibling on handled failure. Keep JSON sorting/newline and CSV column order exactly unchanged.

- [ ] **Step 4: Prove behavioural and protected-evidence parity**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_simulation_atomic_io.py tests/test_simulation_engine_runner.py tests/test_simulation_engine.py tests/test_simulation_handoff.py -v`

  Expected: PASS; pre/post smoke payloads are semantically identical and protected inputs remain byte-identical.

- [ ] **Step 5: Commit intended files and update the ledger**

  Commit: `fix(simulation): replace smoke outputs atomically`

---

### Task 3: Independent Manually Solvable Microtrace Harness

**Files:**
- Create: `src/sme_sim/simulation/microtrace_verification.py`
- Create: `tests/test_simulation_microtraces.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: existing event, decision, scheduler, delivery, queue, reporting, and engine APIs; no production configuration changes.
- Produces: `MicrotraceOracle`, `MicrotraceResult`, `approved_microtrace_catalog()`, `execute_microtrace(case)`, and `certify_microtrace_catalog(cases)`.

- [ ] **Step 1: Write failing independent-oracle tests (CERTIFICATION TEST)**

  Create explicit expected ordered records, final states, counters, and queue/pending identities for:
  `MT_A_NO_PURCHASE`, `MT_B_PURCHASE_DELIVERY`, `MT_C_COOLDOWN_RENEWAL`, `MT_D_INTERLEAVED_AGENTS`, `MT_E_PENDING_DELIVERIES`, `MT_F_EQUAL_TIME_COLLISION`, `MT_G_HORIZON_ENDPOINT`, `MT_H_MISSING_DELIVERY`, `MT_I_PERIODIC_SEQUENCE`, and `MT_J_SHIFTED_SEQUENCE`.

  Assert catalog IDs exactly match this list; each oracle is literal/precomputed and cannot call the production function it checks. Include exact utility/probability and keyed uniform values for decision fixtures, exact delivery purchase linkage, exactly 52 week rows, no day-364 processing, and terminal live-opportunity state.

- [ ] **Step 2: Run the microtrace suite and verify RED**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_simulation_microtraces.py -v`

  Expected: FAIL because the microtrace contracts do not exist.

- [ ] **Step 3: Implement the catalog and comparison harness**

  Keep fixture construction separate from expected oracles. Use existing pure draw seams/keyed RNG; do not expose scripted draws through production CLI/configuration. `MicrotraceResult` records expected/actual behavioural digests plus field-level mismatches and never turns a mismatch into a warning.

- [ ] **Step 4: Run GREEN plus Phase 4C semantic regressions**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_simulation_microtraces.py tests/test_simulation_event_queue.py tests/test_simulation_decision_runtime.py tests/test_simulation_delivery_runtime.py tests/test_simulation_reporting.py -v`

  Expected: PASS.

- [ ] **Step 5: Commit intended files and update the ledger**

  Commit: `test(simulation): add phase4d microtrace certification`

---

### Task 4: Closed-Population Invariants and Exact Reconciliation

**Files:**
- Create: `src/sme_sim/simulation/invariant_audit.py`
- Create: `tests/test_simulation_invariant_audit.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: `SimulationResult`, initial IDs/states, trace records when required, and approved horizon.
- Produces: `InvariantAuditRecord`, `InvariantAuditResult`, and `audit_simulation_result(...)`.

- [ ] **Step 1: Write failing accounting tests (CERTIFICATION TEST)**

  Add tests for exact identities: initial equals final population; unique IDs; processed events equals opportunities plus realized deliveries; purchases equal generated purchase IDs and scheduled deliveries; realized plus pending equals purchases; weekly opportunity/purchase/delivery sums equal run totals; retained count equals final `repeat_count >= 1`; no week 53; maximum queue/live-stream evidence is coherent. Inject one mismatch at a time and require named failed checks rather than a generic boolean.

- [ ] **Step 2: Run and verify RED**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_simulation_invariant_audit.py -v`

  Expected: FAIL because the integrated auditor is absent.

- [ ] **Step 3: Implement transparent invariant records**

  Define:

  ```python
  def audit_simulation_result(
      result: SimulationResult,
      *,
      initial_agent_ids: Collection[str],
      expected_final_states: bool,
  ) -> InvariantAuditResult: ...
  ```

  Each check stores name, observed values, expected relation, availability, pass/fail, and diagnostic. An unavailable check cannot silently pass. Certification mode requires every G2 check to be available.

- [ ] **Step 4: Run GREEN and existing verification regressions**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_simulation_invariant_audit.py tests/test_simulation_verification.py tests/test_simulation_engine.py tests/test_simulation_reporting.py -v`

  Expected: PASS.

- [ ] **Step 5: Commit intended files and update the ledger**

  Commit: `feat(simulation): certify engine reconciliation invariants`

---

### Task 5: Fresh-Process Replay, RNG Isolation, CRN, and Trace Certification

**Files:**
- Create: `src/sme_sim/simulation/replay_verification.py`
- Create: `tests/test_simulation_replay_certification.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: canonical `SimulationResult` payloads, bounded replay commands, seed/regime/scenario identities.
- Produces: `ReplayEquality`, `ReplayAuditRecord`, `canonical_behavioural_payload(result)`, `behavioural_digest(result)`, `compare_replays(left, right)`, and `run_fresh_process_replay(request)`.

- [ ] **Step 1: Write failing replay/equality tests (CERTIFICATION TEST)**

  In independent Python processes with different `PYTHONHASHSEED`, assert identical behavioural digests for one periodic and one shifted fixture across multiple Phase 4D seeds. Assert canonical JSON/CSV bytes where serialization permits; exact typed numeric equality for metrics/states; semantic equality where runtime/environment timestamps differ. Force a trajectory mutation behind matching metadata and require failure.

- [ ] **Step 2: Write failing RNG/CRN/trace tests (CERTIFICATION TEST)**

  Assert extra trace observation, diagnostics, no-op output rendering, and an unused delivery-resampling request do not perturb unrelated domain keys/draws. Assert nonzero price input with protected `theta_price = 0` gives an identical trajectory. For delivery sensitivity/service changes, assert keys align before the first causally permitted divergence and report that point. Assert NONE/SUMMARY/DEBUG_SAMPLE/FULL produce identical behavioural outputs and oversized FULL requests fail before execution.

- [ ] **Step 3: Run and verify RED**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_simulation_replay_certification.py -v`

  Expected: FAIL because replay comparison/fresh-process contracts are absent.

- [ ] **Step 4: Implement canonical replay and causal-divergence audits**

  Canonical serialization fixes UTF-8, LF, sorted JSON keys, CSV column order, and finite float rendering. Exclude only declared nonbehavioural environment/timing fields from the behavioural digest. Do not weaken equality after a mismatch.

- [ ] **Step 5: Run GREEN and RNG/trace regressions**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_simulation_replay_certification.py tests/test_simulation_reproducibility.py tests/test_simulation_trace.py tests/test_simulation_engine.py -v`

  Expected: PASS.

- [ ] **Step 6: Commit intended files and update the ledger**

  Commit: `feat(simulation): certify deterministic replay and rng isolation`

---

### Task 6: Failure Injection, Horizon Boundaries, and Extreme Valid Loads

**Files:**
- Create: `src/sme_sim/simulation/stress_verification.py`
- Create: `tests/test_simulation_stress_certification.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: bounded synthetic fixture factories and production validation APIs.
- Produces: `StressCase`, `StressResult`, `approved_failure_cases()`, `approved_load_cases()`, and `run_stress_case(case)`.

- [ ] **Step 1: Write failing one-fault failure tests (CERTIFICATION TEST)**

  Cover corrupted handoff hash, initialization hash mismatch, alpha/regime mismatch, missing provenance, duplicate agent IDs, malformed history state, invalid eligibility, incoherent delivery reference, unsupported uncertainty label, nonzero production price sensitivity, chronology regression, dangling delivery, duplicate live opportunity, resampling exhaustion, protected direct/hard-link alias, and invalid 364-day horizon. Require the documented exception type/message context and no protected mutation.

- [ ] **Step 2: Write failing boundary/extreme tests (CERTIFICATION TEST)**

  Exercise T0, T0+epsilon, day 7, day 14, day 357, just before day 364, exactly day 364, and after day 364; alpha extremes, every signed-days uncertainty entry, unavailable/large delivery state, zero price exposure, isolated arithmetic-only nonzero price coefficient, very short positive delivery, beyond-horizon delivery, many simultaneous events/pending deliveries, low/high finite probability, large queue, and all agents initially eligible. Assert finite utilities, probabilities in `[0,1]`, exact week assignment, no silent clamp/repair, and bounded event ceilings.

- [ ] **Step 3: Run and verify RED**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_simulation_stress_certification.py -v`

  Expected: FAIL because stress contracts/catalogs are absent.

- [ ] **Step 4: Implement bounded stress catalogs without new research parameters**

  Each case declares whether success or explicit failure is expected, its synthetic-only values, maximum agents/events, and exact invariant oracle. A semantic failure stops certification and is not automatically fixed inside this task.

- [ ] **Step 5: Run GREEN and related regressions**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_simulation_stress_certification.py tests/test_simulation_event_queue.py tests/test_simulation_delivery_runtime.py tests/test_simulation_reporting.py tests/test_simulation_handoff.py -v`

  Expected: PASS.

- [ ] **Step 6: Commit intended files and update the ledger**

  Commit: `test(simulation): add phase4d stress certification`

---

### Task 7: Cross-Phase Parity, Regime Binding, and Uncertainty-Entry Mechanism Checks

**Files:**
- Create: `tests/test_simulation_mechanism_certification.py`
- Modify: `src/sme_sim/simulation/stress_verification.py`

**Interfaces:**
- Consumes: Phase 4B shared wait primitive, `OpportunityScheduler`, protected handoff loader, eight signed-days labels, bounded synthetic runs.
- Produces: `MechanismAuditRecord` and `certify_approved_mechanisms(...)` added to `stress_verification.py`.

- [ ] **Step 1: Write failing multi-agent/multi-seed parity tests (CERTIFICATION TEST)**

  For all four approved regimes, multiple agents, multiple renewal sequences, and seeds `44001`–`44005`, compare Phase 4B reference waits/timestamps to Phase 4C scheduler output exactly. Test correct alpha acceptance plus rejection of wrong alpha, cooldown, wait/interval parameter, registry ID, and missing provenance.

- [ ] **Step 2: Write failing finite uncertainty/ablation checks (CERTIFICATION TEST)**

  Consume exactly `central_refit`, `clustered_ci_lower`, `clustered_ci_upper`, `T10`, `T15`, `T20`, `T25`, and `zero_effect`, preserving signed-days provenance. Assert finite deterministic replay without ranking/weights/distributions or binary/late-only substitution. Add bounded mechanism checks for central versus zero delivery sensitivity, unavailable versus observed delivery state, periodic versus shifted timing, and trace NONE versus FULL; record activation only, not research conclusions.

- [ ] **Step 3: Run and verify RED**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_simulation_mechanism_certification.py -v`

  Expected: FAIL because integrated mechanism audit records are absent.

- [ ] **Step 4: Implement mechanism records and exact registry enforcement**

  Reject extra/missing labels or regimes. Keep units/provenance visible and forbid rank, winner, preferred-regime, or probability fields in result schemas.

- [ ] **Step 5: Run GREEN and Phase 4B/4C parity regressions**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_simulation_mechanism_certification.py tests/test_simulation_opportunity.py tests/test_simulation_opportunity_scheduler.py tests/test_simulation_handoff.py -v`

  Expected: PASS.

- [ ] **Step 6: Commit intended files and update the ledger**

  Commit: `feat(simulation): certify phase4b phase4c mechanism parity`

---

### Task 8: Deterministic Nested Benchmark Cohorts

**Files:**
- Create: `src/sme_sim/simulation/benchmark_subsets.py`
- Create: `tests/test_simulation_benchmark_subsets.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: approved initialization DataFrame, namespace, and requested sizes.
- Produces: `BenchmarkSubset`, `canonical_benchmark_rank(namespace, customer_unique_id)`, and `build_nested_benchmark_subsets(frame, sizes, namespace)`.

- [ ] **Step 1: Write failing deterministic-subset tests (UNIT TEST)**

  Assert SHA-256 rank equals the digest of `namespace.encode("utf-8") + bytes.fromhex("00") + customer_unique_id.encode("utf-8")`; row permutations and independent processes do not alter order; Unicode IDs encode as UTF-8 deterministically; duplicate/missing IDs fail; every smaller identity tuple is a prefix/subset of every larger one; source rows are unchanged; sizes beyond 52,230 fail; and no call to built-in `hash()` is used.

- [ ] **Step 2: Run and verify RED**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_simulation_benchmark_subsets.py -v`

  Expected: FAIL because subset construction is absent.

- [ ] **Step 3: Implement stable ranking and cohort identity metadata**

  Return ordered identities, source-cohort hash, namespace, subset size, ordered-identity SHA-256, and selected rows without mutating the source frame. Label every result `deterministic_benchmark_subset`.

- [ ] **Step 4: Run GREEN and initialization regressions**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_simulation_benchmark_subsets.py tests/test_simulation_runtime_state.py tests/test_simulation_initialization.py -v`

  Expected: PASS.

- [ ] **Step 5: Commit intended files and update the ledger**

  Commit: `feat(simulation): build deterministic phase4d benchmark cohorts`

---

### Task 9: Isolated Runtime and Memory Benchmark Harness

**Files:**
- Create: `src/sme_sim/simulation/performance_verification.py`
- Create: `tests/test_simulation_performance_verification.py`
- Modify: `src/sme_sim/simulation/__init__.py`

**Interfaces:**
- Consumes: one immutable `BenchmarkRequest`, prepared subset identity, protected engine inputs, and injectable clock/memory monitor for tests.
- Produces: `BenchmarkRequest`, `BenchmarkMeasurement`, `BenchmarkStatus`, `run_benchmark_child(request_path, result_path)`, `monitor_benchmark_process(...)`, `summarize_repetitions(rows)`, and `describe_scaling(rows)`.

- [ ] **Step 1: Write failing measurement-contract tests (UNIT TEST)**

  With fake clock/memory providers, assert separate preparation/engine/serialization/end-to-end nanoseconds; process peak working set; `tracemalloc` peak; events/opportunities/purchases/realized/pending deliveries; maximum queue; events/sec; trace/output mode; environment, commit/config/subset hashes, and seed. Assert median/min/max/MAD and individual runs are retained. Assert projected sequential 30-seed seconds equals exactly `30 * median_10k_seconds` and has evidence type `PROJECTED`, never `OBSERVED`.

- [ ] **Step 2: Write failing safety-monitor tests (UNIT TEST)**

  Assert Windows peak-working-set provider returns bytes from a mocked `GetProcessMemoryInfo`; `tracemalloc` is separate; timeout or 4-GiB breach terminates a bounded child and preserves a structured `SAFETY_ABORT` record; unavailable native measurement uses only an already-available declared fallback or fails explicitly; no dependency is installed dynamically.

- [ ] **Step 3: Run and verify RED**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_simulation_performance_verification.py -v`

  Expected: FAIL because benchmark contracts/providers are absent.

- [ ] **Step 4: Implement isolated child protocol and descriptive scaling**

  Use JSON request/result files written atomically, `subprocess.Popen`, parent polling, `time.perf_counter_ns`, native Windows `PeakWorkingSetSize`, child `tracemalloc`, and deterministic termination diagnostics. `describe_scaling` returns raw ratios and a descriptive least-squares runtime-versus-events line/residuals, explicitly labelled empirical rather than asymptotic.

- [ ] **Step 5: Run GREEN and engine regressions**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_simulation_performance_verification.py tests/test_simulation_engine.py tests/test_simulation_reporting.py -v`

  Expected: PASS without asserting local machine speed.

- [ ] **Step 6: Commit intended files and update the ledger**

  Commit: `feat(simulation): add isolated phase4d benchmark harness`

---

### Task 10: Guarded Certification Runner and 256-to-25k Scaling Campaign

**Files:**
- Create: `src/sme_sim/simulation/verification_runner.py`
- Create: `tests/test_simulation_verification_runner.py`
- Modify: `src/sme_sim/simulation/__init__.py`
- Generate (Git-ignored): `outputs/verification/phase4d_*.csv`, `outputs/verification/phase4d_certification.json`

**Interfaces:**
- Consumes: Tasks 1–9 APIs and protected Phase 3D/4A/4B/4C artifacts.
- Produces: `CertificationGateRecord`, `Phase4DCampaignResult`, `decide_certification(gates, performance)`, `run_correctness_campaign(...)`, `run_scaling_campaign(...)`, and CLI subcommands `certify`, `benchmark`, `full-cohort`, `report`.

- [ ] **Step 1: Write failing staged-runner tests (UNIT/CERTIFICATION TEST)**

  Assert benchmark/full-cohort stages refuse to run until G1–G5 pass; before/after hashes are exact; source/config identity cannot change mid-campaign; output direct/hard-link aliases fail before writing; interrupted runs retain stage status; schemas contain no winner/rank/recommended regime/Phase 5 population fields. Assert certification mapping exactly: correctness failure → `FAIL`; correctness pass plus 10k target pass → `PASS` subject to full-cohort evidence; correctness pass plus performance miss/abort → `PASS_WITH_PERFORMANCE_LIMITATION`.

- [ ] **Step 2: Run and verify RED**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_simulation_verification_runner.py -v`

  Expected: FAIL because the staged runner/gate records are absent.

- [ ] **Step 3: Implement guarded orchestration and atomic evidence schemas**

  Keep G1 microtraces, G2 invariants, G3 replay/RNG/CRN/trace/failure, G4 parity, G5 integrity, and G6 performance distinct. Stop before benchmarks on G1–G5 failure. Enforce trace modes and seed/subset metadata from config, not CLI overrides.

- [ ] **Step 4: Run Task 10 GREEN and the full synthetic suite**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_simulation_verification_runner.py tests/test_simulation_microtraces.py tests/test_simulation_invariant_audit.py tests/test_simulation_replay_certification.py tests/test_simulation_stress_certification.py tests/test_simulation_mechanism_certification.py tests/test_simulation_performance_verification.py -v`

  Expected: PASS.

- [ ] **Step 5: Commit runner before real execution**

  Commit: `feat(simulation): orchestrate phase4d engine certification`

- [ ] **Step 6: Run the real correctness campaign and verify G1–G5**

  Run: `.\.venv\Scripts\python.exe -m sme_sim.simulation.verification_runner certify --repository-root . --config configs/simulation_verification.yaml`

  Expected: all G1–G5 records PASS, protected before/after hashes equal, and no Phase 5 artifacts. Any failure is a hard stop for researcher review.

- [ ] **Step 7: Run the guarded scale campaign through 25,000 agents**

  Run: `.\.venv\Scripts\python.exe -m sme_sim.simulation.verification_runner benchmark --repository-root . --config configs/simulation_verification.yaml --maximum-size 25000`

  Protocol: unreported 256-agent instrument warm-up; measured status for 256/1,000/5,000; one unreported 10,000-agent warm-up; five measured 10,000-agent runs using seeds 44001–44005; three 25,000-agent runs if prior safety evidence permits. Trace NONE throughout. Retain every measurement and compute the explicitly PROJECTED 30-seed sequential cost.

- [ ] **Step 8: Record evidence checkpoint in the ledger**

  Generated evidence stays ignored; no source commit is created solely for machine-dependent numbers. Record commands, environment, artifact hashes, row counts, and stop/continue decision in the progress ledger.

---

### Task 11: Required Full 52,230-Agent Feasibility Run

**Files:**
- Generate (Git-ignored): `outputs/verification/phase4d_full_cohort.csv`
- Update: Phase 4D progress ledger only

**Interfaces:**
- Consumes: passing G1–G5 evidence, Task 10 runner, full protected initialization, full-cohort protocol.
- Produces: one structured full-cohort feasibility record and after-run integrity evidence.

- [ ] **Step 1: Verify preconditions without running the engine**

  Confirm exact population 52,230, reference regime `shifted_c7_m30`, protected bound alpha, central delivery sensitivity, `theta_price = 0`, delivery shift zero, trace NONE, seed 44005, 900-second/4-GiB abort ceilings, and unchanged protected hashes.

- [ ] **Step 2: Execute one isolated full-cohort run (PERFORMANCE BENCHMARK)**

  Run: `.\.venv\Scripts\python.exe -m sme_sim.simulation.verification_runner full-cohort --repository-root . --config configs/simulation_verification.yaml`

  Expected: either a successful reconciled measurement or a structured safety limitation. Never substitute a smaller cohort. A second run requires one documented diagnostic reason from the approved list.

- [ ] **Step 3: Verify postconditions**

  Assert protected hashes equal before/after; reconcile population/events/purchases/deliveries/weekly metrics; validate behavioural digest; record wall time, peak working set, `tracemalloc`, queue peak, throughput, and environment. A semantic/reconciliation failure is `FAIL`; a safety/performance limitation with G1–G5 intact is not.

- [ ] **Step 4: Record the evidence checkpoint**

  Update the progress ledger with whether a second run is unnecessary or the exact approved diagnostic reason for one. Generated evidence remains ignored; no evidence-only Git commit is required.

---

### Task 12: Certification Artifacts, Report, Documentation, Full Verification, and Independent Review

**Files:**
- Modify: `src/sme_sim/simulation/verification_runner.py`
- Modify: `tests/test_simulation_verification_runner.py`
- Modify: `README.md`
- Modify: `docs/assumptions.md`
- Modify: `docs/data_dictionary.md`
- Generate (Git-ignored): all files declared in Section 31 of the spec
- Generate (Git-ignored): `outputs/reports/olist_phase4d_engine_verification.md`

**Interfaces:**
- Consumes: all campaign evidence, frozen gate rules, environment metadata, before/after hashes.
- Produces: final CSV/JSON schemas, deterministic certification status, `render_phase4d_report(result)`, and completed documentation.

- [ ] **Step 1: Write failing final-schema/report tests (UNIT TEST)**

  Assert exact columns for microtrace, invariant, replay, stress, performance, memory, trace-cost, and full-cohort outputs; certification JSON has G1–G6, overall status, performance status, hashes, commit/config identities, and limitations; projected 30-seed runtime is explicitly `PROJECTED`; report distinguishes verification from behavioural validation and contains no scenario conclusions, regime ranking, or Phase 5 population decision.

- [ ] **Step 2: Run and verify RED**

  Run: `.\.venv\Scripts\python.exe -m pytest tests/test_simulation_verification_runner.py -v`

  Expected: FAIL because final rendering/documentation contracts are incomplete.

- [ ] **Step 3: Implement final atomic renderers and documentation**

  Render exact observed evidence, certification gates, performance status, limitations, trace cost, full-cohort feasibility, and thesis traceability. Update README status only after real evidence is verified. Document that Phase 5 population/seeds/scenarios remain deferred.

- [ ] **Step 4: Run the complete test suite**

  Run: `.\.venv\Scripts\python.exe -m pytest -v`

  Expected: all existing and Phase 4D tests PASS. Record the exact count/runtime; do not merely state that the prior 624 tests still pass.

- [ ] **Step 5: Regenerate and verify final report/evidence**

  Run: `.\.venv\Scripts\python.exe -m sme_sim.simulation.verification_runner report --repository-root . --config configs/simulation_verification.yaml`

  Verify every expected artifact exists, remains Git-ignored, passes schema validation, and protected hashes remain identical. Do not rerun behavioural workloads during report-only rendering.

- [ ] **Step 6: Commit intended version-controlled files**

  Commit: `docs: complete phase4d engine certification`

- [ ] **Step 7: Perform independent whole-branch review**

  Review against `AGENTS.md`, the spec, and this plan: independent oracles; gate logic; parity; RNG/CRN causality; trace bounds; output atomicity; benchmark subset identity; safety aborts; working-set method; projected terminology; protected hashes; absence of semantic optimization, scenario conclusions, regime ranking, Phase 5 population selection, recalibration, refitting, or nonzero price sensitivity.

- [ ] **Step 8: Apply only the permitted fix pass if needed**

  For Critical/Important implementation defects, add focused RED → GREEN tests, make the smallest semantics-preserving correction, rerun affected certification/benchmarks if outputs could change, rerun the full suite, repeat integrity checks, and commit the fix separately. Record Minor findings without unnecessary code changes.

## Expected Public API at Phase 4D Completion

```python
load_phase4d_verification_config(path) -> Phase4DVerificationConfig
atomic_write_text(path, text, *, validator=None) -> None
atomic_write_dataframe_csv(path, frame, *, validator=None) -> None
approved_microtrace_catalog() -> tuple[MicrotraceOracle, ...]
certify_microtrace_catalog(cases) -> tuple[MicrotraceResult, ...]
audit_simulation_result(result, *, initial_agent_ids, expected_final_states) -> InvariantAuditResult
canonical_behavioural_payload(result) -> Mapping[str, object]
behavioural_digest(result) -> str
compare_replays(left, right) -> ReplayAuditRecord
certify_approved_mechanisms(...) -> tuple[MechanismAuditRecord, ...]
build_nested_benchmark_subsets(frame, sizes, namespace) -> tuple[BenchmarkSubset, ...]
monitor_benchmark_process(...) -> BenchmarkMeasurement
summarize_repetitions(rows) -> Mapping[str, object]
describe_scaling(rows) -> Mapping[str, object]
decide_certification(gates, performance) -> CertificationStatus
run_correctness_campaign(...) -> Phase4DCampaignResult
run_scaling_campaign(...) -> Phase4DCampaignResult
render_phase4d_report(result) -> str
```

No API calibrates alpha, fits a coefficient, selects a regime, approves a nonzero price effect, chooses a Phase 5 population, or runs a Phase 5 scenario matrix.

## Proposed Native Execution Sequence

Use Native execution because Tasks 1–12 share evolving evidence schemas and must proceed through strict sequential gates. For each task: read the exact task, establish the intended RED, implement the minimum approved behaviour, establish GREEN, run the listed regressions, commit only intended files, and update `.superpowers/sdd/2026-09-29-phase4d-engine-verification-and-performance/progress.md`. Do not dispatch parallel edits against shared simulation modules. After Task 12, use one independent whole-branch reviewer and the single permitted fix pass.

## Stop Conditions

Stop for researcher review before continuing if any of these occur:

- a protected artifact or frozen source/config identity changes;
- a Phase 4A/4B/4C semantic or parity invariant fails;
- any G1–G5 correctness gate remains unresolved;
- the required cohort/configuration cannot be reproduced exactly;
- completing a test requires changing approved behaviour rather than exposing a defect;
- a benchmark cannot be terminated safely at an approved ceiling;
- a new dependency appears necessary; or
- work would enter Phase 5.

A 10,000-agent target miss or full-cohort safety limitation alone does not authorize semantic change and does not produce `FAIL` when G1–G5 pass; it produces `PASS_WITH_PERFORMANCE_LIMITATION` and stops for review after evidence/report completion.

## Deferred to Phase 5

- final experiment population (full cohort, approximately 10,000, or another approved design);
- Phase 5 research seed registry and actual >=30-seed batch execution;
- scenario matrix and comparison estimands;
- nonzero price sensitivity assumptions;
- delivery service shifts and uncertainty combinations;
- final production trace retention policy;
- statistical summaries and substantive research conclusions.

Phase 4D ends after certification evidence, documentation, and independent review. It does not begin Phase 5.
