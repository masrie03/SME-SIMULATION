# Comparative Baseline and Delivery-State Ablation Design

## Intent

This bounded evaluation closes the remaining comparative-baseline and limited-component-ablation gap in RO3. It answers one question:

> What useful information or modelling capability does the full behavioural microsimulation provide beyond simpler representations?

The evaluation is not a model-selection competition and does not claim predictive superiority, causal validity, or Malaysian behavioural validity. It must preserve null or inconvenient findings.

## Authoritative research wording

RQ3 asks to what extent the framework demonstrates implementation consistency, theoretically expected sensitivity, incremental value over simpler representations, repeated-run robustness, temporal-pattern plausibility, expert-perceived interpretability, and computational lightness.

RO3 requires verification tests, comparative baselines, limited component ablations, holdout and pattern checks, repeated-seed sensitivity and uncertainty analysis, computational profiling, and structured independent expert assessment.

This extension addresses only the comparative-baseline and limited-component-ablation clauses. It does not begin expert assessment or thesis rewriting.

## Goals

- Compare the protected full-model evidence with one aggregate cohort baseline and one event-based delivery-state ablation.
- Align population, horizon, scenarios, seeds, opportunity regime, price assumption, delivery assumption, outcome definitions, and reporting.
- Reuse protected Phase 5D full-model results rather than rerunning them.
- Execute the delivery-state ablation through an explicit, testable evaluation-only engine entry point.
- Measure the capabilities and resource trade-offs of each representation without ranking them as competing predictive models.

## Non-goals and anti-goals

The extension must not recalibrate alpha, refit coefficients, change any approved parameter, change scenarios, add an estimator, rerun Phase 5D/5E, optimize parameters, select a preferred model, or modify Phase 4/5 evidence. It must not describe the full model as more accurate merely because it is more complex.

## Frozen evaluation contract

| Item | Frozen value |
|---|---|
| Population | `phase5_research_population_v1`, exactly 10,000 customers |
| Horizon | 364 days |
| Scenarios | `P0_D0`, `P-10_D0`, `P+10_D0`, `P0_D-5`, `P0_D+5` |
| Seeds | 51001 through 51030 |
| Opportunity regime | `shifted_c7_m30`, with its protected bound alpha |
| Price assumption | `central`, theta_price = -2.5, literature-informed assumption |
| Delivery assumption | `central_refit` |
| Primary outcome | 364-day cumulative repeat-purchase incidence |
| Internal legacy field | `retention_rate_52w`, retained only for compatibility |
| Full-model source | protected Phase 5D results; 150 rows reused, zero reruns |

The primary outcome is the proportion of initialized customers making at least one qualifying repeat purchase during the 364-day simulation horizon. It is not seller-specific empirical retention.

## Cohort-level stochastic baseline

The cohort comparator uses a single protected probability:

`p_repeat_364d = 0.022710`

This is the protected Phase 5D `P0_D0` mean cumulative repeat-purchase incidence. It is not a new empirical probability estimate, is not the Phase 4B 180-day calibration target, and is used only to align the aggregate comparator with the 364-day full-model baseline. No behavioural fitting or alpha recalibration occurs.

For each seed, the comparator draws at most one repeat-incidence indicator for each of the 10,000 customers. The same seed-specific draw vector is reused across all five analytical scenarios. Price and delivery therefore have no pathway in this comparator, which deliberately exposes the scenario capability it lacks.

- Repeat-customer count is the number of positive indicators.
- Cumulative repeat-purchase incidence is that count divided by 10,000.
- Total repeat purchases equal repeat customers.
- Purchases per customer equal cumulative repeat-purchase incidence.
- Opportunity conversion is not applicable and is stored as missing with an explicit applicability flag; it is never fabricated.
- The comparator has no event timing, multiple opportunities, dynamic history state, delivery state, or weekly trajectory.

The seed derivation uses a versioned SHA-256 comparator namespace, protected population identity, and the approved seed. For each seed, it produces one deterministic 10,000-customer Bernoulli vector with `p = 0.022710`. Scenario ID is excluded from the random key, and that exact vector is reused for all five scenario memberships. Therefore realized outcomes are identical across scenarios within a seed, while realized cumulative incidence is expected to vary stochastically across seeds. No individual seed is required to realize exactly `0.022710`. No claim is made that these draws are CRN-aligned with full-engine Bernoulli draws; exact within-comparator scenario alignment is claimed.

## Delivery-state ablation

### Selected approach: narrow engine policy seam

The Phase 4C event loop receives a private delivery-state update policy through two explicit public entry points:

- `run_simulation(prepared)` always uses normal dynamic delivery-state updating.
- `run_delivery_state_ablation(prepared)` is evaluation-only and suppresses only replacement of the customer's behavioural delivery state after a valid delivery realization.

The production function signature, production default, prepared-run identity, RNG keys, event priorities, queue ordering, scheduling, reporting, and result definitions remain unchanged.

For both paths, delivery realization must still:

1. validate the delivery event normally;
2. clear the corresponding pending delivery;
3. preserve global queue ordering;
4. record the realized delivery and delivery summary;
5. retain structural purchase/delivery linkage and reconciliation;
6. emit the normal trace record when tracing is enabled.

The normal path replaces the customer state returned by `realize_delivery_event`. The ablation path must not retain the entire pre-delivery `CustomerState`. It first obtains the normally validated post-delivery candidate state, then restores only these two behavioural delivery-experience fields from the pre-delivery state:

- `lagged_delivery_difference_days`
- `has_lagged_delivery_experience`

The resulting field-specific ablation state is installed in the agent store. Every other field from the normally realized candidate state is preserved. Characterization tests pin the current Phase 4A transition to those two delivery fields, and parity tests fail if any non-delivery field differs between production and ablation. This protects present and future structural mutations while suppressing only the approved behavioural delivery-experience update. No opportunity, price, purchase, cooldown, delivery scheduling, reporting, or random-number logic changes.

The ablation output receives a separate deterministic evaluation execution identity derived from the protected production trajectory identity plus the explicit comparator ID. The original pairing identity is retained and reported to document CRN alignment. Existing Phase 4C/5 production identities are not changed.

CRN alignment has a precise, limited meaning. Corresponding logical events that exist in both trajectories use identical keyed RNG inputs: the master seed, RNG domains, key construction, and CRN pairing identity remain aligned. Once suppressed delivery-state updating changes a purchase decision, genuine downstream differences in opportunities, purchases, or deliveries are permitted and preserved. The evaluation must not consume artificial draws, insert artificial events, or otherwise force diverged trajectories back into event-for-event alignment. Tests require exact keyed-draw equality only for corresponding events where a logical pairing exists.

### Rejected approaches

- Duplicating the event loop was rejected because copied opportunity, RNG, and reporting logic could drift and make the comparison unfair.
- Monkeypatching or callback interception was rejected because it would obscure provenance and make deterministic replay brittle.

## Configuration

`configs/comparative_evaluation.yaml` is version-controlled and strictly validated. It contains only frozen evaluation choices:

- phase and schema identity;
- comparator IDs and the evaluation-only delivery-state policy;
- population ID, count, path, identity, and artifact hash;
- 364-day horizon;
- exact five scenario IDs and values;
- exact 30 seeds;
- primary opportunity, price, and delivery bindings;
- cohort probability `0.022710` and its protected simulated-reference provenance;
- full-model reuse source;
- protected input paths and expected hashes;
- generated output paths;
- explicit prohibitions on fitting, recalibration, parameter mutation, and unsupported scenario execution.

The configuration contains no newly fitted value.

## Execution and persistence

The runner validates protected hashes and all alignment rules before execution.

1. Load and reconcile exactly 150 protected Phase 5D full-model rows.
2. Generate 30 deterministic cohort draw vectors and materialize 150 analytical rows with shared per-seed draw identities.
3. Execute 150 delivery-state ablation scenario-seed runs.
4. Persist every ablation run atomically as a complete JSON payload with configuration, comparator, population, scenario, seed, engine, parameter, pairing, evaluation-identity, metrics, runtime, and completion provenance.
5. On resume, reuse only complete payloads whose full execution identity matches. Reject partial or incompatible files.
6. Assemble canonical CSV artifacts, capability comparison, summary tables, and the Markdown report.
7. Verify protected hashes again.

The runner must never invoke the full-model engine for reference rows. A Phase 5D reconciliation failure is a hard stop, not authorization to rerun protected evidence.

## Analysis and reporting

For each representation and scenario, report where applicable:

- 364-day cumulative repeat-purchase incidence;
- repeat-customer count;
- total repeat purchases;
- purchases per customer;
- opportunity conversion and applicability;
- runtime;
- peak memory when available from existing lightweight instrumentation.

Summaries across 30 seeds use the existing descriptive Monte Carlo vocabulary and statistics. The evaluation also provides a qualitative capability table covering persistent identity, continuous event timing, multiple opportunities, repeat purchases, dynamic history, dynamic delivery state, price scenarios, delivery scenarios, weekly reporting, customer-level traces, and robustness-compatible scenario execution.

The report explains what the full model adds, what the simpler representations retain, and what none of the comparisons establishes. Null delivery-ablation findings remain visible and cannot be reframed as proof that delivery is unimportant.

## Predeclared failure conditions

Execution must stop if:

- population identity/count, horizon, seeds, scenarios, or parameter bindings differ;
- the five-scenario full-model reference fails to reconcile with protected Phase 5D/5F evidence;
- claimed RNG pairing cannot be demonstrated;
- primary output definitions differ across representations;
- the ablation changes price, opportunity, cooldown, purchase, scheduling, queue, reporting, or reconciliation behavior;
- production `run_simulation` behavior or identities change;
- any protected artifact hash changes;
- implementation requires fitting, alpha recalibration, parameter mutation, or unsupported scenarios.

## Testing strategy

RED-to-GREEN tests cover:

- strict configuration and exact registry validation;
- protected population, horizon, seed, scenario, and parameter bindings;
- deterministic cohort draws and cross-scenario draw identity;
- the cohort's one-incidence maximum and non-applicable opportunity conversion;
- characterization that normal delivery realization currently changes only `lagged_delivery_difference_days` and `has_lagged_delivery_experience`;
- production/ablation parity for every non-delivery customer-state field, opportunity scheduling, price inputs, event ordering, reporting, and reconciliation where corresponding logical events exist;
- exact keyed-RNG input and draw equality for corresponding events, without requiring equality after genuine mechanism-driven trajectory divergence;
- delivery realization clearing pending deliveries in both modes;
- normal candidate-state installation in production and restoration of only the two behavioural delivery fields in ablation;
- unchanged production results and identities;
- protected Phase 5D/5F reconciliation;
- atomic resume validation and deterministic outputs;
- absence of fitting, recalibration, mutation, unsupported scenarios, and full-model reruns;
- report and capability-table generation.

Focused tests run before the complete repository suite. Real outputs are generated only after all integrity and alignment tests pass.

## Protected evidence

At minimum, before/after SHA-256 protection covers:

- Phase 5 research population;
- Phase 5F canonical results and synthesis report;
- Phase 5 configuration;
- Phase 5D manifest and run matrix;
- Phase 5E manifest;
- Phase 4C engine configuration;
- Phase 4B handoff and calibration configuration.

No existing Phase 4 or Phase 5 artifact is rewritten.

## Generated outputs

Generated, Git-ignored evidence is written under:

- `outputs/evaluation/comparative_baseline_runs.csv`
- `outputs/evaluation/delivery_state_ablation_runs.csv`
- `outputs/evaluation/comparative_evaluation_summary.csv`
- `outputs/evaluation/capability_comparison.csv`
- `outputs/evaluation/runs/*.json`
- `outputs/evaluation/comparative_evaluation_manifest.json`
- `outputs/reports/comparative_baseline_and_ablation_evaluation.md`

## Documentation

README and assumptions documentation receive only a concise note that the bounded evaluation addresses RO3's comparative-baseline and component-ablation requirement. Thesis chapters and expert assessment remain out of scope.

## Acceptance criteria

The extension is accepted only when:

- exactly two comparators, five scenarios, and seeds 51001–51030 are represented;
- exactly 150 full-model rows are reused and zero full-model rows are rerun;
- exactly 150 complete delivery-state ablation rows are assembled;
- cohort execution uses Bernoulli `p = 0.022710`; each seed's exact 10,000-customer draw vector and realized outcomes are identical across all five scenarios, while realized incidence may vary across seeds;
- cohort opportunity conversion is reported as not applicable;
- production engine behavior, identities, RNG semantics, and Phase 4C/5 evidence remain unchanged;
- all focused and full regression tests pass;
- protected hashes match before and after;
- independent review finds no unresolved Critical or Important defect;
- reporting avoids predictive-superiority, causal, and Malaysian-validity claims;
- no alpha calibration, behavioural refit, parameter selection, model selection, expert assessment, or thesis rewriting occurs.
