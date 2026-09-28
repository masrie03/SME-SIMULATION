# Phase 4B — Simulation Calibration Bridge Design

**Date:** 2026-09-28  
**Status:** Approved and frozen with researcher clarifications; implementation is deliberately deferred
**Repository:** `sme-microsimulation`

## 1. Purpose and phase boundary

Phase 4B is the empirical and methodological bridge between the frozen Phase 4A simulation semantics and a future Phase 4C event-loop implementation. It defines how later work will construct a leakage-safe initialization snapshot, declare an opportunity process, calibrate the population-wide conditional baseline, generate coherent delivery experiences, perform the one permitted central delivery refit, and expose delivery uncertainty without false precision.

This specification defines rules, interfaces, acceptance criteria, and provenance. It does **not**:

- choose the final numerical snapshot timestamp, opportunity parameters, cooldown, conditional intercept, delivery coefficient, uncertainty levels, or price sensitivity;
- fit any model or run a real-data calibration;
- implement the production event loop, `CustomerAgent`, experiments, or Phase 4C;
- identify latent opportunities from Olist purchases;
- reopen frozen Phase 1B–4A methodology.

The Brazilian Olist data remain proxy calibration and methodological-demonstration evidence. Nothing in Phase 4B establishes Malaysian opportunity frequency, baseline repeat propensity, price sensitivity, delivery sensitivity, causal effects, or predictive validity.

## 2. Binding upstream authority

The implementation shall follow, in descending order of authority:

1. repository-root `AGENTS.md`;
2. this Phase 4B specification;
3. frozen Phase 4A semantics and contracts;
4. the Phase 3D behavioural-parameter policy;
5. frozen Phase 1B–3C evidence and generated artifacts.

Any conflict is a hard stop for researcher review. Phase 4B must not silently repair or reinterpret an upstream decision.

### 2.1 Frozen semantic constraints

- Internal time is continuous and measured in days; weekly periods are reporting intervals only.
- A decision exists only after `eligibility -> realised opportunity -> conditional purchase decision`.
- The behavioural probability is conditional on one realised eligible opportunity, not daily, weekly, unconditional 180-day, or a constant hazard.
- History state is structural only and does not enter primary utility or opportunity timing.
- The primary utility remains `alpha + theta_price * PriceExposure + theta_delivery * DeliveryState`.
- The opportunity process is scenario-controlled and empirically bounded.
- The conditional baseline is population-wide and simulation-calibrated only after the opportunity configuration is declared.
- Delivery must preserve a coherent `E, D, A` triple with `A = E + D > 0`.
- Keyed RNG streams and common random numbers are required where comparisons are semantically comparable.

### 2.2 Frozen evidence-policy constraints

| Quantity | Phase 3D status | Phase 4B consequence |
| --- | --- | --- |
| Population-wide baseline | `PROXY_CALIBRATED`, not yet simulator-ready | May become an Olist-anchored simulation-calibrated conditional intercept only through the approved bridge. |
| Price sensitivity | `SCENARIO_CONTROLLED` | No Olist price refit, sign reversal, or Olist-derived sensitivity band. |
| Delivery sensitivity | `UNCERTAINTY_BOUNDED_PROXY` | One narrow signed-days central refit is permitted; uncertainty must retain zero and positive values. |
| History-state effect | `EXCLUDED_BEHAVIOURAL_EFFECT` | State is initialized and reported, but no coefficient, interaction, or opportunity effect is permitted. |

## 3. Evidence reviewed

The architecture is based on the following read-only sources:

- Phase 4A formal simulation-semantics specification, implementation plan, YAML, and code contracts for events, state, decisions, RNG, and verification;
- Phase 3D policy specification, `configs/behavioural_parameter_policy.yaml`, and evidence report;
- Phase 3C robustness report and price, delivery, horizon, and temporal comparison tables;
- Phase 3B calibration evidence used by the frozen reference;
- Phase 1 interpurchase, episode-sensitivity, and temporal-design reports;
- Phase 2A/2C delivery foundation and feature-design evidence;
- Phase 3A calibration artifact and audit;
- raw Olist orders/items/products tables and processed temporal/historical artifacts needed by the future bridge;
- the improved research proposal's calibration, initialization, uncertainty, experiment, verification, and evidence-boundary sections.

Relevant empirical context includes:

- delivered purchase starts span `2016-09-15T12:16:38` to `2018-08-29T15:00:37`;
- five-minute purchase episodes are frozen, with a median first-to-second episode interval of about 66.6 days among customers who repeat;
- repeat intervals are observed only for successful repeaters and are not opportunity waits;
- the frozen 180-day observable population contains 53,142 rows and 1,035 positives;
- the Phase 3A complete-case population contains 51,881 rows and 1,016 positives;
- signed delivery difference has full coverage in the observable population and is measured on the approved continuous day scale;
- Phase 3C found a weak, negative signed-days point estimate whose clustered interval crosses zero, with same-scale temporal estimates also negative but uncertain;
- price estimates were positive, uncertain, and unsuitable as empirical behavioural sensitivity.

Where the earlier proposal assumed classic RFM, weekly decision steps, interactions, covariance sampling, penalized fallback, or a late-only delivery effect, the later frozen evidence supersedes those assumptions. This adjustment must be documented rather than hidden.

## 4. Architectures considered

### 4.1 Option A — One fully declared opportunity process and one calibrated baseline

The researcher declares one cooldown and one opportunity process. Phase 1 timing supplies plausibility context, and `alpha` is calibrated to the snapshot-specific 180-day target.

**Advantages:** smallest implementation, simplest thesis explanation, and a clear identification boundary.  
**Limitations:** one assumption can appear more empirically privileged than it is; dependence of `alpha` on opportunity frequency is easy to understate.

### 4.2 Option B — Small empirically bounded opportunity family with member-specific baselines

A primary simple process and at most one or two pre-specified sensitivity processes/configurations are declared. Phase 1 evidence bounds plausibility without being treated as exposure data. Each material family member receives its own `alpha` calibration.

**Advantages:** makes non-identification and assumption sensitivity visible; retains interpretability; supports a disciplined Phase 4C handoff without a specification tournament.  
**Limitations:** requires more calibration runs and produces a configuration-bound intercept rather than one portable number.

### 4.3 Option C — Empirical successful-interval resampling as the opportunity process

Observed interpurchase intervals are resampled to schedule opportunities, followed by baseline calibration.

**Advantages:** superficially close to observed timing and computationally easy.  
**Limitations:** conflates successful purchases with latent opportunities, conditions on repeaters, lacks non-purchase exposure information, and violates the frozen identification boundary if presented as empirical opportunity estimation.

### 4.4 Recommendation

Adopt **Option B**. Use one primary transparent family and a very small, pre-specified sensitivity set. Every material configuration has a separately calibrated `alpha`; no member is selected by fit metrics. Option C is not an approved primary or empirical opportunity generator. Its successful-purchase timing evidence may only inform plausibility diagnostics.

## 5. Deterministic T0 selection

### 5.1 Recommended rule

Let `observation_end` be the frozen Phase 1B outcome observation end and `H = 180 days`. Define the candidate boundary:

`T0_rule = observation_end - H`.

The implementation shall audit this boundary and choose the latest representable instant at or before it that preserves the complete inclusive follow-up interval `(T0, T0 + H]` within the frozen observation window. Timestamp precision and inclusivity must be explicit. The rule is derived from timestamps and the frozen horizon only; outcomes are not read to choose it.

This rule is recommended over a population quantile or an optimized balance date because it:

- maximizes pre-T0 history while retaining full 180-day follow-up;
- is deterministic and independent of outcome values;
- directly matches the initialized-population target semantics;
- avoids selecting a date to improve event counts or calibration fit.

The design freezes the **rule**, not the numerical result. The real Phase 4B audit must calculate and report the exact timestamp rather than copying an assumed value.

### 5.2 Mandatory candidate audit

Before accepting the rule-derived T0, report:

- observation-end provenance and arithmetic;
- total customers with an eligible, delivery-complete state at or before T0;
- pre-T0 history depth and history-state distribution;
- initial lagged-delivery availability and missingness;
- count and provenance of customers excluded because their actual latest pre-T0 purchase remains unresolved at T0;
- category-feature coverage as a descriptive check only;
- number and proportion with observable post-T0 180-day outcomes;
- post-T0 repeat count and rate;
- calendar distribution of the selected source rows;
- exact proof that all state fields use events observable by T0.

Failure of full follow-up, duplicate customer initialization, or post-T0 state leakage is a hard stop. Small or inconvenient outcome counts are reported, not repaired by outcome-driven movement of T0.

## 6. Initialization population and artifact

### 6.1 Row selection

For each `customer_unique_id`, first identify the customer's **actual latest realised purchase episode whose episode start is at or before T0**, irrespective of whether delivery has completed. Stable tie-breaking must use the frozen episode identity and never inspect post-T0 outcomes.

The actual latest pre-T0 episode is eligible for primary initialization only when its delivery and other required fields are observable by T0 and sufficient to construct the approved primary state. If it is unresolved at T0, exclude that customer and report the exclusion explicitly. Do **not** backtrack to an older completed episode: doing so would silently backdate `last_purchase_time`, history state, eligibility, and delivery experience. Initialization with historically pending orders is deferred until a separately approved design models that state.

For retained customers, emit exactly one record derived from the actual latest pre-T0 episode.

The source is an Olist proxy/reference cohort. It must never be described as a Malaysian population.

### 6.2 Required fields

The future initialization artifact shall contain only source/provenance fields and irreducible initial state, including:

- unique simulation `agent_id`;
- `source_customer_unique_id`;
- source `episode_index`, episode-start timestamp, index/completion timestamp, and T0;
- `history_state` (`first_purchase` or `returning`);
- initial `simulated_repeat_count = 0`;
- initial `last_purchase_time` expressed relative to T0 and its source timestamp;
- `eligibility_not_before` derived from the declared cooldown;
- `initial_lagged_delivery_difference_days` when historically observable;
- `has_lagged_delivery_experience`;
- `next_opportunity_sequence = 0` if required by the Phase 4A state constructor;
- source and configuration hashes sufficient for traceability.

Redundant probabilities, future labels, fitted outcomes, and post-T0 information are prohibited.

The T0 audit, not the initialization artifact, records excluded customer identity/count, latest unresolved episode identity, purchase timestamp, and exclusion reason. It must not replace the unresolved episode with older state.

### 6.3 Initial delivery state

Use the latest realized historical signed delivery state associated with the selected episode. If delivery experience is unavailable for a retained state for an approved non-pending reason, retain a missing value and `has_lagged_delivery_experience = false`. Unknown is not zero: zero means observed on-time delivery.

The primary linear equation uses a **delivery utility contribution of zero** while `has_lagged_delivery_experience = false`. This is a contribution rule, not an imputation: the signed-delivery value remains missing, the availability indicator remains false, and the record must never be relabelled as observed zero-day delivery. Once a simulated delivery is realized, the observed signed state and indicator replace the missing-state convention.

### 6.4 Initial eligibility

`eligibility_not_before = latest_purchase_time + configured_cooldown`.

If `T0 < eligibility_not_before`, the agent remains in the population but begins ineligible. It must not be deleted or given an immediate opportunity. The cooldown clock is based on purchase time, not delivery completion or weekly report boundaries.

## 7. Population size and resampling policy

### 7.1 Primary recommendation

Use the **full eligible T0 cohort** for baseline calibration and the primary reference experiment if computationally feasible. This avoids sampling weights, duplicated historical persons, and calibration/experiment population mismatch.

Do not downsample merely because later experiments may use approximately 10,000 agents. If a documented performance pilot shows full-cohort calibration is impractical, stop and report the measured limitation before substituting any subset. A subset requires separate researcher approval and must not be chosen automatically by the Phase 4B runner.

An intended 10,000-agent experiment is a computational design target, not evidence that exactly 10,000 must be manufactured. Never calibrate on the full cohort and silently apply the intercept to a materially different subset.

### 7.2 Cloning and synthetic resampling

Synthetic cloning with replacement is not approved for the primary design. If later authorized, sampling must occur at the customer level, each clone must have a new `agent_id`, source identity must remain traceable, and the interpretation must be a weighted synthetic reference population—not additional independent Olist evidence.

## 8. Cooldown and opportunity process

### 8.1 Separation of mechanisms

The eligibility cooldown prohibits opportunities before a date. The opportunity process schedules a dated occasion after eligibility. Neither mechanism is an observed Olist exposure process.

The cooldown is a scenario-controlled, empirically bounded configuration value. No unique cooldown may be inferred from the median interpurchase interval. Phase 1 short-interval and five-minute episode evidence may rule out incoherent assumptions but cannot identify a true cooldown.

### 8.2 Primary opportunity family

Use a **shifted exponential renewal process**:

1. after initialization or a purchase, set `eligibility_not_before` using the declared cooldown;
2. draw a strictly positive exponential waiting time from a configured mean/rate;
3. schedule the next opportunity at `eligibility_not_before + waiting_time`;
4. maintain at most one live next-opportunity event per agent.

This is recommended because it is continuous-time, lightweight, transparent, compatible with keyed inverse-CDF RNG, and does not create automatic weekly decisions. Its memoryless property is a declared simplifying assumption, not an empirical finding.

### 8.3 Approved sensitivity alternative

A deterministic periodic opportunity process after the same cooldown may be retained as one sensitivity alternative. It helps reveal dependence on arrival-time variability without introducing another fitted latent model.

Bounded empirical successful-interval resampling is not approved as an opportunity generator because it re-labels successful repeat intervals as exposures. It may be used only to compare simulated purchase-timing diagnostics.

### 8.4 Small-family discipline

The later configuration may contain shifted-exponential primary member(s) and deterministic-periodic sensitivity member(s) only. Exact cooldowns and waiting parameters require researcher approval after the diagnostic audit. No third family, Cartesian grid, likelihood fitting, AUC-based selection, or automatic winner is permitted.

Each materially different family member receives its own conditional-baseline calibration and provenance record.

## 9. Plausibility evidence

Phase 1 successful-purchase timing is a plausibility reference, not an opportunity calibration target. Report, without jointly optimizing them:

- simulated time to first repeat;
- customer repeat proportions within 90, 180, and 270 days;
- simulated successful interpurchase quantiles;
- proportion of extremely short repeat intervals;
- opportunities per customer and their distribution;
- number of customers with zero opportunities;
- repeat purchases per realized eligible opportunity.

Only the declared 180-day customer-level repeat proportion is used to solve `alpha`. If any other diagnostic influences opportunity/cooldown choice, it becomes a calibration/plausibility-design input and cannot later be called independent validation evidence.

## 10. Baseline target

### 10.1 Alternatives considered

| Target | Advantage | Limitation |
| --- | --- | --- |
| Overall Phase 2/3 observable rate | Frozen and familiar | Row-level index population does not match one-agent-at-T0 semantics. |
| Phase 3A complete-case rate | Matches prior modelling artifact | Conditions on category-price availability irrelevant to the price-neutral simulator baseline. |
| T0 snapshot-specific customer repeat rate | Matches initialized agents, origin time, and horizon | Requires a new leakage-safe target audit and may have different prevalence. |

### 10.2 Recommended target

Use the **T0 snapshot-specific 180-day customer repeat proportion** on exactly the declared initialization cohort:

- denominator: initialized source customers with the full `(T0, T0 + 180 days]` follow-up observable;
- numerator: those customers with at least one frozen-definition delivered purchase episode whose episode start is strictly after T0 and at or before `T0 + 180 days`;
- one binary outcome per initialized customer, regardless of the number of repeats;
- state construction uses only information observable at or before T0; post-T0 episodes are read only to construct the calibration target.

The overall Phase 3 calibration-population rate of approximately 1.95% remains a reconciliation diagnostic and must not be substituted automatically. The real audit must report the snapshot-specific denominator, numerator, exclusions, and target rate. If a separately approved deterministic subset is ever used, the target must be recomputed on that exact subset.

## 11. Baseline reference conditions

The calibration run fixes:

- the exact frozen T0 and full approved initialization cohort;
- the exact declared opportunity-process member, cooldown, and arrival parameter(s);
- horizon `180 days`;
- baseline/reference price exposure, with no scenario price shift active;
- the baseline delivery-generation process;
- the approved central signed-days delivery sensitivity, once available;
- the explicit missing-lagged-delivery rule;
- the Phase 4A event priorities and keyed RNG policy.

These reference conditions and their exact identities/hashes must be persisted in every baseline-calibration row and handoff record.

The primary `alpha` is calibrated at the central delivery setting. Delivery uncertainty sweeps subsequently hold this `alpha` fixed so uncertainty remains visible. Recalibrating `alpha` at every delivery uncertainty value would erase part of the behavioural uncertainty.

## 12. Alpha calibration solver

### 12.1 Recommended solver

Use bracketed **bisection over `alpha`** with fixed common random numbers. Grid interpolation is a diagnostic fallback only for displaying the response curve, not the production solver. Stochastic approximation is unnecessary.

For the customer-level event “at least one repeat by day 180,” the first successful decision determines the target. Before that first success, the customer's opportunity sequence does not depend on a simulated purchase. With fixed uniforms, increasing `alpha` therefore cannot turn a first repeat into no repeat. This supplies the required monotonic structure for the calibration target even though later repeat-event histories may diverge.

### 12.2 Mandatory monotonicity and reachability checks

- Evaluate an ordered diagnostic alpha grid using identical keyed draws.
- Require the simulated repeat proportion to be nondecreasing, allowing only explicitly quantified floating/Monte Carlo tolerance.
- Require the target to be bracketed by the configured lower and upper alpha bounds.
- Fail rather than extrapolate if the target is unreachable.
- Detect an all-zero-opportunity configuration as invalid for baseline calibration.

### 12.3 Seeds, tolerance, and stability

The later configuration must declare:

- a fixed ordered calibration-seed set;
- a disjoint ordered verification-seed set;
- an absolute repeat-rate tolerance;
- an alpha-bracket tolerance;
- maximum iterations;
- a verification tolerance;
- a Monte Carlo stability requirement.

Exact numerical values are deferred. They must be justified by a pre-implementation pilot that uses synthetic or diagnostic runs without selecting a favourable empirical result. The calibration seed count must be increased until the Monte Carlo standard error is small relative to the declared rate tolerance. Bisection stops only when the rate and bracket criteria are satisfied or reports explicit non-convergence.

The solved value must reproduce within tolerance under calibration seeds and remain within the separately declared verification tolerance on untouched verification seeds. Same configuration and seeds must reproduce bit-for-bit where the runtime permits, otherwise within fixed numeric tolerances documented in the artifact.

### 12.4 Conditional provenance and material changes

The calibrated intercept is inseparable from hashes/values for T0, cohort, target, horizon, opportunity family, opportunity parameters, cooldown, price reference, delivery generator, central delivery coefficient, missing-state policy, semantic config, RNG algorithm, and seed sets.

Recalibration is mandatory when the opportunity-process family, cooldown, opportunity-arrival parameter(s), initialization T0, initialization cohort/population definition, baseline calibration horizon, or baseline/reference calibration conditions materially change. Each calibrated `alpha` must carry an exact configuration identity/hash for the complete opportunity and initialization regime.

Later uncertainty or scenario sweeps over delivery sensitivity, price sensitivity, delivery service, or price input normally hold `alpha` fixed at the value calibrated under the declared reference regime. Automatically recalibrating during those sweeps is prohibited because it could calibrate away the effect under study. Any exception requires a separately approved methodological reason and a separately labelled calibration regime. Reporting cadence, report formatting, or additional non-behavioural diagnostics are not material.

## 13. Joint delivery generator

### 13.1 Alternatives considered

| Approach | Assessment |
| --- | --- |
| Independent sampling of E and D | Rejected: destroys joint feasibility and can create `A <= 0`. |
| Parametric bivariate model | Not justified by current evidence; adds estimation and distributional assumptions. |
| Empirical coherent-pair resampling | Recommended: transparent, lightweight, preserves observed dependence and exact feasibility. |
| Broad stratified pair resampling | Deferred unless a later audit demonstrates stable support and a clear scenario role. |

### 13.2 Reference-pair construction

Construct a read-only empirical library from frozen delivered-order/episode logic. For each eligible five-minute episode with complete delivery data:

1. calculate each constituent order's estimated duration `E`, signed deviation `D`, and actual duration `A` from the order purchase, estimated delivery, and actual delivery timestamps;
2. retain only finite coherent triples with `E > 0`, `A > 0`, and `A = E + D` within a fixed timestamp tolerance;
3. select the constituent order attaining the episode's maximum signed delivery deviation, because `index_episode_max_delivery_difference_days` is the frozen behavioural feature;
4. resolve exact ties by stable `order_id` ordering;
5. store the coherent representative triple and episode/source provenance.

This aligns simulated `D` with the fitted signed-days construct while preserving one coherent delivery plan. It is a proxy service-experience generator, not a claim that one order fully represents all multi-order episode logistics.

At purchase, sample a complete `(E,D,A)` record jointly with a keyed delivery-realization draw. Never sample E and D independently.

### 13.3 Scenario transformation

Represent improved/adverse delivery service as a declared additive shift `s` on signed days:

`D_s = D + s`, `A_s = E + D_s`.

Negative `s` means earlier relative to promise; positive `s` means later. If `A_s <= 0`, do not clamp, truncate, or silently set a minimum. Reject that pair and deterministically resample through the keyed stream, with a configured maximum attempt count. Exhaustion is an explicit scenario-feasibility failure.

Report rejection rate and the scenario-induced change in the accepted E/D/A distribution. If rejection materially distorts the reference distribution, that scenario is not silently accepted; it requires researcher review or a separately approved feasibility-preserving transformation.

## 14. Final central delivery refit

### 14.1 Frozen specification

Fit exactly:

`repeat_within_180d ~ intercept + signed_delivery_difference_days`.

Use all Phase 1B/2A primary-outcome-observable rows with a non-missing 180-day label and valid frozen signed delivery difference. This delivery-eligible population is recommended over requiring unrelated category-price completeness. The real run must report its exact count/class reconciliation against the frozen 53,142 / 1,035 / 52,107 source invariants.

The fit uses:

- statsmodels ordinary unpenalized logistic MLE;
- customer-clustered robust inference by `customer_unique_id`;
- natural signed-days units;
- no price or history-state predictor;
- no interaction, class weighting, resampling, regularization, or fallback estimator;
- surfaced convergence, separation, Hessian, non-finite, and probability-boundary diagnostics.

The intercept from this fit is a nuisance **historical 180-day logistic-model intercept at signed delivery difference zero**. It must **never** be used as the simulation `alpha`, which is the conditional purchase-utility intercept per realised eligible opportunity under a declared opportunity process. The refit exists only to estimate the approved central `theta_delivery`. The signed-days coefficient is an associative Olist proxy central estimate, not Malaysian or causal evidence.

The refit artifact must name the nuisance term `delivery_refit_intercept` and the behavioural term `theta_delivery_signed_days`; it must not expose a generic `alpha` field. The Phase 4C manifest must place the simulation-calibrated `alpha` and refit nuisance intercept in different typed sections and must mark the nuisance intercept `simulator_consumable: false`.

### 14.2 Why no neutral price placeholder

A constant zero price exposure is collinear with the intercept and adds no estimable term. Including a fitted Olist price coefficient would violate the Phase 3D policy. The delivery-only model is therefore the narrowest permitted central refit.

### 14.3 Failure policy

If ordinary MLE or clustered inference is unusable, preserve the failed result and warnings. Do not change estimator or specification. Baseline calibration and Phase 4C handoff requiring a central delivery value must stop for review.

## 15. Delivery uncertainty construction

Use a finite, named, provenance-preserving sweep on the single `signed_delivery_difference_days` coefficient scale. Candidate evidence records are:

- final central refit estimate;
- lower and upper customer-clustered confidence limits from that same refit;
- Phase 3C T10/T15/T20/T25 signed-days point estimates;
- explicit zero effect.

Deduplicate numerically equivalent entries using a fixed declared tolerance while retaining all provenance labels. Do not collapse them to unlabelled minima/maxima, average them, or interpret them as draws from a probability distribution. Native/common horizon estimates may be discussed but are excluded from the numerical sweep because their populations and event support differ materially.

Binary-late and late-only coefficients are incompatible scales and are prohibited. The sweep must retain zero and any positive clustered bound; it must not be truncated to negative values. A future expert- or literature-informed directional scenario must be separately labelled external-assumption evidence and may not rewrite empirical uncertainty.

Final numerical entries are produced only by the real Phase 4B run after the refit and integrity checks; none are selected in this design task.

## 16. Price scenario boundary

For a declared proportional input change `r > -1`, use:

`delta_price_exposure = log(1 + r)`.

This is a scenario-input transformation compatible with log-relative price; it is not a behavioural coefficient. The zero-effect reference sets `theta_price = 0` until a separately justified literature, expert-elicitation, or researcher-declared assumption is approved.

Phase 4B must not fit Olist price sensitivity, reverse the positive Olist sign, or manufacture low/base/high betas from Olist estimates or confidence intervals. The handoff records unresolved price-sensitivity provenance and permitted input-change metadata, but no invented numerical response.

## 17. Researcher-review gate and staged execution

Phase 4B implementation and execution are separated into three stages:

### Stage A — Infrastructure and synthetic verification

Implement generic configuration/schema validation, deterministic synthetic tests, T0 and initialization audit machinery, opportunity plausibility summaries, coherent delivery-reference construction, solver infrastructure, refit/uncertainty infrastructure, and protected-artifact integrity checks. Stage A verifies these components on synthetic fixtures only; it may not invent numerical opportunity assumptions, run the real audit, or calibrate a real alpha.

### Stage B — Opportunity-assumption review gate

Run the real read-only T0/population and Phase 1 plausibility audit. From that evidence, produce a small candidate table containing only the approved shifted-exponential primary family and deterministic-periodic sensitivity family. Every row must label cooldown and arrival values as researcher/scenario assumptions and show Phase 1 plausibility context without calling purchase intervals opportunities.

**Hard gate:** if the final numerical opportunity registry has not already been explicitly approved, stop after producing the candidate table. Do not populate final config values, run real alpha calibration, or infer approval from the absence of objections. The researcher must explicitly approve the numerical cooldown, shifted-exponential parameter(s), deterministic-periodic interval(s), and any numerical solver controls required for the real run.

### Stage C — Approved real calibration and handoff

Only after that explicit approval may the real runner calibrate alpha for the approved registry, perform the central delivery refit, construct the finite signed-days uncertainty artifact, generate the final report, and create the Phase 4C handoff manifest. Generic synthetic solver/refit tests do not cross the Stage B gate.

## 18. RNG and reproducibility

All sampling and calibration use the Phase 4A `SeedSequence`-based keyed RNG service. Required domains include cohort sampling if authorized, opportunity scheduling, purchase uniforms, and delivery-pair resampling.

- alpha candidates share opportunity and purchase uniforms through common random numbers;
- verification seeds are disjoint from solver seeds;
- stable keys include run, agent identity, opportunity sequence, draw type, and resampling attempt where applicable;
- no module-global RNG is permitted;
- branch-dependent event counts must not shift unrelated agents' streams.

## 19. Calibration, plausibility, verification, and validation

| Role | Approved use |
| --- | --- |
| Calibration target | T0-cohort customer repeat proportion by 180 days, used only to solve alpha. |
| Design/plausibility evidence | Phase 1 timing and opportunity-count diagnostics used to reject incoherent declared assumptions; not independent validation afterward. |
| Numerical verification | Invariants, deterministic replay, solver convergence, E/D/A coherence, event ordering, hash integrity. |
| Later validation evidence | Evidence not used to choose/calibrate the same mechanism; exact Phase 4C/experiment validation remains deferred. |

No statistic may be described simultaneously as a tuning target and independent validation.

## 20. Artifact architecture

### 20.1 Version-controlled configuration

`configs/simulation_calibration.yaml` shall eventually define schema/version, T0 rule, cohort policy, cooldown and small opportunity registry, target semantics, solver/seeds/tolerances, delivery pair construction, delivery scenario transformation, refit specification, uncertainty-construction rule, price transformation/boundary, protected inputs, and output paths.

It may contain approved numerical assumptions after researcher review. It must not contain hidden fitted outputs copied without provenance.

### 20.2 Generated, Git-ignored artifacts

| Artifact | Purpose |
| --- | --- |
| `data/processed/olist_simulation_initialization.csv` | One traceable row per initialized customer. |
| `data/processed/olist_delivery_pair_reference.csv` | Coherent episode-representative E/D/A library with provenance. |
| `outputs/calibration/phase4b_t0_audit.csv` | Candidate/rule-derived T0 audit and population/follow-up diagnostics. |
| `outputs/calibration/phase4b_baseline_calibration.csv` | Alpha response, brackets, iterations, seed summaries, achieved target, and configuration hashes. |
| `outputs/calibration/phase4b_delivery_refit.csv` | Exact refit population, `delivery_refit_intercept`, `theta_delivery_signed_days`, clustered inference, fit state, warnings, and simulator-consumption flags. |
| `outputs/calibration/phase4b_delivery_uncertainty.csv` | Named same-scale sweep entries and provenance. |
| `outputs/calibration/phase4b_handoff_manifest.json` | Hash-bound Phase 4C interface and unresolved fields. |
| `outputs/reports/olist_phase4b_simulation_calibration.md` | Human-readable methodology, results, limitations, and acceptance report. |

Real-data initialization/calibration/report artifacts remain Git-ignored. The configuration and later source/tests/documentation are version-controlled.

## 21. Protected inputs and integrity

The future runner must hash required inputs before and after execution and fail if any changes. At minimum protect:

- raw Olist tables used for episode/delivery reconstruction;
- temporal index and historical feature foundation;
- Phase 3A calibration dataset/config;
- Phase 3B/3C result artifacts used for provenance or temporal estimates;
- Phase 3D policy YAML/specification/report;
- Phase 4A semantic YAML/specification;
- the Phase 4B calibration configuration itself for the duration of a run.

Outputs must be path-distinct from inputs and from all upstream artifacts. Aliasing or mutation is a hard stop.

## 22. Acceptance and failure criteria

### 22.1 Initialization

- T0 follows the frozen timestamp-only rule and full 180-day follow-up proof.
- Exactly one row exists per source customer and all agent IDs are unique.
- Every state source timestamp is at or before T0.
- The actual latest pre-T0 purchase episode is used; a newer unresolved episode causes explicit exclusion rather than backtracking.
- Target labels are absent from initialization output.
- Initial history and delivery state reconcile with source records.
- Initially ineligible customers are retained and correctly dated.

### 22.2 Opportunity process

- Only approved family members exist; no hidden grid or empirical latent-process fit occurs.
- Cooldown and opportunity wait are separate.
- No opportunity occurs before eligibility and no weekly boundary creates a decision.
- Parameters and plausibility context are explicit.
- Real alpha calibration is blocked until the numerical opportunity registry is explicitly approved.

### 22.3 Baseline

- The target uses the exact initialized cohort and 180-day definition.
- Monotonicity and reachability checks pass.
- Bisection meets declared rate/bracket tolerances and iteration limits.
- Verification seeds meet the separate stability threshold.
- Every alpha is bound to one material configuration and invalidation metadata.
- Delivery/price coefficient and service/input sweeps keep the reference alpha fixed unless a separately approved exception exists.

### 22.4 Delivery

- All source/generated plans satisfy finite `E > 0`, `A > 0`, and `A = E + D`.
- Joint sampling preserves coherent pairs.
- Transformations never silently clamp and report rejection/failure.
- Refit uses only the frozen signed-days specification and clustered ordinary MLE.
- The refit intercept is non-consumable nuisance output and cannot alias simulator alpha.
- Uncertainty contains only comparable signed-day evidence, visibly includes zero/positive empirical uncertainty where present, and is not called a distribution.

### 22.5 Boundaries

- No empirical price refit or history coefficient exists.
- No full production event loop, scenario experiment runner, or Phase 4C functionality exists.
- Protected hashes are identical before/after.
- All existing tests remain passing.

Hard-stop conditions include T0/follow-up failure, post-T0 state leakage, duplicate initialization, target/cohort mismatch, unreachable/nonmonotone calibration target, protected-input mutation, incoherent delivery triples, unusable central delivery refit, or registry/specification violation.

## 23. Eventual testing strategy

Implementation must use deterministic synthetic fixtures and TDD. Coverage must include:

- deterministic T0 arithmetic, inclusive follow-up, outcome-independent selection, no leakage, one row per customer, and exclusion rather than backtracking when the latest pre-T0 episode is unresolved;
- full-cohort/default population policy and a hard stop before any unapproved subset substitution;
- family registry validation, cooldown/wait separation, strictly future opportunity times, keyed replay, and no automatic weekly decisions;
- plausibility summaries without treating successful intervals as opportunities;
- monotonic synthetic alpha response, bracket/reachability, bisection convergence, dual tolerances, fixed/disjoint seeds, and material-change invalidation;
- snapshot-specific target construction, exact cohort reconciliation, and exclusion of post-T0 labels from state;
- coherent reference-pair selection, stable max-D tie-break, joint sampling, `A = E + D > 0`, additive shifts, rejection/resampling, and exhaustion failure;
- delivery-only ordinary MLE, customer-clustered inference, surfaced numerical failure, absence of price/history/fallback terms, and structural prevention of refit-intercept/alpha aliasing;
- same-scale finite uncertainty entries, zero/positive preservation, incompatible-scale rejection, and no distribution semantics;
- exact `log1p` price-input transformation and absence of Olist price fitting;
- missing delivery contribution zero while missingness remains explicit;
- Stage B blocking without explicit numerical-registry approval;
- exact alpha regime hashing, required recalibration triggers, and fixed-alpha scenario/uncertainty sweeps;
- schemas, protected hashes, output isolation, reproducibility, and absence of Phase 4C engine/experiment code.

No automated test may require real Olist data.

## 24. Phase 4C handoff contract

Phase 4C may begin only after researcher approval of real Phase 4B outputs. It receives:

1. frozen Phase 4A semantic configuration and hashes;
2. Phase 4B calibration configuration and exact hash;
3. initialization artifact with one agent row per customer;
4. approved opportunity member(s), cooldown, and an alpha calibrated separately for each material member;
5. coherent delivery-pair library and additive scenario/rejection policy;
6. final central signed-days delivery coefficient and finite named uncertainty sweep;
7. price input transformation plus zero-effect/unresolved sensitivity metadata;
8. calibration target, seeds, tolerances, diagnostics, warnings, and protected-input hashes;
9. a machine-readable manifest declaring unresolved fields and whether the handoff is approved.

The manifest must distinguish `simulation_baseline.alpha` from `delivery_refit.delivery_refit_intercept`; only the former is simulator-consumable as the conditional baseline. The manifest must expose `theta_delivery_signed_days` separately and bind it to the approved refit provenance.

Phase 4C must reject a handoff with missing hashes, unresolved required values, failed acceptance flags, mismatched alpha/opportunity provenance, or an unapproved status. Phase 4B does not implement that engine.

## 25. Thesis traceability

### Methodology

- deterministic T0 and one-customer snapshot construction;
- opportunity non-identification and declared family;
- cooldown/opportunity separation;
- snapshot-specific target and simulation calibration of conditional alpha;
- coherent empirical E/D/A generation;
- delivery-only central refit and signed-scale uncertainty policy.

### Results

- selected T0 and initialization counts;
- target prevalence and alpha calibration diagnostics by opportunity member;
- delivery pair/refit results and uncertainty entries;
- verification-seed stability, plausibility diagnostics, and warnings.

### Discussion

- dependence of alpha on opportunity assumptions;
- why observed purchase intervals do not identify opportunities;
- proxy/transferability limitations;
- why price remains assumption-controlled;
- why delivery uncertainty is retained rather than hidden;
- why transparent scenarios are preferable to false precision.

## 26. Deliberately deferred numerical and methodological decisions

Researcher review is still required for:

- the audited numerical T0 yielded by the frozen rule;
- any response to measured full-cohort infeasibility and any separately approved subset decision;
- numerical cooldown and shifted-exponential/periodic opportunity parameters;
- the exact small opportunity sensitivity registry;
- alpha bounds, calibration/verification seed counts, tolerances, and iteration cap;
- additive delivery scenario shifts and acceptable rejection/distortion thresholds;
- central delivery refit output and resulting signed-day uncertainty entries;
- any external price-sensitivity evidence or declared assumption;
- later validation data/criteria, experiment grid, run count, and Phase 4C implementation.

These cannot be chosen automatically to improve fit, performance, or preferred scenario results.

## 27. Design acceptance criteria

This design is acceptable when it:

1. preserves the repository, Phase 3D, and Phase 4A authority layers;
2. gives a deterministic timestamp-only T0 rule with complete 180-day follow-up;
3. defines one-row-per-customer initialization without leakage;
4. excludes rather than backtracks when the actual latest pre-T0 purchase is unresolved;
5. requires full-cohort primary calibration and a stop before any subset substitution;
6. preserves cooldown/opportunity separation and latent-opportunity non-identification;
7. uses only the approved shifted-exponential and deterministic-periodic families, not a search grid;
8. enforces the explicit researcher gate before numerical opportunity assumptions or real alpha calibration;
9. defines a matching snapshot-specific target and monotone bisection solver;
10. binds alpha to an exact reference-regime hash, mandates recalibration after regime changes, and holds alpha fixed during ordinary scenario/uncertainty sweeps;
11. preserves coherent joint E/D/A structure and prohibits silent clamping;
12. freezes the delivery-only clustered ordinary-MLE refit and makes its intercept structurally non-consumable as alpha;
13. constructs a same-scale, finite, non-probabilistic delivery uncertainty sweep containing zero where evidence crosses it;
14. retains price as scenario-controlled with exact log input transformation but no fitted response;
15. separates calibration, plausibility, verification, and later validation;
16. defines hash-protected artifacts and a strict Phase 4C handoff;
17. leaves all numerical results and Phase 4C implementation for later approved work.

**No real Phase 4B calibration, final numerical parameter selection, event-loop implementation, or Phase 4C work is performed by this specification.**
