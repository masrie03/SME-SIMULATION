# Phase 1B–2A Operational Assumptions

The Brazilian Olist dataset remains proxy data for methodological demonstration. These operational choices do not establish Malaysian behavioural timing, causal effects, coefficients, or predictive validity.

## Frozen primary choices

- Persistent customer identity is `customer_unique_id`.
- A realised purchase is a delivered order.
- Consecutive delivered orders are chain-grouped into one episode when the exact elapsed purchase time from the immediately previous order is at most five minutes.
- The primary future repeat horizon is 180 days; 90 and 270 days are retained as sensitivity horizons.
- The modelling index is the completed episode-delivery timestamp, not purchase time.
- An episode is delivery-complete only when every constituent order has a valid customer-delivery timestamp.
- An otherwise complete episode is index-ineligible when another episode begins before its delivery completes.
- A negative outcome is assigned only when the complete horizon is observable; censored outcomes remain missing.

## Evidence and robustness status

The five-minute rule and 180-day horizon are operational choices informed by Phase 1A diagnostics and sensitivity comparisons. No claim is made that either is behaviorally true for Malaysia. Later evaluation must retain no-grouping, one-hour, and 24-hour episode sensitivities and 90/270-day horizon sensitivities.

## Temporal leakage boundary

Any later predictor must be computable using information observable at or before `index_timestamp`. Future purchases, deliveries, reviews, statuses, and prices are prohibited. Historical episode price/freight totals are retained without defining a final price representation. RFM and its lookback window remain unresolved.

## Repeated observations

Customers may contribute multiple eligible episode-level observations. Later regression must use an appropriate grouped or clustered inference strategy if supported; row-level independence is not assumed. No regression is implemented in Phase 1B.

## Phase 2A historical-foundation assumptions

- Historical state is rebuilt for each eligible row as of that row's `index_timestamp`; later rows never backfill earlier rows.
- The current completed index episode is observable and included in cumulative fields. Fields prefixed `prior_` or `previous_episode_` exclude it.
- An empty prior cumulative monetary history has the mathematical sum zero. Undefined characteristics of a nonexistent previous episode remain missing rather than being imputed.
- Cumulative monetary totals and their derived means remain missing if any included episode monetary value is missing; no arbitrary mean substitution is used.
- Episode delivery maximum, mean, and any-late fields are produced only when every constituent order has both actual and estimated delivery timestamps. An incomplete episode is not silently averaged.
- A prior episode that has started but completes after the current row's index remains part of purchase history, but its future completion timestamp is masked and cannot enter predictors.
- Episode-level distinct product and seller counts are retained for the current episode. Cross-episode cumulative diversity is deferred because summing episode distinct counts could double-count repeated identities.
- Timing, frequency, and monetary ingredients are descriptive foundations only. They are not named or scored as final RFM variables.
- No final effective/relative price, normalization, transformation, behavioral coefficient, regression, or calibration is introduced in Phase 2A.

## Phase 2B segmentation-feasibility status

- Conventional RFM feasibility is assessed empirically against the observable Phase 2A modelling population rather than assumed.
- Candidate quantile bins and segment structures are temporary diagnostics used to inspect ties, sample sizes, and positive-event concentration.
- No final RFM variables, thresholds, scores, segment labels, or segmentation architecture are selected in Phase 2B.
- Findings from the Brazilian Olist proxy data do not establish Malaysian customer segments or behavioural effects.

## Phase 2C frozen history state and diagnostic designs

- The primary segmentation is frozen as `first_purchase` when `prior_episode_count == 0` and `returning` when `prior_episode_count >= 1`.
- Classic RFM was not adopted because frequency was dominated by ties, conventional recency was conceptually unsuitable under the delivery-completion index, and monetary variation did not justify forcing an RFM score.
- Historical-category relative price uses an expanding category median based only on observations with strictly earlier episode-start timestamps. Current, simultaneous, and future observations are excluded.
- Log absolute episode price and historical-category log-relative price remain co-primary diagnostic candidates; neither is selected as the final price representation.
- Signed delivery difference, late-only penalty, and binary late remain the main delivery candidates; no final delivery representation is selected.
- No calibration coefficients, regression model, behavioural probability equation, or scenario experiment is introduced in Phase 2C.

## Phase 3A frozen calibration and validation design

- The primary outcome is `repeat_within_180d`.
- The primary predictors are `category_log_relative_price`, `signed_delivery_difference_days`, and `history_state_returning`. No additional predictor or interaction is added automatically.
- Production category-relative price reuses the Phase 2C expanding category median based on strictly earlier episode-start timestamps. An item contributes only when at least five strictly prior category observations exist; the episode feature is the median of valid item log-relative prices. Missing episode values remain missing without fallback or imputation.
- Signed delivery difference is the primary delivery representation in natural days. Late-only days and binary late are retained only as sensitivity fields.
- The holdout boundary is derived from the primary complete-case population at the timestamp beginning the latest 20% of chronologically ordered observations. All rows sharing the boundary timestamp enter holdout.
- Training requires `index_timestamp + 180 days <= holdout_start_timestamp`. Earlier rows whose label windows cross the boundary form a purged temporal gap and enter neither training nor holdout.
- Category references for a holdout row may use earlier transactions within the holdout calendar period when those transactions strictly precede that row's episode start. Same-time and future observations remain prohibited.
- The real Phase 3A split yields fewer than 500 training positives. The 20% rule is not changed automatically; this diagnostic requires review before Phase 3B.
- Predictors remain in their natural units. No regression, coefficient estimation, standardization, random split, model evaluation, or Phase 3B functionality is implemented in Phase 3A.

## Phase 3B temporal logistic proxy calibration

- M1 is the pre-specified primary behavioural model using category log-relative price and signed delivery difference. M2 is an extended/sensitivity model adding returning history state; fit metrics do not automatically replace M1.
- Coefficients use ordinary, unpenalized maximum-likelihood logistic regression on natural predictor scales. Primary uncertainty summaries use customer-clustered robust inference by `customer_unique_id`.
- There is no class rebalancing, class weighting, oversampling, undersampling, SMOTE, random split, interaction, threshold tuning, or automatic estimator substitution.
- Only frozen `train` rows enter fitting. Frozen `holdout` rows enter prediction and evaluation only, while `purged` rows are descriptive only.
- Average Precision (AP), not literal trapezoidal PR-AUC, is the primary precision-recall ranking diagnostic for the imbalanced outcome.
- The simple mean-prediction prevalence difference, offset-based calibration-in-the-large intercept, and joint calibration intercept/slope are separate diagnostics. They do not alter or recalibrate predictions.
- M2 contains only nine returning-state positive outcomes in training. Its history-state coefficient is treated as potentially unstable and is not promoted to a primary simulator parameter in Phase 3B.
- The Phase 3A calibration dataset and design configuration remain read-only and are hash-verified around the real Phase 3B run.
- No final full-data coefficient refit, final simulator model, causal interpretation, or Phase 3C functionality is introduced.

## Phase 3C pre-specified robustness analysis

- Frozen Phase 3B M1 remains the anchor. Phase 3C changes price representation, delivery representation, outcome horizon, or chronological holdout fraction one at a time; it does not run a Cartesian-product specification search or automatically select an alternative.
- The A0 historical-category feature is reconstructed from the complete historical item stream before any 90-, 180-, or 270-day observability filter. It retains the strictly-prior episode-start rule, category median, five-prior-observation minimum, and episode median aggregation.
- Native horizon cohorts use their own tested follow-up fields, horizon-specific complete cases, timestamp-only 20% cutoff, and matching label-availability purge. The common cohort requires 270-day observability, uses one shared cutoff and conservative 270-day purge, and reuses identical rows for all three outcomes.
- T10/T15/T20/T25 are in-memory diagnostics only. Timestamp ties remain together, cutoff derivation does not read outcomes, the 180-day purge remains enforced, and the persisted Phase 3A `temporal_split` is not overwritten.
- Every sensitivity uses ordinary unpenalized statsmodels MLE on natural scales with customer-clustered robust inference. There is no class balancing, fallback estimator, standardization, random split, threshold optimization, recalibration, interaction search, or full-data refit.
- `average_precision_score` is reported as Average Precision (AP), not literal trapezoidal PR-AUC. Log loss clips probabilities at `1e-15`; calibration logits clip at `1e-12`.
- Calibration difference is mean predicted probability minus observed positive rate. The calibration-in-the-large intercept uses the prediction logit as an offset with slope fixed at one; the separate joint regression supplies the descriptive calibration slope. Neither regression alters predictions.
- Phase 3B anchor row identities, coefficient terms, fit/convergence/warning semantics, and diagnostic-success states must reproduce exactly. Numerical values use fixed `rtol=1e-9` and `atol=1e-12` tolerances, which are never relaxed automatically.
- Coefficients remain associative proxy-calibration evidence from Brazilian Olist data. Phase 3C does not establish Malaysian behavioural coefficients or choose a simulator parameter.

## Phase 3D behavioural-parameter evidence policy

- Phase 3D classifications are researcher-authored methodological decisions. They are validated by code but are not inferred from coefficients, confidence intervals, p-values, discrimination, calibration, or an evidence score.
- Baseline propensity is `PROXY_CALIBRATED` as a population-wide Olist proxy only and is `NOT_YET_SIMULATOR_READY`. History state does not define separate primary calibrated baselines. The 180-day probability is not converted to a weekly, daily, annualised, hazard, or per-opportunity probability; later simulation design must define that mapping.
- Price behavioural sensitivity is `SCENARIO_CONTROLLED`. Controlled relative price inputs remain permissible, but numerical response sensitivity must come from separately justified external evidence or a researcher-declared assumption. The positive Olist estimate is not sign-reversed, and no negative low/base/high band is derived from it.
- Delivery is `UNCERTAINTY_BOUNDED_PROXY` using `signed_delivery_difference_days`. A later eligible central refit may be combined with same-parameter customer-clustered uncertainty, same-scale temporal robustness evidence, and an explicit zero-effect case, but Phase 3D does not create the numerical range.
- Empirical delivery uncertainty retains negative, zero, and positive coefficient values. It is described as a future scenario/sweep range rather than a probability distribution, and incompatible signed-day, late-only, and binary-late coefficient scales are not pooled.
- A future theory-, literature-, or expert-informed directional delivery scenario must be labelled external-assumption evidence and remain separate from empirical Olist uncertainty. It cannot truncate or rewrite the empirical interval.
- `history_state` remains a structural `first_purchase`/`returning` agent state, while its sparsely supported behavioural coefficient is `EXCLUDED_BEHAVIOURAL_EFFECT` and is not used in a primary probability equation.
- Full-data refit eligibility is conditional and quantity-specific: a population-wide baseline may be refitted only after opportunity/time semantics are approved; signed-day delivery may later supply a central proxy; price and history-state effects are ineligible for refits intended to manufacture simulator parameters.
- No fitted simulator coefficient, coefficient sample, CustomerAgent equation, simulation logic, or Phase 4 functionality is introduced in Phase 3D.

## Phase 4A formal simulation semantics

Phase 4A freezes semantic contracts and verification infrastructure only. The following researcher decisions are explicit and are not inferred automatically from Olist metrics:

- The model uses continuous event time in days with seven-day reporting boundaries over the separately configured 52-period horizon. Reporting time `t` aggregates results and never creates an automatic purchase decision.
- Eligibility, opportunity realization, and the conditional purchase decision are three separate stages. Opportunity index `k` counts realised eligible opportunities; population presence or eligibility alone is not a Bernoulli trial.
- The opportunity process is `SCENARIO_CONTROLLED_EMPIRICALLY_BOUNDED`. Observed interpurchase intervals may inform later plausibility bounds but do not identify latent opportunity waiting times.
- The population-wide baseline is `SIMULATION_CALIBRATED_CONDITIONAL_BASELINE`: an Olist-anchored conditional baseline may be solved only after the opportunity process is frozen. A material opportunity-process change invalidates that baseline and requires recalibration. The 180-day empirical probability is not divided, annualised, hazard-converted, or treated as a daily, weekly, or per-opportunity probability.
- Initialization uses a fixed `T0` and exactly one latest eligible row at or before `T0` per persistent `customer_unique_id`. Random row selection, ambiguous tied latest rows, duplicate identities, and post-`T0` information are prohibited.
- History state is structural and irreversible: `first_purchase` may become `returning`, but history state does not enter the primary utility, baseline, eligibility rule, or opportunity process.
- Delivery generation must later use a coherent joint process for estimated duration `E` and signed deviation `D`, preserving `A = E + D > 0`. Infeasible values must be rejected or handled by an approved feasibility-preserving rule; silent clamping is prohibited. A delivery outcome affects decisions only after its realization event.

The Phase 4A conditional-probability helper accepts an already-realised eligible opportunity and explicit caller-supplied `alpha`, price sensitivity, delivery sensitivity, price exposure, and observable lagged delivery state. It performs no coefficient lookup, fitting, draw, scheduling, or state mutation. Missing delivery history remains explicitly unavailable even though its reference utility contribution is neutral zero.

No opportunity process or conditional baseline has been calibrated at Phase 4A completion; Phase 4B supplies the subsequently approved bridge while leaving those Phase 4A semantics unchanged.

## Phase 4B simulation-calibration bridge

- The approved snapshot is `T0 = 2018-03-02 15:00:37`, with observation end `2018-08-29 15:00:37` and a 180-day target window. The full retained cohort is 52,230 customers; 3,677 customers with an unresolved actual latest pre-T0 purchase are excluded without backtracking. The exact empirical target is 589/52,230.
- Four opportunity regimes are researcher assumptions rather than estimated latent opportunities: shifted exponential with cooldown/mean-wait 7/30 and 14/60 days, and deterministic periodic with cooldown/interval 7/30 and 14/60 days. A distinct alpha is calibrated for every regime on the full cohort; no regime is automatically preferred.
- Alpha uses the approved bracket `[-12,-2]`, fixed calibration seeds 41001–41012, untouched verification seeds 42001–42020, and the declared tolerances. It is bound to the exact cohort, T0, horizon, opportunity member, reference delivery coefficient/process, reference price condition, and calibration seed registry. Ordinary sensitivity/scenario sweeps hold it fixed.
- The permitted full delivery refit is `repeat_within_180d ~ intercept + signed_delivery_difference_days`, ordinary unpenalized logistic MLE with customer-clustered inference on all 53,142 observable delivery-valid rows. Its intercept is a historical nuisance term labelled `NON_SIMULATOR_BASELINE`; only the signed-days coefficient is simulator-relevant proxy evidence.
- Delivery uncertainty is a finite unweighted same-scale set containing the central refit, clustered interval endpoints, T10/T15/T20/T25 signed-days estimates, and zero. It is not a fitted or empirical probability distribution and never pools late-only or binary-late scales.
- Reference price exposure and price scenario shift are zero, with `theta_price = 0` as a scenario-controlled assumption. This is not evidence that real-world price has no effect, and no Olist price refit is performed.
- Phase 4B uses the historical coherent `(E,D,A)` delivery reference with `A=E+D>0`; infeasible transformed draws are rejected/resampled up to the approved 100 attempts and are never clamped.
- No Phase 4C event loop, production scenario execution, nonzero price sensitivity, or Phase 5 experiment is implemented.

## Phase 4C deterministic event-loop engine

- One global min-heap is the authoritative chronological queue. Its stable key is event time, configured priority, customer ID, event sequence, and event ID; a delivery realization precedes a purchase opportunity at an identical timestamp.
- Behavioural time is continuous in days over `[0, 364)`. The endpoint at day 364 is excluded. Reporting uses exactly 52 half-open seven-day bins and creates no decision events.
- The population is closed. Every initialized customer has at most one live future opportunity; processing any valid opportunity schedules exactly one successor, including successors beyond the behavioral horizon.
- Purchase probability is conditional on a realised eligible opportunity. Missing lagged delivery experience contributes neutral zero utility while remaining semantically missing, not observed on-time delivery.
- Delivery draws retain coherent historical `(E,D,A)` pairs with `A=E+D>0`; simulated purchases can have multiple pending deliveries, and only a realized delivery updates the lagged experience available to later opportunities.
- Run and CRN-pairing identities are deterministic hashes. Opportunity waits, purchase Bernoulli draws, delivery-reference selection, and delivery-resampling attempts are isolated keyed domains. Trace level and output settings do not enter behavioural identities or draws.
- `retention_rate`, `opportunity_to_purchase_conversion_rate`, and `purchases_per_customer` have different denominators and are never conflated. A zero opportunity denominator produces an undefined/null conversion value.
- Each run consumes exactly one protected, already-calibrated opportunity member and its alpha. Price/delivery sensitivity or scenario sweeps hold that alpha fixed; the engine contains no calibration, refit, ranking, or automatic member-selection path.
- Production price sensitivity remains the Phase 3D zero-effect scenario-controlled reference. This is not evidence that real-world price has no effect.
- Phase 4C was initially exercised through deterministic synthetic smoke verification; Phase 4D subsequently certifies the frozen engine with layered semantic, integrity, reproducibility, stress, and performance evidence. Phase 5 repeated experiments remain deferred.

## Phase 4D engine certification

- Phase 4D uses layered certification: independently oracled microtraces, invariant/reconciliation audits, deterministic replay and RNG/CRN isolation, exact Phase 4B/4C scheduling parity, integrity checks, and performance evidence.
- The operational performance target is one 10,000-agent, 52-period, one-seed run below 60 seconds and 2 GiB peak process working set. This is an explicit project interpretation of ambiguous proposal wording, not a claim that the proposal unambiguously specified one seed.
- Five dedicated benchmark seeds (`44001`–`44005`) and deterministic SHA-256-ranked benchmark subsets are technical evidence only. They do not define the Phase 5 population or research seed registry.
- Runtime uses end-to-end wall time as the primary statistic; engine-only time remains diagnostic. Whole-process Windows peak working set and Python `tracemalloc` peak are reported separately because they measure different memory concepts.
- The sequential 30-seed cost is `30 × median single-seed runtime` and is labelled `PROJECTED`; no production 30-seed research batch is executed in Phase 4D.
- The full 52,230-agent workload is not launched when the largest measured-cohort evidence strongly projects beyond the approved 900-second or 4-GiB abort ceiling. Such a safety skip is a performance limitation, not a semantic failure, and never authorizes silent downsampling.
- Correctness Gates 1–5 determine scientific engine certification. A performance target miss with those gates green yields `PASS_WITH_PERFORMANCE_LIMITATION`, not `FAIL`.
- Phase 4D does not recalibrate alpha, refit behaviour, introduce a nonzero production price sensitivity, rank opportunity regimes, select the Phase 5 population, or execute the Phase 5 scenario matrix.

## Phase 5A experimental-design contract

- The primary Phase 5 experiment population contains exactly 10,000 persistent customers selected from the protected 52,230-customer Phase 4B initialization cohort. It is a deterministic proxy experiment cohort, not a statistically representative Malaysian sample.
- Allocation preserves the parent `first_purchase`/`returning` proportions by deterministic largest remainder. Within each state, selection uses SHA-256 over the frozen namespace `phase5-research-population-v1`, the history state, and `customer_unique_id`. Phase 4D benchmark subsets and their namespace are not reused.
- Selection uses structural initialization information only. Future/post-T0 outcomes, response variables, opportunity counts, and behavioural predictions cannot enter selection.
- The primary outcome is 52-week retention: the share of initial customers with at least one qualifying simulated repeat purchase. It is distinct from the Phase 4B 180-day calibration target and from opportunity-to-purchase conversion.
- The primary targeted design has 13 unique price/delivery scenarios rather than a 25-cell factorial. Opportunity robustness has 12 targeted cells; delivery uncertainty has 24 targeted cells. No Cartesian product across all dimensions is permitted.
- `shifted_c7_m30` is the primary opportunity regime. Each robustness regime remains bound to its own exact protected Phase 4B alpha; Phase 5A performs no recalibration.
- The signed-days delivery registry remains an unweighted, unranked sensitivity set. The price registry includes approved `zero_reference` plus unresolved `low`, `central`, and `high` placeholders; nonzero price experiment execution is locked pending Phase 5B.
- Candidate research seeds are `51001`–`51040` with CRN-compatible same-seed scenario pairing. Stability checkpoints at 5, 10, 20, 30, and 40 and the final 30-versus-40 decision remain deferred to Phase 5C.
- Production experiment trace is `NONE`. Phase 5A does not execute simulations, aggregate research results, conduct Phase 5B price research, run Phase 5C stability experiments, or begin Phase 5D.

## Phase 5B price-sensitivity evidence decision

- Direct numerical transfer from the reviewed literature is not treated as defensible; bounded transfer is represented through discrete scenario assumptions only.
- The registry is `zero_reference=0.0`, `low=-1.0`, `central=-2.5`, and `high=-4.0`. Only low/central/high form the price-uncertainty set; `zero_reference` is a separate ablation.
- Low, central, and high use the exact provenance class `literature_informed_assumption`. They are not Malaysian coefficients, Olist estimates, confidence bounds, posterior estimates, calibrated coefficients, or probabilities.
- The later Tier 1 primary binding is `central`. The price-uncertainty structure is exactly nine unexecuted cells: low/central/high crossed with -10%, 0%, and +10%, at zero delivery shift and the primary opportunity regime.
- Price exposure is `log(1 + proportional_price_change)`. `theta_price` is a conditional-log-odds slope with respect to log relative price inside the simulation, not an ordinary sales elasticity. Alpha is held fixed across price changes.
- No weights, distributions, interpolation, or random sampling are attached to the price assumptions. Phase 5B performs no scenario execution, alpha calibration, behavioural refit, Phase 5C stability run, Phase 5D primary run, or Phase 5E robustness run.

## Bounded comparative baseline and delivery-state ablation

- The aggregate cohort comparator uses `0.022710` only as the protected Phase 5D 364-day simulated baseline reference. It is not a new empirical estimate and is not the Phase 4B 180-day target. Each seed draws one deterministic 10,000-customer Bernoulli vector and reuses it across the five scenarios; realized incidence may vary across seeds.
- The delivery-state ablation retains normal delivery validation, pending-delivery clearing, purchase linkage, queue ordering, reporting, reconciliation, tracing, and every structural customer-state mutation. It suppresses only post-delivery replacement of `lagged_delivery_difference_days` and `has_lagged_delivery_experience`.
- CRN alignment applies to corresponding logical events with identical keyed RNG inputs. Genuine downstream divergence is preserved after the ablated mechanism changes behaviour; no draws or events are inserted to force trajectories back into alignment.
- The comparison reuses protected Phase 5D full-model rows and does not recalibrate alpha, refit behaviour, change parameters, rank models, or establish predictive superiority, causality, or Malaysian behavioural validity.
