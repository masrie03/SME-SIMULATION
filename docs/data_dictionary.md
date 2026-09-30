# Phase 2A Data Dictionary

This dictionary covers only fields inspected by the source-data audit. The Brazilian Olist dataset is proxy data for methodological demonstration; these fields do not represent Malaysian consumer data or establish Malaysian predictive validity.

## Source fields

### Customers

| Field | Phase 1A use |
| --- | --- |
| `customer_id` | Order-level customer key used to join orders to customers. |
| `customer_unique_id` | Cross-order customer identity used for descriptive delivered-order frequency. Multiple `customer_id` values may legitimately share one value. |

### Orders

| Field | Phase 1A use |
| --- | --- |
| `order_id` | Order identifier; audited for duplicates. |
| `customer_id` | Join key to the customers table. |
| `order_status` | Audited by count/proportion and used to label the delivered-only diagnostic subset. |
| `order_purchase_timestamp` | Timestamp coverage, chronology, and delivery-duration audit. |
| `order_approved_at` | Timestamp coverage and purchase-to-approval chronology audit. |
| `order_delivered_carrier_date` | Timestamp coverage and purchase-to-carrier chronology audit. |
| `order_delivered_customer_date` | Timestamp coverage, chronology, and actual-delivery audit. |
| `order_estimated_delivery_date` | Timestamp coverage and comparison with actual delivery. |

### Order items

| Field | Phase 1A use |
| --- | --- |
| `order_id` | Links items to orders; audited with `order_item_id` for duplicate combinations. |
| `order_item_id` | Item-within-order identifier. |
| `product_id` | Product identifier; unique count only. |
| `seller_id` | Minimum-schema inspection only. |
| `shipping_limit_date` | Minimum-schema inspection only. |
| `price` | Untransformed descriptive audit, including non-positive counts. |
| `freight_value` | Untransformed descriptive audit, including negative counts. |

### Optional tables, when present

| Table | Inspected source fields |
| --- | --- |
| Products | `product_id`, `product_category_name` |
| Payments | `order_id`, `payment_sequential`, `payment_type`, `payment_installments`, `payment_value` |
| Reviews | `review_id`, `order_id`, `review_score` |

Seller, geolocation, and category-translation files are reported for availability but have no field-level Phase 1A analysis.

## Audit-only derived fields

These values are calculated only on DataFrame copies for descriptive auditing. They are not final calibration features.

| Field | Definition |
| --- | --- |
| `actual_delivery_days` | `order_delivered_customer_date - order_purchase_timestamp`, expressed in days. |
| `estimated_delivery_days` | `order_estimated_delivery_date - order_purchase_timestamp`, expressed in days. |
| `delivery_difference_days` | `order_delivered_customer_date - order_estimated_delivery_date`, expressed in days; positive values indicate late delivery. |
| `interpurchase_days` | Diagnostic elapsed days between chronologically consecutive delivered purchases for one `customer_unique_id`, using `order_purchase_timestamp`. First-to-second intervals are reported separately from all consecutive intervals. This is not yet a final calibration or simulation variable. |
| `interpurchase_seconds` | Audit-only precise elapsed seconds between consecutive delivered purchase timestamps; used for Phase 1A.2 short-interval classification. |
| `interpurchase_minutes` | Audit-only `interpurchase_seconds / 60`, used for readable near-simultaneous summaries. |
| `item_count` | Audit-only count of order-item rows grouped by `order_id`. |
| `distinct_product_count` | Audit-only number of distinct `product_id` values within an order. |
| `distinct_seller_count` | Audit-only number of distinct `seller_id` values within an order. |
| `item_price_total` | Audit-only sum of untransformed order-item `price` values by order. It is not the final behavioural price feature. |
| `freight_total` | Audit-only sum of order-item `freight_value` values by order. |

## Temporal-design fields

These fields implement the frozen Phase 1B operational design. They are not evidence of Malaysian behavioural timing.

| Field | Definition |
| --- | --- |
| `episode_index` | Chronological five-minute chain-grouped episode number within `customer_unique_id`. |
| `episode_start_timestamp` | Exact purchase timestamp of the first delivered order in an episode. |
| `episode_end_timestamp` | Exact purchase timestamp of the last delivered order in an episode. |
| `episode_order_count` | Number of delivered order records assigned to the episode. |
| `order_ids` | Constituent order identifiers, pipe-delimited in the CSV artifact. |
| `episode_completion_timestamp` | Maximum valid customer-delivery timestamp, populated only when every episode order has a valid delivery timestamp. |
| `episode_delivery_complete` | Whether every constituent order has a valid customer-delivery timestamp. |
| `episode_estimate_complete` | Whether every constituent order has a valid estimated-delivery timestamp. |
| `episode_actual_delivery_days` | Episode completion minus episode start, in days, for delivery-complete episodes. |
| `episode_estimated_delivery_days` | Maximum constituent estimated-delivery timestamp minus episode start, when all estimates are available. |
| `episode_delivery_difference_days` | Maximum order-level actual-minus-estimated delivery difference within the episode. |
| `index_timestamp` | Episode completion timestamp; the point when completed delivery experience is observable. |
| `has_valid_index_timestamp` | Whether a valid completion/index timestamp exists. |
| `has_purchase_before_episode_completion` | Whether the next purchase episode starts before the current episode completes delivery. |
| `full_followup_90d` | Whether 90 days after the index are within the dataset observation boundary. |
| `full_followup_180d` | Whether 180 days after the index are observable. |
| `full_followup_270d` | Whether 270 days after the index are observable. |
| `primary_index_eligible` | Complete delivery, valid index, and no intervening purchase before completion. |
| `primary_outcome_observable` | Primary-index eligible with full 180-day follow-up. |

Episode `item_count`, distinct-product/seller counts, price total, and freight total remain transparent historical episode aggregates rather than final calibration features.

## Historical-foundation fields

These Phase 2A fields are calculated independently for every primary-index-eligible observation, using only episode information at or before its `index_timestamp`. The current completed index episode is included unless a name explicitly says `prior` or `previous`.

| Family | Field | Definition |
| --- | --- | --- |
| Index episode | `index_episode_order_count` | Delivered orders in the completed current episode. |
| Index episode | `index_episode_item_count` | Order-item rows in the current episode. |
| Index episode | `index_episode_distinct_product_count` | Distinct products within the current episode. |
| Index episode | `index_episode_distinct_seller_count` | Distinct sellers within the current episode. |
| Index episode | `index_episode_item_price_total` | Untransformed item-price total for the current episode. |
| Index episode | `index_episode_freight_total` | Untransformed freight total for the current episode. |
| Index episode | `index_episode_total_paid_proxy` | Current item-price total plus freight total; not a final behavioral price variable. |
| Index episode | `index_episode_start_timestamp` | Start timestamp of the current episode. |
| Index episode | `index_episode_completion_timestamp` | Completion timestamp of the current episode, equal to its modelling index. |
| History depth | `history_episode_count_including_index` | Episodes for the customer through the current episode, including it. |
| History depth | `prior_episode_count` | Episodes strictly before the current episode. |
| Timing | `latest_episode_start_timestamp` | Latest episode start in included history; for these rows, the current episode start. |
| Timing | `days_since_latest_episode_start` | Days from current episode start to `index_timestamp`. This is not final RFM recency. |
| Timing | `days_since_previous_episode_start` | Days from the prior episode start to `index_timestamp`, missing without a prior episode. |
| Timing | `gap_from_previous_episode_to_index_episode_days` | Days between previous and current episode starts, missing without a prior episode. |
| Prior episode | `previous_episode_start_timestamp` | Start of the immediately preceding episode. |
| Prior episode | `previous_episode_completion_timestamp` | Completion of the immediately preceding episode. |
| Prior episode | `previous_episode_completion_observable` | Nullable indicator: false when a prior episode exists but its completion occurs after the current index; missing when no prior episode exists. |
| Prior episode | `previous_episode_item_price_total` | Untransformed item-price total of the immediately preceding episode. |
| Prior episode | `previous_episode_freight_total` | Freight total of the immediately preceding episode. |
| Prior episode | `previous_episode_item_count` | Item count of the immediately preceding episode. |
| Cumulative | `cumulative_episode_count` | Episode count through and including the current episode. |
| Cumulative | `cumulative_order_count` | Constituent order count through and including the current episode. |
| Cumulative | `cumulative_item_count` | Item count through and including the current episode. |
| Cumulative | `cumulative_item_price_total` | Complete item-price sum through and including the current episode. |
| Cumulative | `cumulative_freight_total` | Complete freight sum through and including the current episode. |
| Cumulative | `prior_cumulative_item_price_total` | Complete item-price sum strictly before the current episode; zero for an empty prior history. |
| Cumulative | `prior_cumulative_freight_total` | Complete freight sum strictly before the current episode; zero for an empty prior history. |
| Descriptive history | `historical_mean_episode_price_total` | Mean episode item-price total through the current episode. |
| Descriptive history | `historical_median_episode_price_total` | Median episode item-price total through the current episode. |
| Descriptive history | `historical_mean_episode_freight_total` | Mean episode freight total through the current episode. |
| Descriptive history | `historical_mean_item_count_per_episode` | Mean item count per episode through the current episode. |
| Delivery foundation | `index_episode_actual_delivery_days` | Current episode completion minus start, in days. |
| Delivery foundation | `index_episode_estimated_delivery_days` | Latest complete estimated delivery minus episode start, in days. |
| Delivery foundation | `index_episode_delivery_difference_days` | Phase 1B maximum order-level actual-minus-estimated difference. |
| Delivery foundation | `index_episode_max_delivery_difference_days` | Recomputed maximum constituent-order delivery difference; populated only when every order has both timestamps. |
| Delivery foundation | `index_episode_mean_delivery_difference_days` | Mean constituent-order delivery difference; populated only when every order has both timestamps. |
| Delivery foundation | `index_episode_delivery_difference_complete` | Whether all constituent orders have usable actual and estimated delivery timestamps. |
| Delivery foundation | `index_episode_any_late_order` | Nullable indicator that at least one constituent order was delivered after its estimate. |
| Delivery foundation | `index_episode_late_delivery` | Transparent nullable alias of the any-late foundation, retained for later comparison. |

Undefined previous-episode characteristics remain missing. Cumulative monetary fields remain missing if any included constituent episode value is missing. Cumulative distinct-product and distinct-seller counts are not produced because episode-level distinct counts cannot be added without double-counting identities across episodes.

## Outcome fields

| Field | Definition |
| --- | --- |
| `repeat_within_90d` | Nullable sensitivity label: 1 when a distinct later episode begins strictly after index and within 90 days; 0 only with full observable follow-up. |
| `repeat_within_180d` | Nullable primary label under the corresponding 180-day rule. |
| `repeat_within_270d` | Nullable sensitivity label under the corresponding 270-day rule. |

Right-censored primary-index-eligible observations retain missing outcomes in the Phase 2A artifact. RFM segments, relative/effective or normalized price, model predictions, and regression fields are not implemented.

## Phase 3A calibration-dataset fields

The Phase 3A artifact contains only complete cases for the frozen primary outcome and three primary predictors. Sensitivity fields do not determine row inclusion. No prediction, coefficient, standardized feature, or random split is included.

| Role | Field | Definition |
| --- | --- | --- |
| State | `history_state` | Frozen readable state: `first_purchase` when `prior_episode_count == 0`, otherwise `returning`. |
| Primary predictor | `history_state_returning` | Numeric encoding: 0 for `first_purchase`, 1 for `returning`; equal to 1 if and only if `prior_episode_count >= 1`. |
| Primary predictor | `category_log_relative_price` | Episode median of item-level `log(item_price / strictly_prior_category_median_price)`. Only items with at least five strictly prior category observations contribute. |
| Primary predictor | `signed_delivery_difference_days` | Leakage-safe episode maximum of constituent-order actual-minus-estimated delivery days. Negative is early, zero is on time, and positive is late. |
| Price sensitivity | `log_index_episode_item_price_total` | Natural logarithm of the positive index-episode item-price total. Not part of the primary specification. |
| Price sensitivity | `log_index_episode_total_paid_proxy` | Natural logarithm of positive item-price-plus-freight total. Not part of the primary specification. |
| Delivery sensitivity | `delivery_late_only_days` | `max(signed_delivery_difference_days, 0)`. Not part of the primary specification. |
| Delivery sensitivity | `delivery_binary_late` | 1 when signed delivery difference is positive, otherwise 0. Not part of the primary specification. |
| Reference audit | `category_reference_min_prior_count_used` | Frozen production minimum of five for episodes with an available production category reference. |
| Reference audit | `category_reference_available` | Whether the episode has at least one valid item-relative price under the five-prior-observation rule. |
| Reference audit | `category_reference_valid_item_count` | Number of episode items contributing to the production episode median. |
| Reference audit | `category_reference_minimum_observed_prior_count` | Smallest strictly-prior category observation count among contributing episode items. |
| Temporal validation | `temporal_split` | Exactly `train`, `purged`, or `holdout`. Holdout begins at the timestamp starting the latest 20% of complete cases; train labels must finish their 180-day window by that boundary. |

The artifact also retains identity, `prior_episode_count`, primary observability/follow-up fields, and the 90-/270-day outcome and follow-up sensitivity fields from earlier phases. The `purged` rows remain in the artifact for auditability but must enter neither primary training nor holdout evaluation.

## Phase 3C generated robustness outputs

These are generated analytical comparison tables, not production calibration-dataset fields. The Git-ignored files are `phase3c_price_robustness.csv`, `phase3c_delivery_robustness.csv`, `phase3c_horizon_robustness.csv`, and `phase3c_temporal_robustness.csv` under `outputs/calibration/`.

All four tables use the same schema:

| Field group | Fields | Definition |
| --- | --- | --- |
| Specification | `dimension`, `specification_id`, `is_anchor`, `cohort_type` | Approved one-at-a-time dimension, pre-specified identifier, frozen-reference marker, and native/common/frozen cohort semantics. `is_anchor` is the only anchor marker. |
| Outcome/design | `outcome`, `outcome_horizon_days`, `price_feature`, `delivery_feature`, `holdout_fraction`, `holdout_start_timestamp` | Actual outcome and predictor names plus timestamp-consistent chronological design used by the row. |
| Population | `source_rows`, `retained_rows`, `excluded_rows`, `train_rows`, `train_positives`, `purged_rows`, `purged_positives`, `holdout_rows`, `holdout_positives` | Source, complete-case, excluded, and split-specific row/event support. Purged rows remain descriptive only. |
| Exclusion audit | `excluded_price_feature_rows`, `excluded_delivery_feature_rows`, `excluded_outcome_rows`, `excluded_train_rows`, `excluded_train_positives`, `excluded_train_negatives`, `excluded_purged_rows`, `excluded_purged_positives`, `excluded_purged_negatives`, `excluded_holdout_rows`, `excluded_holdout_positives`, `excluded_holdout_negatives` | Complete-case exclusions by missing feature/outcome and by frozen split/outcome class. A row missing more than one required value can appear in more than one feature/outcome reason count, while the split counts partition `excluded_rows`. |
| History-state support | `train_returning_rows`, `train_returning_positives`, `holdout_returning_rows`, `holdout_returning_positives` | Returning-state support retained because the frozen extended predictor has sparse events. |
| Price inference | `price_coefficient`, `price_clustered_se`, `price_ci_lower`, `price_ci_upper`, `price_odds_ratio` | Ordinary-MLE price estimate and customer-clustered inference on the feature's natural scale. Absolute-log and category-relative-log constructs are not treated as directly interchangeable. |
| Delivery inference | `delivery_coefficient`, `delivery_clustered_se`, `delivery_ci_lower`, `delivery_ci_upper`, `delivery_odds_ratio` | Ordinary-MLE delivery estimate and clustered inference. For signed delivery difference, negative = early, zero = on time, and positive = late; binary late represents late versus non-late, while late-only days use an asymmetric severity scale. |
| Holdout metrics | `holdout_roc_auc`, `holdout_average_precision`, `holdout_brier_score`, `holdout_log_loss`, `holdout_positive_rate`, `holdout_mean_predicted_probability` | Untouched temporal-holdout diagnostics. `holdout_average_precision` is Average Precision (AP), not literal trapezoidal PR-AUC. |
| Calibration | `calibration_difference`, `calibration_intercept`, `calibration_intercept_succeeded`, `calibration_slope`, `calibration_slope_succeeded` | `calibration_difference` is mean predicted probability minus observed positive rate. `calibration_intercept` is offset-based calibration-in-the-large with slope fixed at one; `calibration_slope` is from the separate joint diagnostic regression. Neither recalibrates predictions. |
| Fit state | `fit_succeeded`, `converged`, `warning_count`, `warnings` | Estimation state and all surfaced numerical/failure diagnostics. A failed pre-specified fit remains a row with unavailable estimates. |
| Descriptive stability | `same_price_sign_as_anchor`, `same_delivery_sign_as_anchor`, `price_confidence_interval_includes_zero`, `delivery_confidence_interval_includes_zero` | Non-ranking descriptors relative to frozen M1. Coefficients with incompatible units are not averaged or compared as though magnitudes were commensurate. |

Positive `calibration_difference` means the mean predicted probability exceeds observed prevalence. The associated Markdown report is `outputs/reports/olist_phase3c_robustness_analysis.md`. No generated Phase 3C table is a final simulator-coefficient artifact.

## Phase 4B simulation-calibration bridge artifacts

All files in this section are generated and Git-ignored. They preserve Olist proxy-calibration provenance and do not constitute a Phase 4C simulator.

| Artifact | Key fields | Definition |
| --- | --- | --- |
| `data/processed/olist_simulation_initialization.csv` | `customer_unique_id`, `episode_index`, `last_purchase_time`, `history_state`, `lagged_delivery_difference_days`, `has_lagged_delivery_experience`, `delivery_utility_input`, regime-specific `eligibility_not_before__*`/`initially_eligible__*`, `initialization_t0`, `cohort_identity_hash` | One row per approved T0 customer. Missing delivery remains explicitly unavailable while contributing neutral zero utility; it is not relabelled as observed on-time delivery. |
| `data/processed/olist_delivery_pair_reference.csv` | `source_order_id`, `estimated_duration_days`, `signed_deviation_days`, `actual_duration_days` | Coherent historical delivery triples satisfying `actual = estimated + signed deviation > 0`, selected using the frozen episode rule. |
| `outputs/calibration/phase4b_baseline_calibration.csv` | opportunity registry metadata, `regime_id`, exact target, `alpha`, iterations, calibration/verification rates, seed SD/min/max/Monte Carlo interval, acceptance flags, reference conditions | One independently calibrated row per approved opportunity assumption. Opportunity values are researcher assumptions, not empirical estimates. |
| `outputs/calibration/phase4b_delivery_refit.csv` | `delivery_refit_intercept`, `delivery_refit_intercept_role`, `theta_delivery_signed_days`, clustered SE/CI, population/support, convergence/warnings | The intercept is `NON_SIMULATOR_BASELINE` and is non-consumable as alpha. Only signed-days theta is simulator-relevant proxy evidence. |
| `outputs/calibration/phase4b_delivery_uncertainty.csv` | `theta_delivery_signed_days`, `provenance`, `parameterization`, `is_distribution` | Finite same-scale signed-days sensitivity entries. No weight or probability field is present, and `is_distribution` is false. |
| `outputs/calibration/phase4b_handoff_manifest.json` | `calibration_configuration`, `protected_input_hashes`, `opportunity_regimes`, `delivery_refit`, `reference_price`, `acceptance_flags` | Reviewable hash-bound Phase 4C handoff metadata. Every regime nests its simulator-consumable alpha under `simulation_baseline`, while the nuisance delivery intercept remains structurally separate and non-consumable. |

## Phase 4C deterministic smoke outputs

These generated, Git-ignored outputs describe one explicitly requested smoke run. They are not Phase 5 research comparisons and contain no fitted nuisance intercept or historical outcome label.

| Artifact / record | Fields | Definition |
| --- | --- | --- |
| `outputs/simulation/phase4c_smoke_result.json` | run/trajectory/pairing identities, regime/cohort/protected hashes, seed, `horizon_days`, endpoint convention, canonical run metrics, queue/invariant diagnostics | Compact provenance and aggregate result for one deterministic synthetic smoke execution. |
| `outputs/simulation/phase4c_smoke_weekly.csv` | `week_index`, `period_start_day`, `period_end_day`, `realised_opportunity_count`, `repeat_purchase_count`, `realised_delivery_count`, `opportunity_to_purchase_conversion_rate`, `purchases_per_initial_customer`, cumulative retention and purchase fields | Exactly 52 rows for `[0,7)`, …, `[357,364)`. Empty-week conversion is missing/null rather than zero. |
| `retention_rate` | run level | Unique initialized customers with at least one simulated repeat divided by initialized customers. |
| `opportunity_to_purchase_conversion_rate` | run and week level | Successful simulated repeats divided by realised eligible opportunities; undefined when the opportunity denominator is zero. |
| `purchases_per_customer` | run level | Successful repeat event count divided by initialized customers; an event intensity, not retention. |
| `pending_delivery_count_at_end` | run level | In-horizon simulated purchases whose delivery event lies at or beyond the half-open endpoint. |

## Phase 4D verification outputs

These generated, Git-ignored artifacts are technical certification evidence. They are not behavioural scenario results and do not select an opportunity regime or Phase 5 population.

| Artifact | Key fields | Definition |
| --- | --- | --- |
| `outputs/verification/phase4d_microtrace_results.csv` | `case_id`, `passed`, expected/actual event order, mismatches | Ten independently specified, manually solvable semantic oracles. |
| `outputs/verification/phase4d_invariant_audit.csv` | invariant name, availability, pass state, expected relation, observed values, diagnostic | Exact conservation, linkage, opportunity-stream, weekly/run-total, and pending-delivery reconciliation evidence. |
| `outputs/verification/phase4d_replay_audit.csv` | byte/numerical/semantic equality, left/right digest, mismatches | Deterministic replay evidence; behavioural digests exclude legitimately variable metadata. |
| `outputs/verification/phase4d_stress_results.csv` | case ID, expected failure, observed exception, diagnostics | Failure-injection, horizon-edge, and bounded load-stress evidence. |
| `outputs/verification/phase4d_mechanism_audit.csv` | category, registry/uncertainty identifier, pass state, comparison count, units, provenance, detail | Auditable no-purchase and post-purchase scheduling parity, exact regime binding, and deterministic engine consumption of all eight approved signed-days entries. |
| `outputs/verification/phase4d_performance.csv` | request/cohort/seed, engine and end-to-end time, Windows peak working set, `tracemalloc` peak, event/accounting totals, throughput, provenance | Individual benchmark measurements. End-to-end wall time is primary; engine-only time remains diagnostic. |
| `outputs/verification/phase4d_memory.csv` | request/cohort/seed, Windows process peak, `tracemalloc` peak | Whole-process and Python-managed memory evidence reported separately. |
| `outputs/verification/phase4d_trace_cost.csv` | trace level, runtime, memory, retained records/bytes, behavioural digest | Bounded trace-overhead and trace-invariance evidence. |
| `outputs/verification/phase4d_full_cohort.csv` | status, approved cohort/seed/regime, measurements or safety diagnostic | One approved full-cohort feasibility status; `SKIPPED_FOR_SAFETY` records a pre-run ceiling decision without downsampling. |
| `outputs/verification/phase4d_certification.json` | Gates 1–6, overall/performance status, protected hashes, code/config identity, 10k summary, limitations | Machine-readable final certification. Performance cannot override a correctness failure and cannot alone turn green correctness gates into `FAIL`. |
| `outputs/reports/olist_phase4d_engine_verification.md` | gate evidence, benchmark summaries, trace/full-cohort evidence, limitations, deferred decisions | Human-readable certification report. Projected 30-seed cost is explicitly not an observed batch. |

## Phase 5A experiment-design artifacts

These generated, Git-ignored artifacts define a reproducible experiment cohort and audit the frozen design. They contain no simulated outcomes or research scenario results.

| Artifact / field | Definition |
| --- | --- |
| `data/processed/phase5_research_population.csv` | Exact 10,000-customer deterministic subset of the protected Phase 4B initialization cohort. It retains approved initialization fields and adds selection provenance only. |
| `research_population_id` | Frozen identifier `phase5_research_population_v1`. |
| `selection_namespace` | Frozen Phase 5 selection namespace `phase5-research-population-v1`, distinct from the Phase 4D benchmark namespace. |
| `selection_hash` | SHA-256 ranking value derived from namespace, `history_state`, and persistent `customer_unique_id`, separated by null bytes. |
| `selection_stratum_rank` | One-based deterministic rank within the customer's frozen history-state stratum. |
| `selection_method` | `history_state_stratified_sha256`; no future/post-T0 outcome or response field enters selection. |
| `selection_identity_field` | Persistent identity field `customer_unique_id`. |
| `outputs/experiments/phase5_population_audit.csv` | Parent-versus-research composition, duplicate/membership/leakage checks, and selection/source hash provenance. It does not establish representativeness. |
| `outputs/reports/phase5a_experiment_design.md` | Human-readable Phase 5A population, scenario, seed, metric, evidence-boundary, and deferred-decision audit. |
