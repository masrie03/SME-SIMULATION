# Phase 3C Pre-Specified Robustness and Coefficient-Stability Design

## Status and scope

This specification defines Phase 3C of the SME microsimulation research project. Phase 3C asks whether the weak Phase 3B price and delivery findings remain similar across a small, pre-specified set of one-at-a-time changes to price representation, delivery representation, outcome horizon, and chronological holdout fraction.

Phase 3C is a coefficient- and conclusion-stability analysis. It is not model hunting, feature selection, a predictive leaderboard, a simulator-parameter selection procedure, or a full-data refit. M1 remains the anchor specification regardless of any alternative's coefficient direction, statistical significance, information criterion, discrimination, or calibration.

This document is a design specification only. It does not authorize implementation, a real-data Phase 3C run, a full-data refit, or simulator work.

## Repository instruction layer

The repository-root `AGENTS.md` applies to the entire repository; no more-specific nested `AGENTS.md` exists. Phase 3C must therefore:

- preserve the frozen Phase 1B through Phase 3B methodology and temporal leakage boundary;
- treat Olist estimates as associative proxy calibration evidence, not causal effects or Malaysian behavioural parameters;
- reuse tested components rather than independently recreating category references, temporal outcomes, splits, estimation, inference, or metrics;
- keep train, purged, and holdout roles explicit and prohibit holdout influence on fitting or specification decisions;
- retain ordinary unpenalized MLE, natural feature scales, customer-clustered inference, and surfaced numerical warnings;
- avoid class weighting, resampling, random splitting, threshold optimization, automatic model selection, fallback estimators, and silent methodological changes;
- protect user changes and upstream evidence, keep generated outputs Git-ignored, and verify claims with deterministic tests and reproducible commands.

`AGENTS.md` must not be modified to record Phase 3C methodology. Phase-specific decisions belong in this specification, the later implementation plan, a Phase 3C configuration, and ordinary project documentation.

## Evidence boundary and preserved Phase 3B result

The Brazilian Olist dataset is proxy calibration data for methodological demonstration. Phase 3C estimates remain associative. They do not establish causal price effects, causal delivery effects, Malaysian behavioural coefficients, Malaysian predictive validity, or universal behavioural relationships.

The frozen Phase 3B reference is:

- training: 13,735 rows and 271 positives;
- holdout: 10,377 rows and 192 positives;
- purged: 27,769 rows and 553 positives;
- M1 outcome: `repeat_within_180d`;
- M1 price: `category_log_relative_price`;
- M1 delivery: `signed_delivery_difference_days`;
- M1 price coefficient: 0.043658, 95% CI [-0.087404, 0.174720];
- M1 delivery coefficient: -0.007687, 95% CI [-0.020373, 0.004999];
- holdout ROC-AUC: 0.492725;
- holdout Average Precision (AP): 0.018384;
- holdout prevalence: 0.018502;
- holdout diagnostic calibration slope: -0.191396.

Weak or unstable temporal behaviour is evidence, not an implementation defect by itself. Phase 3C must preserve conflicting or disappointing results and must never change a specification merely to improve a metric.

M2 remains extended/sensitivity context only. Its frozen training population contains 171 returning rows and nine returning positives. Phase 3C will display the existing Phase 3B M2 result and sparse-support warning as context, but it will not run an M2 sensitivity grid, add history-state interactions, or promote the history-state coefficient to a simulator parameter.

## Approaches considered

### Approach 1: Use only the persisted Phase 3A calibration CSV

This approach would reuse `olist_calibration_dataset.csv` for every sensitivity analysis. It is simple and naturally preserves the frozen 180-day complete-case population and split.

It is rejected as the complete architecture because that CSV was constructed after applying 180-day outcome observability. It cannot represent the native 90-day population, which may contain later observations with 90-day but not 180-day follow-up. Using it for a supposedly native 90-day analysis would silently condition on 180-day observability and answer a different question.

### Approach 2: Build an in-memory robustness foundation and reuse tested phase boundaries

This approach uses the persisted Phase 3A calibration CSV for price, delivery, and temporal-cutoff sensitivity, where its frozen population is exactly the intended base. For horizon sensitivity, it creates an in-memory candidate foundation from the Phase 2A historical artifact and raw item/category inputs by calling the tested Phase 2C and Phase 3A helpers. It then delegates fitting, inference, probability metrics, and calibration diagnostics to the Phase 3B computational primitives.

Advantages:

- native 90-, 180-, and 270-day cohorts remain methodologically valid;
- the common 270-day-observable cohort can isolate horizon definition from population composition;
- no new production dataset is created;
- category-reference and temporal-split methodology remain single-sourced;
- Phase 3B numerical safeguards and metric terminology remain consistent;
- each robustness dimension has an explicit, auditable population boundary.

The cost is a more deliberate orchestration layer and stronger integrity testing. This is the recommended architecture.

### Approach 3: Persist a new expanded Phase 3C modelling foundation

This approach would materialize all horizon labels, alternative features, and diagnostic splits in a new row-level artifact before fitting. It would be easy to inspect but would duplicate data already represented in upstream artifacts, create another synchronization boundary, and increase the risk that temporary alternative splits are mistaken for production assignments.

It is not recommended. Phase 3C needs comparison tables and a report, not a new production population artifact. Row-level working frames should remain in memory.

## Recommended architecture

Implement a focused future module at `src/sme_sim/data/calibration_robustness.py`. Its responsibilities will be orchestration, specification validation, cohort construction, stability summaries, rendering, artifact writing, and integrity checks. It must not own new versions of episode formation, censoring, category references, temporal splitting, logistic estimation, clustered inference, probability metrics, or calibration regression.

The module should define immutable, typed structures such as:

- `RobustnessDesign`: the exact approved specification registry and prohibited-strategy settings;
- `SensitivitySpecification`: one pre-specified comparison with dimension, cohort, outcome, price feature, delivery feature, horizon, and holdout fraction;
- `CohortResult`: isolated train, purged, and holdout frames plus population and integrity diagnostics;
- `SensitivityFitResult`: coefficients, clustered inference, metrics, calibration diagnostics, convergence state, and warnings for one specification;
- `Phase3CRobustnessResult`: the four stability tables, frozen-reference checks, integrity results, documentation metadata, and no-selection markers.

Calculation, validation, serialization, and Markdown rendering should remain separate. No result field may encode model selection, recommendation, promotion, a final behavioural coefficient, or a simulator coefficient.

## Reusable components and ownership

Phase 3C will reuse these existing components:

- Phase 1B `full_followup_90d`, `full_followup_180d`, `full_followup_270d`, and corresponding nullable outcomes. Phase 3C will select these fields; it will not recreate censoring or labels.
- Phase 2C `build_real_category_item_frame`, `build_category_relative_item_features`, `aggregate_episode_relative_prices`, `build_simple_price_candidates`, and `build_delivery_candidates`.
- Phase 3A `build_production_category_features`, `build_calibration_candidates`, `derive_holdout_start`, `assign_temporal_split`, and `validate_temporal_split`.
- Phase 3A.1 `audit_candidate_split` semantics for 10%, 15%, 20%, and 25% timestamp-consistent cutoffs. The Phase 3C implementation may reuse or factor the helper, but must preserve its observable-label purge and returning-event summaries.
- Phase 3B `ModelDefinition`, `fit_model`, `predict_probabilities`, `evaluate_probabilities`, `fit_calibration_in_the_large`, and `fit_calibration_slope`.

The Phase 3B YAML loader remains strict to M0/M1/M2 and must not be weakened. Phase 3C should create an in-memory one-model adapter containing the actual sensitivity feature and outcome names, while retaining Phase 3B's ordinary-MLE, clustering, split, and numerical settings. Coefficient terms must retain their real feature names; sensitivity columns must never be temporarily renamed to masquerade as primary M1 fields.

No Phase 3B generated output will be rewritten. Behaviour-preserving refactoring of shared computation is permitted only if later implementation tests prove the frozen Phase 3B reference outputs and warnings unchanged; the preferred implementation is to call the existing primitives without altering their Phase 3B interfaces.

## Version-controlled Phase 3C configuration

The later implementation should add `configs/robustness_design.yaml`. It will contain only pre-specified analysis metadata, never fitted values. At minimum it will declare:

- anchor specification and M1 role;
- exact price alternatives A0/A1/A2;
- exact delivery alternatives B0/B1/B2;
- exact horizons C0/C1/C2;
- native and common-cohort modes;
- exact temporal fractions 0.10/0.15/0.20/0.25;
- common-cohort restriction to 270-day observability;
- customer cluster variable;
- ordinary-MLE estimator and no-fallback policy;
- no standardization, class rebalancing, random split, threshold tuning, interactions, full-data refit, or automatic selection;
- metric and calibration clipping constants;
- protected input and reference-output paths.

Configuration validation must reject unknown alternatives, altered anchors, extra combinations, duplicate specification IDs, and any prohibited strategy. The config is a whitelist, not a search space.

## Exact one-at-a-time specification registry

The implementation must instantiate only the following families. The anchor result may be computed once and reused in multiple comparison tables.

### Anchor

`M1_A0_B0_C180_T20`:

- price A0: `category_log_relative_price`;
- delivery B0: `signed_delivery_difference_days`;
- outcome C180: `repeat_within_180d`;
- frozen persisted Phase 3A 20% split.

The anchor must reproduce the Phase 3B M1 result before sensitivity results are accepted. Row identities and counts must match exactly. Coefficient term names and output schema must match exactly. Fit, convergence, and warning state must have exact semantic equality. Numerical coefficients, metrics, and calibration values must satisfy `rtol = 1e-9` and `atol = 1e-12`. These tolerances are frozen and must not be loosened automatically after a failure. Any mismatch is a hard stop requiring researcher review.

### Price family

All price specifications use B0, C180, and the frozen persisted 20% split:

- A0: `category_log_relative_price`;
- A1: `log_index_episode_item_price_total`;
- A2: `log_index_episode_total_paid_proxy`.

### Delivery family

All delivery specifications use A0, C180, and the frozen persisted 20% split:

- B0: `signed_delivery_difference_days`;
- B1: `delivery_late_only_days`;
- B2: `delivery_binary_late`.

### Horizon family

All horizon specifications use A0, B0, and a 20% timestamp-consistent chronological design:

- C90: `repeat_within_90d`;
- C180: `repeat_within_180d`;
- C270: `repeat_within_270d`.

Each horizon is evaluated in both `native` and `common_270_observable` cohort modes, defined below.

### Temporal-cutoff family

All temporal specifications use A0, B0, C180, and the Phase 3A 180-day purge:

- T10: holdout fraction 0.10;
- T15: holdout fraction 0.15;
- T20: holdout fraction 0.20;
- T25: holdout fraction 0.25.

T20 is the primary reference. T10, T15, and T25 are diagnostic only.

The registry validator must calculate the difference from the anchor and accept either zero changed dimensions for the anchor or exactly one changed dimension for a sensitivity specification. It must reject a price-plus-delivery change, horizon-plus-cutoff change, or any generated Cartesian product. Specifications must be enumerated explicitly rather than created with nested product loops.

## Frozen 180-day feature-sensitivity population

Price and delivery sensitivity start from `data/processed/olist_calibration_dataset.csv` and consume its persisted `temporal_split` without reassignment. The source anchor must pass the frozen Phase 3B invariants before fitting.

For a substituted feature, complete-case eligibility requires that specification's outcome and its two predictors to be finite. No imputation or fallback to the primary feature is allowed. Any additional missingness is applied within the already frozen train, purged, and holdout labels; it does not cause the holdout boundary to be re-derived. Each table reports source rows, retained rows, exclusions by split and outcome, and retained positives.

Only retained train rows enter fitting. Retained holdout rows enter prediction and evaluation only. Purged rows remain descriptive only.

## Horizon population construction

Horizon analysis cannot use the Phase 3A calibration CSV as its only row source because that artifact is conditioned on 180-day observability. The category-reference universe must be independent of the selected outcome horizon. The required conceptual sequence is:

`historical item stream -> strictly-prior category reference -> production A0 category-relative price -> horizon-specific observability/cohort filtering`

No 90-, 180-, or 270-day observability filter may be applied before the category reference and production A0 feature have been constructed. The in-memory foundation is therefore built as follows:

1. Load `data/processed/olist_historical_feature_foundation.csv` and retain Phase 1B's tested horizon observability and outcome fields unchanged.
2. Load `data/processed/olist_temporal_index.csv` and the raw order-item/product tables only to reproduce category item membership.
3. Call the Phase 2C category-item helper and Phase 3A `build_production_category_features` with the frozen strictly-prior category median, minimum five prior observations, and episode median aggregation.
4. Call Phase 3A `build_calibration_candidates` to attach the frozen primary and declared sensitivity fields.
5. Preserve row identity with `customer_unique_id`, `episode_index`, and `index_timestamp`; assert one-to-one episode keys and unchanged outcome values.

Category history is constructed once from the exact tested Phase 2C/Phase 3A historical item stream and reference logic before any horizon-specific cohort filtering. Each row's reference uses only strictly earlier episode-start timestamps, excluding current, simultaneous, and future observations. The identical pre-filter reference universe supplies A0 for every horizon analysis. Horizon filtering occurs only after the production A0 feature exists; the selected outcome horizon must never change a row's historical category reference.

### Native-horizon cohorts

For horizon H in 90, 180, and 270 days:

1. Select `primary_index_eligible == True`, `full_followup_Hd == True`, and a non-missing tested `repeat_within_Hd` label.
2. Require finite A0 and B0 values, with no imputation.
3. Derive the 20% holdout timestamp after this horizon-specific complete-case cohort exists, using timestamps only and keeping all cutoff-timestamp ties in holdout.
4. Assign train, purged, and holdout using an H-day label-availability purge.
5. Read outcome values for fitting/evaluation only after the population and split are fixed.

This is the realistic analysis available for each horizon, but both population composition and horizon differ. Its report must not attribute all coefficient changes solely to horizon length.

### Common 270-day-observable cohort

The common cohort isolates outcome definition more tightly:

1. Restrict to rows with `primary_index_eligible == True`, `full_followup_270d == True`, non-missing 90/180/270-day labels, and finite A0/B0.
2. Derive one timestamp-consistent 20% holdout boundary from this common cohort using timestamps only.
3. Apply one conservative 270-day label-availability purge.
4. Reuse the exact same train, purged, and holdout row identities for C90, C180, and C270.

The 270-day purge is intentionally common to all three outcomes so their coefficient differences are not confounded by different training rows. The report must show native and common results in separate rows with explicit `cohort_type` values.

The reconstructed native C180 cohort and split must exactly reproduce the Phase 3A primary complete-case row identities and persisted temporal assignments. A mismatch is a hard stop indicating upstream or reuse inconsistency.

## Temporal-cutoff construction

Temporal sensitivity begins with the already complete-case Phase 3A calibration population. For each fraction:

1. Ignore the persisted split only inside a copied diagnostic frame.
2. Derive the cutoff from all complete-case `index_timestamp` values without reading outcomes.
3. Keep every row sharing the cutoff timestamp in holdout.
4. Apply the Phase 3A 180-day label-availability purge.
5. Validate mutually exclusive and exhaustive train/purged/holdout assignments.
6. Fit M1 on train only and evaluate holdout only.

The diagnostic assignments remain in memory and must never overwrite `temporal_split` in the production calibration artifact. The re-derived T20 assignments must match the persisted Phase 3A split exactly. For every fraction, prominently report train returning rows, train returning positives, holdout returning rows, and holdout returning positives alongside overall event support.

No fraction may be selected or rejected automatically based on performance. Sparse-event flags are reported without changing the requested cutoff.

## Model hierarchy and M2 policy

M1 is the sole Phase 3C fitting anchor. Every pre-specified sensitivity changes one M1 dimension only. M0 remains prevalence context from Phase 3B and need not be refitted for every sensitivity. M2 remains a read-only Phase 3B contextual result; no M2 interaction or sensitivity grid is permitted.

There is no automatic model replacement. A result table may include boolean descriptive fields such as `same_sign_as_anchor`, `confidence_interval_includes_zero`, or `fit_succeeded`, but it must not include a rank, score, winner, promoted model, or selected parameter.

## Estimation and clustered inference

Every sensitivity fit uses statsmodels ordinary, unpenalized logistic maximum likelihood on train rows only. Predictors remain in natural, unstandardized units. Primary inference uses customer-clustered robust covariance with `customer_unique_id`.

There is no Firth, Bayesian, penalized, weighted, oversampled, undersampled, SMOTE, random-split, or fallback estimator. An unusable ordinary-MLE fit is recorded as a failed pre-specified sensitivity with diagnostics; it is not replaced. Other pre-specified sensitivities may continue if integrity and methodology remain valid.

Each coefficient result records estimate, clustered standard error, z statistic, p-value, 95% confidence interval, odds ratio, odds-ratio confidence interval, observations, positives, customer clusters, convergence, iterations when available, log-likelihood, AIC, BIC, and warnings.

Raw coefficient magnitudes are directly comparable only when the feature and unit are the same. A binary-late coefficient cannot be numerically compared as though it were a one-day signed-difference coefficient, and absolute-log-price coefficients are not identical in meaning to category-relative-log-price coefficients. The report must compare direction, uncertainty, and interpretation while preserving these scale differences.

## Numerical diagnostics and failure policy

For every fit, capture and surface:

- convergence state and iteration information;
- complete or quasi-separation warnings;
- singular design and rank diagnostics;
- Hessian or covariance-inversion warnings;
- non-finite coefficients;
- non-finite customer-clustered standard errors;
- non-finite predictions;
- prediction values outside `[0, 1]`;
- exact probability-boundary counts;
- one-class metric or calibration failures.

Methodological, leakage, assignment, protected-hash, and frozen-anchor mismatches are hard failures for the run. Model-specific numerical failure produces a clearly marked row with available population metadata, `fit_succeeded = false`, undefined estimates/metrics as appropriate, and all diagnostics. It never triggers estimator substitution or specification search.

## Metrics and terminology

For train and holdout, calculate the Phase 3B probability metrics:

- rows and positives;
- observed positive rate;
- mean predicted probability;
- simple prevalence/calibration difference;
- Brier score;
- log loss;
- ROC-AUC;
- Average Precision (AP).

Scikit-learn is used only for ROC-AUC and `average_precision_score`. The latter must be labelled **Average Precision (AP)** and stored as `average_precision`, never called literal trapezoidal PR-AUC. No threshold optimization or classification metric is introduced.

Log loss uses clipping epsilon `1e-15` only inside the logarithm. Stored predictions remain unchanged. The Phase 3C report and documentation cleanup must state this explicitly.

## Calibration diagnostics

Holdout diagnostics retain the exact corrected Phase 3B distinction:

1. `calibration_difference` is mean predicted probability minus observed positive rate.
2. `calibration_intercept` is calibration-in-the-large from a logistic model with `logit(predicted_probability)` as an offset and its slope fixed at 1.
3. `calibration_slope` comes from a joint logistic model with an estimated intercept and slope on `logit(predicted_probability)`.

Calibration logits use clipping epsilon `1e-12`. Both calibration regressions preserve warnings and fail gracefully for one-class outcomes, separation, singularity, non-convergence, or non-finite estimates. They are diagnostics only and must not modify or recalibrate the original predictions.

## Stability questions and descriptive comparisons

Phase 3C does not reduce robustness to one score. It answers the following questions descriptively.

### Price

- Does the price coefficient retain the anchor sign?
- Are estimates repeatedly close to zero in practical context?
- Do confidence intervals repeatedly include zero and overlap the anchor interval?
- Does direction or interpreted magnitude depend materially on category-relative versus absolute expenditure representation?
- Does temporal discrimination remain weak under the alternatives?

### Delivery

- Does the delivery association remain negative across signed, late-only, and binary-late representations?
- Does representing direction, severity, or occurrence change the conclusion?
- Do confidence intervals include zero or conflict across representations?
- Does later-period discrimination or calibration change materially?

### Outcome horizon

- Do price and delivery directions change across 90, 180, and 270 days?
- Are apparent changes also present on the exact common 270-day-observable cohort?
- Which differences plausibly reflect changed population composition rather than horizon alone?

### Temporal cutoff

- Do price and delivery signs and uncertainty remain similar across 10%, 15%, 20%, and 25% holdouts?
- Does holdout discrimination remain weak across cutoffs?
- Are changes accompanied by shifts in event support, particularly returning-state positives?

Useful descriptive fields include anchor sign agreement, confidence-interval inclusion of zero, interval overlap with the anchor, and absolute coefficient difference where units match. No universal numeric threshold defines stability, and incompatible coefficients are not averaged.

## Structured output schemas

Each of the four generated CSVs contains one row per pre-specified fit and uses explicit long-form metadata. Common columns include:

- `dimension`, `specification_id`, `is_anchor`, `cohort_type`;
- `outcome`, `outcome_horizon_days`, `price_feature`, `delivery_feature`;
- `holdout_fraction`, `holdout_start_timestamp`;
- `train_rows`, `train_positives`, `purged_rows`, `purged_positives`, `holdout_rows`, `holdout_positives`;
- `train_returning_rows`, `train_returning_positives`, `holdout_returning_rows`, `holdout_returning_positives`;
- `price_coefficient`, `price_clustered_se`, `price_ci_lower`, `price_ci_upper`, `price_odds_ratio`;
- `delivery_coefficient`, `delivery_clustered_se`, `delivery_ci_lower`, `delivery_ci_upper`, `delivery_odds_ratio`;
- `holdout_roc_auc`, `holdout_average_precision`, `holdout_brier_score`, `holdout_log_loss`;
- `holdout_positive_rate`, `holdout_mean_predicted_probability`, `calibration_difference`;
- `calibration_intercept`, `calibration_intercept_succeeded`, `calibration_slope`, `calibration_slope_succeeded`;
- `fit_succeeded`, `converged`, `warning_count`, `warnings`;
- `same_price_sign_as_anchor`, `same_delivery_sign_as_anchor`, and zero/interval-overlap descriptors where meaningful.

`is_anchor` is the only field used to identify the frozen Phase 3B reference. Output schemas, result objects, reports, and configuration must not introduce fields or concepts named `selected_*`, `winner`, `rank`, `score`, or `recommended_model`.

The price table contains A0/A1/A2; the delivery table B0/B1/B2; the horizon table contains native and common rows for C90/C180/C270; and the temporal table contains T10/T15/T20/T25. Column definitions and sign conventions must be documented in the report and `docs/data_dictionary.md` under generated analytical outputs, not as fields in the calibration dataset.

Important sign conventions are:

- positive `category_log_relative_price` means an episode price above its strictly-prior category median on the log scale;
- negative `signed_delivery_difference_days` means early, zero means on time, and positive means late;
- positive `calibration_difference` means mean prediction exceeds observed prevalence;
- the offset calibration intercept is calibration-in-the-large with slope fixed at 1;
- `calibration_slope` is the joint diagnostic slope and does not recalibrate predictions.

## Generated artifact design

The later real run will write only Git-ignored analytical outputs:

- `outputs/calibration/phase3c_price_robustness.csv`;
- `outputs/calibration/phase3c_delivery_robustness.csv`;
- `outputs/calibration/phase3c_horizon_robustness.csv`;
- `outputs/calibration/phase3c_temporal_robustness.csv`;
- `outputs/reports/olist_phase3c_robustness_analysis.md`.

Four focused tables are preferred to one heterogeneous file because each dimension has different population semantics, especially native/common horizon cohorts and diagnostic temporal cutoffs. Shared column names still allow concatenation for exploratory reading. No serialized model, row-level alternative-split artifact, final simulator parameter file, or full-data coefficient artifact is created.

The Markdown report will contain:

1. purpose and evidence boundary;
2. preserved Phase 3B anchor findings;
3. exact one-at-a-time specification registry;
4. protected-input integrity;
5. price stability;
6. delivery stability;
7. native-horizon results;
8. common 270-day-observable cohort results;
9. temporal-cutoff stability;
10. event and returning-state support;
11. numerical warnings and failed fits;
12. discrimination and Average Precision (AP);
13. calibration difference, calibration-in-the-large, and calibration slope;
14. sign, magnitude, uncertainty, temporal, and population stability;
15. methodological limitations and conflicting evidence;
16. decisions deferred for researcher review.

It must state clearly that no alternative is ranked or selected, no prediction is recalibrated, no final simulator coefficient is created, no full-data refit is performed, and Olist evidence does not establish Malaysian behavioural parameters.

## Integrity policy

The real runner will hash protected inputs before reading and after every Phase 3C output is written. At minimum protect:

- `data/processed/olist_calibration_dataset.csv`;
- `configs/calibration_design.yaml`;
- `configs/calibration_model.yaml`;
- `data/processed/olist_historical_feature_foundation.csv`;
- `data/processed/olist_temporal_index.csv`;
- the raw order-item and product inputs used for category reconstruction;
- all three Phase 3B calibration CSV outputs;
- `outputs/reports/olist_phase3b_logistic_calibration.md`.

All output paths must be resolved and checked against protected paths before analysis. Any protected hash change is a hard failure. Phase 3C must not mutate persisted Phase 3A `temporal_split`, Phase 3B results, earlier reports, or upstream generated data.

The Phase 3B anchor check is an additional integrity boundary: population counts, coefficient terms and estimates, holdout metrics, calibration diagnostics, and warning state must match the protected Phase 3B evidence within specified floating-point tolerance.

## Testing strategy

The later implementation must follow test-driven development with deterministic synthetic fixtures and no real Olist data in automated tests. Tests will cover at least:

- exact config loading and rejection of unknown or prohibited choices;
- frozen M1 anchor and Phase 3B reference reproduction;
- registry enforcement of zero-or-one changed dimensions;
- rejection of combinatorial price/delivery/horizon/cutoff search;
- A1/A2 price substitution with B0/C180/T20 fixed;
- B1/B2 delivery substitution with A0/C180/T20 fixed;
- specification-specific complete-case filtering without imputation;
- unchanged frozen split for price/delivery sensitivity;
- native 90/180/270 observability selection from tested fields;
- native horizon-specific cutoff and H-day purge;
- common 270-day-observable cohort construction;
- identical common-cohort row identities across outcomes;
- native C180 reproduction of the Phase 3A population and split;
- timestamp-tie consistency and outcome-independent cutoff derivation;
- diagnostic 10/15/20/25% cutoffs and 180-day purge preservation;
- exact T20 match to the production `temporal_split`;
- no production `temporal_split` mutation;
- train-only fitting, holdout-only evaluation, and purged descriptive-only use;
- ordinary MLE and customer-clustered robust inference;
- surfaced separation, singularity, non-convergence, Hessian, covariance, and non-finite warnings;
- explicit failed-fit rows with no fallback estimator;
- ROC-AUC and Average Precision (AP) terminology;
- log-loss epsilon `1e-15` and calibration-logit epsilon `1e-12`;
- distinction among calibration difference, offset calibration intercept, and joint calibration slope;
- no recalibration of predictions;
- exact four-CSV schemas and Markdown rendering;
- protected input and Phase 3B result hash checks;
- no fields or concepts named `selected_*`, `winner`, `rank`, `score`, or `recommended_model`;
- no full-data refit, simulator coefficient selection, interaction search, class balancing, or threshold tuning;
- preservation of the complete existing test suite.

Tests must also inspect source/config structure sufficiently to prove there is no nested product loop or dynamically expanded specification grid.

## Documentation changes for the later implementation

After implementation and real-data verification:

- `README.md` will record Phase 3C status, the one-at-a-time design, continued M1 primacy, absence of a final simulator parameter decision, and the run command.
- `docs/assumptions.md` will record native versus common-cohort horizon semantics, alternative-cutoff diagnostic status, no estimator fallback, and the continued Olist proxy boundary.
- `docs/data_dictionary.md` will document the four generated comparison-table schemas, sign conventions, and calibration diagnostic meanings without presenting sensitivity fields as new production calibration columns.
- Phase 3B's deferred minor documentation item will be closed by documenting log-loss clipping epsilon `1e-15`, calibration-logit clipping epsilon `1e-12`, generated-output column names, and the sign conventions listed above.

This documentation cleanup must not rerun, alter, or reinterpret Phase 3B numerical results.

## Explicitly deferred decisions

Phase 3C does not decide among:

- an empirically calibrated proxy simulator parameter;
- an empirically anchored but uncertainty-bounded parameter;
- a scenario-controlled parameter because calibration is unstable;
- exclusion of an effect because no defensible empirical basis exists.

It also defers:

- final full-data refitting on 51,881 complete cases / 1,016 positives;
- final simulator coefficients or probability equations;
- feature or model promotion;
- history-state interactions or stratified coefficient estimation;
- nonlinear, penalized, weighted, or resampled models;
- model-selection rules, thresholds, and recalibration;
- causal interpretation, Malaysian parameter claims, and Phase 4 simulation work.

These are researcher decisions after Phase 3C evidence is reviewed.

## Acceptance criteria

Phase 3C implementation will be acceptable only when:

1. The frozen Phase 3B M1 reference is reproduced before sensitivity evidence is accepted: row identities/counts and term/schema/state match exactly, while numerical values satisfy the frozen `rtol = 1e-9` and `atol = 1e-12` tolerances without automatic relaxation.
2. The exact one-at-a-time registry is enforced and no combinatorial search exists.
3. Price sensitivity changes only price; delivery sensitivity changes only delivery; horizon sensitivity changes only outcome/cohort; temporal sensitivity changes only cutoff.
4. Native horizon cohorts use the tested horizon-specific observability fields and H-day purges.
5. Common-cohort results use identical 270-day-observable train/purged/holdout rows for all three outcomes.
6. Price/delivery analyses preserve the production Phase 3A split, and T20 re-derivation matches it exactly.
7. Only train rows enter ordinary MLE fitting; only holdout rows enter later-period evaluation; purged rows remain descriptive.
8. Customer-clustered inference and all numerical warnings/failures are surfaced without fallback estimation.
9. Average Precision (AP), calibration difference, calibration-in-the-large, and calibration slope retain their approved meanings and clipping constants.
10. The four comparison artifacts and report have the approved schemas and contain no winner or final coefficient selection.
11. Protected upstream and Phase 3B evidence remains hash-identical.
12. All deterministic synthetic tests and the complete regression suite pass.
13. No full-data refit, simulator coefficient selection, production split mutation, class balancing, automatic model replacement, or later-phase functionality is implemented.

## Methodological questions requiring researcher review

No question blocks this design. The design resolves the main horizon ambiguity by reporting both a realistic native-horizon analysis and a conservative common-270-day-cohort analysis rather than treating either as uniquely definitive.

The substantive post-Phase 3C question remains deliberately unresolved: whether the accumulated evidence supports a proxy-calibrated parameter, an uncertainty-bounded anchor, a scenario-controlled parameter, or exclusion of the behavioural effect. Phase 3C will supply evidence for that decision but will not make it automatically.
