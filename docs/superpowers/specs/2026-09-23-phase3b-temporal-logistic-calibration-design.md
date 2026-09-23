# Phase 3B Temporal Logistic Calibration and Holdout Evaluation Design

## Status and scope

This specification defines Phase 3B of the SME microsimulation research project. Phase 3B fits the first pre-specified behavioural proxy calibration models on the frozen Phase 3A chronological training population and evaluates their predicted probabilities on the untouched chronological holdout population.

Phase 3B does not rebuild the calibration dataset, alter the temporal split, rebalance classes, tune thresholds, select new predictors, refit on all available data, or implement Phase 3C. Its purpose is interpretable associative calibration and later-period evaluation, not classifier optimization.

## Evidence boundary

The Brazilian Olist dataset is proxy calibration data for methodological demonstration. Estimated price and delivery coefficients are associative proxy parameters. They are not causal effects, Malaysian behavioural parameters, universal price elasticities, universal delivery sensitivities, or evidence of Malaysian predictive validity.

## Frozen inputs and integrity boundary

Phase 3B reads:

- `data/processed/olist_calibration_dataset.csv`
- `configs/calibration_design.yaml`
- a new version-controlled model specification, `configs/calibration_model.yaml`

The Phase 3A calibration dataset and Phase 3A calibration-design configuration are read-only. The real-data runner computes SHA-256 hashes for both protected Phase 3A files before loading them and again after all Phase 3B outputs have been written. A mismatch is a hard failure and must be reported explicitly.

Phase 3B must not call Phase 3A dataset-construction or temporal-split-assignment functions. It consumes the persisted `temporal_split` values exactly as supplied.

Before fitting, the runner enforces these real-data invariants:

| Population | Rows | Positive outcomes |
|---|---:|---:|
| Train | 13,735 | 271 |
| Holdout | 10,377 | 192 |
| M2 train returning state | 171 | 9 |

Any mismatch stops the run before model fitting or final output generation.

## Population access rules

Population access is enforced through explicit, separate frames:

- `train`: the only rows permitted to enter any M0, M1, or M2 fitting function.
- `holdout`: permitted only in prediction and evaluation functions after a train-fitted model exists.
- `purged`: descriptive counts only. Purged rows do not enter fitting, model comparison metrics, calibration diagnostics, or primary evaluation.

The fitting interface accepts a train frame rather than the full dataset and validates that every supplied row has `temporal_split == "train"`. The evaluation interface similarly validates its requested split. This makes accidental holdout or purged fitting a rejected input rather than a convention.

Holdout outcomes do not influence coefficients, feature selection, model specification, transformations, thresholds, or estimator choice.

## Pre-specified model hierarchy

The outcome is `repeat_within_180d`. The models are fixed as follows:

| Model | Role | Predictors |
|---|---|---|
| M0 | Intercept-only baseline | none |
| M1 | Pre-specified primary behavioural model | `category_log_relative_price`, `signed_delivery_difference_days` |
| M2 | Extended/sensitivity model | M1 predictors plus `history_state_returning` |

M1 remains the primary model regardless of relative holdout performance or information criteria. M2 remains extended/sensitivity only. No model-selection logic may automatically replace M1, promote M2, or mutate the specification.

No interactions, polynomials, splines, recency variables, frequency variables, monetary totals, fixed effects, or other predictors are added. Predictors remain on their natural, unstandardized scales.

## Estimation and inference ownership

`statsmodels` owns all model estimation and coefficient inference.

Each model uses ordinary, unpenalized, maximum-likelihood binary logistic regression. There is no L1, L2, elastic-net, Firth, Bayesian, class-weighted, oversampled, or undersampled estimation.

The fitted ordinary MLE coefficients are retained. Primary inference for M1 and M2 uses customer-clustered robust covariance with `customer_unique_id` as the clustering variable. The implementation must not fit a different coefficient vector merely to obtain clustered inference. M0 is reported as the prevalence baseline; clustered inference may be reported consistently where supported.

For each coefficient, the structured result contains:

- coefficient estimate;
- customer-clustered robust standard error;
- z statistic;
- p-value;
- 95% confidence interval;
- odds ratio;
- odds-ratio 95% confidence interval.

Model metadata include observations, positive outcomes, customer clusters, log-likelihood, AIC, BIC, convergence state, and available iteration information.

## Numerical diagnostics and warning policy

Warnings are evidence, not noise. The fitting boundary captures and preserves relevant warnings from estimation and robust covariance calculation. The result and report surface:

- non-convergence;
- complete- or quasi-separation warnings;
- Hessian or covariance-inversion warnings;
- singular-matrix failures;
- non-finite coefficients;
- non-finite clustered standard errors;
- non-finite predictions;
- probabilities outside `[0, 1]`;
- counts of probabilities equal to or beyond 0 and 1.

Warnings must not be silently suppressed. Standard MLE failures do not trigger an automatic estimator substitution. The report explains the failure or instability and retains whatever valid diagnostics are available.

M2 always receives a sparse-support warning because the frozen training population has only 171 returning rows and nine returning positive outcomes. Its history-state coefficient is not promoted to a primary simulation parameter in Phase 3B.

## Prediction boundary

Each train-fitted model generates probabilities for train and holdout only. Predictions are continuous probabilities; Phase 3B does not create threshold-based classifications, optimize thresholds, or use 0.5 accuracy as a primary metric.

The prediction helper validates finite probabilities in `[0, 1]` and records minima, maxima, and exact boundary counts. It does not clip probabilities except inside the log-loss calculation.

## Evaluation metrics

Metrics are calculated separately for train and holdout:

- sample size and positive count;
- observed positive rate;
- mean predicted probability;
- simple prevalence/calibration difference, defined as mean predicted probability minus observed positive rate;
- Brier score;
- log loss;
- ROC-AUC;
- Average Precision (AP), used as the primary precision-recall ranking metric for the imbalanced outcome.

NumPy owns Brier score and log loss. Log loss uses a documented epsilon solely to avoid evaluating `log(0)`; stored model probabilities remain unchanged.

`scikit-learn` is used only for `roc_auc_score` and `average_precision_score`. The numerical result from `average_precision_score` is labelled **Average Precision (AP)**, not literal trapezoidal PR-AUC. No additional precision-recall curve integration is performed. Scikit-learn is not used for fitting, preprocessing, splitting, calibration, class balancing, threshold selection, or model selection. Metrics that are undefined because a split contains only one outcome class are returned as undefined with an explicit diagnostic rather than forced to a number.

M0 supplies the prevalence-only context. Model comparison is descriptive and includes train log-likelihood, AIC, BIC, and holdout probability metrics. It never declares or applies an automatic winner.

## Calibration diagnostics

For M1 and M2 holdout predictions, Phase 3B creates an in-memory calibration table using up to ten quantile-based probability groups. Ties may reduce the actual number of groups. The result records requested groups, actual groups, tie collapse, and for each produced group:

- row count;
- minimum and maximum predicted probability;
- mean predicted probability;
- observed positive count;
- observed positive rate.

Phase 3B distinguishes three calibration quantities:

1. The simple prevalence/calibration difference is `mean predicted probability - observed positive rate`. This is a direct descriptive difference, not a regression intercept.
2. Calibration-in-the-large is estimated with a logistic model in which `logit(predicted probability)` is an offset whose coefficient is fixed at 1. The fitted intercept is reported as the calibration intercept.
3. The calibration slope is estimated jointly with an intercept from the descriptive calibration model:

`logit(observed outcome) ~ intercept + slope * logit(train-fitted predicted probability)`

The offset calibration intercept and joint-model intercept/slope are reported separately. All are diagnostic only. They do not alter, rescale, replace, or recalibrate predictions. Probability clipping for each diagnostic logit is documented. Sparse outcomes, separation, non-convergence, singularity, or non-finite estimates produce explicit graceful-failure results and surfaced numerical warnings rather than an alternative method.

No isotonic, Platt, or other recalibration is performed.

## Coefficient interpretation

M1 is the source of primary scenario-oriented associative interpretations.

For relative price adjustment `a`, the reported odds multiplier is:

`exp(beta_price * log(1 + a))`

for `a` equal to -10%, -5%, +5%, and +10%.

For delivery difference `d`, the reported odds multiplier is:

`exp(beta_delivery * d)`

for -5, +1, +5, and +10 days relative to the estimate.

These values describe fitted odds relationships, not causal price elasticity or treatment effects.

## Architecture and interfaces

The main implementation is a focused module, expected at `src/sme_sim/data/logistic_calibration.py`, with clear boundaries:

1. Configuration types load and validate the exact M0/M1/M2 specifications and prohibited strategy settings.
2. Population validation loads the frozen dataset, checks required columns and invariants, and returns isolated train, purged, and holdout frames.
3. Design-matrix construction creates an explicit intercept and only the configured predictors.
4. Estimation fits ordinary MLE models on train and derives customer-clustered robust inference using train customer IDs.
5. Prediction applies already-fitted results to train or holdout matrices with exact schema checks.
6. Evaluation calculates probability metrics and numerical diagnostics.
7. Calibration diagnostics build holdout bin tables and diagnostic intercept/slope results.
8. Interpretation helpers convert M1 coefficients into the pre-specified odds multipliers.
9. Rendering and artifact writers serialize structured results without refitting models.
10. The real-data runner performs hash verification around the complete read/evaluate/write workflow.

A structured result object contains population validation, fitted-model summaries, coefficients, predictions metadata, split metrics, calibration tables, calibration intercept/slope diagnostics, scenario interpretations, numerical warnings, and protected-input integrity results. Raw fitted objects may remain internal and are not a production simulator artifact.

## Configuration design

`configs/calibration_model.yaml` is version-controlled and contains only the frozen modelling specification:

- primary model M1;
- exact feature lists for M0, M1, and M2;
- outcome and split names;
- customer cluster variable;
- ordinary MLE estimator;
- no standardization;
- no class rebalancing;
- no random split;
- no threshold tuning;
- no interactions;
- no full-data refit.

Estimated coefficients and performance results are never written into configuration.

## Generated artifacts

The real run writes Git-ignored outputs:

- `outputs/calibration/phase3b_coefficients.csv`
- `outputs/calibration/phase3b_metrics.csv`
- `outputs/calibration/phase3b_holdout_calibration.csv`
- `outputs/reports/olist_phase3b_logistic_calibration.md`

The coefficient artifact contains model, term, estimate, clustered inference, confidence intervals, and odds-ratio transformations. The metrics artifact contains model/split population and probability metrics. The holdout-calibration artifact contains M1/M2 probability-group diagnostics. No serialized final simulator model or final full-data coefficient set is produced.

Writers use resolved-path safeguards so generated outputs cannot alias either protected Phase 3A input.

The human-readable report must state verbatim:

- "The models are estimated on the frozen temporally earlier training population and evaluated on the untouched later holdout population."
- "No class rebalancing or random splitting is used."
- "The price and delivery coefficients are associative proxy calibration parameters and are not causal effects."
- "The Brazilian Olist dataset does not establish Malaysian behavioural coefficients."
- "The history-state coefficient is interpreted cautiously because the training population contains only nine returning-state positive outcomes."
- "No final full-data simulator coefficient refit is performed in Phase 3B."

## Dependency policy

Phase 3B adds:

- `statsmodels` for logistic MLE and customer-clustered inference;
- `scikit-learn` only for ROC-AUC and average precision.

Declarations remain consistent between `pyproject.toml` and `requirements.txt`. No other modelling dependency is introduced.

## Test strategy

Implementation follows test-driven development with deterministic synthetic data. Tests cover:

- strict split filtering and rejection of non-train fitting rows;
- purged exclusion and holdout prediction-only behavior;
- exact M0/M1/M2 design matrices and configuration agreement;
- well-behaved ordinary MLE fitting and customer-clustered inference;
- odds ratios and scenario multipliers;
- Brier, clipped log loss, ROC-AUC, and average precision;
- tied calibration groups and actual-bin reporting;
- calibration intercept/slope success or explicit graceful failure;
- finite bounded predictions and numerical diagnostics;
- surfaced convergence, separation, Hessian, and non-finite warnings;
- mandatory M2 sparse-support warning;
- absence of class balancing, random split, holdout fitting, automatic model replacement, and full-data refit;
- protected Phase 3A file hashes before and after an isolated runner test;
- CSV and Markdown artifact generation;
- preservation of all existing tests.

Automated tests do not use real Olist data. The real-data run occurs only after the complete synthetic and regression suite passes.

## Documentation updates

After implementation and verification:

- README records Phase 3B status, M1 primacy, M2 sensitivity status, frozen chronological evaluation, proxy interpretation, and absence of a full-data refit.
- `docs/assumptions.md` records ordinary MLE, no rebalancing, customer-clustered inference, model hierarchy, and the nine-event history-state caveat.
- `docs/data_dictionary.md` changes only if Phase 3B persists a new field that requires definition; metric and coefficient output columns are documented in the Phase 3B report rather than presented as calibration-dataset fields.

## Explicitly deferred decisions

Phase 3B does not implement:

- final full-data refitting;
- final simulator coefficients;
- Phase 3C functionality;
- interaction or nonlinear specifications;
- alternative price, delivery, outcome-horizon, or episode definitions;
- class weighting or resampling;
- random cross-validation;
- hyperparameter or threshold tuning;
- recalibration;
- CustomerAgent probability equations;
- scenario experiments;
- application or Streamlit work.

## Acceptance criteria

Phase 3B is complete only when:

1. Frozen population invariants pass before fitting.
2. Only train rows enter M0/M1/M2 fitting.
3. Holdout rows enter prediction and evaluation only.
4. Purged rows remain descriptive only.
5. M1 remains primary and M2 remains extended/sensitivity only.
6. Ordinary MLE coefficients and customer-clustered robust inference are reported without estimator substitution.
7. All numerical warnings and failures are surfaced.
8. Probability metrics and calibration diagnostics are generated without threshold tuning or recalibration.
9. Protected Phase 3A artifacts retain identical before/after SHA-256 hashes.
10. All generated artifacts and mandatory report statements are present.
11. The full pytest suite passes.
12. No final full-data refit or Phase 3C functionality exists.
