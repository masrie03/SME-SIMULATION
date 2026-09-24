# Phase 3D Behavioural Parameter Evidence Classification and Uncertainty Policy Design

## Status and scope

This specification defines the methodological bridge between the completed proxy calibration and robustness phases and any later simulator parameter mapping. Phase 3D classifies what the frozen Phase 1B–3C evidence permits the project to do with four quantities:

1. baseline repeat-purchase propensity;
2. price sensitivity;
3. delivery sensitivity; and
4. history-state behavioural sensitivity.

Phase 3D is a researcher-authored evidence decision, not another estimator, predictive comparison, or automatic decision engine. It will not fit a model, perform a full-data refit, store fitted numerical coefficients, create a CustomerAgent equation, implement simulation, or begin a later phase.

The future implementation may validate and render an approved policy. It must never infer an evidence status from a coefficient, confidence interval, p-value, ROC-AUC, Average Precision, calibration diagnostic, or composite score.

## Repository instruction layer

The repository-root `AGENTS.md` applies to the whole repository; no more-specific instruction file governs this work. Phase 3D must therefore:

- preserve Phase 1B–3C methodology and generated evidence as read-only;
- describe Olist quantities only as associative proxy-calibration evidence;
- maintain the distinction between the Malaysian SME target context and the Brazilian empirical demonstration population;
- expose weak, conflicting, sparse, and unstable findings rather than repairing their signs or searching for alternatives;
- keep research decisions in version-controlled configuration and documentation rather than code branches;
- protect the pre-existing user modification to `AGENTS.md`;
- avoid model fitting, full-data refitting, simulator equations, coefficient sampling, scenario experiments, and later-phase implementation; and
- stop if implementation would require changing an earlier frozen result or methodology.

`AGENTS.md` must not be edited for Phase 3D methodology.

## Evidence sources and boundary

Phase 3D treats the following as frozen evidence:

- `outputs/reports/olist_phase3b_logistic_calibration.md` and the Phase 3B coefficient, metric, and calibration CSVs;
- `docs/superpowers/specs/2026-09-23-phase3c-robustness-coefficient-stability-design.md`;
- the four `outputs/calibration/phase3c_*_robustness.csv` comparison tables;
- `outputs/reports/olist_phase3c_robustness_analysis.md`;
- the protected Phase 3A calibration population and split, indirectly through the verified Phase 3B/3C evidence; and
- `../Concept/Improved_Research_Proposal_TP143355_v2.docx`, especially its evidence boundary, proxy-calibration, parameter-mapping, uncertainty, scenario-control, and simulation-interpretation sections.

The Phase 3C execution established that 306 tests passed, the Phase 3B anchor reproduced, native C180 reproduced Phase 3A, T20 reproduced the production split, all protected hashes remained unchanged, and all 16 pre-specified fits completed without real-data numerical or convergence warnings.

The Brazilian Olist data do not establish Malaysian baseline retention, Malaysian price sensitivity, Malaysian delivery sensitivity, causal effects, or predictive Malaysian validity. Even a stable Olist estimate remains an associative proxy parameter whose transfer requires separate justification.

The improved proposal already defines the artefact as exploratory decision support rather than forecasting, separates Malaysian context evidence from Brazilian calibration evidence, and requires uncertainty and assumptions to be explicit. Phase 3D refines that proposal in light of the observed evidence. It does not silently rewrite the earlier research history.

## Frozen empirical evidence summary

### Baseline propensity

The Phase 3B M0 training prevalence was approximately 1.9731%, while holdout prevalence was approximately 1.8502%. This shift is modest relative to the instability in covariate ranking. The baseline is well supported as a descriptive Olist proxy rate, but its direct use in a future repeated-opportunity simulator depends on matching the simulator's opportunity definition and time scale to the 180-day calibration outcome.

### Price

The A0, A1, and A2 price estimates were all positive:

- A0 category-relative log price: 0.043658, 95% CI [-0.087404, 0.174720];
- A1 log item-price total: 0.074494, 95% CI [-0.047944, 0.196932]; and
- A2 log total-paid proxy: 0.088841, 95% CI [-0.052105, 0.229787].

All intervals include zero. T10/T15/T20/T25 preserved the positive point-estimate direction, but later-period discrimination remained approximately chance. Alternative outcome horizons did not provide stable corrective evidence. The estimates do not support manually reversing the sign or presenting an empirically estimated negative price penalty.

### Delivery

The three delivery estimates were negative:

- B0 signed delivery difference: -0.007687 per day, 95% CI [-0.020373, 0.004999];
- B1 late-only days: -0.021307, 95% CI [-0.081648, 0.039034]; and
- B2 binary late: -0.181739, 95% CI [-0.850453, 0.486975].

T10/T15/T20/T25 also retained negative delivery point estimates. Every interval includes zero, and calibration slopes vary materially across representations. Directional consistency is therefore stronger than inferential precision, while magnitude comparisons across B0/B1/B2 are invalid because the units differ.

### History state

The Phase 3B M2 returning-state estimate was approximately 1.033 (OR approximately 2.81), but it was supported by only 171 returning training rows and nine returning positive outcomes. The binary `first_purchase`/`returning` state remains a valid structural representation. The sparse M2 coefficient is not a defensible primary simulator parameter.

### Horizon and temporal evidence

Native and common-cohort horizon results changed materially. The common 270-day-observable cohort contained only one to three training positives, so it primarily demonstrates event-support uncertainty rather than a stable horizon effect. Across chronological cutoffs, price remained positive and delivery remained negative, while all corresponding confidence intervals included zero. ROC-AUC remained approximately 0.49–0.51 and Average Precision remained near prevalence.

## Evidence-status taxonomy

Exactly four statuses are permitted.

### `PROXY_CALIBRATED`

The Olist evidence is sufficiently stable and conceptually aligned for a later approved full-data proxy estimate to serve as the main simulation anchor. This status does not imply causality, Malaysian validity, or freedom from uncertainty.

### `UNCERTAINTY_BOUNDED_PROXY`

The evidence supports an interpretable proxy direction or central anchor, but sampling, specification, temporal, or transfer uncertainty is too substantial for one fixed coefficient. A later simulator may use a central proxy estimate with explicit ranges, sweeps, or sampling only after the uncertainty design is separately approved.

### `SCENARIO_CONTROLLED`

The conceptual variable remains relevant, but Olist does not provide a defensible behavioural coefficient. A later simulator may expose the behavioural sensitivity as an explicit assumption. It must not label that assumed value as Olist-calibrated.

### `EXCLUDED_BEHAVIOURAL_EFFECT`

The evidence and current conceptual basis do not justify allowing the quantity to alter purchase probability. A related variable may remain descriptive, operational, or structural.

No aliases or graded variants are allowed. In particular, there is no `assumed_calibrated`, `partially_validated`, or confidence-percentage status.

## Evidence dimensions

Every policy entry must contain a narrative assessment of:

- conceptual alignment;
- directional consistency;
- representation robustness;
- temporal robustness;
- horizon robustness;
- uncertainty and interval interpretation;
- temporal predictive stability;
- positive-event support;
- transferability limitation;
- full-data refit eligibility; and
- intended simulator role.

These fields are evidence statements, not ordinal categories that can be summed. No field may contain a numeric evidence score, rank, winner marker, or automatic threshold outcome.

## Approaches considered

### Approach 1: Markdown-only methodological decision record

A committed narrative document could record each decision and its reasoning. This is maximally flexible and easy to review, but later simulator work could not reliably validate allowed statuses, refit eligibility, structural-only state, or uncertainty semantics. Narrative drift would be difficult to detect.

### Approach 2: Python-coded policy objects

Enums and dataclasses could encode the decisions directly in source code. This would provide strong typing, but it would mix researcher-owned methodological choices with executable implementation. It would also create pressure to derive classifications from metrics or to import a simulation package merely to read research policy.

### Approach 3: Declarative YAML policy with strict validation and report rendering

A version-controlled YAML artifact records the researcher-approved status, evidence narratives, uncertainty method, refit eligibility, and simulator role. A focused validator checks vocabulary, schema, scale restrictions, forbidden numeric coefficient fields, and cross-field consistency. A renderer combines the approved policy with read-only Phase 3B/3C evidence to produce a human-readable report.

This is the recommended architecture because it separates human methodological judgment from code while remaining machine-readable and reproducible. The validator confirms that a decision is expressed consistently; it does not decide what the status should be.

## Recommended architecture

The future implementation should add:

- version-controlled `configs/behavioural_parameter_policy.yaml`;
- a focused validation/reporting module, preferably `src/sme_sim/data/behavioural_parameter_policy.py`;
- deterministic synthetic tests in `tests/test_behavioural_parameter_policy.py`; and
- Git-ignored `outputs/reports/olist_phase3d_parameter_evidence.md`.

The module should have four separated responsibilities:

1. load and strictly validate the researcher-authored YAML;
2. read and hash-check the frozen Phase 3B/3C evidence without mutating it;
3. construct the evidence matrix from approved policy text and read-only evidence summaries; and
4. render the report.

It must not contain a classifier, model fitter, coefficient sampler, utility equation, scenario runner, or simulator import.

## Baseline propensity policy

### Approaches assessed

1. **Joint-model intercept from a future full-data M1 refit.** This preserves a familiar logistic parameter but conditions the intercept on zero-valued covariates and entangles it with uncertain price and delivery slopes.
2. **Separately calibrated empirical baseline probability.** This uses the Olist repeat-purchase prevalence as the baseline anchor, then requires later scenario effects to be expressed relative to an explicit reference state.
3. **Fully scenario-controlled baseline.** This is transparent but discards the most stable empirical quantity available from Olist.

### Recommended policy

The baseline receives candidate status `PROXY_CALIBRATED`, using approach 2. A later approved phase may estimate an Olist proxy baseline probability on the full eligible complete-case 180-day population and transform it to the utility scale if required. It must not blindly copy the M1 intercept.

The primary baseline is population-wide. History state does not define separate primary calibrated baseline probabilities because its behavioural coefficient has insufficient event support. Retaining `history_state` structurally does not authorize state-specific baseline calibration.

The baseline must also be marked `NOT_YET_SIMULATOR_READY`. The mapping between the 180-day Olist outcome and the future simulator opportunity/time-step semantics is unresolved. Phase 3D must not convert the 180-day probability into a weekly, daily, or per-opportunity probability by division, annualisation, hazard conversion, or another transformation.

This recommendation is conditional on a later parameter-mapping specification defining:

- the simulator opportunity and time unit;
- the reference price and delivery state;
- how scenario effects are centred so the baseline remains interpretable; and
- how the single population-wide baseline is preserved when later effects are introduced.

If those semantics do not match the 180-day outcome, the baseline must be reclassified before use rather than silently rescaled. The resulting value remains an Olist proxy baseline, never a Malaysian retention probability. Any time-step or opportunity mapping belongs to a later formal behavioural/simulation design.

Full-data baseline re-estimation is eligible after those conditions are approved. Phase 3D does not perform it.

## Price policy

Price receives candidate status `SCENARIO_CONTROLLED`.

The conceptual price input remains useful: a later scenario may apply transparent relative/effective-price adjustments such as -10%, -5%, 0%, +5%, and +10%. That input change is separate from the behavioural sensitivity translating log-price change into purchase utility.

Olist currently does not supply a defensible negative price-sensitivity estimate. The observed positive coefficients are weak and uncertain, but their sign must not be manually reversed. Phase 3D therefore prohibits a full-data refit whose purpose is to manufacture a final empirical price coefficient.

A later simulator design may expose:

- a zero-effect reference case;
- explicit low/base/high sensitivity assumptions;
- a separately justified literature- or expert-informed range; or
- direct configuration of the sensitivity parameter.

No numerical sensitivity value or sign constraint is selected in Phase 3D. Any future negative-price-sensitivity assumption must be labelled as an assumption, not an Olist estimate. The category-relative price construct may remain the primary scenario input without implying an empirically calibrated behavioural response.

Any later numerical price-sensitivity band must come from separately justified external evidence and/or a researcher-declared assumption. It must not be created by reversing the Olist point estimate, extracting a negative subrange from an Olist confidence interval, or manufacturing low/base/high values from the existing proxy estimates. The approved -10%, -5%, 0%, +5%, and +10% price-input changes remain input scenarios only; they do not supply the behavioural response coefficient.

## Delivery policy

Delivery receives candidate status `UNCERTAINTY_BOUNDED_PROXY`.

The retained parameterization is `signed_delivery_difference_days` because it:

- measures performance relative to the promised date;
- preserves early/on-time/late direction;
- expresses severity in interpretable days;
- supports direct service-condition scenarios; and
- is the frozen M1 parameterization with same-scale temporal-cutoff evidence.

A later approved full-data refit may supply the central Olist proxy estimate for this signed-day coefficient. That central estimate must not be treated as a fixed truth. Uncertainty must combine clustered sampling uncertainty with same-parameterization temporal robustness evidence and an explicitly declared researcher range.

Zero effect and positive coefficient values must remain representable in the empirical uncertainty evidence because the clustered confidence interval crosses zero. Phase 3D does not truncate the range to negative values. The future representation is a scenario/sweep range, not a probability distribution, unless a distribution is independently justified later. Phase 3D does not implement coefficient sampling.

A future theory-, literature-, or expert-informed directional sensitivity scenario may be introduced only as explicitly labelled external-assumption evidence. It must remain separate from the empirical Olist uncertainty representation and must never retroactively truncate, rewrite, or relabel the empirical confidence interval.

B1 late-only and B2 binary-late results remain representation-sensitivity evidence. Their raw coefficients must not be pooled with B0 because they use different units.

## History-state policy

The policy must represent two separate concepts:

- `history_state` as a structural agent/state variable; and
- `history_state_behavioural_effect` as a coefficient that changes purchase utility.

The structural state remains enabled with values `first_purchase` and `returning`. It may support descriptive outputs, state transitions, eligibility logic, or later stratification where separately approved.

The behavioural effect receives candidate status `EXCLUDED_BEHAVIOURAL_EFFECT` for the primary probability equation. The sparse M2 estimate and nine returning training positives do not support mapping the observed OR directly into the simulator. No history-state interaction or full-data refit is approved under the current design.

Reconsidering this exclusion would require a separate specification with adequate event support, an explicit behavioural role, and new robustness analysis. Structural retention of the state does not constitute coefficient calibration.

## Uncertainty-policy alternatives

### Option 1: Clustered Wald interval

Use the customer-clustered 95% confidence interval from one fitted specification.

Advantages: simple, reproducible, and directly connected to the estimator.

Limitations: represents sampling uncertainty conditional on one model and population; it does not capture temporal, horizon, representation, or transfer instability.

### Option 2: Robustness envelope

Use extrema from comparable pre-specified estimates.

Advantages: exposes temporal or specification sensitivity.

Limitations: extrema are not a probability distribution, depend on the pre-specified analysis set, and become invalid when coefficients have different units or constructs.

### Option 3: Hybrid researcher-declared range

Use a later central proxy estimate where eligible, the clustered interval for the same signed-days parameterization, same-scale Phase 3C temporal evidence, an explicit zero-effect reference case, and transparent researcher-declared scenario bounds. The result is an uncertainty-analysis scenario/sweep range, not an estimated population distribution.

Advantages: respects sampling uncertainty, observed instability, conceptual interpretation, and exploratory scenario use.

Limitations: requires documented researcher judgment and cannot be represented as purely data-derived.

### Recommendation

Use Option 3. It matches the exploratory microsimulation purpose and avoids false precision. The future policy must identify each bound's evidence source and distinguish:

- sampling uncertainty;
- temporal/specification sensitivity;
- researcher-declared scenario uncertainty; and
- transferability uncertainty, which is narrative rather than numerically estimated from Olist.

Phase 3D selects the method but no numerical range. Coefficient sampling is prohibited in Phase 3D and remains deferred unless a probability distribution is independently justified later.

## Scale-comparability rules

Uncertainty evidence may be combined numerically only when all of the following match:

- conceptual construct;
- feature transformation;
- unit of change;
- outcome definition;
- coefficient role; and
- compatible population/split interpretation.

Therefore:

- B0 signed days cannot be numerically pooled with B1 late-only days or B2 binary late;
- A0 category-relative log price cannot be pooled with A1/A2 absolute expenditure coefficients;
- native and common-horizon estimates must remain separately identified;
- baseline prevalence cannot be treated as a joint-model intercept without an explicit mapping; and
- odds ratios and log-odds coefficients cannot be averaged together.

Cross-representation results may inform narrative robustness and scenario interpretation only. A future implementation must reject any policy field that requests raw minima, maxima, means, or distributions across incompatible representations.

## Full-data refit eligibility policy

Phase 3D does not run a full-data refit. It defines eligibility:

| Quantity | Candidate status | Later full-data action |
| --- | --- | --- |
| Baseline propensity | `PROXY_CALIBRATED` and `NOT_YET_SIMULATOR_READY` | Eligible for population-wide baseline re-estimation after opportunity/reference-state mapping is approved; no Phase 3D time-scale conversion. |
| Price behavioural sensitivity | `SCENARIO_CONTROLLED` | Not eligible for a refit whose purpose is to manufacture a simulator coefficient. A nuisance estimate may arise in a separately approved model but cannot be mapped as the price parameter. |
| Signed delivery effect | `UNCERTAINTY_BOUNDED_PROXY` | Eligible for a central proxy refit using the frozen signed-day parameterization; uncertainty remains separate and must include zero unless independently constrained later. |
| History-state behavioural effect | `EXCLUDED_BEHAVIOURAL_EFFECT` | Not eligible under the current design. Structural state remains available. |

A future refit specification must declare exactly which eligible quantities it produces, which predictors are nuisance adjustments, and how reference-state mapping preserves the baseline. One refit must not silently promote an ineligible coefficient merely because it is estimated alongside an eligible one.

## Future policy artifact

The version-controlled artifact should be `configs/behavioural_parameter_policy.yaml`. YAML is appropriate because the repository already uses strict YAML configurations for temporal, calibration, and robustness decisions, and because the policy must be reviewable without executing Python.

The proposed top-level schema is:

```yaml
policy_version: 1
evidence_boundary:
  empirical_context: brazilian_olist_proxy
  target_context: malaysian_ecommerce_sme_exploratory_decision_support
  causal_claims: prohibited
  malaysian_parameter_claims: prohibited

uncertainty_policy:
  method: hybrid_researcher_declared_range
  coefficient_sampling_enabled: false
  incompatible_scale_pooling: prohibited
  transferability_uncertainty: narrative_only

parameters:
  baseline_propensity:
    evidence_status: PROXY_CALIBRATED
    conceptual_role: empirical_proxy_baseline_probability
    simulator_role: baseline_anchor_pending_mapping
    simulator_readiness: NOT_YET_SIMULATOR_READY
    population_scope: population_wide
    history_state_specific_baseline: false
    time_step_conversion: prohibited_in_phase3d
    full_data_refit_eligible: true
    researcher_decision_required: true

  price_behavioural_effect:
    evidence_status: SCENARIO_CONTROLLED
    conceptual_role: price_change_to_purchase_utility
    simulator_role: configured_assumption_pending_later_design
    behavioural_sensitivity_source: external_evidence_or_researcher_assumption
    full_data_refit_eligible: false
    researcher_decision_required: true

  delivery_behavioural_effect:
    evidence_status: UNCERTAINTY_BOUNDED_PROXY
    conceptual_role: signed_days_relative_to_promise
    simulator_role: bounded_proxy_pending_refit_and_range_approval
    full_data_refit_eligible: true
    uncertainty_must_include_zero: true
    positive_values_must_remain_representable: true
    uncertainty_representation: scenario_sweep_range
    coefficient_sampling_enabled: false
    researcher_decision_required: true

  history_state_behavioural_effect:
    evidence_status: EXCLUDED_BEHAVIOURAL_EFFECT
    conceptual_role: first_purchase_vs_returning_utility_shift
    simulator_role: none
    full_data_refit_eligible: false
    researcher_decision_required: true

structural_states:
  history_state:
    enabled: true
    values: [first_purchase, returning]
    behavioural_coefficient_enabled: false
```

The schema omits numerical-value keys entirely. Validation must reject coefficient-like fields such as `coefficient`, `beta`, `estimate`, `odds_ratio`, `lower_bound`, `upper_bound`, or `sample_distribution`.

Each parameter entry must additionally carry the narrative evidence dimensions, evidence-source references, scale/unit metadata where applicable, full-data-refit conditions, transferability limitation, reasoning, and `researcher_decision_required`. Those fields are omitted from the compact illustration only for readability.

Forbidden policy concepts include `score`, `rank`, `winner`, `selected_model`, `recommended_model`, automatic thresholds, and any fitted numerical coefficient.

## Evidence matrix

The human-readable matrix must use this schema:

| Field | Meaning |
| --- | --- |
| `parameter` | Baseline, price effect, delivery effect, or history-state behavioural effect. |
| `conceptual_role` | Construct required by the future model. |
| `candidate_status` | Exactly one allowed evidence status, authored by the researcher. |
| `conceptual_alignment` | Match between empirical feature and simulation construct. |
| `directional_consistency` | Direction across relevant pre-specified analyses. |
| `representation_robustness` | Whether reasonable representation changes alter the conclusion. |
| `temporal_robustness` | Stability across chronological cutoffs. |
| `horizon_robustness` | Stability across outcomes, with support limitations. |
| `event_support` | Relevant positive-event and subgroup support. |
| `uncertainty_summary` | Sampling and robustness uncertainty without a score. |
| `holdout_stability` | Later-period discrimination/calibration evidence. |
| `transferability_limit` | Explicit Olist-to-Malaysia boundary. |
| `full_data_refit_policy` | Eligible, ineligible, or conditional action and rationale. |
| `simulator_role` | Baseline anchor, scenario assumption, bounded proxy, structural-only, or none. |
| `reasoning` | Researcher-authored synthesis. |
| `researcher_decision_required` | Must remain true until the policy is explicitly approved. |

The matrix must not contain score, rank, confidence percentage, winner, or automatic recommendation fields.

## Reporting design

The future generated report should be `outputs/reports/olist_phase3d_parameter_evidence.md` and remain Git-ignored. It should contain:

1. purpose and evidence boundary;
2. frozen Phase 3B/3C evidence and integrity summary;
3. evidence-status taxonomy;
4. baseline assessment;
5. price assessment;
6. delivery assessment;
7. history-state structural/effect distinction;
8. uncertainty-method comparison;
9. scale-comparability restrictions;
10. final-refit eligibility;
11. simulator-role implications;
12. parameter evidence matrix;
13. proposal alignment and transparent adjustments;
14. unresolved researcher choices; and
15. explicitly deferred numerical decisions.

The report must state:

- classifications are researcher-authored and are not inferred from metrics;
- no numerical simulator coefficient or uncertainty range is selected;
- price input scenarios are distinct from price behavioural sensitivity;
- structural history state is distinct from a history-state coefficient;
- zero remains visible in delivery uncertainty;
- positive delivery-coefficient values remain visible in empirical uncertainty evidence;
- the population-wide baseline is not simulator-ready and is not converted to another time scale;
- any expert- or literature-constrained delivery scenario remains separate from empirical Olist uncertainty;
- Olist evidence is associative and does not establish Malaysian parameters; and
- no full-data refit or simulation is performed.

## Proposal alignment and transparent adjustments

The improved proposal remains aligned in its central claims: Olist is proxy evidence, the artefact is exploratory, assumptions must be explicit, Monte Carlo uncertainty must be separated from parameter uncertainty, and weak findings must be reported.

Observed evidence requires the following transparent refinements:

- Classic RFM and segment interactions proposed earlier were not adopted after the Phase 2B feasibility assessment; binary history state remains structural.
- The proposal anticipated mapping a relative-price coefficient into utility. Phase 3C does not support a defensible negative Olist price sensitivity, so the price behavioural effect becomes scenario-controlled rather than sign-corrected.
- The proposal anticipated positive-delay or late-only delivery. The frozen primary empirical feature is signed delivery difference; Phase 3D retains it as an uncertainty-bounded proxy because it preserves both direction and severity.
- The proposal contemplated covariance-based coefficient sampling when stable. Current evidence does not justify treating a joint coefficient covariance as a transferable simulator distribution; hybrid sweeps are preferred pending later approval.
- The proposal mentioned penalized estimation if instability remained. The approved implemented evidence uses ordinary unpenalized MLE with surfaced failure states and no estimator fallback. Phase 3D does not reopen that methodology.

These are evidence-driven refinements, not attempts to conceal divergence from the proposal.

## Testing strategy for the future implementation

The later implementation must use deterministic synthetic tests and no real Olist data in automated tests. Tests must cover:

- exact acceptance of the four allowed statuses;
- rejection of invalid or aliased statuses;
- absence of any metric-to-status classifier;
- rejection of score, rank, winner, selected-model, recommended-model, threshold, and coefficient-value fields;
- price represented as `SCENARIO_CONTROLLED` without a fitted numerical value;
- signed delivery represented as `UNCERTAINTY_BOUNDED_PROXY` with zero retained in future uncertainty semantics;
- history state enabled structurally while its behavioural coefficient is excluded;
- baseline represented as a proxy baseline subject to mapping conditions;
- population-wide baseline enforcement and rejection of history-state-specific primary baselines;
- `NOT_YET_SIMULATOR_READY` baseline metadata and rejection of daily, weekly, hazard, annualised, or per-opportunity conversion metadata;
- rejection of price bands derived by sign reversal, confidence-interval slicing, or low/base/high transformation of Olist estimates;
- delivery empirical uncertainty preserving zero and positive values;
- external directional constraints represented separately from empirical Olist uncertainty;
- scenario/sweep uncertainty metadata with coefficient sampling disabled;
- full-data-refit eligibility and ineligibility rules;
- rejection of incompatible coefficient pooling;
- hybrid uncertainty-policy metadata;
- exact evidence-matrix schema;
- Markdown report generation;
- before/after hashes for every Phase 3B/3C evidence input;
- no mutation of Phase 3B/3C artifacts;
- no model fitting, full-data refit, coefficient sampling, CustomerAgent import, utility equation, or simulation output; and
- preservation of the complete existing test suite.

Tests should validate explicit configuration semantics and source structure where needed. They must not manufacture an automatic classifier merely to test that it is disabled.

## Documentation changes for eventual implementation

After the policy is approved and implemented:

- `README.md` should record Phase 3D as an evidence-policy phase and state that no final numerical simulator coefficients have been created;
- `docs/assumptions.md` should record the four approved classifications, hybrid uncertainty method, scale restrictions, and refit eligibility;
- `docs/data_dictionary.md` should remain unchanged unless a genuine production data field is added; policy/report fields are not calibration-dataset fields; and
- the generated report should carry the detailed evidence matrix and proposal adjustments.

No simulation documentation should be marked complete.

## Thesis implications

### Methodology chapter

Document the four-status evidence framework, researcher-authored decision process, evidence dimensions, scale-comparability rule, hybrid uncertainty policy, proxy-data boundary, and final-refit eligibility rules.

### Results chapter

Report the Phase 3B/3C estimates, uncertainty intervals, sparse event support, temporal and horizon instability, holdout diagnostics, and the evidence basis for each classification. Preserve counterintuitive price evidence and conflicting horizon results.

### Discussion chapter

Explain why weak proxy calibration does not invalidate the framework: it changes which quantities may be empirically mapped and which must remain transparent scenario assumptions. Discuss Olist scarcity, transfer limitations, false precision, and why scenario-controlled sensitivities can be more defensible than forced empirical coefficients.

The thesis must not present the classifications as proof of Malaysian behaviour or as an automatic statistical verdict.

## Explicitly deferred decisions

Phase 3D design defers:

- all numerical baseline, price, delivery, and history-state parameters;
- numerical uncertainty bounds and sampling distributions;
- any full-data refit;
- detailed baseline reference-state centring;
- numerical price assumption bands or directional constraint;
- any independently justified delivery sign constraint;
- coefficient covariance sampling;
- agent-level heterogeneity distributions;
- the CustomerAgent utility equation;
- eligibility/time-step mapping;
- scenario execution, Monte Carlo runs, and experiment design; and
- all later-phase simulator implementation.

## Acceptance criteria

Phase 3D implementation will be acceptable only when:

1. The policy uses exactly the four allowed statuses and records them as researcher-authored decisions.
2. No code derives a status from metrics, confidence intervals, significance, discrimination, calibration, or a composite score.
3. The baseline, price, delivery, and history-state effect are represented separately with explicit conceptual and simulator roles.
4. Structural history state remains distinct from the excluded behavioural coefficient.
5. Price input scenarios remain distinct from scenario-controlled price sensitivity.
6. Signed delivery difference remains the primary bounded-proxy parameterization, with zero visible in uncertainty.
7. No incompatible coefficient scales are pooled.
8. The hybrid uncertainty policy distinguishes sampling, robustness, researcher-declared, and transferability uncertainty.
9. The policy artifact contains no fitted coefficient, odds ratio, bound, or sampling distribution.
10. Full-data-refit eligibility follows the approved status and conditional rules without executing a refit.
11. The report contains the approved evidence matrix and proposal adjustments without strengthening claims.
12. Phase 3B/3C evidence remains read-only and hash-identical.
13. All deterministic tests and the complete regression suite pass.
14. No CustomerAgent, simulator equation, scenario run, full-data refit, or later-phase functionality exists.
15. The primary baseline remains population-wide, is marked `NOT_YET_SIMULATOR_READY`, and is not converted from 180 days to another time or opportunity scale.
16. Price sensitivity remains assumption-driven and no numerical band is derived from the Olist point estimates or intervals.
17. Delivery uncertainty is represented as a future scenario/sweep range with zero and positive values retained, no incompatible-scale pooling, and no coefficient sampling.
18. Any later theory/expert directional delivery scenario remains provenance-separated from empirical Olist uncertainty and cannot rewrite it.

## Unresolved methodological questions requiring researcher review

The following decisions do not block the design but require explicit researcher approval before implementation or later parameter mapping:

1. Which reference state and time/opportunity semantics will map the population-wide 180-day Olist baseline into the future microsimulation?
2. Which separately justified external evidence or researcher assumptions, if any, will define future numerical price-sensitivity bands?
3. What numerical construction will combine a final signed-day delivery estimate, its customer-clustered uncertainty, and T10/T15/T20/T25 same-scale evidence into a scenario/sweep range without treating extrema as a distribution?
4. Which later evidence, if any, would independently justify a probability distribution for coefficient sampling or a separate theory/expert-informed directional delivery scenario?

Until these questions are resolved, `researcher_decision_required` remains true and no numerical parameter mapping is authorized.
