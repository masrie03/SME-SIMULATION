# Development of a Lightweight Agent-Based Behavioural Microsimulation Framework for Repeat-Purchase and Retention Scenario Analysis in Malaysian E-Commerce SMEs

## Research purpose

This repository is the research software foundation for an exploratory behavioural microsimulation of repeat-purchase and retention scenarios for existing e-commerce customers. Later phases will examine relative/effective price and lagged delivery experience using persistent customer state, stochastic Bernoulli decisions, and repeated seeded experiments.

## Evidence boundary

The project is **not a Malaysian sales prediction system**. A later phase will use the Brazilian Olist dataset only as proxy calibration data. Results must therefore be interpreted as scenario-analysis evidence rather than claims of Malaysian predictive accuracy, market representativeness, revenue forecasts, or causal effects.

## Current status

**Phase 5B — price-sensitivity evidence decision implemented.** Direct numerical transfer was judged not defensible; bounded transfer was judged defensible. The resolved registry contains the separate zero-effect ablation and literature-informed assumptions `low=-1.0`, `central=-2.5`, and `high=-4.0`. `central` is the later Tier 1 binding, and the nine-cell low/central/high × {-10%, 0%, +10%} price-uncertainty registry is unlocked as metadata only.

These values are scenario assumptions, not Malaysian estimates, Olist coefficients, confidence bounds, probabilities, or calibrated coefficients. No price scenario, seed-stability run, primary experiment, or robustness experiment has been executed; Phase 5C, 5D, and 5E remain disabled.

**Phase 5A — experimental-design contract and deterministic research population implemented.** The primary experiment population is a reproducible 10,000-customer subset of the protected 52,230-customer Phase 4B initialization cohort, stratified only by `history_state` and ranked with the frozen `phase5-research-population-v1` SHA-256 namespace. The configuration freezes the targeted 13-scenario primary design, opportunity and delivery robustness structures, candidate seeds `51001`–`51040`, CRN pairing, and canonical outcomes.

Phase 5A is design infrastructure only. The cohort is proxy experiment infrastructure and is not statistically representative of Malaysian SMEs or customers. Its population and 13-scenario design remain unchanged by Phase 5B.

**Phase 4D — research-grade engine verification and performance certification implemented.** Independent microtrace oracles, reconciliation, replay/RNG/CRN checks, cross-phase scheduling parity, failure injection, and protected-hash checks pass. The approved 10,000-agent single-seed runtime target is not met, and the 52,230-agent run is skipped under the approved pre-run safety rule because measured 25,000-agent evidence projects beyond the 15-minute ceiling. The resulting certification is `PASS_WITH_PERFORMANCE_LIMITATION`: correctness gates pass while the performance limitation remains explicit.

Phase 4D technical benchmarks are not behavioural validation or Phase 5 scenario results. They do not select a preferred opportunity regime, a Phase 5 population, a nonzero price sensitivity, or a research seed registry.

**Phase 4C — deterministic event-loop simulation engine implemented.** The engine uses one global deterministic min-heap, continuous day-valued event time over the half-open interval `[0, 364)`, delivery-before-opportunity ordering at identical timestamps, one live opportunity stream per customer, keyed random-number domains, and exactly 52 post-run weekly reporting bins. The primary API prepares one protected, explicitly selected opportunity regime and executes it without refitting, recalibrating, ranking regimes, or reading historical outcome labels.

Phase 4C remains the frozen production implementation, not a research scenario experiment. Price sensitivity is still the approved zero-effect scenario-controlled reference; ordinary price/delivery sweeps retain their regime-specific alpha; and Phase 5 experiments remain deferred.

**Phase 4B — simulation calibration bridge implemented.** The approved full 52,230-customer `T0` cohort is initialized without backtracking over unresolved purchases; a delivery-only ordinary-MLE proxy is fitted with customer-clustered inference; and a separate conditional alpha is calibrated and independently verified for each of four researcher-approved opportunity assumptions. The fitted delivery-regression intercept is explicitly `NON_SIMULATOR_BASELINE` and never supplies alpha.

The opportunity configurations are declared assumptions, not empirically estimated opportunity processes, and none is ranked or selected automatically. Price sensitivity remains the zero-effect scenario-controlled reference; the finite signed-days delivery set is unweighted and is not a probability distribution. Phase 4B does **not** implement the Phase 4C event loop, delivery scenario experiments, a nonzero price sensitivity, or Phase 5 experiments.

**Phase 4A — formal simulation semantics infrastructure implemented.** Its continuous-time contracts, keyed RNG, event ordering, and separation of eligibility, opportunity realization, and conditional purchase decisions remain frozen beneath the Phase 4B bridge.

**Phase 3D — Behavioural parameter evidence classification and uncertainty policy implemented.** The policy is researcher-authored rather than inferred from metrics. The population-wide Olist-proxy baseline remains `NOT_YET_SIMULATOR_READY`; price sensitivity is `SCENARIO_CONTROLLED`; signed-day delivery is `UNCERTAINTY_BOUNDED_PROXY`; and history state remains structural while its behavioural coefficient is excluded. No fitted simulator coefficient, full-data refit, parameter distribution, or simulator has been produced.

**Phase 3C — Pre-specified robustness and coefficient-stability analysis implemented.** M1 remains the frozen Phase 3B anchor. Price representation, delivery representation, outcome horizon, and chronological cutoff are varied one at a time; no alternative is automatically selected. No full-data refit or simulator parameter has been produced.

Phase 3B — Temporal logistic proxy calibration implemented. M1 is the primary behavioural model, while M2 is an extended history-state specification retained as sensitivity evidence. The final full-data refit has not been performed.

## Repository structure

```text
sme-microsimulation/
├── configs/           # Version-controlled model and experiment inputs
├── data/              # Local raw, interim, and processed data (contents ignored)
├── docs/              # Research documentation placeholders
├── notebooks/         # Exploratory notebooks
├── outputs/           # Generated artifacts (contents ignored)
├── src/sme_sim/       # Installable Python package
└── tests/             # Automated foundation tests
```

Raw Olist files must never be committed. Place any local source files under `data/raw/`, whose contents are ignored by Git.

## Setup

Python 3.11 or newer is required. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

For development, including pytest, use the optional development dependencies:

```bash
python -m pip install -e ".[dev]"
```

## Run tests

```bash
pytest -v
```

## Run the exploratory evidence prototype

The Streamlit prototype reads the completed, validated Phase 5 evidence
package. It does not invoke the simulator or generate new research results.

```bash
streamlit run streamlit_app.py
```

Use the Scenario Explorer for the 13 validated primary conditions, then open
Research & Validation for robustness, repeated-run consistency, claim
boundaries, RQ/RO traceability, and reproducibility metadata. The interface is
an exploratory decision-support prototype, not a Malaysian forecast,
optimisation tool, or business recommendation system.

## Run the approved Phase 4B calibration bridge

```bash
python -m sme_sim.simulation.calibration_runner calibrate --config configs/simulation_calibration.yaml
```

This reads the frozen Stage B snapshot evidence and approved registry, hash-protects all upstream inputs, and writes Git-ignored initialization, coherent-delivery reference, baseline calibration, delivery refit, finite uncertainty, handoff, and Markdown report artifacts. It uses the exact audited target `589 / 52,230`; verification seeds never tune alpha. The output remains Olist proxy-calibration evidence and is not a Malaysian behavioural estimate.

## Run the Phase 1A audit

Place the Olist CSV files locally in `data/raw/`, then run:

```bash
python -m sme_sim.data.audit
```

The command never downloads or changes source files. It requires the customers, orders, and order-items CSVs, recognizes six optional Olist files, and writes `outputs/reports/olist_data_audit.md` by default.

Phase 1A outputs are descriptive source-data diagnostics only. They do not establish a final repeat-purchase outcome or any calibration, simulation, Malaysian prediction, or validation result.

## Run the Phase 4C deterministic smoke check

Choose one approved opportunity member explicitly; the command performs one tiny synthetic smoke execution while hash-verifying the protected Phase 4A/4B/3D inputs before and after:

```powershell
python -m sme_sim.simulation.engine_runner --synthetic-smoke --opportunity-registry-id shifted_c7_m30 --seed 43001
```

The generated JSON and weekly CSV are Git-ignored smoke evidence. This command has no scenario-grid, calibration, refit, ranking, or Phase 5 mode.

## Run the Phase 1A.1 interpurchase diagnostic

With the raw Olist files in `data/raw/`, run:

```bash
python -m sme_sim.data.interpurchase
```

This generates `outputs/reports/olist_interpurchase_audit.md`. It describes observed repeat-customer timing and candidate-horizon coverage without selecting a final horizon. Phase 1B must separately address observation-window eligibility and right censoring.

## Run the Phase 1A.2 near-zero interval diagnostic

```bash
python -m sme_sim.data.purchase_episode_audit
```

This generates `outputs/reports/olist_near_zero_interval_audit.md`. It describes potential same-session and near-simultaneous ordering without merging orders, classifying duplicates, or selecting a purchase-episode threshold.

## Run the Phase 1A.3 purchase-episode sensitivity diagnostic

```bash
python -m sme_sim.data.purchase_episode_sensitivity
```

This generates `outputs/reports/olist_purchase_episode_sensitivity.md`. The comparison is a sensitivity diagnostic only: it does not select an episode threshold or final outcome horizon, and it does not implement Phase 1B eligibility or censoring rules.

## Run the Phase 1B temporal design

```bash
python -m sme_sim.data.temporal_design
```

This uses `configs/temporal_design.yaml` and generates the Git-ignored temporal artifact at `data/processed/olist_temporal_index.csv` plus `outputs/reports/olist_temporal_design_audit.md`. The artifact freezes temporal alignment and outcome observability; it is not yet a calibration dataset.

## Run the Phase 2A historical feature foundation

After generating the Phase 1B temporal artifact, run:

```bash
python -m sme_sim.data.historical_features
```

This generates the Git-ignored `data/processed/olist_historical_feature_foundation.csv` and `outputs/reports/olist_historical_feature_audit.md`. The artifact contains transparent index-episode, prior-episode, cumulative-history, timing, and delivery-experience fields as of each `index_timestamp`. It is a feature-audit foundation, not a final calibration dataset; no final RFM or behavioral price feature is defined.

## Run the Phase 2B RFM feasibility diagnostic

```bash
python -m sme_sim.data.rfm_feasibility
```

This reads the Phase 2A artifact and writes the Git-ignored `outputs/reports/olist_rfm_feasibility_audit.md`. Candidate quantile bins and segmentation structures are temporary report diagnostics only; no production segment artifact or final RFM definition is created.

## Run the Phase 2C behavioural feature-design diagnostic

```bash
python -m sme_sim.data.behavioural_feature_design
```

This reads the Phase 2A foundation, reuses Phase 1B episode membership for leakage-controlled category histories, and writes the Git-ignored `outputs/reports/olist_behavioural_feature_design_audit.md`. All price and delivery transformations remain diagnostic; the command does not create a calibration dataset or select a final feature.

## Build the Phase 3A calibration dataset

```bash
python -m sme_sim.data.calibration_dataset
```

This uses the version-controlled design in `configs/calibration_design.yaml`, reuses the tested Phase 2C strictly-prior category-reference helpers, and writes the Git-ignored `data/processed/olist_calibration_dataset.csv` and `outputs/reports/olist_calibration_dataset_audit.md`. The primary category-relative price requires at least five strictly prior category observations. The temporal split is chronological: the latest 20% timestamp defines holdout, timestamp ties remain together, and pre-holdout rows whose 180-day labels would not yet be observable are purged. No regression, coefficient estimation, standardization, or model evaluation is performed.

## Run the Phase 3B temporal logistic calibration

```bash
python -m sme_sim.data.logistic_calibration
```

This reads the frozen Phase 3A calibration artifact without rebuilding it. Ordinary maximum-likelihood M0, M1, and M2 logistic models are fitted only on `train` rows, with customer-clustered inference; `holdout` rows are used only for prediction and evaluation, and `purged` rows remain descriptive. The run writes Git-ignored coefficient, metric, calibration-table, and Markdown audit outputs. No class balancing, random split, threshold tuning, automatic model replacement, prediction recalibration, or final full-data refit is performed.

## Run the Phase 3C robustness analysis

```bash
python -m sme_sim.data.calibration_robustness
```

This hash-protects the Phase 3A/3B evidence, reproduces the frozen M1 anchor, and runs only the approved one-at-a-time A0/A1/A2, B0/B1/B2, native/common C90/C180/C270, and T10/T15/T20/T25 comparisons. It writes four Git-ignored comparison tables and one Markdown report. Ordinary unpenalized MLE, customer-clustered inference, train-only fitting, and holdout-only evaluation remain unchanged. Failed pre-specified fits are retained with diagnostics; there is no specification search, ranking, class balancing, estimator fallback, full-data refit, or simulator-parameter selection.

## Generate the Phase 3D parameter-evidence policy report

```bash
python -m sme_sim.data.behavioural_parameter_policy
```

This validates the version-controlled researcher policy in `configs/behavioural_parameter_policy.yaml`, reads Phase 3B/3C evidence without refitting it, hash-verifies the protected evidence before and after report generation, and writes the Git-ignored `outputs/reports/olist_phase3d_parameter_evidence.md`. It does not infer statuses from metrics, convert the 180-day baseline to a simulator time step, create numerical behavioural coefficients or uncertainty distributions, or implement simulation functionality.

## Run the bounded comparative evaluation

```bash
python -m sme_sim.simulation.comparative_evaluation --root . --config configs/comparative_evaluation.yaml
```

This reads and reconciles protected Phase 5D evidence, generates the fixed 364-day cohort Bernoulli comparator, and resumes only the approved delivery-state ablation runs. It does not refit behaviour, recalibrate alpha, rerun the protected full-model reference, perform model selection, or begin expert assessment.
