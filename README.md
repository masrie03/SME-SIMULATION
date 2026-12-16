# Development and Evaluation of an Evidence-Traceable Behavioural Microsimulation for E-Commerce Repeat-Purchase Scenario Analysis

## Academic submission — start here

This repository accompanies the Master's dissertation in Artificial Intelligence at Asia Pacific University of Technology & Innovation (APU). It provides the research source code for examiner review, including the data-preparation pipeline, proxy calibration, continuous-event simulation, experimental analysis, comparative evaluation, automated tests and Streamlit demonstration.

**Source code access:** [GitHub repository](https://github.com/masrie03/SME-SIMULATION). Select **Code → Download ZIP** to obtain the tracked source files, or clone the repository using:

```bash
git clone https://github.com/masrie03/SME-SIMULATION.git
cd SME-SIMULATION
```

The repository link is provided as an alternative means of accessing the source code where the university submission portal cannot accommodate the full source-code archive. Acceptance of this alternative is subject to the university's submission requirements.

### Important: data and research outputs

The Git repository deliberately excludes raw and processed datasets and generated research evidence (see [.gitignore](.gitignore)). Its tracked `data/` and `outputs/` directories contain placeholders, not the completed data or results. A fresh clone or GitHub ZIP is therefore **not a standalone reproduction package**.

- Dataset: [Brazilian E-Commerce Public Dataset by Olist (Kaggle)](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). Extract the original CSV files into `data/raw/`.
- For reviewing the completed experiments or launching the evidence dashboard, restore the original generated evidence and processed artifacts from the accompanying submission materials, preserving their relative paths. Do not alter protected artifacts.
- Literature-review references, dissertation figures and other supporting materials are supplied separately from the source-code repository.
- If the evidence files are unavailable, the examiner can inspect the implementation and configurations; full reproduction requires regenerating or obtaining the missing artifacts.

## Research overview

The framework explores how relative-price conditions and lagged realised delivery experience affect repeat-purchase behaviour under explicitly declared assumptions. Persistent customer agents encounter eligible purchasing opportunities, make stochastic logistic/Bernoulli decisions, and update their state through continuous-time events.

The primary outcome is **364-day cumulative repeat-purchase incidence**, not seller-specific retention. The Brazilian Olist dataset is used only as proxy evidence for calibration and methodological demonstration. The framework is not a Malaysian sales predictor, causal inference system, or commercial optimisation tool.

### Reported dissertation findings

The completed research reported a 10,000-customer experimental population, 13 primary scenarios and 30 seeds (390 scenario-seed outcomes). Under the central price assumption, the reference incidence was 2.271%, the −10% relative-price scenario yielded 2.957%, and the +10% scenario yielded 1.806%. Price-response direction was robust within the tested assumptions, while magnitude remained parameter-sensitive. Delivery scenarios and delivery-state ablation produced a bounded null primary result; this does not establish that delivery is irrelevant in reality.

The cohort Bernoulli comparator demonstrated that similar aggregate reference incidence can be reproduced with a simpler representation, while the full model provides additional temporal and state-dependent capabilities. The dissertation reported successful scientific verification but a missed runtime target, classified as `PASS_WITH_PERFORMANCE_LIMITATION`. These findings refer to the completed research campaign, not a new execution of this GitHub snapshot.

### Repository navigation

| Location | Purpose |
|---|---|
| [src/sme_sim/](src/sme_sim/) | Python research implementation |
| [configs/](configs/) | Model, calibration and experiment configurations |
| [tests/](tests/) | Automated verification and regression tests |
| [docs/](docs/) | Research specifications and documentation |
| [streamlit_app.py](streamlit_app.py) | Read-only evidence dashboard |
| [pyproject.toml](pyproject.toml) | Python package and dependencies |
| [data/](data/) | Local dataset directory structure |
| [outputs/](outputs/) | Local generated-evidence directory structure |

## Installation and examiner quick start

Python 3.11 or newer is required by the package metadata. From the repository root on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest -v
```

Install using the package metadata rather than relying solely on `requirements.txt`, which does not list Streamlit. Some tests and research commands may require local data or generated evidence.

To open the prototype after restoring the required completed evidence:

```powershell
python -m streamlit run streamlit_app.py
```

The dashboard reads precomputed research outputs; it does not execute new simulation campaigns. A fresh clone without the evidence artifacts may not be able to display the completed results.

## Detailed research execution instructions

The historical phase-by-phase commands below are retained for methodological traceability. They describe the scope of each individual phase, not the current overall project status. Execute them only with the appropriate prerequisite evidence, and preserve the protected research files.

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
