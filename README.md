# Development of a Lightweight Agent-Based Behavioural Microsimulation Framework for Repeat-Purchase and Retention Scenario Analysis in Malaysian E-Commerce SMEs

## Research purpose

This repository is the research software foundation for an exploratory behavioural microsimulation of repeat-purchase and retention scenarios for existing e-commerce customers. Later phases will examine relative/effective price and lagged delivery experience using persistent customer state, stochastic Bernoulli decisions, and repeated seeded experiments.

## Evidence boundary

The project is **not a Malaysian sales prediction system**. A later phase will use the Brazilian Olist dataset only as proxy calibration data. Results must therefore be interpreted as scenario-analysis evidence rather than claims of Malaysian predictive accuracy, market representativeness, revenue forecasts, or causal effects.

## Current status

**Phase 2C — Behavioural price/delivery feature-design diagnostic implemented.** Binary history-state segmentation is frozen as `first_purchase` versus `returning`; classic RFM was evaluated but not adopted. Log absolute price and leakage-controlled historical-category log-relative price are co-primary price candidates. Signed delivery difference, late-only penalty, and binary late are the main delivery candidates. No final price or delivery representation is selected, and calibration has not started.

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

## Run the Phase 1A audit

Place the Olist CSV files locally in `data/raw/`, then run:

```bash
python -m sme_sim.data.audit
```

The command never downloads or changes source files. It requires the customers, orders, and order-items CSVs, recognizes six optional Olist files, and writes `outputs/reports/olist_data_audit.md` by default.

Phase 1A outputs are descriptive source-data diagnostics only. They do not establish a final repeat-purchase outcome or any calibration, simulation, Malaysian prediction, or validation result.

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
