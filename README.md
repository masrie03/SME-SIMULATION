# Development of a Lightweight Agent-Based Behavioural Microsimulation Framework for Repeat-Purchase and Retention Scenario Analysis in Malaysian E-Commerce SMEs

## Research purpose

This repository is the research software foundation for an exploratory behavioural microsimulation of repeat-purchase and retention scenarios for existing e-commerce customers. Later phases will examine relative/effective price and lagged delivery experience using persistent customer state, stochastic Bernoulli decisions, and repeated seeded experiments.

## Evidence boundary

The project is **not a Malaysian sales prediction system**. A later phase will use the Brazilian Olist dataset only as proxy calibration data. Results must therefore be interpreted as scenario-analysis evidence rather than claims of Malaysian predictive accuracy, market representativeness, revenue forecasts, or causal effects.

## Current status

**Phase 1A — Olist ingestion and source-data audit.** The repository provides the Phase 0 foundation plus non-mutating raw CSV ingestion, minimum-schema checks, identifier and timestamp diagnostics, descriptive delivered-order repetition, delivery, price, and freight audits, a structured result, and a Markdown audit report. RFM segmentation, calibration, prediction, customer behavior, simulation, scenario experiments, evaluation, and a user interface are intentionally not implemented.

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
