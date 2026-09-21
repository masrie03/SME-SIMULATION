# Development of a Lightweight Agent-Based Behavioural Microsimulation Framework for Repeat-Purchase and Retention Scenario Analysis in Malaysian E-Commerce SMEs

## Research purpose

This repository is the research software foundation for an exploratory behavioural microsimulation of repeat-purchase and retention scenarios for existing e-commerce customers. Later phases will examine relative/effective price and lagged delivery experience using persistent customer state, stochastic Bernoulli decisions, and repeated seeded experiments.

## Evidence boundary

The project is **not a Malaysian sales prediction system**. A later phase will use the Brazilian Olist dataset only as proxy calibration data. Results must therefore be interpreted as scenario-analysis evidence rather than claims of Malaysian predictive accuracy, market representativeness, revenue forecasts, or causal effects.

## Current status

**Phase 0 — Foundation.** This phase provides package structure, validated YAML configuration loading, deterministic random-number utilities, logging setup, documentation placeholders, and tests. Data preprocessing, calibration, customer behavior, simulation, experiments, evaluation logic, and a user interface are intentionally not implemented.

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

Install pytest separately if it is not already available:

```bash
python -m pip install pytest
```

## Run tests

```bash
pytest -v
```

No Phase 1 research functionality is claimed by this repository yet.

