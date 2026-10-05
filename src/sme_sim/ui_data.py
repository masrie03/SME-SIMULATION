# src/sme_sim/ui_data.py

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd


class ArtifactNotFoundError(FileNotFoundError):
    """Raised when a required validated research artifact is unavailable."""


class ArtifactSchemaError(ValueError):
    """Raised when validated evidence does not satisfy the UI contract."""


PHASE5_ARTIFACTS = {
    "canonical_results": (
        "outputs/synthesis/phase5_canonical_results.csv"
    ),
    "robustness": (
        "outputs/synthesis/phase5_robustness_classification.csv"
    ),
    "claim_boundaries": (
        "outputs/synthesis/phase5_claim_boundaries.csv"
    ),
    "rq_traceability": (
        "outputs/synthesis/phase5_rq_traceability.csv"
    ),
    "monte_carlo": (
        "outputs/synthesis/phase5c_monte_carlo_stability.csv"
    ),
    "price_axis": (
        "outputs/synthesis/phase5d_primary_price_axis.csv"
    ),
    "delivery_axis": (
        "outputs/synthesis/phase5d_primary_delivery_axis.csv"
    ),
    "joint_conditions": (
        "outputs/synthesis/phase5d_selected_joint_conditions.csv"
    ),
    "price_uncertainty": (
        "outputs/synthesis/phase5e_price_uncertainty.csv"
    ),
    "delivery_uncertainty": (
        "outputs/synthesis/phase5e_delivery_uncertainty.csv"
    ),
    "opportunity_robustness": (
        "outputs/synthesis/phase5e_opportunity_robustness.csv"
    ),
    "reproducibility_manifest": (
        "outputs/synthesis/phase5_reproducibility_manifest.json"
    ),
}


REQUIRED_UI_ARTIFACTS = {
    "canonical_results",
    "robustness",
    "claim_boundaries",
}


CSV_SCHEMA: dict[str, set[str]] = {
    "canonical_results": {"table_id", "scenario_id", "mean"},
    "robustness": {
        "finding_id", "construct", "finding", "primary_evidence",
        "robustness_evidence", "status",
    },
    "claim_boundaries": {
        "claim_id", "evidence_support", "claim", "evidence", "boundary",
    },
    "rq_traceability": {
        "rq_id", "research_question", "ro_id", "research_objective",
        "evidence_source", "relevant_phase", "demonstrated",
        "remaining_limitation",
    },
    "monte_carlo": {
        "quantity", "checkpoint_n", "mean", "sd", "mcse",
        "precision_pass", "drift_pass", "final_seed_decision",
        "extend_to_40",
    },
    "price_axis": {
        "scenario_id", "price_change", "delivery_shift_days", "mean",
        "purchases_per_customer_mean", "opportunity_conversion_rate_mean",
    },
    "delivery_axis": {
        "scenario_id", "price_change", "delivery_shift_days", "mean",
        "purchases_per_customer_mean", "opportunity_conversion_rate_mean",
    },
    "joint_conditions": {
        "scenario_id", "price_change", "delivery_shift_days", "mean",
        "purchases_per_customer_mean", "opportunity_conversion_rate_mean",
    },
    "price_uncertainty": {
        "analytical_cell_id", "theta_price_id", "theta_price_value",
        "price_change", "delivery_shift_days", "mean",
    },
    "delivery_uncertainty": {
        "analytical_cell_id", "delivery_sensitivity_id", "price_change",
        "delivery_shift_days", "mean",
    },
    "opportunity_robustness": {
        "analytical_cell_id", "opportunity_regime_id", "context_id", "mean",
    },
}


def artifact_paths(project_root: Path) -> dict[str, Path]:
    project_root = Path(project_root)

    return {
        name: project_root / relative_path
        for name, relative_path in PHASE5_ARTIFACTS.items()
    }


def validate_required_artifacts(
    paths: dict[str, Path],
    required_keys: Iterable[str] | None = None,
) -> None:
    keys = set(required_keys or paths.keys())

    missing = [
        str(paths[key])
        for key in keys
        if key not in paths or not paths[key].is_file()
    ]

    if missing:
        raise ArtifactNotFoundError(
            "Required Phase 5 evidence artifact(s) not found:\n"
            + "\n".join(missing)
        )


def validate_artifact_schemas(
    artifacts: dict[str, pd.DataFrame | dict],
) -> None:
    """Validate the evidence package without changing or recomputing it."""
    for name, required_columns in CSV_SCHEMA.items():
        if name not in artifacts:
            continue
        value = artifacts[name]
        if not isinstance(value, pd.DataFrame):
            raise ArtifactSchemaError(f"{name} must be a CSV table")
        missing = sorted(required_columns.difference(value.columns))
        if missing:
            raise ArtifactSchemaError(
                f"{name} is missing required columns: {missing}"
            )

    if "reproducibility_manifest" in artifacts:
        manifest = artifacts["reproducibility_manifest"]
        if not isinstance(manifest, dict):
            raise ArtifactSchemaError(
                "reproducibility_manifest must be a JSON object"
            )
        required_manifest = {
            "final_seed_count", "population", "phase5_config",
            "phase5d_manifest", "phase5e_manifest", "reconciliation_status",
        }
        missing = sorted(required_manifest.difference(manifest))
        if missing:
            raise ArtifactSchemaError(
                "reproducibility_manifest is missing required keys: "
                f"{missing}"
            )


def load_phase5_artifacts(
    project_root: Path,
    *,
    required_only: bool = False,
) -> dict[str, pd.DataFrame | dict]:
    paths = artifact_paths(project_root)

    required_keys = REQUIRED_UI_ARTIFACTS if required_only else set(paths)
    validate_required_artifacts(paths, required_keys)

    artifacts: dict[str, pd.DataFrame | dict] = {}

    for name, path in paths.items():
        if not path.is_file():
            continue

        if path.suffix.lower() == ".csv":
            artifacts[name] = pd.read_csv(path)

        elif path.suffix.lower() == ".json":
            with path.open(
                "r",
                encoding="utf-8",
            ) as handle:
                artifacts[name] = json.load(handle)

    validate_artifact_schemas(artifacts)

    return artifacts


def find_column(
    df: pd.DataFrame,
    candidates: Iterable[str],
    *,
    required: bool = True,
) -> str | None:
    normalized = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for candidate in candidates:
        key = candidate.strip().lower()

        if key in normalized:
            return normalized[key]

    if required:
        raise KeyError(
            "None of the expected columns were found. "
            f"Candidates: {list(candidates)}. "
            f"Available: {list(df.columns)}"
        )

    return None


def scenario_column(df: pd.DataFrame) -> str | None:
    return find_column(
        df,
        [
            "scenario_id",
            "scenario",
            "scenario_name",
        ],
        required=False,
    )


def retention_column(df: pd.DataFrame) -> str | None:
    return find_column(
        df,
        [
            "mean_retention",
            "retention_mean",
            "mean_retention_rate_52w",
            "retention_rate_52w_mean",
            "retention_rate_52w",
        ],
        required=False,
    )


def paired_delta_column(df: pd.DataFrame) -> str | None:
    return find_column(
        df,
        [
            "mean_paired_delta",
            "mean_difference",
            "paired_delta",
            "delta_retention",
            "mean_delta_retention",
        ],
        required=False,
    )


def baseline_retention(
    canonical_results: pd.DataFrame,
) -> float | None:
    scenario = scenario_column(canonical_results)
    retention = retention_column(canonical_results)

    if scenario is None or retention is None:
        return None

    baseline = canonical_results[
        canonical_results[scenario].astype(str) == "P0_D0"
    ]

    if baseline.empty:
        return None

    return float(baseline.iloc[0][retention])
