# src/sme_sim/ui_data.py

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd


class ArtifactNotFoundError(FileNotFoundError):
    """Raised when a required validated research artifact is unavailable."""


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
            "Required research artifact(s) not found:\n"
            + "\n".join(missing)
        )


def load_phase5_artifacts(
    project_root: Path,
    *,
    required_only: bool = False,
) -> dict[str, pd.DataFrame | dict]:
    paths = artifact_paths(project_root)

    required_keys = (
        REQUIRED_UI_ARTIFACTS
        if required_only
        else set()
    )

    if required_only:
        validate_required_artifacts(
            paths,
            required_keys,
        )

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

    if not required_only:
        validate_required_artifacts(
            paths,
            REQUIRED_UI_ARTIFACTS,
        )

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