"""Phase 3A.1 read-only diagnostic for temporal-split adequacy."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from sme_sim.data.calibration_dataset import (
    CalibrationDesign,
    assign_temporal_split,
    derive_holdout_start,
    validate_temporal_split,
)


HOLDOUT_FRACTIONS = (0.10, 0.15, 0.20, 0.25)
FEATURES = (
    "category_log_relative_price",
    "signed_delivery_difference_days",
)
REQUIRED_COLUMNS = {
    "customer_unique_id",
    "index_timestamp",
    "history_state",
    "history_state_returning",
    "category_log_relative_price",
    "signed_delivery_difference_days",
    "repeat_within_180d",
    "temporal_split",
}


@dataclass(frozen=True)
class TemporalSplitAdequacyResult:
    primary_split: dict[str, Any]
    feature_distributions: dict[str, Any]
    temporal_shift: dict[str, Any]
    event_support: dict[str, Any]
    split_sensitivity: dict[float, dict[str, Any]]
    primary_split_matches_recomputed_20_percent: bool
    input_integrity: dict[str, bool | None]


def _native(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _positive_stats(frame: pd.DataFrame) -> dict[str, Any]:
    labels = pd.to_numeric(frame["repeat_within_180d"], errors="raise")
    count = int(len(frame))
    positives = int(labels.eq(1).sum())
    return {
        "observation_count": count,
        "positive_count": positives,
        "negative_count": int(labels.eq(0).sum()),
        "positive_rate": float(positives / count) if count else None,
    }


def summarize_split(frame: pd.DataFrame) -> dict[str, Any]:
    """Summarize outcomes overall and within the frozen history states."""
    summary = _positive_stats(frame)
    for state in ("first_purchase", "returning"):
        summary[state] = _positive_stats(frame.loc[frame["history_state"].eq(state)])
    return summary


def summarize_feature(series: pd.Series) -> dict[str, Any]:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return {
        "valid_count": int(values.size),
        "mean": _native(values.mean()),
        "standard_deviation": _native(values.std()),
        "minimum": _native(values.min()),
        "percentile_25": _native(values.quantile(0.25)),
        "median": _native(values.median()),
        "percentile_75": _native(values.quantile(0.75)),
        "percentile_90": _native(values.quantile(0.90)),
        "percentile_95": _native(values.quantile(0.95)),
        "maximum": _native(values.max()),
    }


def calculate_standardized_mean_difference(
    train: pd.Series, holdout: pd.Series
) -> float | None:
    """Return (holdout mean - train mean) divided by pooled SD."""
    train_values = pd.to_numeric(train, errors="coerce").dropna()
    holdout_values = pd.to_numeric(holdout, errors="coerce").dropna()
    if train_values.size < 2 or holdout_values.size < 2:
        return None
    pooled_variance = (train_values.var(ddof=1) + holdout_values.var(ddof=1)) / 2
    if pd.isna(pooled_variance) or pooled_variance <= 0:
        return None
    return float((holdout_values.mean() - train_values.mean()) / np.sqrt(pooled_variance))


def _rate_shift(train_rate: float, holdout_rate: float) -> dict[str, Any]:
    difference = holdout_rate - train_rate
    return {
        "train": train_rate,
        "holdout": holdout_rate,
        "absolute_difference": abs(difference),
        "relative_difference": float(difference / train_rate) if train_rate else None,
    }


def calculate_temporal_shift(
    train: pd.DataFrame, holdout: pd.DataFrame
) -> dict[str, Any]:
    train_outcome = float(pd.to_numeric(train["repeat_within_180d"]).mean())
    holdout_outcome = float(pd.to_numeric(holdout["repeat_within_180d"]).mean())
    train_returning = float(pd.to_numeric(train["history_state_returning"]).mean())
    holdout_returning = float(pd.to_numeric(holdout["history_state_returning"]).mean())
    result: dict[str, Any] = {
        "outcome_positive_rate": _rate_shift(train_outcome, holdout_outcome),
        "returning_proportion": {
            **_rate_shift(train_returning, holdout_returning),
            "standardized_mean_difference": calculate_standardized_mean_difference(
                train["history_state_returning"], holdout["history_state_returning"]
            ),
        },
    }
    for feature in FEATURES:
        train_summary = summarize_feature(train[feature])
        holdout_summary = summarize_feature(holdout[feature])
        result[feature] = {
            "train": train_summary,
            "holdout": holdout_summary,
            "mean_difference": holdout_summary["mean"] - train_summary["mean"],
            "median_difference": holdout_summary["median"] - train_summary["median"],
            "percentile_25_difference": (
                holdout_summary["percentile_25"] - train_summary["percentile_25"]
            ),
            "percentile_75_difference": (
                holdout_summary["percentile_75"] - train_summary["percentile_75"]
            ),
            "percentile_90_difference": (
                holdout_summary["percentile_90"] - train_summary["percentile_90"]
            ),
            "percentile_95_difference": (
                holdout_summary["percentile_95"] - train_summary["percentile_95"]
            ),
            "standardized_mean_difference": calculate_standardized_mean_difference(
                train[feature], holdout[feature]
            ),
        }
    return result


def planned_model_event_support(
    train: pd.DataFrame, slope_predictors: int = 3
) -> dict[str, Any]:
    if slope_predictors <= 0:
        raise ValueError("slope_predictors must be positive")
    overall = _positive_stats(train)
    returning = _positive_stats(train.loc[train["history_state"].eq("returning")])
    first = _positive_stats(train.loc[train["history_state"].eq("first_purchase")])
    positives = overall["positive_count"]
    returning_positives = returning["positive_count"]
    return {
        "total_rows": overall["observation_count"],
        "total_positive_events": positives,
        "planned_slope_predictors": slope_predictors,
        "planned_parameters_with_intercept": slope_predictors + 1,
        "positive_events_per_slope_predictor": float(positives / slope_predictors),
        "positive_events_per_parameter_with_intercept": float(
            positives / (slope_predictors + 1)
        ),
        "returning_positive_events": returning_positives,
        "first_purchase_positive_events": first["positive_count"],
        "flags": {
            "returning_positives_below_20": returning_positives < 20,
            "returning_positives_below_50": returning_positives < 50,
            "total_positives_below_100": positives < 100,
            "total_positives_below_500": positives < 500,
        },
    }


def _customer_overlap(assigned: pd.DataFrame) -> dict[str, int]:
    train = set(
        assigned.loc[assigned["temporal_split"].eq("train"), "customer_unique_id"]
    )
    holdout = set(
        assigned.loc[assigned["temporal_split"].eq("holdout"), "customer_unique_id"]
    )
    return {
        "unique_train_customers": len(train),
        "unique_holdout_customers": len(holdout),
        "customers_in_both": len(train & holdout),
    }


def audit_candidate_split(
    complete_cases: pd.DataFrame,
    holdout_fraction: float,
    outcome_horizon_days: int = 180,
) -> dict[str, Any]:
    """Reapply the frozen Phase 3A temporal method for one diagnostic fraction."""
    frame = complete_cases.copy(deep=True)
    frame["index_timestamp"] = pd.to_datetime(
        frame["index_timestamp"], errors="raise", format="mixed"
    )
    holdout_start = derive_holdout_start(frame["index_timestamp"], holdout_fraction)
    assigned = assign_temporal_split(frame, holdout_start, outcome_horizon_days)
    safeguards = validate_temporal_split(assigned, holdout_start, outcome_horizon_days)
    cutoff_rows = assigned["index_timestamp"].eq(holdout_start)
    safeguards.update(
        {
            "cutoff_uses_timestamps_only": True,
            "cutoff_timestamp_rows_kept_together": bool(
                assigned.loc[cutoff_rows, "temporal_split"].eq("holdout").all()
            ),
        }
    )
    subsets = {
        split: assigned.loc[assigned["temporal_split"].eq(split)]
        for split in ("train", "purged", "holdout")
    }
    train_returning = subsets["train"].loc[
        subsets["train"]["history_state"].eq("returning")
    ]
    holdout_returning = subsets["holdout"].loc[
        subsets["holdout"]["history_state"].eq("returning")
    ]
    return {
        "holdout_fraction": holdout_fraction,
        "holdout_start_timestamp": holdout_start,
        "train": summarize_split(subsets["train"]),
        "purged": summarize_split(subsets["purged"]),
        "holdout": summarize_split(subsets["holdout"]),
        "purge_percentage": float(len(subsets["purged"]) / len(assigned) * 100),
        "train_returning_rows": int(len(train_returning)),
        "train_returning_positives": int(
            train_returning["repeat_within_180d"].eq(1).sum()
        ),
        "holdout_returning_rows": int(len(holdout_returning)),
        "holdout_returning_positives": int(
            holdout_returning["repeat_within_180d"].eq(1).sum()
        ),
        "customer_overlap": _customer_overlap(assigned),
        "safeguards": safeguards,
        "assigned": assigned,
    }


def _validate_input(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(REQUIRED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(f"Calibration dataset is missing required columns: {missing}")
    output = frame.copy(deep=True)
    output["index_timestamp"] = pd.to_datetime(
        output["index_timestamp"], errors="raise", format="mixed"
    )
    if output[list(REQUIRED_COLUMNS - {"temporal_split"})].isna().any().any():
        raise ValueError("Calibration dataset contains missing required diagnostic values")
    try:
        outcome = pd.to_numeric(output["repeat_within_180d"], errors="raise")
        indicator = pd.to_numeric(output["history_state_returning"], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Outcome and history-state indicator must be binary numeric values") from exc
    if not set(outcome.unique()).issubset({0, 1}):
        raise ValueError("repeat_within_180d must be binary with values 0 or 1")
    if not set(indicator.unique()).issubset({0, 1}):
        raise ValueError("history_state_returning must be binary with values 0 or 1")
    states = output["history_state"].astype("string")
    if not set(states.unique()).issubset({"first_purchase", "returning"}):
        raise ValueError("history_state must contain only first_purchase or returning")
    if not states.eq("returning").eq(indicator.eq(1)).all():
        raise ValueError("history_state and history_state_returning must be consistent")
    output["repeat_within_180d"] = outcome.astype("Int64")
    output["history_state_returning"] = indicator.astype("Int64")
    for feature in FEATURES:
        try:
            numeric = pd.to_numeric(output[feature], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{feature} must contain finite numeric values") from exc
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise ValueError(f"{feature} must contain finite numeric values")
        output[feature] = numeric
    if set(output["temporal_split"].unique()) != {"train", "purged", "holdout"}:
        raise ValueError("Calibration dataset must contain train, purged, and holdout rows")
    return output


def analyze_temporal_split_adequacy(
    calibration_dataset: pd.DataFrame,
    outcome_horizon_days: int = 180,
    slope_predictors: int = 3,
) -> TemporalSplitAdequacyResult:
    frame = _validate_input(calibration_dataset)
    primary = {
        split: summarize_split(frame.loc[frame["temporal_split"].eq(split)])
        for split in ("train", "purged", "holdout")
    }
    train = frame.loc[frame["temporal_split"].eq("train")]
    holdout = frame.loc[frame["temporal_split"].eq("holdout")]
    feature_distributions = {
        feature: {
            "train": summarize_feature(train[feature]),
            "holdout": summarize_feature(holdout[feature]),
        }
        for feature in FEATURES
    }
    feature_distributions["history_state_returning"] = {
        "train_count": int(train["history_state_returning"].eq(1).sum()),
        "train_percentage": float(train["history_state_returning"].mean() * 100),
        "holdout_count": int(holdout["history_state_returning"].eq(1).sum()),
        "holdout_percentage": float(holdout["history_state_returning"].mean() * 100),
    }
    sensitivity = {
        fraction: audit_candidate_split(frame, fraction, outcome_horizon_days)
        for fraction in HOLDOUT_FRACTIONS
    }
    recomputed = sensitivity[0.20]["assigned"]["temporal_split"].astype("string")
    persisted = frame["temporal_split"].astype("string")
    matches = bool(recomputed.eq(persisted).all())
    if not matches:
        raise ValueError(
            "Persisted production temporal_split does not match recomputed 20% Phase 3A split"
        )
    return TemporalSplitAdequacyResult(
        primary_split=primary,
        feature_distributions=feature_distributions,
        temporal_shift=calculate_temporal_shift(train, holdout),
        event_support=planned_model_event_support(train, slope_predictors),
        split_sensitivity=sensitivity,
        primary_split_matches_recomputed_20_percent=matches,
        input_integrity={
            "calibration_artifact_unchanged": None,
            "calibration_design_unchanged": None,
        },
    )


def _format(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        return f"{value:,.6f}".rstrip("0").rstrip(".")
    return f"{value:,}" if isinstance(value, int) else str(value)


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(_format(value) for value in row) + " |" for row in rows)
    return lines


def _mapping_table(values: Mapping[str, Any]) -> list[str]:
    return _table(["Statistic", "Value"], [[name, value] for name, value in values.items()])


def _split_history_table(summary: Mapping[str, Any]) -> list[str]:
    return _table(
        ["Group", "Rows", "Positives", "Negatives", "Positive rate"],
        [
            ["All", summary["observation_count"], summary["positive_count"], summary["negative_count"], summary["positive_rate"]],
            ["First purchase", *[summary["first_purchase"][key] for key in ("observation_count", "positive_count", "negative_count", "positive_rate")]],
            ["Returning", *[summary["returning"][key] for key in ("observation_count", "positive_count", "negative_count", "positive_rate")]],
        ],
    )


def render_temporal_split_adequacy_report(
    result: TemporalSplitAdequacyResult,
) -> str:
    lines = [
        "# Olist Temporal-Split Adequacy Diagnostic",
        "",
        "## 1. Purpose",
        "",
        "This diagnostic assesses descriptive event support and temporal shift for the planned three-predictor calibration model. It does not evaluate a fitted model or establish causal effects.",
        "",
        "**The 20% chronological holdout remains the frozen primary Phase 3A design.**",
        "",
        "**Alternative holdout fractions are evaluated only as sensitivity diagnostics.**",
        "",
        "**No regression or coefficient estimation is performed in Phase 3A.1.**",
        "",
        "## 2. Existing primary 20% temporal split",
        "",
    ]
    lines += _table(
        ["Split", "Rows", "Positives", "Negatives", "Positive rate"],
        [
            [split, values["observation_count"], values["positive_count"], values["negative_count"], values["positive_rate"]]
            for split, values in result.primary_split.items()
        ],
    )
    lines += ["", "## 3. Train history-state event support", ""]
    lines += _split_history_table(result.primary_split["train"])
    lines += ["", "## 4. Holdout history-state event support", ""]
    lines += _split_history_table(result.primary_split["holdout"])
    lines += ["", "### Purged history-state distribution", ""]
    lines += _split_history_table(result.primary_split["purged"])
    lines += ["", "## 5. Feature distributions", ""]
    for feature in FEATURES:
        lines += [f"### `{feature}`", ""]
        lines += _table(
            ["Statistic", "Train", "Holdout"],
            [
                [statistic, result.feature_distributions[feature]["train"][statistic], result.feature_distributions[feature]["holdout"][statistic]]
                for statistic in result.feature_distributions[feature]["train"]
            ],
        )
        lines += [""]
    lines += ["### `history_state_returning`", ""]
    lines += _mapping_table(result.feature_distributions["history_state_returning"])
    lines += [
        "",
        "## 6. Temporal shift diagnostics",
        "",
        "Standardized mean difference (SMD) is `(holdout mean - train mean) / sqrt((train variance + holdout variance) / 2)`. If the pooled variance is zero, SMD is reported as NA.",
        "",
    ]
    for name, values in result.temporal_shift.items():
        lines += [f"### `{name}`", ""] + _mapping_table(values) + [""]
    lines += [
        "Observed differences are descriptive temporal associations, not causal effects or model-performance estimates.",
        "",
        "## 7. Planned-model event support",
        "",
    ]
    lines += _mapping_table(result.event_support)
    lines += ["", "## 8. 10/15/20/25% split sensitivity", ""]
    lines += _table(
        [
            "Holdout fraction", "Holdout start", "Train rows", "Train positives", "Train rate",
            "Purged rows", "Purged positives", "Purge %", "Holdout rows", "Holdout positives",
            "Holdout rate", "Train returning rows", "Train returning positives",
            "Holdout returning rows", "Holdout returning positives",
        ],
        [
            [
                fraction,
                values["holdout_start_timestamp"],
                values["train"]["observation_count"],
                values["train"]["positive_count"],
                values["train"]["positive_rate"],
                values["purged"]["observation_count"],
                values["purged"]["positive_count"],
                values["purge_percentage"],
                values["holdout"]["observation_count"],
                values["holdout"]["positive_count"],
                values["holdout"]["positive_rate"],
                values["train_returning_rows"],
                values["train_returning_positives"],
                values["holdout_returning_rows"],
                values["holdout_returning_positives"],
            ]
            for fraction, values in result.split_sensitivity.items()
        ],
    )
    lines += ["", "## 9. Customer overlap", ""]
    lines += _table(
        ["Holdout fraction", "Unique train", "Unique holdout", "Customers in both"],
        [
            [
                fraction,
                values["customer_overlap"]["unique_train_customers"],
                values["customer_overlap"]["unique_holdout_customers"],
                values["customer_overlap"]["customers_in_both"],
            ]
            for fraction, values in result.split_sensitivity.items()
        ],
    )
    lines += ["", "### Split safeguards", ""]
    for fraction, values in result.split_sensitivity.items():
        lines += [f"- `{fraction:.0%}`: `{values['safeguards']}`"]
    lines += [
        "",
        "## 10. Methodological interpretation",
        "",
        "Event counts and distribution shifts describe empirical support for later calibration. They do not define a universal adequacy threshold, select a split, or establish Malaysian behavioural parameters.",
        "",
        "## 11. Decision deferred",
        "",
        "The frozen 20% split is unchanged. Any decision about Phase 3B remains deferred for review; no alternative split is selected automatically.",
        "",
    ]
    return "\n".join(lines)


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def run_temporal_split_adequacy(
    input_path: str | Path,
    report_path: str | Path,
    config_path: str | Path = "configs/calibration_design.yaml",
) -> TemporalSplitAdequacyResult:
    source = Path(input_path).resolve()
    config = Path(config_path).resolve()
    output = Path(report_path).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Calibration dataset not found: {source}")
    if not config.is_file():
        raise FileNotFoundError(f"Calibration design not found: {config}")
    if output in {source, config}:
        raise ValueError("Report path must differ from protected calibration inputs")
    before = {"source": _digest(source), "config": _digest(config)}
    design = CalibrationDesign.from_yaml(config)
    frame = pd.read_csv(source, low_memory=False)
    result = analyze_temporal_split_adequacy(
        frame,
        outcome_horizon_days=design.temporal_validation.outcome_horizon_days,
        slope_predictors=len(design.primary_features),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_temporal_split_adequacy_report(result), encoding="utf-8")
    integrity = {
        "calibration_artifact_unchanged": before["source"] == _digest(source),
        "calibration_design_unchanged": before["config"] == _digest(config),
    }
    if not all(integrity.values()):
        raise AssertionError("Phase 3A.1 modified a protected production input")
    return replace(result, input_integrity=integrity)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/olist_calibration_dataset.csv"),
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/calibration_design.yaml")
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("outputs/reports/olist_temporal_split_adequacy.md"),
    )
    args = parser.parse_args(argv)
    try:
        result = run_temporal_split_adequacy(args.input, args.report, args.config)
    except (FileNotFoundError, ValueError, AssertionError) as exc:
        parser.exit(2, f"Temporal-split adequacy diagnostic failed: {exc}\n")
    print(f"Temporal-split adequacy report written to: {args.report}")
    if result.event_support["flags"]["total_positives_below_500"]:
        print("Review flag: primary training positives are below 500.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
