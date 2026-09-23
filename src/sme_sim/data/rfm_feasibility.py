"""Phase 2B RFM feasibility and segmentation-design diagnostic."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


RECENCY_CANDIDATES = (
    "days_since_latest_episode_start",
    "days_since_previous_episode_start",
    "gap_from_previous_episode_to_index_episode_days",
)
MONETARY_CANDIDATES = (
    "index_episode_item_price_total",
    "cumulative_item_price_total",
    "historical_mean_episode_price_total",
    "prior_cumulative_item_price_total",
    "index_episode_total_paid_proxy",
)
CORRELATION_CANDIDATES = (
    "prior_episode_count",
    "cumulative_episode_count",
    "index_episode_item_price_total",
    "cumulative_item_price_total",
    "historical_mean_episode_price_total",
    *RECENCY_CANDIDATES,
)
PROHIBITED_PRODUCTION_COLUMNS = {
    "rfm_segment",
    "rfm_score",
    "recency_score",
    "frequency_score",
    "monetary_score",
}


@dataclass(frozen=True)
class PopulationExpectations:
    observable: int
    positive: int
    negative: int


REAL_POPULATION_EXPECTATIONS = PopulationExpectations(53_142, 1_035, 52_107)


@dataclass(frozen=True)
class RFMFeasibilityResult:
    analysis_population: dict[str, Any]
    history_depth_outcomes: dict[str, Any]
    frequency_feasibility: dict[str, Any]
    recency_feasibility: dict[str, Any]
    monetary_feasibility: dict[str, Any]
    quantile_feasibility: dict[str, Any]
    candidate_segmentations: dict[str, Any]
    positive_event_distribution: dict[str, Any]
    returning_customer_audit: dict[str, Any]
    first_purchase_audit: dict[str, Any]
    interaction_feasibility: dict[str, Any]
    correlation_diagnostics: dict[str, Any]
    classic_rfm_feasibility: dict[str, Any]


def _native(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def load_historical_feature_foundation(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Phase 2A historical feature artifact not found: {source}")
    frame = pd.read_csv(source, low_memory=False)
    if "repeat_within_180d" in frame:
        frame["repeat_within_180d"] = pd.to_numeric(
            frame["repeat_within_180d"], errors="coerce"
        ).astype("Int64")
    return frame


def select_primary_population(features: pd.DataFrame) -> pd.DataFrame:
    """Return a detached copy of observable rows with non-missing primary labels."""
    required = {
        "primary_outcome_observable",
        "repeat_within_180d",
        "prior_episode_count",
        "cumulative_episode_count",
    }
    missing = sorted(required.difference(features.columns))
    if missing:
        raise ValueError(f"Phase 2A artifact is missing required columns: {missing}")
    observable = features["primary_outcome_observable"].eq(True)  # noqa: E712
    labelled = pd.to_numeric(features["repeat_within_180d"], errors="coerce").notna()
    population = features.loc[observable & labelled].copy(deep=True)
    population["repeat_within_180d"] = pd.to_numeric(
        population["repeat_within_180d"], errors="raise"
    ).astype("Int64")
    return population.reset_index(drop=True)


def validate_population(
    population: pd.DataFrame, expectations: PopulationExpectations
) -> dict[str, int]:
    labels = pd.to_numeric(population["repeat_within_180d"], errors="coerce")
    actual = {
        "observable_rows": int(len(population)),
        "positive_count": int(labels.eq(1).sum()),
        "negative_count": int(labels.eq(0).sum()),
    }
    expected = {
        "observable_rows": expectations.observable,
        "positive_count": expectations.positive,
        "negative_count": expectations.negative,
    }
    if actual != expected:
        raise ValueError(
            "Phase 2B population invariant mismatch: "
            f"expected observable={expected['observable_rows']}, actual observable={actual['observable_rows']}; "
            f"expected positive={expected['positive_count']}, actual positive={actual['positive_count']}; "
            f"expected negative={expected['negative_count']}, actual negative={actual['negative_count']}"
        )
    return actual


def _numeric_summary(series: pd.Series, include_skewness: bool = False) -> dict[str, Any]:
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    modes = valid.mode()
    most_common = modes.iloc[0] if not modes.empty else np.nan
    most_common_count = int(valid.eq(most_common).sum()) if not modes.empty else 0
    result: dict[str, Any] = {
        "valid_count": int(valid.size),
        "missing_count": int(numeric.isna().sum()),
        "mean": _native(valid.mean()),
        "median": _native(valid.median()),
        "standard_deviation": _native(valid.std()),
        "minimum": _native(valid.min()),
        "maximum": _native(valid.max()),
        "percentile_25": _native(valid.quantile(0.25)),
        "percentile_50": _native(valid.quantile(0.50)),
        "percentile_75": _native(valid.quantile(0.75)),
        "percentile_90": _native(valid.quantile(0.90)),
        "percentile_95": _native(valid.quantile(0.95)),
        "percentile_99": _native(valid.quantile(0.99)),
        "unique_value_count": int(valid.nunique()),
        "most_common_value": _native(most_common),
        "most_common_value_count": most_common_count,
        "most_common_value_percentage": (
            float(most_common_count / valid.size * 100) if valid.size else None
        ),
    }
    if include_skewness:
        result["skewness"] = _native(valid.skew())
    return result


def _outcome_stats(frame: pd.DataFrame, total: int) -> dict[str, Any]:
    count = int(len(frame))
    positive = int(frame["repeat_within_180d"].eq(1).sum())
    negative = int(frame["repeat_within_180d"].eq(0).sum())
    return {
        "observation_count": count,
        "population_percentage": float(count / total * 100) if total else None,
        "positive_count": positive,
        "negative_count": negative,
        "positive_rate": float(positive / count) if count else None,
    }


def _history_outcomes(population: pd.DataFrame) -> dict[str, Any]:
    total = len(population)
    prior = population["prior_episode_count"]
    coarse_masks = {
        "no_prior": prior.eq(0),
        "exactly_one_prior": prior.eq(1),
        "two_or_more_prior": prior.ge(2),
    }
    fine_masks = {
        "0": prior.eq(0),
        "1": prior.eq(1),
        "2": prior.eq(2),
        "3+": prior.ge(3),
    }
    return {
        "coarse": {
            name: _outcome_stats(population.loc[mask], total)
            for name, mask in coarse_masks.items()
        },
        "fine": {
            name: _outcome_stats(population.loc[mask], total)
            for name, mask in fine_masks.items()
        },
    }


def _frequency_audit(population: pd.DataFrame) -> dict[str, Any]:
    cumulative = population["cumulative_episode_count"]
    total = len(population)
    masks = {
        "1": cumulative.eq(1),
        "2": cumulative.eq(2),
        "3": cumulative.eq(3),
        "4+": cumulative.ge(4),
    }
    return {
        "prior_episode_count": {
            "summary": _numeric_summary(population["prior_episode_count"]),
            "distribution": {
                str(_native(key)): int(value)
                for key, value in population["prior_episode_count"].value_counts().sort_index().items()
            },
        },
        "cumulative_episode_count": {
            "summary": _numeric_summary(cumulative),
            "distribution": {
                str(_native(key)): int(value)
                for key, value in cumulative.value_counts().sort_index().items()
            },
        },
        "cumulative_episode_groups": {
            name: _outcome_stats(population.loc[mask], total) for name, mask in masks.items()
        },
        "concentration": {
            "cumulative_equals_1_percentage": float(cumulative.eq(1).mean() * 100),
            "cumulative_at_least_2_percentage": float(cumulative.ge(2).mean() * 100),
            "cumulative_at_least_3_percentage": float(cumulative.ge(3).mean() * 100),
        },
    }


def _bin_details(codes: pd.Series, values: pd.Series) -> tuple[int, list[dict[str, Any]]]:
    valid_codes = pd.to_numeric(codes, errors="coerce").dropna().astype(int)
    details: list[dict[str, Any]] = []
    for code in sorted(valid_codes.unique()):
        mask = codes.eq(code)
        subset = values.loc[mask]
        details.append(
            {
                "bin": int(code + 1),
                "size": int(mask.sum()),
                "minimum": _native(subset.min()),
                "maximum": _native(subset.max()),
            }
        )
    return len(details), details


def diagnostic_quantiles(
    series: pd.Series, requested_bins: Iterable[int] = (2, 3, 4, 5)
) -> dict[str, Any]:
    """Diagnose strict qcut and explicitly labelled duplicate-dropping fallback."""
    values = pd.to_numeric(series, errors="coerce").dropna()
    output: dict[str, Any] = {}
    for requested in requested_bins:
        item: dict[str, Any] = {
            "requested_bins": int(requested),
            "strict_success": False,
            "strict_actual_bins": 0,
            "strict_bin_details": [],
            "strict_error": None,
            "duplicate_edge_condition": False,
            "tie_problem": False,
        }
        try:
            strict_codes, _ = pd.qcut(
                values, q=requested, labels=False, retbins=True, duplicates="raise"
            )
            actual, details = _bin_details(strict_codes, values)
            item["strict_success"] = actual == requested
            item["strict_actual_bins"] = actual
            item["strict_bin_details"] = details
            item["tie_problem"] = actual != requested
        except ValueError as exc:
            message = str(exc)
            item["strict_error"] = message
            item["duplicate_edge_condition"] = "Bin edges must be unique" in message
            item["tie_problem"] = item["duplicate_edge_condition"]

        drop_item: dict[str, Any] = {
            "method": "qcut_duplicates_drop_secondary",
            "requested_bins": int(requested),
            "success": False,
            "actual_bins": 0,
            "bin_details": [],
            "error": None,
        }
        try:
            drop_codes, _ = pd.qcut(
                values, q=requested, labels=False, retbins=True, duplicates="drop"
            )
            actual, details = _bin_details(drop_codes, values)
            drop_item.update(
                {"success": actual > 0, "actual_bins": actual, "bin_details": details}
            )
        except ValueError as exc:
            drop_item["error"] = str(exc)
        item["drop_diagnostic"] = drop_item
        output[str(requested)] = item
    return output


def _segment_stats(frame: pd.DataFrame, total: int) -> dict[str, Any]:
    stats = _outcome_stats(frame, total)
    positive = stats["positive_count"]
    count = stats["observation_count"]
    stats["flags"] = {
        "fewer_than_500_observations": count < 500,
        "fewer_than_100_positives": positive < 100,
        "fewer_than_50_positives": positive < 50,
        "fewer_than_20_positives": positive < 20,
    }
    return stats


def _segments_from_labels(
    population: pd.DataFrame, labels: pd.Series
) -> dict[str, dict[str, Any]]:
    total = len(population)
    return {
        str(label): _segment_stats(population.loc[labels.eq(label)], total)
        for label in sorted(labels.dropna().unique(), key=str)
    }


def _temporary_qcut_labels(series: pd.Series, bins: int) -> tuple[pd.Series, dict[str, Any]]:
    values = pd.to_numeric(series, errors="coerce")
    labels = pd.Series(pd.NA, index=series.index, dtype="object")
    diagnostic = diagnostic_quantiles(values, (bins,))[str(bins)]
    if diagnostic["strict_success"]:
        codes = pd.qcut(values, q=bins, labels=False, duplicates="raise")
        labels.loc[codes.notna()] = codes.loc[codes.notna()].astype(int).map(lambda x: f"q{x + 1}")
    return labels, diagnostic


def _candidate_segmentations(population: pd.DataFrame) -> dict[str, Any]:
    prior = population["prior_episode_count"]
    history_three = pd.Series(
        np.select(
            [prior.eq(0), prior.eq(1)],
            ["first_purchase", "exactly_one_prior"],
            default="two_or_more_prior",
        ),
        index=population.index,
    )
    history_binary = pd.Series(
        np.where(prior.eq(0), "no_prior", "any_prior"), index=population.index
    )
    monetary_labels, monetary_diag = _temporary_qcut_labels(
        population["index_episode_item_price_total"], 3
    )
    combined = history_binary.astype(str) + "__monetary_" + monetary_labels.astype(str)
    combined = combined.where(monetary_labels.notna())

    r_labels, r_diag = _temporary_qcut_labels(
        population["days_since_latest_episode_start"], 3
    )
    f_labels, f_diag = _temporary_qcut_labels(population["prior_episode_count"], 3)
    m_labels, m_diag = _temporary_qcut_labels(
        population["cumulative_item_price_total"], 3
    )
    classic_feasible = all(
        diagnostic["strict_success"] for diagnostic in (r_diag, f_diag, m_diag)
    )
    classic_labels = r_labels + "__" + f_labels + "__" + m_labels
    classic_segments = (
        _segments_from_labels(population, classic_labels) if classic_feasible else {}
    )
    return {
        "structure_a_classic_rfm_like": {
            "feasible": classic_feasible,
            "method": "temporary strict tertiles for R/F/M candidates",
            "component_diagnostics": {"R": r_diag, "F": f_diag, "M": m_diag},
            "segments": classic_segments,
        },
        "structure_b_history_depth_first": {
            "feasible": True,
            "method": "fixed diagnostic history-depth states",
            "segments": _segments_from_labels(population, history_three),
        },
        "structure_c_binary_history": {
            "feasible": True,
            "method": "fixed diagnostic binary history states",
            "segments": _segments_from_labels(population, history_binary),
        },
        "structure_d_history_plus_monetary": {
            "feasible": bool(monetary_diag["strict_success"]),
            "method": "binary history state crossed with temporary strict monetary tertiles",
            "monetary_diagnostic": monetary_diag,
            "segments": (
                _segments_from_labels(population, combined)
                if monetary_diag["strict_success"]
                else {}
            ),
        },
    }


def _field_completeness(frame: pd.DataFrame, columns: Iterable[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for column in columns:
        if column in frame:
            item = {
                "valid_count": int(frame[column].notna().sum()),
                "missing_count": int(frame[column].isna().sum()),
            }
            valid = frame[column].dropna()
            if not valid.empty and valid.isin([True, False]).all():
                item["true_count"] = int(valid.eq(True).sum())  # noqa: E712
                item["false_count"] = int(valid.eq(False).sum())  # noqa: E712
            result[column] = item
    return result


def _subpopulation_audits(population: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    returning = population.loc[population["prior_episode_count"].ge(1)]
    first = population.loc[population["prior_episode_count"].eq(0)]
    returning_stats = _outcome_stats(returning, len(population))
    returning_stats.update(
        {
            "prior_episode_count_distribution": {
                str(_native(key)): int(value)
                for key, value in returning["prior_episode_count"].value_counts().sort_index().items()
            },
            "recency_candidates": {
                column: _numeric_summary(returning[column])
                for column in RECENCY_CANDIDATES
                if column in returning
            },
            "monetary_candidates": {
                column: _numeric_summary(returning[column], include_skewness=True)
                for column in MONETARY_CANDIDATES
                if column in returning
            },
            "previous_episode_field_completeness": _field_completeness(
                returning,
                (
                    "previous_episode_start_timestamp",
                    "previous_episode_completion_timestamp",
                    "previous_episode_item_price_total",
                    "previous_episode_freight_total",
                    "previous_episode_item_count",
                ),
            ),
            "delivery_experience_completeness": _field_completeness(
                returning,
                (
                    "index_episode_delivery_difference_complete",
                    "index_episode_actual_delivery_days",
                    "index_episode_max_delivery_difference_days",
                ),
            ),
        }
    )
    first_stats = _outcome_stats(first, len(population))
    first_stats.update(
        {
            "index_monetary_distribution": _numeric_summary(
                first["index_episode_item_price_total"], include_skewness=True
            ),
            "delivery_experience_distribution": (
                _numeric_summary(first["index_episode_actual_delivery_days"])
                if "index_episode_actual_delivery_days" in first
                else {}
            ),
            "previous_purchase_recency_structurally_unavailable": True,
            "frequency_variation_structurally_minimal": True,
            "missing_previous_episode_fields_expected": True,
        }
    )
    return returning_stats, first_stats


def _interaction_feasibility(segmentations: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for name, structure in segmentations.items():
        segments = structure["segments"]
        positives = [segment["positive_count"] for segment in segments.values()]
        sizes = [segment["observation_count"] for segment in segments.values()]
        output[name] = {
            "number_of_groups": len(segments),
            "smallest_segment_size": min(sizes) if sizes else None,
            "smallest_positive_count": min(positives) if positives else None,
            "median_positive_count": float(np.median(positives)) if positives else None,
            "groups_with_fewer_than_100_positives": sum(value < 100 for value in positives),
            "groups_with_fewer_than_50_positives": sum(value < 50 for value in positives),
            "groups_with_fewer_than_20_positives": sum(value < 20 for value in positives),
        }
    return output


def _correlation_diagnostics(population: pd.DataFrame) -> dict[str, Any]:
    columns = [column for column in CORRELATION_CANDIDATES if column in population]
    numeric = population[columns].apply(pd.to_numeric, errors="coerce")

    def matrix(method: str) -> dict[str, dict[str, float | None]]:
        values = numeric.corr(method=method)
        return {
            row: {column: _native(values.loc[row, column]) for column in columns}
            for row in columns
        }

    pearson = matrix("pearson")
    spearman = matrix("spearman")
    strong: list[dict[str, Any]] = []
    for method, values in (("pearson", pearson), ("spearman", spearman)):
        for left_index, left in enumerate(columns):
            for right in columns[left_index + 1 :]:
                correlation = values[left][right]
                if correlation is not None and abs(correlation) > 0.8:
                    strong.append(
                        {
                            "method": method,
                            "left": left,
                            "right": right,
                            "correlation": correlation,
                        }
                    )
    return {"pearson": pearson, "spearman": spearman, "strong_absolute_over_0_8": strong}


def analyze_rfm_feasibility(
    features: pd.DataFrame,
    expectations: PopulationExpectations = REAL_POPULATION_EXPECTATIONS,
) -> RFMFeasibilityResult:
    """Calculate Phase 2B diagnostics without modifying or segmenting the source artifact."""
    if PROHIBITED_PRODUCTION_COLUMNS.intersection(features.columns):
        raise ValueError("Phase 2A input unexpectedly contains production RFM columns")
    population = select_primary_population(features)
    analysis_population = validate_population(population, expectations)
    analysis_population["positive_rate"] = float(
        analysis_population["positive_count"] / analysis_population["observable_rows"]
    )

    history = _history_outcomes(population)
    frequency = _frequency_audit(population)
    recency = {
        column: _numeric_summary(population[column])
        for column in RECENCY_CANDIDATES
        if column in population
    }
    monetary = {
        column: _numeric_summary(population[column], include_skewness=True)
        for column in MONETARY_CANDIDATES
        if column in population
    }
    quantile_candidates = {
        **{column: "R" for column in recency},
        "prior_episode_count": "F",
        "cumulative_episode_count": "F",
        **{column: "M" for column in monetary},
    }
    quantiles = {
        column: {
            "component_family": family,
            "diagnostics": diagnostic_quantiles(population[column]),
        }
        for column, family in quantile_candidates.items()
    }
    segmentations = _candidate_segmentations(population)
    monetary_tertile_labels, monetary_tertile_diagnostic = _temporary_qcut_labels(
        population["index_episode_item_price_total"], 3
    )
    returning, first = _subpopulation_audits(population)
    interaction = _interaction_feasibility(segmentations)
    correlations = _correlation_diagnostics(population)
    positives = {
        "history_depth_coarse": {
            key: value["positive_count"] for key, value in history["coarse"].items()
        },
        "cumulative_episode_groups": {
            key: value["positive_count"]
            for key, value in frequency["cumulative_episode_groups"].items()
        },
        "candidate_monetary_tertiles": (
            _segments_from_labels(population, monetary_tertile_labels)
            if monetary_tertile_diagnostic["strict_success"]
            else {}
        ),
        "candidate_segmentations": {
            structure: {
                segment: stats["positive_count"]
                for segment, stats in details["segments"].items()
            }
            for structure, details in segmentations.items()
        },
    }
    classic = {
        "technical_feasibility": {
            "strict_tertile_structure_feasible": segmentations[
                "structure_a_classic_rfm_like"
            ]["feasible"],
            "frequency_tie_collapse_detected": any(
                not quantiles["prior_episode_count"]["diagnostics"][str(bins)][
                    "strict_success"
                ]
                for bins in (2, 3, 4, 5)
            ),
            "monetary_continuous_variation": monetary[
                "index_episode_item_price_total"
            ]["unique_value_count"]
            > 5,
        },
        "conceptual_suitability": {
            "latest_episode_candidate_confounded_with_delivery_timing": True,
            "frequency_dominated_by_first_purchase_state": frequency["concentration"][
                "cumulative_equals_1_percentage"
            ]
            > 50,
            "classic_rfm_validity_not_assumed": True,
        },
    }
    return RFMFeasibilityResult(
        analysis_population=analysis_population,
        history_depth_outcomes=history,
        frequency_feasibility=frequency,
        recency_feasibility=recency,
        monetary_feasibility=monetary,
        quantile_feasibility=quantiles,
        candidate_segmentations=segmentations,
        positive_event_distribution=positives,
        returning_customer_audit=returning,
        first_purchase_audit=first,
        interaction_feasibility=interaction,
        correlation_diagnostics=correlations,
        classic_rfm_feasibility=classic,
    )


def _format(value: Any) -> str:
    if value is None:
        return "—"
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


def _summary_table(summary: dict[str, Any]) -> list[str]:
    return _table(["Statistic", "Value"], [[key, value] for key, value in summary.items()])


def _segment_table(segments: dict[str, dict[str, Any]]) -> list[str]:
    return _table(
        ["Segment", "N", "%", "Positive", "Negative", "Positive rate", "Sparse flags"],
        [
            [
                name,
                values["observation_count"],
                values["population_percentage"],
                values["positive_count"],
                values["negative_count"],
                values["positive_rate"],
                ", ".join(key for key, flagged in values.get("flags", {}).items() if flagged)
                or "None",
            ]
            for name, values in segments.items()
        ],
    )


def render_rfm_feasibility_report(result: RFMFeasibilityResult) -> str:
    """Render diagnostics only; no temporary label is persisted."""
    lines = [
        "# Olist RFM Feasibility and Segmentation-Design Audit",
        "",
        "## 1. Purpose and evidence boundary",
        "",
        "This diagnostic assesses what segmentation structure the Brazilian Olist proxy data can empirically support. The Brazilian Olist proxy data do not establish Malaysian customer segments.",
        "",
        "**No final RFM definition or segmentation is selected in Phase 2B.**",
        "",
        "**Diagnostic quantile bins are exploratory only and are not production segmentation thresholds.**",
        "",
        "The dominant first-purchase population means conventional RFM assumptions must be assessed rather than assumed.",
        "",
        "## 2. Primary modelling population",
        "",
    ]
    lines += _summary_table(result.analysis_population)
    lines += ["", "## 3. Outcome by history depth", ""]
    lines += _segment_table(result.history_depth_outcomes["coarse"])
    lines += ["", "### Fine history-depth split", ""]
    lines += _segment_table(result.history_depth_outcomes["fine"])
    lines += ["", "## 4. Frequency feasibility", ""]
    for column in ("prior_episode_count", "cumulative_episode_count"):
        lines += [f"### `{column}`", ""]
        lines += _summary_table(result.frequency_feasibility[column]["summary"])
        lines += ["", f"Distribution: `{result.frequency_feasibility[column]['distribution']}`", ""]
    lines += ["### Cumulative episode groups", ""]
    lines += _segment_table(result.frequency_feasibility["cumulative_episode_groups"])
    lines += ["", "## 5. Recency candidate feasibility", ""]
    lines += [
        "`days_since_latest_episode_start` may primarily reflect the elapsed duration between the current purchase episode and its delivery-completion index rather than conventional customer recency. No candidate is labelled final RFM Recency.",
        "",
    ]
    for name, summary in result.recency_feasibility.items():
        lines += [f"### `{name}`", ""] + _summary_table(summary) + [""]
    lines += ["## 6. Monetary candidate feasibility", ""]
    for name, summary in result.monetary_feasibility.items():
        lines += [f"### `{name}`", ""] + _summary_table(summary) + [""]
    lines += ["## 7. Quantile/tie diagnostics", ""]
    for name, candidate in result.quantile_feasibility.items():
        lines += [f"### `{name}` ({candidate['component_family']})", ""]
        rows = []
        for bins, diagnostic in candidate["diagnostics"].items():
            drop = diagnostic["drop_diagnostic"]
            rows.append(
                [
                    bins,
                    diagnostic["strict_success"],
                    diagnostic["strict_actual_bins"],
                    diagnostic["duplicate_edge_condition"],
                    diagnostic["tie_problem"],
                    diagnostic["strict_bin_details"],
                    drop["actual_bins"],
                    drop["bin_details"],
                    diagnostic["strict_error"],
                ]
            )
        lines += _table(
            ["Requested", "Strict success", "Strict actual", "Duplicate edges", "Tie problem", "Strict bins", "Drop actual", "Drop bins", "Strict error"],
            rows,
        ) + [""]
    lines += ["## 8. Classic RFM technical feasibility", ""]
    lines += _summary_table(result.classic_rfm_feasibility["technical_feasibility"])
    lines += ["", "## 9. Classic RFM conceptual suitability", ""]
    lines += _summary_table(result.classic_rfm_feasibility["conceptual_suitability"])
    lines += [
        "",
        "Technical ability to create bins does not establish conceptual RFM validity. Frequency ties and the delivery-index interpretation of the latest-start timing candidate are assessed separately from monetary variation.",
        "",
        "## 10. Candidate segmentation structures",
        "",
    ]
    for name, structure in result.candidate_segmentations.items():
        lines += [f"### `{name}`", "", f"Feasible: {_format(structure['feasible'])}. Method: {structure['method']}", ""]
        if structure["segments"]:
            lines += _segment_table(structure["segments"]) + [""]
        else:
            lines += ["No segment table was produced because the requested diagnostic structure was not technically feasible.", ""]
    lines += ["## 11. Segment sample-size / positive-event audit", ""]
    lines += ["Sparse flags are descriptive only; no group is deleted or automatically merged.", ""]
    lines += ["Positive-event distributions: `" + str(result.positive_event_distribution) + "`", ""]
    lines += ["## 12. Returning-customer subpopulation", ""]
    returning_core = {
        key: result.returning_customer_audit[key]
        for key in ("observation_count", "positive_count", "negative_count", "positive_rate")
    }
    lines += _summary_table(returning_core)
    lines += ["", f"Prior-depth distribution: `{result.returning_customer_audit['prior_episode_count_distribution']}`", ""]
    lines += ["### Returning recency candidates", ""]
    for name, summary in result.returning_customer_audit["recency_candidates"].items():
        lines += [f"#### `{name}`", ""] + _summary_table(summary) + [""]
    lines += ["### Returning monetary candidates", ""]
    for name, summary in result.returning_customer_audit["monetary_candidates"].items():
        lines += [f"#### `{name}`", ""] + _summary_table(summary) + [""]
    lines += [f"Previous-field completeness: `{result.returning_customer_audit['previous_episode_field_completeness']}`", ""]
    lines += [f"Delivery completeness: `{result.returning_customer_audit['delivery_experience_completeness']}`", ""]
    lines += ["## 13. First-purchase subpopulation", ""]
    first_core = {
        key: result.first_purchase_audit[key]
        for key in ("observation_count", "positive_count", "negative_count", "positive_rate")
    }
    lines += _summary_table(first_core)
    lines += [
        "",
        "Conventional previous-purchase recency is structurally unavailable and conventional frequency variation is structurally minimal in this state. Missing previous-episode values are expected, not data errors.",
        "",
        "### First-purchase index monetary distribution",
        "",
    ]
    lines += _summary_table(result.first_purchase_audit["index_monetary_distribution"])
    lines += [
        "",
        "### First-purchase delivery-experience distribution",
        "",
    ]
    lines += _summary_table(result.first_purchase_audit["delivery_experience_distribution"])
    lines += [
        "",
        "## 14. Interaction feasibility",
        "",
    ]
    lines += _table(
        ["Structure", "Groups", "Smallest N", "Smallest positives", "Median positives", "Groups <100", "Groups <50", "Groups <20"],
        [
            [
                name,
                values["number_of_groups"],
                values["smallest_segment_size"],
                values["smallest_positive_count"],
                values["median_positive_count"],
                values["groups_with_fewer_than_100_positives"],
                values["groups_with_fewer_than_50_positives"],
                values["groups_with_fewer_than_20_positives"],
            ]
            for name, values in result.interaction_feasibility.items()
        ],
    )
    lines += ["", "## 15. Correlation / redundancy diagnostics", ""]
    lines += ["### Strong absolute correlations over 0.8", ""]
    strong = result.correlation_diagnostics["strong_absolute_over_0_8"]
    lines += _table(
        ["Method", "Variable A", "Variable B", "Correlation"],
        [[item["method"], item["left"], item["right"], item["correlation"]] for item in strong]
        or [["None", "—", "—", "—"]],
    )
    lines += [
        "",
        "Correlations are descriptive redundancy diagnostics. Variables are not automatically dropped, and correlation is not interpreted as a behavioural or causal effect.",
        "",
        "## 16. Methodological constraints",
        "",
        "No transformation, normalization, clipping, coefficient estimation, model fitting, calibration, or class balancing is performed. Candidate labels exist only during calculation and report rendering.",
        "",
        "## 17. Decisions deliberately deferred",
        "",
        "Final recency, frequency, and monetary definitions; thresholds; segment architecture; regression; calibration; and Phase 2C design remain unresolved.",
        "",
    ]
    return "\n".join(lines)


def write_rfm_feasibility_report(
    result: RFMFeasibilityResult, output_path: str | Path
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_rfm_feasibility_report(result), encoding="utf-8")
    return path


def run_rfm_feasibility(
    features: pd.DataFrame,
    output_path: str | Path,
    expectations: PopulationExpectations = REAL_POPULATION_EXPECTATIONS,
) -> RFMFeasibilityResult:
    """Validate, calculate, then write; validation failure leaves no report."""
    result = analyze_rfm_feasibility(features, expectations)
    write_rfm_feasibility_report(result, output_path)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/olist_historical_feature_foundation.csv"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("outputs/reports/olist_rfm_feasibility_audit.md"),
    )
    args = parser.parse_args(argv)
    try:
        features = load_historical_feature_foundation(args.input)
        run_rfm_feasibility(features, args.report)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"RFM feasibility audit failed: {exc}\n")
    print(f"RFM feasibility audit written to: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
