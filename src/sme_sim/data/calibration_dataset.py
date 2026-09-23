"""Phase 3A final calibration dataset and chronological validation design."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from sme_sim.config import load_yaml_config
from sme_sim.data.behavioural_feature_design import (
    aggregate_episode_relative_prices,
    build_category_relative_item_features,
    build_delivery_candidates,
    build_real_category_item_frame,
    build_simple_price_candidates,
)
from sme_sim.data.loader import OLIST_FILES, load_olist_table
from sme_sim.data.rfm_feasibility import (
    REAL_POPULATION_EXPECTATIONS,
    PopulationExpectations,
    load_historical_feature_foundation,
    select_primary_population,
    validate_population,
)


PRIMARY_FEATURES = (
    "category_log_relative_price",
    "signed_delivery_difference_days",
    "history_state_returning",
)
SENSITIVITY_PRICE_FEATURES = (
    "log_index_episode_item_price_total",
    "log_index_episode_total_paid_proxy",
)
SENSITIVITY_DELIVERY_FEATURES = (
    "delivery_late_only_days",
    "delivery_binary_late",
)
SENSITIVITY_OUTCOMES = ("repeat_within_90d", "repeat_within_270d")

CALIBRATION_COLUMNS = [
    "customer_unique_id",
    "episode_index",
    "index_timestamp",
    "history_state",
    "history_state_returning",
    "prior_episode_count",
    "category_log_relative_price",
    "signed_delivery_difference_days",
    "repeat_within_180d",
    "primary_outcome_observable",
    "full_followup_180d",
    "log_index_episode_item_price_total",
    "log_index_episode_total_paid_proxy",
    "delivery_late_only_days",
    "delivery_binary_late",
    "repeat_within_90d",
    "repeat_within_270d",
    "full_followup_90d",
    "full_followup_270d",
    "category_reference_min_prior_count_used",
    "category_reference_available",
    "category_reference_valid_item_count",
    "category_reference_minimum_observed_prior_count",
    "temporal_split",
]


@dataclass(frozen=True)
class CategoryReferenceDesign:
    statistic: str
    minimum_prior_observations: int
    episode_aggregation: str
    temporal_rule: str


@dataclass(frozen=True)
class TemporalValidationDesign:
    holdout_fraction: float
    outcome_horizon_days: int
    require_training_label_observable_before_holdout: bool


@dataclass(frozen=True)
class CalibrationDesign:
    primary_outcome: str
    primary_features: tuple[str, ...]
    category_reference: CategoryReferenceDesign
    temporal_validation: TemporalValidationDesign
    sensitivity_features: dict[str, tuple[str, ...]]
    sensitivity_outcomes: tuple[str, ...]

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> CalibrationDesign:
        _require_exact_keys(
            values,
            {
                "primary_outcome",
                "primary_features",
                "category_reference",
                "temporal_validation",
                "sensitivity_features",
                "sensitivity_outcomes",
            },
            "calibration design",
        )
        category = values.get("category_reference")
        temporal = values.get("temporal_validation")
        sensitivity = values.get("sensitivity_features")
        if not isinstance(category, Mapping):
            raise ValueError("category_reference must be a mapping")
        if not isinstance(temporal, Mapping):
            raise ValueError("temporal_validation must be a mapping")
        if not isinstance(sensitivity, Mapping):
            raise ValueError("sensitivity_features must be a mapping")
        _require_exact_keys(
            category,
            {
                "statistic",
                "minimum_prior_observations",
                "episode_aggregation",
                "temporal_rule",
            },
            "category_reference",
        )
        _require_exact_keys(
            temporal,
            {
                "holdout_fraction",
                "outcome_horizon_days",
                "require_training_label_observable_before_holdout",
            },
            "temporal_validation",
        )
        _require_exact_keys(
            sensitivity, {"price", "delivery"}, "sensitivity_features"
        )

        design = cls(
            primary_outcome=_required_string(values, "primary_outcome"),
            primary_features=_required_string_tuple(values, "primary_features"),
            category_reference=CategoryReferenceDesign(
                statistic=_required_string(category, "statistic"),
                minimum_prior_observations=_required_int(
                    category, "minimum_prior_observations"
                ),
                episode_aggregation=_required_string(
                    category, "episode_aggregation"
                ),
                temporal_rule=_required_string(category, "temporal_rule"),
            ),
            temporal_validation=TemporalValidationDesign(
                holdout_fraction=_required_float(temporal, "holdout_fraction"),
                outcome_horizon_days=_required_int(
                    temporal, "outcome_horizon_days"
                ),
                require_training_label_observable_before_holdout=_required_bool(
                    temporal, "require_training_label_observable_before_holdout"
                ),
            ),
            sensitivity_features={
                "price": _required_string_tuple(sensitivity, "price"),
                "delivery": _required_string_tuple(sensitivity, "delivery"),
            },
            sensitivity_outcomes=_required_string_tuple(
                values, "sensitivity_outcomes"
            ),
        )
        design._validate()
        return design

    @classmethod
    def from_yaml(cls, path: str | Path) -> CalibrationDesign:
        return cls.from_mapping(load_yaml_config(path))

    def _validate(self) -> None:
        errors: list[str] = []
        if self.primary_outcome != "repeat_within_180d":
            errors.append("primary_outcome must be repeat_within_180d")
        if self.primary_features != PRIMARY_FEATURES:
            errors.append(f"primary_features must be {list(PRIMARY_FEATURES)}")
        reference = self.category_reference
        if reference.statistic != "median":
            errors.append("category_reference.statistic must be median")
        if reference.minimum_prior_observations != 5:
            errors.append("category_reference.minimum_prior_observations must be 5")
        if reference.episode_aggregation != "median":
            errors.append("category_reference.episode_aggregation must be median")
        if reference.temporal_rule != "strictly_prior_episode_start":
            errors.append(
                "category_reference.temporal_rule must be strictly_prior_episode_start"
            )
        validation = self.temporal_validation
        if validation.holdout_fraction != 0.20:
            errors.append("temporal_validation.holdout_fraction must be 0.20")
        if validation.outcome_horizon_days != 180:
            errors.append("temporal_validation.outcome_horizon_days must be 180")
        if not validation.require_training_label_observable_before_holdout:
            errors.append(
                "temporal_validation must require training labels before holdout"
            )
        if self.sensitivity_features["price"] != SENSITIVITY_PRICE_FEATURES:
            errors.append(
                "sensitivity_features.price must contain the frozen price alternatives"
            )
        if self.sensitivity_features["delivery"] != SENSITIVITY_DELIVERY_FEATURES:
            errors.append(
                "sensitivity_features.delivery must contain the frozen delivery alternatives"
            )
        if self.sensitivity_outcomes != SENSITIVITY_OUTCOMES:
            errors.append(
                "sensitivity_outcomes must contain the frozen 90-day and 270-day outcomes"
            )
        if errors:
            raise ValueError("Invalid calibration design: " + "; ".join(errors))


def _require_exact_keys(
    values: Mapping[str, Any], expected: set[str], section: str
) -> None:
    actual = set(values)
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if missing or unknown:
        details: list[str] = []
        if missing:
            details.append(f"missing keys: {missing}")
        if unknown:
            details.append(f"unknown keys: {unknown}")
        raise ValueError(f"Invalid {section}: " + "; ".join(details))


def _required_string(values: Mapping[str, Any], field: str) -> str:
    value = values[field]
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _required_string_tuple(values: Mapping[str, Any], field: str) -> tuple[str, ...]:
    value = values[field]
    if not isinstance(value, (list, tuple)) or not all(
        isinstance(item, str) and item for item in value
    ):
        raise ValueError(f"{field} must be a list of non-empty strings")
    return tuple(value)


def _required_int(values: Mapping[str, Any], field: str) -> int:
    value = values[field]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    return value


def _required_float(values: Mapping[str, Any], field: str) -> float:
    value = values[field]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    return float(value)


def _required_bool(values: Mapping[str, Any], field: str) -> bool:
    value = values[field]
    if not isinstance(value, bool):
        raise ValueError(f"{field} must be boolean")
    return value


@dataclass(frozen=True)
class CalibrationDatasetResult:
    dataset: pd.DataFrame
    source_population: dict[str, Any]
    category_reference: dict[str, Any]
    complete_case_population: dict[str, Any]
    history_state: dict[str, Any]
    feature_distributions: dict[str, Any]
    sensitivity_fields: dict[str, Any]
    holdout_start_timestamp: pd.Timestamp
    temporal_splits: dict[str, Any]
    temporal_validation: dict[str, Any]
    customer_overlap: dict[str, Any]
    leakage_checks: dict[str, bool]
    exclusions_by_calendar_month: list[dict[str, Any]]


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


def _numeric_summary(series: pd.Series) -> dict[str, Any]:
    values = pd.to_numeric(series, errors="coerce")
    valid = values.dropna()
    return {
        "valid_count": int(valid.size),
        "missing_count": int(values.isna().sum()),
        "mean": _native(valid.mean()),
        "median": _native(valid.median()),
        "standard_deviation": _native(valid.std()),
        "minimum": _native(valid.min()),
        "maximum": _native(valid.max()),
        "percentile_25": _native(valid.quantile(0.25)),
        "percentile_75": _native(valid.quantile(0.75)),
        "percentile_90": _native(valid.quantile(0.90)),
        "percentile_95": _native(valid.quantile(0.95)),
        "percentile_99": _native(valid.quantile(0.99)),
    }


def _class_summary(frame: pd.DataFrame) -> dict[str, Any]:
    labels = pd.to_numeric(frame["repeat_within_180d"], errors="coerce")
    count = int(len(frame))
    positives = int(labels.eq(1).sum())
    return {
        "observation_count": count,
        "positive_count": positives,
        "negative_count": int(labels.eq(0).sum()),
        "positive_rate": float(positives / count) if count else None,
    }


def build_production_category_features(
    category_items: pd.DataFrame, minimum_prior: int = 5
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reuse Phase 2C helpers and apply the frozen production reliability rule."""
    if minimum_prior != 5:
        raise ValueError("Production minimum category reference count must remain 5")
    enriched = build_category_relative_item_features(category_items)
    eligible = (
        enriched["category_reference_available"].eq(True)  # noqa: E712
        & enriched["prior_category_observation_count"].ge(minimum_prior).fillna(False)
    )
    enriched = enriched.copy()
    enriched["category_reference_meets_minimum"] = eligible
    enriched["item_log_relative_price"] = enriched["item_log_relative_price"].where(
        eligible
    )

    episodes = aggregate_episode_relative_prices(enriched)
    episodes = episodes.rename(
        columns={"episode_median_log_relative_price": "category_log_relative_price"}
    )
    keys = ["customer_unique_id", "episode_index"]
    contributing = enriched.loc[eligible]
    counts = (
        contributing.groupby(keys, sort=False)["prior_category_observation_count"]
        .agg(
            category_reference_minimum_observed_prior_count="min",
            category_reference_maximum_observed_prior_count="max",
        )
        .reset_index()
    )
    episodes = episodes.merge(counts, on=keys, how="left", validate="one_to_one")
    episodes["category_reference_available"] = episodes[
        "category_log_relative_price"
    ].notna()
    episodes["category_reference_min_prior_count_used"] = pd.array(
        np.where(episodes["category_reference_available"], minimum_prior, pd.NA),
        dtype="Int64",
    )
    episodes["category_reference_valid_item_count"] = pd.array(
        episodes["episode_valid_relative_item_count"], dtype="Int64"
    )
    episodes["category_reference_minimum_observed_prior_count"] = pd.array(
        episodes["category_reference_minimum_observed_prior_count"], dtype="Int64"
    )
    return enriched, episodes


def build_calibration_candidates(
    population: pd.DataFrame,
    episode_category_features: pd.DataFrame,
    minimum_prior: int = 5,
) -> pd.DataFrame:
    """Attach only frozen primary and declared sensitivity fields."""
    frame = population.copy(deep=True)
    frame["index_timestamp"] = pd.to_datetime(
        frame["index_timestamp"], errors="raise", format="mixed"
    )
    prices = build_simple_price_candidates(frame)
    delivery = build_delivery_candidates(frame)
    frame["history_state"] = prices["history_state"]
    frame["history_state_returning"] = pd.array(
        frame["history_state"].eq("returning").astype(int), dtype="Int64"
    )
    frame["log_index_episode_item_price_total"] = prices[
        "log_index_episode_item_price_total"
    ]
    frame["log_index_episode_total_paid_proxy"] = prices[
        "log_index_episode_total_paid_proxy"
    ]
    frame["signed_delivery_difference_days"] = delivery[
        "signed_delivery_difference_days"
    ]
    frame["delivery_late_only_days"] = delivery["late_only_penalty_days"]
    frame["delivery_binary_late"] = delivery["binary_late"]

    category_columns = [
        "customer_unique_id",
        "episode_index",
        "category_log_relative_price",
        "category_reference_available",
        "category_reference_valid_item_count",
        "category_reference_min_prior_count_used",
        "category_reference_minimum_observed_prior_count",
    ]
    available = [name for name in category_columns if name in episode_category_features]
    frame = frame.merge(
        episode_category_features[available],
        on=["customer_unique_id", "episode_index"],
        how="left",
        validate="one_to_one",
    )
    frame["category_reference_available"] = frame[
        "category_log_relative_price"
    ].notna()
    for name in (
        "category_reference_valid_item_count",
        "category_reference_min_prior_count_used",
        "category_reference_minimum_observed_prior_count",
    ):
        frame[name] = pd.array(frame[name], dtype="Int64")

    expected_returning = pd.to_numeric(
        frame["prior_episode_count"], errors="raise"
    ).ge(1)
    if not frame["history_state_returning"].astype(bool).eq(expected_returning).all():
        raise AssertionError(
            "history_state_returning must equal 1 iff prior_episode_count >= 1"
        )
    if minimum_prior != 5:
        raise ValueError("Production minimum category reference count must remain 5")
    return frame


def select_complete_cases(candidates: pd.DataFrame) -> pd.DataFrame:
    required = ["repeat_within_180d", *PRIMARY_FEATURES]
    missing = sorted(set(required).difference(candidates.columns))
    if missing:
        raise ValueError(f"Calibration candidates are missing required columns: {missing}")
    valid = candidates[required].notna().all(axis=1)
    return candidates.loc[valid].copy(deep=True)


def derive_holdout_start(
    index_timestamps: pd.Series, holdout_fraction: float = 0.20
) -> pd.Timestamp:
    """Derive the boundary from timestamps alone, preserving timestamp ties."""
    if not 0 < holdout_fraction < 1:
        raise ValueError("holdout_fraction must be strictly between zero and one")
    timestamps = pd.to_datetime(index_timestamps, errors="raise", format="mixed")
    if timestamps.empty or timestamps.isna().any():
        raise ValueError("Complete-case index timestamps must be non-missing")
    ordered = timestamps.sort_values(kind="mergesort").reset_index(drop=True)
    position = min(int(np.floor(len(ordered) * (1 - holdout_fraction))), len(ordered) - 1)
    return pd.Timestamp(ordered.iloc[position])


def assign_temporal_split(
    complete_cases: pd.DataFrame,
    holdout_start: pd.Timestamp,
    outcome_horizon_days: int = 180,
) -> pd.DataFrame:
    frame = complete_cases.copy(deep=True)
    timestamps = pd.to_datetime(frame["index_timestamp"], errors="raise", format="mixed")
    holdout_start = pd.Timestamp(holdout_start)
    label_end = timestamps + pd.to_timedelta(outcome_horizon_days, unit="D")
    holdout = timestamps.ge(holdout_start)
    train = timestamps.lt(holdout_start) & label_end.le(holdout_start)
    frame["temporal_split"] = np.select(
        [train, holdout], ["train", "holdout"], default="purged"
    )
    return frame


def validate_temporal_split(
    assigned: pd.DataFrame,
    holdout_start: pd.Timestamp,
    outcome_horizon_days: int = 180,
) -> dict[str, bool]:
    timestamps = pd.to_datetime(assigned["index_timestamp"], errors="raise", format="mixed")
    labels = assigned["temporal_split"].astype("string")
    allowed = {"train", "purged", "holdout"}
    if not set(labels.dropna().unique()).issubset(allowed):
        raise AssertionError("temporal_split contains an unsupported assignment")
    if labels.isna().any():
        raise AssertionError("temporal_split assignments must be exhaustive")

    train = labels.eq("train")
    holdout = labels.eq("holdout")
    purged = labels.eq("purged")
    label_end = timestamps + pd.to_timedelta(outcome_horizon_days, unit="D")
    expected = pd.Series(
        np.select(
            [timestamps.lt(holdout_start) & label_end.le(holdout_start), timestamps.ge(holdout_start)],
            ["train", "holdout"],
            default="purged",
        ),
        index=assigned.index,
        dtype="string",
    )
    if not labels.eq(expected).all():
        raise AssertionError(
            "Temporal assignments do not match the exact chronological rule; "
            "a training row, purged row, or holdout row is misassigned"
        )
    train_valid = (
        label_end.loc[train]
    ).le(holdout_start).all()
    holdout_valid = timestamps.loc[holdout].ge(holdout_start).all()
    if not train_valid:
        raise AssertionError(
            "At least one training row's 180-day label is unavailable at holdout start"
        )
    if not holdout_valid:
        raise AssertionError("At least one holdout row starts before holdout start")
    exhaustive = bool((train | purged | holdout).all())
    if not exhaustive:
        raise AssertionError("Temporal assignments are not exhaustive")
    return {
        "train_labels_observable_by_holdout": True,
        "holdout_at_or_after_boundary": True,
        "purged_excluded_from_train_and_holdout": bool(
            ~(purged & (train | holdout)).any()
        ),
        "assignments_mutually_exclusive": True,
        "assignments_exhaustive": exhaustive,
        "no_random_split": True,
    }


def _split_summary(frame: pd.DataFrame) -> dict[str, Any]:
    result = _class_summary(frame)
    timestamps = pd.to_datetime(frame["index_timestamp"], errors="coerce")
    result.update(
        {
            "earliest_index_timestamp": _native(timestamps.min()),
            "latest_index_timestamp": _native(timestamps.max()),
        }
    )
    return result


def _history_exclusion_summary(
    population: pd.DataFrame, excluded: pd.Series
) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for state in ("first_purchase", "returning"):
        state_mask = population["history_state"].eq(state)
        source_count = int(state_mask.sum())
        retained_count = int((state_mask & ~excluded).sum())
        result[state] = {
            "source_count": source_count,
            "excluded_count": int((state_mask & excluded).sum()),
            "retained_count": retained_count,
            "coverage_percentage": (
                float(retained_count / source_count * 100) if source_count else None
            ),
        }
    return result


def analyze_calibration_dataset(
    historical_features: pd.DataFrame,
    category_items: pd.DataFrame,
    design: CalibrationDesign,
    expectations: PopulationExpectations = REAL_POPULATION_EXPECTATIONS,
) -> CalibrationDatasetResult:
    population = select_primary_population(historical_features)
    source_summary = validate_population(population, expectations)
    enriched_items, category_episodes = build_production_category_features(
        category_items, design.category_reference.minimum_prior_observations
    )
    candidates = build_calibration_candidates(
        population,
        category_episodes,
        design.category_reference.minimum_prior_observations,
    )
    complete = select_complete_cases(candidates)
    if complete.empty:
        raise ValueError("The primary complete-case calibration population is empty")

    holdout_start = derive_holdout_start(
        complete["index_timestamp"], design.temporal_validation.holdout_fraction
    )
    assigned = assign_temporal_split(
        complete,
        holdout_start,
        design.temporal_validation.outcome_horizon_days,
    )
    leakage_checks = validate_temporal_split(
        assigned,
        holdout_start,
        design.temporal_validation.outcome_horizon_days,
    )

    excluded = ~candidates.index.isin(complete.index)
    excluded_frame = candidates.loc[excluded]
    excluded_labels = pd.to_numeric(
        excluded_frame["repeat_within_180d"], errors="coerce"
    )
    valid_category = candidates["category_log_relative_price"].notna()
    category_reference = {
        "minimum_prior_observations": design.category_reference.minimum_prior_observations,
        "source_rows": int(len(candidates)),
        "valid_rows": int(valid_category.sum()),
        "excluded_rows": int((~valid_category).sum()),
        "coverage_percentage": float(valid_category.mean() * 100),
        "excluded_positive_count": int(
            candidates.loc[~valid_category, "repeat_within_180d"].eq(1).sum()
        ),
        "excluded_negative_count": int(
            candidates.loc[~valid_category, "repeat_within_180d"].eq(0).sum()
        ),
        "by_history_state": _history_exclusion_summary(candidates, ~valid_category),
        "valid_item_count": int(
            enriched_items["category_reference_meets_minimum"].sum()
        ),
    }
    complete_summary = _class_summary(complete)
    complete_summary.update(
        {
            "excluded_count": int(len(candidates) - len(complete)),
            "retained_percentage": float(len(complete) / len(candidates) * 100),
            "excluded_positive_count": int(excluded_labels.eq(1).sum()),
            "excluded_negative_count": int(excluded_labels.eq(0).sum()),
            "exclusions_by_history_state": _history_exclusion_summary(
                candidates, pd.Series(excluded, index=candidates.index)
            ),
        }
    )

    calendar = candidates.assign(
        calendar_month=pd.to_datetime(candidates["index_timestamp"]).dt.to_period("M").astype(str),
        excluded=excluded,
    )
    calendar_rows = [
        {
            "calendar_month": month,
            "source_count": int(len(group)),
            "excluded_count": int(group["excluded"].sum()),
            "retained_count": int((~group["excluded"]).sum()),
        }
        for month, group in calendar.groupby("calendar_month", sort=True)
    ]

    temporal_splits = {
        name: _split_summary(assigned.loc[assigned["temporal_split"].eq(name)])
        for name in ("train", "purged", "holdout")
    }
    train_positives = temporal_splits["train"]["positive_count"]
    holdout_positives = temporal_splits["holdout"]["positive_count"]
    purge_count = temporal_splits["purged"]["observation_count"]
    temporal_validation = {
        "holdout_fraction_rule": design.temporal_validation.holdout_fraction,
        "outcome_horizon_days": design.temporal_validation.outcome_horizon_days,
        "purge_percentage": float(purge_count / len(assigned) * 100),
        "train_fewer_than_500_positives": train_positives < 500,
        "holdout_fewer_than_100_positives": holdout_positives < 100,
        **leakage_checks,
    }

    train_customers = set(
        assigned.loc[assigned["temporal_split"].eq("train"), "customer_unique_id"]
    )
    holdout_customers = set(
        assigned.loc[assigned["temporal_split"].eq("holdout"), "customer_unique_id"]
    )
    customer_overlap = {
        "unique_train_customers": len(train_customers),
        "unique_holdout_customers": len(holdout_customers),
        "customers_in_both_train_and_holdout": len(train_customers & holdout_customers),
    }
    history_state = {
        state: _class_summary(assigned.loc[assigned["history_state"].eq(state)])
        for state in ("first_purchase", "returning")
    }
    feature_distributions = {
        name: _numeric_summary(assigned[name]) for name in PRIMARY_FEATURES
    }
    sensitivity_fields = {
        "price": list(design.sensitivity_features["price"]),
        "delivery": list(design.sensitivity_features["delivery"]),
        "outcomes": list(design.sensitivity_outcomes),
    }
    leakage_checks.update(
        {
            "category_reference_strictly_prior": bool(
                enriched_items.loc[
                    enriched_items["category_reference_meets_minimum"],
                    "latest_prior_category_timestamp",
                ].lt(
                    enriched_items.loc[
                        enriched_items["category_reference_meets_minimum"],
                        "episode_start_timestamp",
                    ]
                ).all()
            ),
            "category_minimum_prior_count_enforced": bool(
                enriched_items.loc[
                    enriched_items["category_reference_meets_minimum"],
                    "prior_category_observation_count",
                ].ge(5).all()
            ),
            "history_state_encoding_consistent": bool(
                assigned["history_state_returning"].astype(bool).eq(
                    assigned["prior_episode_count"].ge(1)
                ).all()
            ),
            "outcomes_not_used_for_holdout_boundary": True,
        }
    )
    output = assigned.loc[:, CALIBRATION_COLUMNS].sort_values(
        ["index_timestamp", "customer_unique_id", "episode_index"], kind="mergesort"
    ).reset_index(drop=True)
    return CalibrationDatasetResult(
        dataset=output,
        source_population=source_summary,
        category_reference=category_reference,
        complete_case_population=complete_summary,
        history_state=history_state,
        feature_distributions=feature_distributions,
        sensitivity_fields=sensitivity_fields,
        holdout_start_timestamp=holdout_start,
        temporal_splits=temporal_splits,
        temporal_validation=temporal_validation,
        customer_overlap=customer_overlap,
        leakage_checks=leakage_checks,
        exclusions_by_calendar_month=calendar_rows,
    )


def _format(value: Any) -> str:
    if value is None:
        return "—"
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
    return _table(["Statistic", "Value"], [[key, value] for key, value in values.items()])


def render_calibration_dataset_report(result: CalibrationDatasetResult) -> str:
    lines = [
        "# Olist Calibration Dataset Audit",
        "",
        "## 1. Purpose and evidence boundary",
        "",
        "The Brazilian Olist dataset is used as proxy calibration data and does not establish Malaysian behavioural coefficients.",
        "",
        "**The primary calibration model has not yet been fitted.**",
        "",
        "## 2. Frozen calibration specification",
        "",
        "Primary outcome: `repeat_within_180d`. Primary predictors: `category_log_relative_price`, `signed_delivery_difference_days`, and `history_state_returning`.",
        "",
        "## 3. Source population invariants",
        "",
    ]
    lines += _mapping_table(result.source_population)
    lines += [
        "",
        "## 4. Production category-relative price construction",
        "",
        "Production values reuse the tested Phase 2C strictly-prior category helper, require at least five prior category observations, and take the episode median. Current, simultaneous, and future items are excluded; no fallback or imputation is used.",
        "",
        "## 5. Category-reference coverage",
        "",
    ]
    lines += _mapping_table(result.category_reference)
    lines += ["", "## 6. Complete-case exclusions", ""]
    lines += _mapping_table(
        {
            key: value
            for key, value in result.complete_case_population.items()
            if key.startswith("excluded")
        }
    )
    lines += [""] + _table(
        ["Month", "Source", "Excluded", "Retained"],
        [
            [
                row["calendar_month"],
                row["source_count"],
                row["excluded_count"],
                row["retained_count"],
            ]
            for row in result.exclusions_by_calendar_month
        ],
    )
    lines += ["", "## 7. Final calibration population", ""]
    lines += _mapping_table(result.complete_case_population)
    lines += ["", "## 8. Final class balance", ""]
    lines += _mapping_table(
        {
            key: result.complete_case_population[key]
            for key in ("positive_count", "negative_count", "positive_rate")
        }
    )
    lines += ["", "## 9. Frozen history-state encoding", ""]
    lines += _table(
        ["State", "N", "Positive", "Negative", "Positive rate"],
        [
            [
                state,
                values["observation_count"],
                values["positive_count"],
                values["negative_count"],
                values["positive_rate"],
            ]
            for state, values in result.history_state.items()
        ],
    )
    lines += ["", "## 10. Primary feature distributions", ""]
    for name, values in result.feature_distributions.items():
        lines += [f"### `{name}`", ""] + _mapping_table(values) + [""]
    lines += ["## 11. Sensitivity features retained", ""]
    lines += _mapping_table(result.sensitivity_fields)
    lines += [
        "",
        "## 12. Temporal validation design",
        "",
        "The temporal split is chronological; no random split is used for the primary validation design.",
        "",
        "Training rows are required to have their complete 180-day outcome observable by the start of the holdout period.",
        "",
        "A holdout row may use category history that is strictly earlier than its own event time, including earlier transactions within the holdout calendar period. It may never use observations from its own or a future timestamp.",
        "",
        "## 13. Holdout-start timestamp",
        "",
        f"`{result.holdout_start_timestamp.isoformat()}`",
        "",
        "## 14. Train/purged/holdout counts",
        "",
    ]
    lines += _table(
        ["Split", "N", "Positive", "Negative", "Positive rate", "Earliest", "Latest"],
        [
            [
                name,
                values["observation_count"],
                values["positive_count"],
                values["negative_count"],
                values["positive_rate"],
                values["earliest_index_timestamp"],
                values["latest_index_timestamp"],
            ]
            for name, values in result.temporal_splits.items()
        ],
    )
    lines += ["", "## 15. Train/purged/holdout positive counts", ""]
    lines += _table(
        ["Split", "Positive count"],
        [[name, values["positive_count"]] for name, values in result.temporal_splits.items()],
    )
    lines += [
        "",
        "## 16. Purge impact",
        "",
        "The purged temporal-gap observations are excluded from both primary training and holdout evaluation.",
        "",
    ]
    lines += _mapping_table(result.temporal_validation)
    lines += ["", "## 17. Customer overlap across train/holdout", ""]
    lines += _mapping_table(result.customer_overlap)
    lines += ["", "## 18. Leakage checks", ""]
    lines += _table(
        ["Check", "Passed"], [[name, passed] for name, passed in result.leakage_checks.items()]
    )
    lines += ["", "## 19. Dataset schema", ""]
    lines += _table(["Position", "Column"], [[index + 1, name] for index, name in enumerate(CALIBRATION_COLUMNS)])
    lines += [
        "",
        "## 20. Decisions deferred to Phase 3B",
        "",
        "Regression fitting, coefficient estimation, standardization, model evaluation, sensitivity models, and simulation remain deferred. Low positive-count flags do not change the frozen 20% boundary; they require review before Phase 3B.",
        "",
    ]
    return "\n".join(lines)


def write_calibration_dataset(frame: pd.DataFrame, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.loc[:, CALIBRATION_COLUMNS].to_csv(path, index=False)
    return path


def write_calibration_dataset_report(
    result: CalibrationDatasetResult, output_path: str | Path
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_calibration_dataset_report(result), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/olist_historical_feature_foundation.csv"),
    )
    parser.add_argument(
        "--temporal-index", type=Path, default=Path("data/processed/olist_temporal_index.csv")
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--config", type=Path, default=Path("configs/calibration_design.yaml")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/processed/olist_calibration_dataset.csv")
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("outputs/reports/olist_calibration_dataset_audit.md"),
    )
    args = parser.parse_args(argv)
    try:
        design = CalibrationDesign.from_yaml(args.config)
        features = load_historical_feature_foundation(args.input)
        temporal = pd.read_csv(args.temporal_index, low_memory=False)
        order_items = load_olist_table(args.data_dir, OLIST_FILES["order_items"])
        products = load_olist_table(args.data_dir, OLIST_FILES["products"])
        category_items = build_real_category_item_frame(temporal, order_items, products)
        result = analyze_calibration_dataset(features, category_items, design)
        write_calibration_dataset(result.dataset, args.output)
        write_calibration_dataset_report(result, args.report)
    except (FileNotFoundError, ValueError, AssertionError) as exc:
        parser.exit(2, f"Calibration-dataset construction failed: {exc}\n")
    print(f"Calibration dataset written to: {args.output}")
    print(f"Calibration dataset audit written to: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
