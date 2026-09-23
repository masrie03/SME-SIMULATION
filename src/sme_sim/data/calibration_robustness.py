"""Phase 3C pre-specified robustness and coefficient-stability analysis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from sme_sim.config import load_yaml_config


PRICE_ALTERNATIVES = {
    "A0": "category_log_relative_price",
    "A1": "log_index_episode_item_price_total",
    "A2": "log_index_episode_total_paid_proxy",
}
DELIVERY_ALTERNATIVES = {
    "B0": "signed_delivery_difference_days",
    "B1": "delivery_late_only_days",
    "B2": "delivery_binary_late",
}
OUTCOME_HORIZONS = {"C90": 90, "C180": 180, "C270": 270}
HORIZON_COHORTS = ("native", "common_270_observable")
TEMPORAL_FRACTIONS = (0.10, 0.15, 0.20, 0.25)
APPROVED_OUTPUT_COLUMNS = (
    "dimension",
    "specification_id",
    "is_anchor",
    "cohort_type",
    "outcome",
    "outcome_horizon_days",
    "price_feature",
    "delivery_feature",
    "holdout_fraction",
)


@dataclass(frozen=True)
class SensitivitySpecification:
    dimension: str
    specification_id: str
    cohort_type: str
    price_feature: str
    delivery_feature: str
    outcome: str
    outcome_horizon_days: int
    holdout_fraction: float
    is_anchor: bool = False


@dataclass(frozen=True)
class RobustnessDesign:
    anchor: SensitivitySpecification
    price_alternatives: dict[str, str]
    delivery_alternatives: dict[str, str]
    outcome_horizons: dict[str, int]
    horizon_cohorts: tuple[str, ...]
    temporal_holdout_fractions: tuple[float, ...]
    cluster_variable: str
    estimator: str
    class_rebalancing: str
    standardization: str
    random_split: bool
    threshold_tuning: str
    interactions: str
    full_data_refit: bool
    automatic_selection: bool
    log_loss_epsilon: float
    calibration_logit_epsilon: float
    anchor_rtol: float
    anchor_atol: float
    protected_inputs: dict[str, str]

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "RobustnessDesign":
        expected = {
            "anchor",
            "price_alternatives",
            "delivery_alternatives",
            "outcome_horizons",
            "horizon_cohorts",
            "temporal_holdout_fractions",
            "cluster_variable",
            "estimator",
            "class_rebalancing",
            "standardization",
            "random_split",
            "threshold_tuning",
            "interactions",
            "full_data_refit",
            "automatic_selection",
            "numerics",
            "protected_inputs",
        }
        errors: list[str] = []
        missing = sorted(expected - set(values))
        unknown = sorted(set(values) - expected)
        if missing:
            errors.append(f"missing keys: {missing}")
        if unknown:
            errors.append(f"unknown keys: {unknown}")
        if errors:
            raise ValueError("Invalid robustness design: " + "; ".join(errors))

        anchor_values = values["anchor"]
        anchor_expected = {
            "specification_id": "M1_A0_B0_C180_T20",
            "price_feature": PRICE_ALTERNATIVES["A0"],
            "delivery_feature": DELIVERY_ALTERNATIVES["B0"],
            "outcome": "repeat_within_180d",
            "outcome_horizon_days": 180,
            "holdout_fraction": 0.20,
        }
        if not isinstance(anchor_values, Mapping):
            raise ValueError("Invalid robustness design: anchor must be a mapping")
        if dict(anchor_values) != anchor_expected:
            errors.append("anchor must equal the frozen M1 A0/B0/C180/T20 specification")

        frozen = {
            "price_alternatives": PRICE_ALTERNATIVES,
            "delivery_alternatives": DELIVERY_ALTERNATIVES,
            "outcome_horizons": OUTCOME_HORIZONS,
            "horizon_cohorts": list(HORIZON_COHORTS),
            "temporal_holdout_fractions": list(TEMPORAL_FRACTIONS),
            "cluster_variable": "customer_unique_id",
            "estimator": "ordinary_mle_logit",
            "class_rebalancing": "none",
            "standardization": "none",
            "random_split": False,
            "threshold_tuning": "none",
            "interactions": "none",
            "full_data_refit": False,
            "automatic_selection": False,
        }
        for field, expected_value in frozen.items():
            if values[field] != expected_value:
                errors.append(f"{field} must be {expected_value!r}")

        numerics = values["numerics"]
        expected_numerics = {
            "log_loss_epsilon": 1e-15,
            "calibration_logit_epsilon": 1e-12,
            "anchor_rtol": 1e-9,
            "anchor_atol": 1e-12,
        }
        if not isinstance(numerics, Mapping):
            errors.append("numerics must be a mapping")
            numerics = {}
        else:
            if set(numerics) != set(expected_numerics):
                errors.append("numerics must contain exactly the approved fields")
            for field, expected_value in expected_numerics.items():
                if numerics.get(field) != expected_value:
                    errors.append(f"{field} must be {expected_value!r}")
        protected = values["protected_inputs"]
        if not isinstance(protected, Mapping) or not protected or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in protected.items()
        ):
            errors.append("protected_inputs must be a non-empty string mapping")
        if errors:
            raise ValueError("Invalid robustness design: " + "; ".join(errors))

        anchor = SensitivitySpecification(
            dimension="anchor",
            cohort_type="frozen_phase3b",
            is_anchor=True,
            **anchor_expected,
        )
        return cls(
            anchor=anchor,
            price_alternatives=dict(values["price_alternatives"]),
            delivery_alternatives=dict(values["delivery_alternatives"]),
            outcome_horizons=dict(values["outcome_horizons"]),
            horizon_cohorts=tuple(values["horizon_cohorts"]),
            temporal_holdout_fractions=tuple(
                float(value) for value in values["temporal_holdout_fractions"]
            ),
            cluster_variable=values["cluster_variable"],
            estimator=values["estimator"],
            class_rebalancing=values["class_rebalancing"],
            standardization=values["standardization"],
            random_split=values["random_split"],
            threshold_tuning=values["threshold_tuning"],
            interactions=values["interactions"],
            full_data_refit=values["full_data_refit"],
            automatic_selection=values["automatic_selection"],
            log_loss_epsilon=float(numerics["log_loss_epsilon"]),
            calibration_logit_epsilon=float(numerics["calibration_logit_epsilon"]),
            anchor_rtol=float(numerics["anchor_rtol"]),
            anchor_atol=float(numerics["anchor_atol"]),
            protected_inputs=dict(protected),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RobustnessDesign":
        return cls.from_mapping(load_yaml_config(path))


def load_robustness_design(path: str | Path) -> RobustnessDesign:
    return RobustnessDesign.from_yaml(path)


def _spec(
    design: RobustnessDesign,
    *,
    dimension: str,
    specification_id: str,
    cohort_type: str = "frozen_phase3b",
    price_feature: str | None = None,
    delivery_feature: str | None = None,
    outcome_horizon_days: int | None = None,
    holdout_fraction: float | None = None,
    is_anchor: bool = False,
) -> SensitivitySpecification:
    horizon = outcome_horizon_days or design.anchor.outcome_horizon_days
    return SensitivitySpecification(
        dimension=dimension,
        specification_id=specification_id,
        cohort_type=cohort_type,
        price_feature=price_feature or design.anchor.price_feature,
        delivery_feature=delivery_feature or design.anchor.delivery_feature,
        outcome=f"repeat_within_{horizon}d",
        outcome_horizon_days=horizon,
        holdout_fraction=(
            design.anchor.holdout_fraction
            if holdout_fraction is None
            else float(holdout_fraction)
        ),
        is_anchor=is_anchor,
    )


def build_specification_registry(
    design: RobustnessDesign,
) -> dict[str, tuple[SensitivitySpecification, ...]]:
    price = tuple(
        _spec(
            design,
            dimension="price",
            specification_id=name,
            price_feature=feature,
            is_anchor=name == "A0",
        )
        for name, feature in design.price_alternatives.items()
    )
    delivery = tuple(
        _spec(
            design,
            dimension="delivery",
            specification_id=name,
            delivery_feature=feature,
            is_anchor=name == "B0",
        )
        for name, feature in design.delivery_alternatives.items()
    )
    horizon = (
        _spec(design, dimension="horizon", specification_id="C90", cohort_type="native", outcome_horizon_days=90),
        _spec(design, dimension="horizon", specification_id="C180", cohort_type="native", outcome_horizon_days=180, is_anchor=True),
        _spec(design, dimension="horizon", specification_id="C270", cohort_type="native", outcome_horizon_days=270),
        _spec(design, dimension="horizon", specification_id="C90", cohort_type="common_270_observable", outcome_horizon_days=90),
        _spec(design, dimension="horizon", specification_id="C180", cohort_type="common_270_observable", outcome_horizon_days=180),
        _spec(design, dimension="horizon", specification_id="C270", cohort_type="common_270_observable", outcome_horizon_days=270),
    )
    temporal = tuple(
        _spec(
            design,
            dimension="temporal",
            specification_id=f"T{int(fraction * 100)}",
            holdout_fraction=fraction,
            is_anchor=fraction == 0.20,
        )
        for fraction in design.temporal_holdout_fractions
    )
    registry = {
        "price": price,
        "delivery": delivery,
        "horizon": horizon,
        "temporal": temporal,
    }
    for specifications in registry.values():
        for specification in specifications:
            validate_one_at_a_time(specification, design.anchor)
    return registry


def validate_one_at_a_time(
    specification: SensitivitySpecification,
    anchor: SensitivitySpecification,
) -> bool:
    changed = [
        specification.price_feature != anchor.price_feature,
        specification.delivery_feature != anchor.delivery_feature,
        (
            specification.outcome_horizon_days,
            specification.cohort_type if specification.dimension == "horizon" else anchor.cohort_type,
        )
        != (anchor.outcome_horizon_days, anchor.cohort_type),
        specification.holdout_fraction != anchor.holdout_fraction,
    ]
    count = sum(changed)
    if count == 0 and specification.is_anchor:
        return True
    if count == 1:
        return True
    raise ValueError(
        f"{specification.specification_id} must change exactly one robustness dimension"
    )
