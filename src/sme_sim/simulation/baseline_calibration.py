"""Calibration-only first-repeat evaluator and conditional-alpha solver."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from sme_sim.random_utils import RandomStreamKey, create_keyed_rng
from sme_sim.simulation.calibration_config import OpportunityMember, SolverControls
from sme_sim.simulation.opportunity import draw_next_opportunity_time


class AlphaCalibrationError(RuntimeError):
    """Raised when a pre-specified alpha calibration is invalid or fails."""


@dataclass(frozen=True)
class AlphaEvaluation:
    alpha: float
    rate: float
    population_count: int
    success_count: int
    opportunity_count: int
    seed_count: int
    missing_delivery_customers: int
    reference_price_exposure: float


@dataclass(frozen=True)
class AlphaCalibrationResult:
    alpha: float
    achieved_rate: float
    target_rate: float
    iterations: int
    converged: bool
    regime_id: str
    calibration_seeds: tuple[int, ...]


Evaluator = Callable[[float, tuple[int, ...]], AlphaEvaluation]


def evaluate_first_repeat_rate(
    cohort: pd.DataFrame,
    member: OpportunityMember,
    *,
    alpha: float,
    theta_delivery: float,
    t0: pd.Timestamp,
    horizon_days: int,
    seeds: Iterable[int],
) -> AlphaEvaluation:
    """Evaluate first repeat only under fixed baseline reference conditions."""

    required = {
        "customer_unique_id", "eligibility_not_before",
        "has_lagged_delivery_experience", "lagged_delivery_difference_days",
        "delivery_utility_input",
    }
    missing = sorted(required - set(cohort.columns))
    if missing:
        raise AlphaCalibrationError("Cohort missing fields: " + ", ".join(missing))
    if not all(np.isfinite(value) for value in (alpha, theta_delivery)):
        raise AlphaCalibrationError("alpha and theta_delivery must be finite.")
    seed_values = tuple(int(seed) for seed in seeds)
    if not seed_values:
        raise AlphaCalibrationError("At least one calibration seed is required.")
    ordered = cohort.sort_values("customer_unique_id", kind="mergesort")
    cutoff = pd.Timestamp(t0) + pd.Timedelta(days=int(horizon_days))
    successes = 0
    opportunities = 0
    missing_delivery = int((~ordered["has_lagged_delivery_experience"].astype(bool)).sum())
    for seed in seed_values:
        for row in ordered.itertuples(index=False):
            customer = str(row.customer_unique_id)
            delivery_input = float(row.delivery_utility_input)
            if not bool(row.has_lagged_delivery_experience):
                if not pd.isna(row.lagged_delivery_difference_days) or delivery_input != 0.0:
                    raise AlphaCalibrationError("Missing delivery must remain unavailable with neutral utility input.")
            current = pd.Timestamp(row.eligibility_not_before)
            opportunity_index = 1
            succeeded = False
            while not succeeded:
                wait_key = RandomStreamKey(seed, 0, customer, opportunity_index, "opportunity_wait")
                event_time = draw_next_opportunity_time(member, current, wait_key)
                if event_time > cutoff:
                    break
                if event_time <= current:
                    raise AlphaCalibrationError("Opportunity occurred before or at eligibility.")
                opportunities += 1
                utility = float(alpha) + float(theta_delivery) * delivery_input
                probability = _logistic(utility)
                purchase_key = RandomStreamKey(seed, 0, customer, opportunity_index, "purchase_uniform")
                if float(create_keyed_rng(purchase_key).random()) < probability:
                    successes += 1
                    succeeded = True
                else:
                    current = event_time
                    opportunity_index += 1
    denominator = len(ordered) * len(seed_values)
    return AlphaEvaluation(
        alpha=float(alpha),
        rate=float(successes / denominator) if denominator else float("nan"),
        population_count=int(len(ordered)),
        success_count=int(successes),
        opportunity_count=int(opportunities),
        seed_count=len(seed_values),
        missing_delivery_customers=missing_delivery,
        reference_price_exposure=0.0,
    )


def check_monotonic_response(
    evaluator: Evaluator,
    alpha_values: Iterable[float],
    seeds: Iterable[int],
) -> tuple[AlphaEvaluation, ...]:
    """Require non-decreasing repeat rate under common random numbers."""

    seed_values = tuple(seeds)
    results = tuple(evaluator(float(alpha), seed_values) for alpha in alpha_values)
    if any(result.opportunity_count == 0 for result in results):
        raise AlphaCalibrationError("Calibration configuration produced zero opportunities.")
    if any(right.rate < left.rate for left, right in zip(results, results[1:])):
        raise AlphaCalibrationError("Alpha response is not monotone non-decreasing.")
    return results


def solve_alpha_bisection(
    evaluator: Evaluator,
    *,
    target_rate: float,
    controls: SolverControls,
    regime_id: str,
) -> AlphaCalibrationResult:
    """Solve conditional alpha by bracketed bisection using calibration seeds."""

    if set(controls.calibration_seeds) & set(controls.verification_seeds):
        raise AlphaCalibrationError("Calibration and verification seeds must be disjoint.")
    if controls.rate_tolerance <= 0 or controls.alpha_tolerance <= 0:
        raise AlphaCalibrationError("Both rate and alpha tolerances must be positive.")
    lower = float(controls.alpha_lower)
    upper = float(controls.alpha_upper)
    lower_eval, upper_eval = check_monotonic_response(
        evaluator, (lower, upper), controls.calibration_seeds
    )
    if not lower_eval.rate <= target_rate <= upper_eval.rate:
        raise AlphaCalibrationError(
            f"Target rate {target_rate} is not bracketed by {lower_eval.rate} and {upper_eval.rate}."
        )
    last = lower_eval
    for iteration in range(1, controls.maximum_iterations + 1):
        midpoint = (lower + upper) / 2.0
        last = evaluator(midpoint, controls.calibration_seeds)
        if last.opportunity_count == 0:
            raise AlphaCalibrationError("Calibration configuration produced zero opportunities.")
        if abs(last.rate - target_rate) <= controls.rate_tolerance or (upper - lower) / 2 <= controls.alpha_tolerance:
            return AlphaCalibrationResult(
                midpoint, last.rate, float(target_rate), iteration, True,
                str(regime_id), tuple(controls.calibration_seeds),
            )
        if last.rate < target_rate:
            lower = midpoint
        else:
            upper = midpoint
    raise AlphaCalibrationError("Alpha bisection reached maximum iterations without convergence.")


def verify_alpha_stability(
    evaluator: Evaluator,
    *,
    alpha: float,
    target_rate: float,
    controls: SolverControls,
) -> AlphaEvaluation:
    """Evaluate untouched verification seeds without changing calibrated alpha."""

    if set(controls.calibration_seeds) & set(controls.verification_seeds):
        raise AlphaCalibrationError("Calibration and verification seeds must be disjoint.")
    result = evaluator(float(alpha), controls.verification_seeds)
    if abs(result.rate - target_rate) > controls.verification_tolerance:
        raise AlphaCalibrationError("Verification rate exceeds the approved tolerance.")
    return result


def apply_sweep_with_fixed_alpha(
    alpha: float,
    **sweep_values: float,
) -> float:
    """Document that ordinary parameter/scenario sweeps do not recalibrate alpha."""

    if not np.isfinite(alpha) or not all(np.isfinite(value) for value in sweep_values.values()):
        raise AlphaCalibrationError("Alpha and sweep values must be finite.")
    return float(alpha)


def _logistic(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)
