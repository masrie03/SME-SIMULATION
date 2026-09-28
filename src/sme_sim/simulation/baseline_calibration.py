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
    seed_rates: tuple[float, ...] = ()


@dataclass(frozen=True)
class AlphaCalibrationResult:
    alpha: float
    achieved_rate: float
    target_rate: float
    iterations: int
    converged: bool
    regime_id: str
    calibration_seeds: tuple[int, ...]


@dataclass(frozen=True)
class SeedRateSummary:
    mean: float
    standard_deviation: float
    minimum: float
    maximum: float
    interval_lower: float
    interval_upper: float
    seed_count: int


Evaluator = Callable[[float, tuple[int, ...]], AlphaEvaluation]


@dataclass(frozen=True)
class PreparedFirstRepeatEvaluator:
    """Replay pre-generated cohort-level keyed draws across alpha candidates."""

    delivery_inputs: np.ndarray
    seed_min_uniforms: dict[int, np.ndarray]
    seed_opportunity_counts: dict[int, int]
    missing_delivery_customers: int

    def __call__(self, alpha: float, seeds: tuple[int, ...]) -> AlphaEvaluation:
        if not np.isfinite(alpha):
            raise AlphaCalibrationError("alpha must be finite.")
        missing = sorted(set(seeds) - set(self.seed_min_uniforms))
        if missing:
            raise AlphaCalibrationError(
                "Requested seeds were not prepared: " + ", ".join(map(str, missing))
            )
        logits = float(alpha) + self.delivery_inputs
        probabilities = np.where(
            logits >= 0,
            1.0 / (1.0 + np.exp(-logits)),
            np.exp(logits) / (1.0 + np.exp(logits)),
        )
        seed_successes = tuple(
            int(np.less(self.seed_min_uniforms[int(seed)], probabilities).sum())
            for seed in seeds
        )
        population = int(len(self.delivery_inputs))
        denominator = population * len(seeds)
        successes = int(sum(seed_successes))
        return AlphaEvaluation(
            alpha=float(alpha),
            rate=float(successes / denominator) if denominator else float("nan"),
            population_count=population,
            success_count=successes,
            opportunity_count=int(sum(self.seed_opportunity_counts[int(seed)] for seed in seeds)),
            seed_count=len(seeds),
            missing_delivery_customers=self.missing_delivery_customers,
            reference_price_exposure=0.0,
            seed_rates=tuple(float(value / population) for value in seed_successes),
        )


def prepare_first_repeat_evaluator(
    cohort: pd.DataFrame,
    member: OpportunityMember,
    *,
    theta_delivery: float,
    t0: pd.Timestamp,
    horizon_days: int,
    available_seeds: Iterable[int],
    cohort_identity_hash: str,
) -> PreparedFirstRepeatEvaluator:
    """Pre-generate keyed opportunity and purchase draws once for CRN bisection.

    Streams are keyed to the exact sorted cohort identity, opportunity member,
    seed, and draw domain.  Alpha never affects the prepared draws.
    """

    required = {
        "customer_unique_id", "eligibility_not_before",
        "has_lagged_delivery_experience", "lagged_delivery_difference_days",
        "delivery_utility_input",
    }
    missing = sorted(required - set(cohort.columns))
    if missing:
        raise AlphaCalibrationError("Cohort missing fields: " + ", ".join(missing))
    if not np.isfinite(theta_delivery):
        raise AlphaCalibrationError("theta_delivery must be finite.")
    seed_values = tuple(int(seed) for seed in available_seeds)
    if not seed_values or len(seed_values) != len(set(seed_values)):
        raise AlphaCalibrationError("Prepared seeds must be non-empty and unique.")
    if not cohort_identity_hash:
        raise AlphaCalibrationError("cohort_identity_hash must be non-empty.")
    ordered = cohort.sort_values("customer_unique_id", kind="mergesort").reset_index(drop=True)
    available = ordered["has_lagged_delivery_experience"].astype(bool).to_numpy()
    lagged = pd.to_numeric(ordered["lagged_delivery_difference_days"], errors="coerce")
    utility_input = pd.to_numeric(ordered["delivery_utility_input"], errors="raise").to_numpy(float)
    if ((~available) & (lagged.notna().to_numpy() | (utility_input != 0.0))).any():
        raise AlphaCalibrationError("Missing delivery must remain unavailable with neutral utility input.")
    delivery_inputs = float(theta_delivery) * utility_input
    start = pd.to_datetime(ordered["eligibility_not_before"], errors="raise")
    start_ns = np.maximum(start.astype("int64").to_numpy(), pd.Timestamp(t0).value)
    cutoff_ns = (pd.Timestamp(t0) + pd.Timedelta(days=int(horizon_days))).value
    day_ns = float(pd.Timedelta(days=1).value)
    stream_agent = f"phase4b:{member.member_id}:{cohort_identity_hash}"
    uniform_sets: dict[int, np.ndarray] = {}
    opportunity_counts: dict[int, int] = {}
    for seed in seed_values:
        wait_rng = create_keyed_rng(RandomStreamKey(seed, 0, stream_agent, 0, "opportunity_wait"))
        purchase_rng = create_keyed_rng(RandomStreamKey(seed, 0, stream_agent, 0, "purchase_uniform"))
        current = start_ns.astype(np.float64, copy=True)
        minimum = np.ones(len(ordered), dtype=float)
        count = 0
        for _ in range(10000):
            active = current < cutoff_ns
            if not bool(active.any()):
                break
            active_indices = np.flatnonzero(active)
            if member.family.value == "shifted_exponential":
                waits = wait_rng.exponential(float(member.mean_wait_days), size=len(active_indices))
            else:
                waits = np.full(len(active_indices), float(member.interval_days))
            event_ns = current[active_indices] + waits * day_ns
            within = event_ns <= cutoff_ns
            expired = active_indices[~within]
            current[expired] = cutoff_ns
            indices = active_indices[within]
            if len(indices):
                draws = purchase_rng.random(len(indices))
                minimum[indices] = np.minimum(minimum[indices], draws)
                current[indices] = event_ns[within]
                count += int(len(indices))
        else:
            raise AlphaCalibrationError("Opportunity preparation exceeded its safety iteration limit.")
        uniform_sets[seed] = minimum
        opportunity_counts[seed] = count
    return PreparedFirstRepeatEvaluator(
        delivery_inputs=delivery_inputs,
        seed_min_uniforms=uniform_sets,
        seed_opportunity_counts=opportunity_counts,
        missing_delivery_customers=int((~available).sum()),
    )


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
    per_seed_successes: list[int] = []
    missing_delivery = int((~ordered["has_lagged_delivery_experience"].astype(bool)).sum())
    for seed in seed_values:
        seed_successes = 0
        for row in ordered.itertuples(index=False):
            customer = str(row.customer_unique_id)
            delivery_input = float(row.delivery_utility_input)
            if not bool(row.has_lagged_delivery_experience):
                if not pd.isna(row.lagged_delivery_difference_days) or delivery_input != 0.0:
                    raise AlphaCalibrationError("Missing delivery must remain unavailable with neutral utility input.")
            current = max(pd.Timestamp(row.eligibility_not_before), pd.Timestamp(t0))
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
                    seed_successes += 1
                    succeeded = True
                else:
                    current = event_time
                    opportunity_index += 1
        per_seed_successes.append(seed_successes)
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
        seed_rates=tuple(float(value / len(ordered)) for value in per_seed_successes),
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
        if (
            abs(last.rate - target_rate) <= controls.rate_tolerance
            and (upper - lower) / 2 <= controls.alpha_tolerance
        ):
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


def summarize_seed_rates(seed_rates: Iterable[float]) -> SeedRateSummary:
    values = np.asarray(tuple(float(value) for value in seed_rates), dtype=float)
    if values.size == 0 or not np.isfinite(values).all():
        raise AlphaCalibrationError("Seed rates must be a non-empty finite collection.")
    mean = float(values.mean())
    standard_deviation = float(values.std(ddof=1)) if values.size > 1 else 0.0
    half_width = 1.96 * standard_deviation / math.sqrt(values.size)
    return SeedRateSummary(
        mean=mean,
        standard_deviation=standard_deviation,
        minimum=float(values.min()),
        maximum=float(values.max()),
        interval_lower=max(0.0, mean - half_width),
        interval_upper=min(1.0, mean + half_width),
        seed_count=int(values.size),
    )


def _logistic(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)
