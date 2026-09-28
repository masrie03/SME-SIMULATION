"""Tests for the calibration-only first-repeat evaluator and alpha solver."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from sme_sim.simulation.baseline_calibration import (
    AlphaCalibrationError,
    AlphaEvaluation,
    apply_sweep_with_fixed_alpha,
    check_monotonic_response,
    evaluate_first_repeat_rate,
    prepare_first_repeat_evaluator,
    solve_alpha_bisection,
    summarize_seed_rates,
    verify_alpha_stability,
)
from sme_sim.simulation.calibration_config import (
    OpportunityFamily,
    OpportunityMember,
    OpportunityRole,
    SolverControls,
)


def _member() -> OpportunityMember:
    return OpportunityMember("periodic", OpportunityFamily.DETERMINISTIC_PERIODIC, OpportunityRole.STRUCTURAL_SENSITIVITY, 0.0, None, 10.0)


def _cohort() -> pd.DataFrame:
    return pd.DataFrame(
        {"customer_unique_id": ["A", "B", "C"], "eligibility_not_before": pd.to_datetime(["2020-01-01"] * 3), "has_lagged_delivery_experience": [True, False, True], "lagged_delivery_difference_days": [2.0, float("nan"), -1.0], "delivery_utility_input": [2.0, 0.0, -1.0]}
    )


def _controls(**changes) -> SolverControls:
    values = dict(alpha_lower=-8.0, alpha_upper=2.0, rate_tolerance=1e-7, alpha_tolerance=1e-7, verification_tolerance=0.05, maximum_iterations=100, stability_tolerance=0.05, calibration_seeds=(1, 2), verification_seeds=(3, 4))
    values.update(changes)
    return SolverControls(**values)


def test_first_repeat_evaluation_is_order_independent_and_preserves_missing_semantics() -> None:
    first = evaluate_first_repeat_rate(_cohort(), _member(), alpha=-2.0, theta_delivery=-0.1, t0=pd.Timestamp("2020-01-01"), horizon_days=30, seeds=(11, 12))
    second = evaluate_first_repeat_rate(_cohort().iloc[::-1], _member(), alpha=-2.0, theta_delivery=-0.1, t0=pd.Timestamp("2020-01-01"), horizon_days=30, seeds=(11, 12))
    assert first == second
    assert first.success_count <= first.population_count * first.seed_count
    assert first.reference_price_exposure == 0.0
    assert first.missing_delivery_customers == 1
    assert first.opportunity_count > 0
    assert len(first.seed_rates) == 2


def test_calibration_opportunities_never_start_before_t0() -> None:
    cohort = _cohort()
    cohort["eligibility_not_before"] = pd.Timestamp("2019-01-01")
    result = evaluate_first_repeat_rate(
        cohort, _member(), alpha=-20.0, theta_delivery=0.0,
        t0=pd.Timestamp("2020-01-01"), horizon_days=5, seeds=(11,),
    )
    assert result.opportunity_count == 0


def test_prepared_full_cohort_evaluator_replays_common_random_numbers() -> None:
    prepared = prepare_first_repeat_evaluator(
        _cohort(), _member(), theta_delivery=-0.1,
        t0=pd.Timestamp("2020-01-01"), horizon_days=30,
        available_seeds=(11, 12, 13), cohort_identity_hash="abc",
    )
    first = prepared(-2.0, (11, 12))
    second = prepared(-2.0, (11, 12))
    higher = prepared(-1.0, (11, 12))
    assert first == second
    assert higher.rate >= first.rate
    assert len(first.seed_rates) == 2
    with pytest.raises(AlphaCalibrationError, match="prepared"):
        prepared(-2.0, (99,))


def test_bisection_reaches_known_logistic_root() -> None:
    target = 0.25
    root = math.log(target / (1 - target))
    def evaluator(alpha, seeds):
        return AlphaEvaluation(alpha, 1 / (1 + math.exp(-alpha)), 100, 1, 100, len(seeds), 0, 0.0)
    result = solve_alpha_bisection(evaluator, target_rate=target, controls=_controls(), regime_id="r")
    assert result.alpha == pytest.approx(root, abs=1e-6)
    assert result.converged


def test_solver_surfaces_unreachable_nonmonotone_and_iteration_failures() -> None:
    constant = lambda alpha, seeds: AlphaEvaluation(alpha, 0.1, 100, 10, 100, len(seeds), 0, 0.0)
    with pytest.raises(AlphaCalibrationError, match="not bracketed"):
        solve_alpha_bisection(constant, target_rate=0.5, controls=_controls(), regime_id="r")
    decreasing = lambda alpha, seeds: AlphaEvaluation(alpha, -alpha, 100, 10, 100, len(seeds), 0, 0.0)
    with pytest.raises(AlphaCalibrationError, match="monotone"):
        check_monotonic_response(decreasing, (-1.0, 0.0, 1.0), (1,))
    logistic = lambda alpha, seeds: AlphaEvaluation(alpha, 1 / (1 + math.exp(-alpha)), 100, 10, 100, len(seeds), 0, 0.0)
    with pytest.raises(AlphaCalibrationError, match="maximum iterations"):
        solve_alpha_bisection(logistic, target_rate=0.3, controls=_controls(maximum_iterations=1, rate_tolerance=1e-15, alpha_tolerance=1e-15), regime_id="r")


def test_zero_opportunities_and_overlapping_seeds_are_rejected() -> None:
    no_opportunities = lambda alpha, seeds: AlphaEvaluation(alpha, 0.0, 10, 0, 0, len(seeds), 0, 0.0)
    with pytest.raises(AlphaCalibrationError, match="zero opportunities"):
        solve_alpha_bisection(no_opportunities, target_rate=0.1, controls=_controls(), regime_id="r")
    with pytest.raises(AlphaCalibrationError, match="disjoint"):
        solve_alpha_bisection(no_opportunities, target_rate=0.1, controls=_controls(verification_seeds=(2, 3)), regime_id="r")


def test_verification_uses_separate_seeds_and_sweeps_hold_alpha_fixed() -> None:
    calls = []
    def evaluator(alpha, seeds):
        calls.append(tuple(seeds))
        return AlphaEvaluation(alpha, 0.2, 10, 2, 10, len(seeds), 0, 0.0)
    verification = verify_alpha_stability(evaluator, alpha=-1.0, target_rate=0.2, controls=_controls())
    assert calls == [(3, 4)]
    assert verification.rate == 0.2
    assert apply_sweep_with_fixed_alpha(-1.0, delivery_sensitivity=99.0, price_sensitivity=-99.0, price_scenario=0.1, delivery_scenario=-2.0) == -1.0


def test_seed_rate_summary_reports_distribution_and_monte_carlo_interval() -> None:
    summary = summarize_seed_rates((0.01, 0.02, 0.03))
    assert summary.mean == pytest.approx(0.02)
    assert summary.standard_deviation == pytest.approx(0.01)
    assert summary.minimum == 0.01
    assert summary.maximum == 0.03
    assert summary.interval_lower < summary.mean < summary.interval_upper
