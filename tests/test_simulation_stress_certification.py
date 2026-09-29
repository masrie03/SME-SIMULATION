from __future__ import annotations

import math


FAILURE_IDS = {
    "CORRUPTED_HANDOFF_HASH",
    "INITIALIZATION_HASH_MISMATCH",
    "ALPHA_REGIME_MISMATCH",
    "MISSING_PROVENANCE",
    "DUPLICATE_AGENT_IDS",
    "MALFORMED_HISTORY_STATE",
    "INVALID_ELIGIBILITY",
    "INCOHERENT_DELIVERY_REFERENCE",
    "UNSUPPORTED_UNCERTAINTY_LABEL",
    "NONZERO_PRODUCTION_PRICE",
    "CHRONOLOGY_REGRESSION",
    "DANGLING_DELIVERY",
    "DUPLICATE_LIVE_OPPORTUNITY",
    "DELIVERY_RESAMPLING_EXHAUSTION",
    "PROTECTED_OUTPUT_ALIAS",
    "INVALID_HORIZON",
}


def test_all_approved_one_fault_cases_fail_loudly_for_expected_context() -> None:
    from sme_sim.simulation.stress_verification import approved_failure_cases, run_stress_case

    cases = approved_failure_cases()
    assert {case.case_id for case in cases} == FAILURE_IDS
    results = tuple(run_stress_case(case) for case in cases)
    assert all(result.passed for result in results)
    assert all(result.observed_exception_type for result in results)
    assert all(result.expected_error_context in result.diagnostic.lower() for result in results)


def test_horizon_boundary_case_has_exact_half_open_week_assignment() -> None:
    from sme_sim.simulation.stress_verification import approved_load_cases, run_stress_case

    case = next(case for case in approved_load_cases() if case.case_id == "HORIZON_BOUNDARIES")
    result = run_stress_case(case)
    assert result.passed
    observed = dict(result.observations)
    assert observed["processed_times"] == (0.0, 1e-09, 7.0, 14.0, 357.0, 363.999999)
    assert observed["excluded_times"] == (364.0, 364.000001)
    assert observed["week_indices"] == (1, 1, 2, 3, 52, 52)
    assert observed["week_53"] == 0


def test_decision_extremes_remain_finite_and_bounded() -> None:
    from sme_sim.simulation.stress_verification import approved_load_cases, run_stress_case

    case = next(case for case in approved_load_cases() if case.case_id == "DECISION_EXTREMES")
    result = run_stress_case(case)
    assert result.passed
    probabilities = dict(result.observations)["probabilities"]
    assert all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in probabilities)


def test_delivery_and_large_queue_stress_are_bounded_and_reconciled() -> None:
    from sme_sim.simulation.stress_verification import approved_load_cases, run_stress_case

    results = {case.case_id: run_stress_case(case) for case in approved_load_cases()}
    assert all(result.passed for result in results.values())
    assert dict(results["DELIVERY_EXTREMES"].observations)["silent_clamps"] == 0
    queue = dict(results["SIMULTANEOUS_QUEUE"].observations)
    assert queue["scheduled"] == queue["processed"] == 256
    assert queue["maximum_queue_size"] == 256

