from __future__ import annotations

from dataclasses import fields


EXPECTED_IDS = (
    "MT_A_NO_PURCHASE",
    "MT_B_PURCHASE_DELIVERY",
    "MT_C_COOLDOWN_RENEWAL",
    "MT_D_INTERLEAVED_AGENTS",
    "MT_E_PENDING_DELIVERIES",
    "MT_F_EQUAL_TIME_COLLISION",
    "MT_G_HORIZON_ENDPOINT",
    "MT_H_MISSING_DELIVERY",
    "MT_I_PERIODIC_SEQUENCE",
    "MT_J_SHIFTED_SEQUENCE",
)


def test_approved_microtrace_catalog_is_exact_and_independently_oracled() -> None:
    from sme_sim.simulation.microtrace_verification import approved_microtrace_catalog

    cases = approved_microtrace_catalog()
    assert tuple(case.case_id for case in cases) == EXPECTED_IDS
    assert len({case.case_id for case in cases}) == 10
    assert all(case.oracle.expected_event_order for case in cases)
    assert all(case.oracle.expected_accounting for case in cases)
    # Oracles are values, not callbacks into the production path under test.
    assert "function" not in {field.type for field in fields(cases[0].oracle)}


def test_all_ten_microtraces_match_literal_oracles() -> None:
    from sme_sim.simulation.microtrace_verification import (
        approved_microtrace_catalog,
        certify_microtrace_catalog,
    )

    certification = certify_microtrace_catalog(approved_microtrace_catalog())
    assert certification.passed
    assert len(certification.results) == 10
    assert all(result.passed and not result.mismatches for result in certification.results)


def test_decision_microtraces_preserve_exact_probability_and_uniform() -> None:
    from sme_sim.simulation.microtrace_verification import (
        approved_microtrace_catalog,
        execute_microtrace,
    )

    by_id = {case.case_id: case for case in approved_microtrace_catalog()}
    no_purchase = execute_microtrace(by_id["MT_A_NO_PURCHASE"])
    purchase = execute_microtrace(by_id["MT_B_PURCHASE_DELIVERY"])
    assert no_purchase.actual_probability == 0.5
    assert no_purchase.actual_uniform == 0.75
    assert purchase.actual_probability == 0.5
    assert purchase.actual_uniform == 0.25


def test_equal_time_delivery_precedes_opportunity_and_horizon_is_half_open() -> None:
    from sme_sim.simulation.microtrace_verification import (
        approved_microtrace_catalog,
        execute_microtrace,
    )

    by_id = {case.case_id: case for case in approved_microtrace_catalog()}
    collision = execute_microtrace(by_id["MT_F_EQUAL_TIME_COLLISION"])
    endpoint = execute_microtrace(by_id["MT_G_HORIZON_ENDPOINT"])
    assert collision.actual_event_order[:2] == (
        "delivery_realization:agent-a:10.0",
        "delivery_realization:agent-a:10.0",
    )
    assert collision.actual_event_order[2] == "purchase_opportunity:agent-a:10.0"
    assert dict(endpoint.actual_accounting)["processed_before_endpoint"] == 1
    assert dict(endpoint.actual_accounting)["week_rows"] == 52
    assert dict(endpoint.actual_accounting)["week_53"] == 0


def test_missing_delivery_remains_distinct_and_scheduler_sequences_are_exact() -> None:
    from sme_sim.simulation.microtrace_verification import (
        approved_microtrace_catalog,
        execute_microtrace,
    )

    by_id = {case.case_id: case for case in approved_microtrace_catalog()}
    missing = execute_microtrace(by_id["MT_H_MISSING_DELIVERY"])
    periodic = execute_microtrace(by_id["MT_I_PERIODIC_SEQUENCE"])
    shifted = execute_microtrace(by_id["MT_J_SHIFTED_SEQUENCE"])
    assert dict(missing.actual_state)["has_lagged_delivery_experience"] is False
    assert dict(missing.actual_state)["lagged_delivery_difference_days"] is None
    assert periodic.actual_event_order == (
        "purchase_opportunity:agent-i:30.0",
        "purchase_opportunity:agent-i:60.0",
    )
    assert shifted.actual_event_order == shifted.oracle.expected_event_order

