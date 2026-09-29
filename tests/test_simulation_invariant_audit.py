from __future__ import annotations

from dataclasses import replace


def _result():
    from sme_sim.simulation.engine import run_simulation
    from test_simulation_engine import _prepared

    return run_simulation(_prepared())


def test_integrated_result_passes_all_required_reconciliation_checks() -> None:
    from sme_sim.simulation.invariant_audit import audit_simulation_result

    result = _result()
    audit = audit_simulation_result(
        result, initial_agent_ids={"a", "b", "c"}, expected_final_states=True
    )
    assert audit.passed
    assert not audit.failed_checks
    assert all(record.available and record.passed for record in audit.records)
    names = {record.name for record in audit.records}
    assert {
        "closed_population",
        "unique_agent_identity",
        "processed_event_accounting",
        "purchase_delivery_reconciliation",
        "weekly_opportunity_reconciliation",
        "weekly_purchase_reconciliation",
        "weekly_delivery_reconciliation",
        "retained_customer_reconciliation",
        "one_purchase_per_opportunity",
        "monotonic_repeat_counts",
        "no_week_53",
        "one_live_opportunity_evidence",
    }.issubset(names)


def test_each_injected_accounting_mismatch_is_named() -> None:
    from sme_sim.simulation.invariant_audit import audit_simulation_result

    original = _result()
    broken = replace(
        original,
        run_metrics=replace(
            original.run_metrics,
            pending_delivery_count_at_end=original.run_metrics.pending_delivery_count_at_end + 1,
        ),
    )
    audit = audit_simulation_result(
        broken, initial_agent_ids={"a", "b", "c"}, expected_final_states=True
    )
    assert not audit.passed
    assert "purchase_delivery_reconciliation" in audit.failed_checks
    record = next(item for item in audit.records if item.name == "purchase_delivery_reconciliation")
    assert record.available
    assert "realized + pending" in record.expected_relation


def test_weekly_and_processed_event_mismatch_do_not_collapse_to_generic_failure() -> None:
    from sme_sim.simulation.invariant_audit import audit_simulation_result

    original = _result()
    broken = replace(
        original,
        diagnostics=replace(
            original.diagnostics,
            processed_event_count=original.diagnostics.processed_event_count + 2,
        ),
        run_metrics=replace(
            original.run_metrics,
            realised_opportunity_count=original.run_metrics.realised_opportunity_count + 1,
        ),
    )
    audit = audit_simulation_result(
        broken, initial_agent_ids={"a", "b", "c"}, expected_final_states=True
    )
    assert {"processed_event_accounting", "weekly_opportunity_reconciliation"}.issubset(
        set(audit.failed_checks)
    )


def test_unavailable_final_state_evidence_cannot_silently_pass_certification() -> None:
    from sme_sim.simulation.invariant_audit import audit_simulation_result

    result = replace(_result(), final_states=None)
    audit = audit_simulation_result(
        result, initial_agent_ids={"a", "b", "c"}, expected_final_states=True
    )
    assert not audit.passed
    unavailable = {record.name for record in audit.records if not record.available}
    assert {"closed_population", "unique_agent_identity", "retained_customer_reconciliation"}.issubset(
        unavailable
    )


def test_initial_identity_mismatch_and_duplicate_identity_are_independently_reported() -> None:
    from sme_sim.simulation.invariant_audit import audit_simulation_result

    result = _result()
    duplicated = replace(result, final_states=(*result.final_states, result.final_states[0]))
    audit = audit_simulation_result(
        duplicated, initial_agent_ids={"a", "b", "c", "missing"}, expected_final_states=True
    )
    assert "closed_population" in audit.failed_checks
    assert "unique_agent_identity" in audit.failed_checks

