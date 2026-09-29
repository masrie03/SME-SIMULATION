"""Transparent Phase 4D run-level invariant and reconciliation audit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Collection

from sme_sim.simulation.results import SimulationResult
from sme_sim.simulation.semantics import HistoryState


@dataclass(frozen=True)
class InvariantAuditRecord:
    name: str
    observed: object
    expected_relation: str
    available: bool
    passed: bool
    diagnostic: str


@dataclass(frozen=True)
class InvariantAuditResult:
    records: tuple[InvariantAuditRecord, ...]
    passed: bool
    failed_checks: tuple[str, ...]


def audit_simulation_result(
    result: SimulationResult,
    *,
    initial_agent_ids: Collection[str],
    expected_final_states: bool,
) -> InvariantAuditResult:
    """Audit exact production accounting without repairing missing evidence."""

    initial = tuple(initial_agent_ids)
    initial_set = set(initial)
    final = result.final_states
    records: list[InvariantAuditRecord] = []

    def add(name: str, observed: object, relation: str, passed: bool,
            *, available: bool = True, diagnostic: str = "") -> None:
        records.append(InvariantAuditRecord(
            name, observed, relation, available, bool(passed) if available else False,
            diagnostic or ("pass" if available and passed else "failed" if available else "unavailable"),
        ))

    if final is None:
        required = expected_final_states
        for name, relation in (
            ("closed_population", "final agent identities equal initial identities"),
            ("unique_agent_identity", "each final agent identity occurs exactly once"),
            ("retained_customer_reconciliation", "retained count equals final repeat_count >= 1"),
            ("monotonic_repeat_counts", "repeat counts are non-negative and history transition is irreversible"),
        ):
            add(name, None, relation, not required, available=False,
                diagnostic="final-state evidence was not emitted")
    else:
        final_ids = tuple(state.agent_id for state in final)
        add("closed_population", {"initial": len(initial), "final": len(final),
                                   "same_ids": set(final_ids) == initial_set},
            "final agent identities equal initial identities",
            len(final) == len(initial) and set(final_ids) == initial_set)
        add("unique_agent_identity", final_ids,
            "each final agent identity occurs exactly once",
            len(final_ids) == len(set(final_ids)) == len(initial_set))
        retained = sum(state.simulated_repeat_count >= 1 for state in final)
        add("retained_customer_reconciliation",
            {"final_retained": retained, "reported": result.run_metrics.retained_customer_count},
            "retained count equals final repeat_count >= 1",
            retained == result.run_metrics.retained_customer_count)
        monotonic = all(
            state.simulated_repeat_count >= 0
            and (state.simulated_repeat_count == 0 or state.history_state is HistoryState.RETURNING)
            for state in final
        )
        add("monotonic_repeat_counts", tuple(state.simulated_repeat_count for state in final),
            "repeat counts are non-negative and any purchaser is returning", monotonic)

    metrics = result.run_metrics
    processed_expected = metrics.realised_opportunity_count + metrics.realised_delivery_count
    add("processed_event_accounting",
        {"processed": result.diagnostics.processed_event_count,
         "opportunities_plus_deliveries": processed_expected},
        "processed events = opportunities + realized deliveries",
        result.diagnostics.processed_event_count == processed_expected)

    add("purchase_delivery_reconciliation",
        {"purchases": metrics.repeat_purchase_count,
         "realized": metrics.realised_delivery_count,
         "pending": metrics.pending_delivery_count_at_end},
        "successful purchases = realized + pending deliveries",
        metrics.repeat_purchase_count
        == metrics.realised_delivery_count + metrics.pending_delivery_count_at_end)

    weekly_opportunities = sum(row.realised_opportunity_count for row in result.weekly_metrics)
    weekly_purchases = sum(row.repeat_purchase_count for row in result.weekly_metrics)
    weekly_deliveries = sum(row.realised_delivery_count for row in result.weekly_metrics)
    add("weekly_opportunity_reconciliation",
        {"weekly": weekly_opportunities, "run": metrics.realised_opportunity_count},
        "weekly opportunity totals equal run total",
        weekly_opportunities == metrics.realised_opportunity_count)
    add("weekly_purchase_reconciliation",
        {"weekly": weekly_purchases, "run": metrics.repeat_purchase_count},
        "weekly purchase totals equal run total",
        weekly_purchases == metrics.repeat_purchase_count)
    add("weekly_delivery_reconciliation",
        {"weekly": weekly_deliveries, "run": metrics.realised_delivery_count},
        "weekly delivery totals equal run total",
        weekly_deliveries == metrics.realised_delivery_count)

    opportunity_traces = [
        trace for trace in result.trace_records if trace.event_type == "purchase_opportunity"
    ]
    trace_available = bool(result.trace_records) or result.diagnostics.processed_event_count == 0
    if trace_available:
        purchased_traces = sum(bool(dict(trace.details).get("purchased")) for trace in opportunity_traces)
        add("one_purchase_per_opportunity",
            {"opportunities": len(opportunity_traces), "purchases": purchased_traces,
             "reported_purchases": metrics.repeat_purchase_count},
            "each opportunity creates at most one purchase and trace totals reconcile",
            purchased_traces <= len(opportunity_traces)
            and purchased_traces == metrics.repeat_purchase_count)
    else:
        add("one_purchase_per_opportunity", None,
            "each opportunity creates at most one purchase and trace totals reconcile",
            False, available=False, diagnostic="full trace evidence was not retained")

    week_indices = tuple(row.week_index for row in result.weekly_metrics)
    add("no_week_53", week_indices,
        "exactly weeks 1..52 and no week 53",
        week_indices == tuple(range(1, 53)))
    add("one_live_opportunity_evidence", result.diagnostics.invariant_checks,
        "production diagnostics certify one live opportunity per agent",
        "one_live_opportunity_per_agent" in result.diagnostics.invariant_checks)

    failed = tuple(record.name for record in records if not record.available or not record.passed)
    return InvariantAuditResult(tuple(records), not failed, failed)

