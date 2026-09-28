from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest


def test_half_open_week_boundaries_and_all_52_rows() -> None:
    from sme_sim.simulation.reporting import ReportingContractError, WeeklyAccumulator

    accumulator = WeeklyAccumulator(initial_customer_count=2)
    accumulator.record_opportunity("a", 0.0, purchased=False)
    accumulator.record_opportunity("a", 6.999999, purchased=True)
    accumulator.record_opportunity("b", 7.0, purchased=False)
    accumulator.record_delivery(363.999999, signed_delivery_difference_days=2.0)

    weeks, metrics = accumulator.finalize(pending_delivery_count_at_end=0)
    assert len(weeks) == 52
    assert [(row.week_index, row.period_start_day, row.period_end_day) for row in weeks[:2]] == [
        (1, 0.0, 7.0),
        (2, 7.0, 14.0),
    ]
    assert weeks[0].realised_opportunity_count == 2
    assert weeks[1].realised_opportunity_count == 1
    assert weeks[-1].realised_delivery_count == 1
    assert metrics.realised_opportunity_count == 3

    with pytest.raises(ReportingContractError, match="half-open"):
        accumulator.record_delivery(364.0, signed_delivery_difference_days=0.0)


def test_denominators_are_explicit_and_not_conflated() -> None:
    from sme_sim.simulation.reporting import WeeklyAccumulator

    accumulator = WeeklyAccumulator(initial_customer_count=4)
    accumulator.record_opportunity("a", 1.0, purchased=True)
    accumulator.record_opportunity("a", 2.0, purchased=True)
    accumulator.record_opportunity("b", 8.0, purchased=False)
    weeks, metrics = accumulator.finalize(pending_delivery_count_at_end=1)

    assert metrics.repeat_purchase_count == 2
    assert metrics.retained_customer_count == 1
    assert metrics.retention_rate == 0.25
    assert metrics.opportunity_to_purchase_conversion_rate == pytest.approx(2 / 3)
    assert metrics.purchases_per_customer == 0.5
    assert metrics.customers_with_zero_opportunities == 2
    assert metrics.pending_delivery_count_at_end == 1
    assert weeks[0].opportunity_to_purchase_conversion_rate == 1.0
    assert weeks[0].purchases_per_initial_customer == 0.5
    assert weeks[0].cumulative_retained_customer_count == 1
    assert weeks[1].cumulative_retention_rate == 0.25
    assert weeks[1].cumulative_purchases_per_customer == 0.5


def test_zero_opportunities_produce_null_conversion_not_zero() -> None:
    from sme_sim.simulation.reporting import WeeklyAccumulator

    weeks, metrics = WeeklyAccumulator(initial_customer_count=3).finalize(
        pending_delivery_count_at_end=0
    )
    assert metrics.opportunity_to_purchase_conversion_rate is None
    assert all(row.opportunity_to_purchase_conversion_rate is None for row in weeks)
    assert metrics.retention_rate == 0.0


def test_result_schema_is_immutable_and_contains_only_engine_evidence() -> None:
    from sme_sim.simulation.reporting import WeeklyAccumulator
    from sme_sim.simulation.results import SimulationDiagnostics, SimulationResult

    weeks, metrics = WeeklyAccumulator(initial_customer_count=1).finalize(
        pending_delivery_count_at_end=0
    )
    diagnostics = SimulationDiagnostics(
        processed_event_count=0,
        maximum_queue_size=0,
        rejected_delivery_draw_count=0,
        invariant_checks=("weekly_and_run_totals_reconcile",),
        warnings=(),
    )
    result = SimulationResult(
        run_identity="a" * 64,
        trajectory_identity="b" * 64,
        pairing_identity="c" * 64,
        regime_id="shifted_c7_m30",
        cohort_identity_hash="d" * 64,
        artifact_hashes=(("handoff", "e" * 64),),
        seed=101,
        horizon_days=364.0,
        endpoint_convention="half_open",
        weekly_metrics=weeks,
        run_metrics=metrics,
        diagnostics=diagnostics,
        final_states=None,
        trace_records=(),
    )
    assert len(result.weekly_metrics) == 52
    assert not hasattr(result, "historical_outcome")
    assert not hasattr(result, "fitted_nuisance_intercept")
    with pytest.raises(FrozenInstanceError):
        result.seed = 5  # type: ignore[misc]


def test_invalid_population_and_delivery_inputs_are_rejected() -> None:
    from sme_sim.simulation.reporting import ReportingContractError, WeeklyAccumulator

    with pytest.raises(ReportingContractError):
        WeeklyAccumulator(initial_customer_count=0)
    accumulator = WeeklyAccumulator(initial_customer_count=1)
    with pytest.raises(ReportingContractError):
        accumulator.record_delivery(1.0, signed_delivery_difference_days=float("nan"))
    with pytest.raises(ReportingContractError):
        accumulator.finalize(pending_delivery_count_at_end=-1)
