from __future__ import annotations

import pytest


def _records():
    from sme_sim.simulation.trace import TraceRecord

    return (
        TraceRecord(1.0, "purchase_opportunity", "a", "e1", (("purchased", False),)),
        TraceRecord(2.0, "purchase_opportunity", "b", "e2", (("purchased", True),)),
        TraceRecord(3.0, "delivery_realization", "b", "e3", ()),
    )


def test_trace_levels_change_observability_only() -> None:
    from sme_sim.simulation.engine_config import TraceLevel
    from sme_sim.simulation.trace import TraceCollector

    records = _records()
    none = TraceCollector(level=TraceLevel.NONE, full_trace_max_records=10)
    summary = TraceCollector(level=TraceLevel.SUMMARY, full_trace_max_records=10)
    debug = TraceCollector(
        level=TraceLevel.DEBUG_SAMPLE,
        full_trace_max_records=10,
        debug_agent_ids=("b",),
    )
    full = TraceCollector(level=TraceLevel.FULL, full_trace_max_records=10)
    for record in records:
        for collector in (none, summary, debug, full):
            collector.record(record)
    assert none.records() == summary.records() == ()
    assert [row.agent_id for row in debug.records()] == ["b", "b"]
    assert full.records() == records
    assert all(collector.observed_event_count == 3 for collector in (none, summary, debug, full))


def test_full_trace_fails_instead_of_silently_truncating() -> None:
    from sme_sim.simulation.engine_config import TraceLevel
    from sme_sim.simulation.trace import TraceCollector, TraceContractError

    collector = TraceCollector(level=TraceLevel.FULL, full_trace_max_records=1)
    collector.record(_records()[0])
    with pytest.raises(TraceContractError, match="cap"):
        collector.record(_records()[1])


def test_debug_sample_is_explicit_and_deterministic() -> None:
    from sme_sim.simulation.engine_config import TraceLevel
    from sme_sim.simulation.trace import TraceCollector, TraceContractError

    with pytest.raises(TraceContractError, match="debug_agent_ids"):
        TraceCollector(level=TraceLevel.DEBUG_SAMPLE, full_trace_max_records=5)
    collector = TraceCollector(
        level=TraceLevel.DEBUG_SAMPLE,
        full_trace_max_records=5,
        debug_agent_ids=("b", "a", "b"),
    )
    assert collector.debug_agent_ids == ("a", "b")
