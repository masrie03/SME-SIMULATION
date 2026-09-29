from __future__ import annotations

from dataclasses import replace

import pytest


def _measurement(*, request_id: str, seconds: float, agents: int = 10_000, events: int = 20_000):
    from sme_sim.simulation.performance_verification import BenchmarkMeasurement, BenchmarkStatus

    return BenchmarkMeasurement(
        request_id=request_id,
        status=BenchmarkStatus.COMPLETE,
        agent_count=agents,
        seed=44001,
        opportunity_registry_id="shifted_c7_m30",
        trace_mode="NONE",
        output_mode="aggregate_only",
        preparation_nanoseconds=100,
        engine_nanoseconds=int(seconds * 1e9),
        serialization_nanoseconds=200,
        end_to_end_nanoseconds=int(seconds * 1e9) + 300,
        peak_working_set_bytes=123_000_000,
        peak_working_set_source="windows_peak_working_set",
        tracemalloc_peak_bytes=12_000_000,
        processed_events=events,
        opportunities=events - 90,
        purchases=100,
        realized_deliveries=90,
        pending_deliveries=10,
        maximum_queue_size=agents + 10,
        events_per_second=events / seconds,
        commit_hash="a" * 40,
        config_sha256="b" * 64,
        subset_sha256="c" * 64,
        environment="Python 3.12 test",
        diagnostic="complete",
    )


def test_measurement_schema_keeps_runtime_memory_and_engine_counts_separate() -> None:
    row = _measurement(request_id="r1", seconds=2.0)
    assert row.engine_nanoseconds == 2_000_000_000
    assert row.end_to_end_nanoseconds == 2_000_000_300
    assert row.peak_working_set_bytes == 123_000_000
    assert row.tracemalloc_peak_bytes == 12_000_000
    assert row.processed_events == row.opportunities + row.realized_deliveries
    assert row.realized_deliveries + row.pending_deliveries == row.purchases


def test_repetition_summary_retains_runs_and_labels_30_seed_cost_projected() -> None:
    from sme_sim.simulation.performance_verification import summarize_repetitions

    rows = tuple(_measurement(request_id=f"r{i}", seconds=value) for i, value in enumerate((1, 2, 3, 4, 8)))
    summary = summarize_repetitions(rows)
    assert summary.median_seconds == pytest.approx(3.0000003)
    assert summary.minimum_seconds == pytest.approx(1.0000003)
    assert summary.maximum_seconds == pytest.approx(8.0000003)
    assert summary.median_absolute_deviation_seconds == 1.0
    assert summary.projected_sequential_30_seed_seconds == pytest.approx(90.000009)
    assert summary.projection_evidence_type == "PROJECTED"
    assert summary.individual_request_ids == ("r0", "r1", "r2", "r3", "r4")


def test_windows_memory_provider_reports_native_current_and_peak_separately() -> None:
    from sme_sim.simulation.performance_verification import windows_process_memory_bytes

    current, peak = windows_process_memory_bytes(123, query=lambda _pid: (50, 80))
    assert current == 50
    assert peak == 80


class _FakeProcess:
    def __init__(self) -> None:
        self.terminated = False

    def poll(self):
        return -15 if self.terminated else None

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return -15


def test_safety_monitor_aborts_on_timeout_or_working_set_and_keeps_diagnostics() -> None:
    from sme_sim.simulation.performance_verification import monitor_benchmark_process

    clock_values = iter((0.0, 2.0, 4.0))
    process = _FakeProcess()
    timeout = monitor_benchmark_process(
        process,
        maximum_seconds=1.0,
        maximum_working_set_bytes=1_000,
        clock=lambda: next(clock_values),
        memory_reader=lambda _pid: (100, 100),
        sleeper=lambda _seconds: None,
        pid=123,
    )
    assert timeout.status.value == "SAFETY_ABORT"
    assert "wall-clock" in timeout.diagnostic
    assert process.terminated

    process = _FakeProcess()
    clock_values = iter((0.0, 0.1))
    memory = monitor_benchmark_process(
        process,
        maximum_seconds=10.0,
        maximum_working_set_bytes=1_000,
        clock=lambda: next(clock_values),
        memory_reader=lambda _pid: (1_001, 1_100),
        sleeper=lambda _seconds: None,
        pid=123,
    )
    assert memory.status.value == "SAFETY_ABORT"
    assert memory.peak_working_set_bytes == 1_100


def test_descriptive_scaling_is_labelled_empirical_not_asymptotic() -> None:
    from sme_sim.simulation.performance_verification import describe_scaling

    rows = (
        _measurement(request_id="a", seconds=1, agents=100, events=1000),
        _measurement(request_id="b", seconds=2, agents=200, events=2000),
        _measurement(request_id="c", seconds=3, agents=300, events=3000),
    )
    scaling = describe_scaling(rows)
    assert scaling.evidence_type == "EMPIRICAL_SCALING"
    assert scaling.runtime_seconds_per_event > 0
    assert "asymptotic" in scaling.limitation.lower()


def test_invalid_or_incomplete_repetition_set_fails_explicitly() -> None:
    from sme_sim.simulation.performance_verification import BenchmarkStatus, PerformanceVerificationError, summarize_repetitions

    with pytest.raises(PerformanceVerificationError, match="complete"):
        summarize_repetitions((replace(_measurement(request_id="bad", seconds=1), status=BenchmarkStatus.SAFETY_ABORT),))

