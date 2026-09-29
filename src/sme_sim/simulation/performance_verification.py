"""Isolated Phase 4D runtime and memory measurement contracts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from enum import Enum
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import tracemalloc
from typing import Callable, Protocol

import pandas as pd

from sme_sim.simulation.atomic_io import atomic_write_text
from sme_sim.simulation.benchmark_subsets import build_nested_benchmark_subsets
from sme_sim.simulation.decision_runtime import ScenarioInputs
from sme_sim.simulation.engine import prepare_simulation_run, run_simulation
from sme_sim.simulation.engine_config import TraceLevel, load_simulation_engine_config
from sme_sim.simulation.handoff import load_and_validate_handoff
from sme_sim.simulation.runtime_state import initialize_population


class PerformanceVerificationError(RuntimeError):
    pass


class BenchmarkStatus(str, Enum):
    COMPLETE = "COMPLETE"
    SAFETY_ABORT = "SAFETY_ABORT"
    FAILED = "FAILED"
    SKIPPED_FOR_SAFETY = "SKIPPED_FOR_SAFETY"


@dataclass(frozen=True)
class BenchmarkRequest:
    request_id: str
    repository_root: str
    config_path: str
    namespace: str
    subset_size: int
    subset_sha256: str
    seed: int
    opportunity_registry_id: str
    delivery_sensitivity_provenance: str
    trace_mode: str = "NONE"
    output_mode: str = "aggregate_only"


@dataclass(frozen=True)
class BenchmarkMeasurement:
    request_id: str
    status: BenchmarkStatus
    agent_count: int
    seed: int
    opportunity_registry_id: str
    trace_mode: str
    output_mode: str
    preparation_nanoseconds: int
    engine_nanoseconds: int
    serialization_nanoseconds: int
    end_to_end_nanoseconds: int
    peak_working_set_bytes: int
    peak_working_set_source: str
    tracemalloc_peak_bytes: int
    processed_events: int
    opportunities: int
    purchases: int
    realized_deliveries: int
    pending_deliveries: int
    maximum_queue_size: int
    events_per_second: float
    commit_hash: str
    config_sha256: str
    subset_sha256: str
    environment: str
    diagnostic: str


@dataclass(frozen=True)
class BenchmarkSummary:
    median_seconds: float
    minimum_seconds: float
    maximum_seconds: float
    median_absolute_deviation_seconds: float
    projected_sequential_30_seed_seconds: float
    projection_evidence_type: str
    individual_request_ids: tuple[str, ...]


@dataclass(frozen=True)
class ScalingDescription:
    evidence_type: str
    runtime_seconds_per_event: float
    intercept_seconds: float
    residual_seconds: tuple[float, ...]
    limitation: str


@dataclass(frozen=True)
class MonitorOutcome:
    status: BenchmarkStatus
    returncode: int | None
    elapsed_seconds: float
    peak_working_set_bytes: int
    diagnostic: str


class ProcessLike(Protocol):
    def poll(self): ...
    def terminate(self): ...
    def wait(self, timeout=None): ...


def summarize_repetitions(rows: tuple[BenchmarkMeasurement, ...]) -> BenchmarkSummary:
    if not rows or any(row.status is not BenchmarkStatus.COMPLETE for row in rows):
        raise PerformanceVerificationError("all repetition rows must be complete")
    # The frozen Phase 4D target is end-to-end single-seed wall time. Engine-only
    # time remains a separately reported diagnostic and must not replace it.
    seconds = [row.end_to_end_nanoseconds / 1e9 for row in rows]
    median = float(statistics.median(seconds))
    deviations = [abs(value - median) for value in seconds]
    return BenchmarkSummary(
        median, min(seconds), max(seconds), float(statistics.median(deviations)),
        30.0 * median, "PROJECTED", tuple(row.request_id for row in rows),
    )


def describe_scaling(rows: tuple[BenchmarkMeasurement, ...]) -> ScalingDescription:
    complete = tuple(row for row in rows if row.status is BenchmarkStatus.COMPLETE)
    if len(complete) < 2:
        raise PerformanceVerificationError("scaling description requires at least two complete rows")
    x = [float(row.processed_events) for row in complete]
    y = [row.engine_nanoseconds / 1e9 for row in complete]
    x_mean, y_mean = statistics.mean(x), statistics.mean(y)
    denominator = sum((value - x_mean) ** 2 for value in x)
    slope = sum((a - x_mean) * (b - y_mean) for a, b in zip(x, y)) / denominator if denominator else 0.0
    intercept = y_mean - slope * x_mean
    residuals = tuple(observed - (intercept + slope * events) for events, observed in zip(x, y))
    return ScalingDescription(
        "EMPIRICAL_SCALING", slope, intercept, residuals,
        "Descriptive measurements do not establish formal asymptotic complexity.",
    )


def windows_process_memory_bytes(
    pid: int,
    *,
    query: Callable[[int], tuple[int, int]] | None = None,
) -> tuple[int, int]:
    """Return (current working set, peak working set) in bytes."""

    if query is not None:
        current, peak = query(pid)
        return int(current), int(peak)
    if os.name != "nt":
        raise PerformanceVerificationError("Windows native process memory measurement is unavailable")
    return _windows_memory_query(pid)


def monitor_benchmark_process(
    process: ProcessLike,
    *,
    maximum_seconds: float,
    maximum_working_set_bytes: int,
    clock: Callable[[], float] = time.monotonic,
    memory_reader: Callable[[int], tuple[int, int]] = windows_process_memory_bytes,
    sleeper: Callable[[float], None] = time.sleep,
    pid: int | None = None,
) -> MonitorOutcome:
    start = clock(); peak = 0; target_pid = pid if pid is not None else int(getattr(process, "pid"))
    while process.poll() is None:
        now = clock()
        current, observed_peak = memory_reader(target_pid)
        peak = max(peak, current, observed_peak)
        if now - start > maximum_seconds:
            process.terminate(); process.wait(timeout=10)
            return MonitorOutcome(BenchmarkStatus.SAFETY_ABORT, process.poll(), now-start, peak,
                                  "wall-clock safety ceiling exceeded")
        if current > maximum_working_set_bytes or peak > maximum_working_set_bytes:
            process.terminate(); process.wait(timeout=10)
            return MonitorOutcome(BenchmarkStatus.SAFETY_ABORT, process.poll(), now-start, peak,
                                  "working-set safety ceiling exceeded")
        sleeper(0.1)
    end = clock()
    return MonitorOutcome(BenchmarkStatus.COMPLETE, process.poll(), end-start, peak, "child completed")


def run_benchmark_child(request_path: Path, result_path: Path) -> BenchmarkMeasurement:
    """Execute exactly one protected benchmark request in the current child process."""

    request = BenchmarkRequest(**json.loads(request_path.read_text(encoding="utf-8")))
    end_to_end_start = time.perf_counter_ns()
    root = Path(request.repository_root).resolve()
    config_path = Path(request.config_path)
    if not config_path.is_absolute(): config_path = root / config_path
    config_bytes = config_path.read_bytes()
    config = load_simulation_engine_config(config_path)
    handoff = load_and_validate_handoff(
        config, root, request.opportunity_registry_id,
        delivery_sensitivity_provenance=request.delivery_sensitivity_provenance,
    )
    preparation_start = time.perf_counter_ns()
    initialization_path = _resolve(root, config.protected_inputs["initialization"].path)
    delivery_path = _resolve(root, config.protected_inputs["delivery_reference"].path)
    frame = pd.read_csv(initialization_path)
    if request.subset_size > len(frame):
        raise PerformanceVerificationError("benchmark subset exceeds protected cohort")
    subset = build_nested_benchmark_subsets(frame, (request.subset_size,), request.namespace)[0]
    if subset.ordered_identity_sha256 != request.subset_sha256:
        raise PerformanceVerificationError("benchmark subset identity changed")
    if request.subset_size == handoff.population_count:
        benchmark_handoff = handoff
        benchmark_frame = frame.copy(deep=True)
    else:
        benchmark_handoff = replace(
            handoff,
            cohort_identity_hash=subset.ordered_identity_sha256,
            population_count=request.subset_size,
        )
        benchmark_frame = subset.rows.copy(deep=True)
        benchmark_frame["cohort_identity_hash"] = subset.ordered_identity_sha256
    population = initialize_population(
        benchmark_frame, benchmark_handoff, benchmark_handoff.opportunity_regime
    )
    delivery_reference = pd.read_csv(delivery_path)
    scenario = ScenarioInputs(
        0.0, benchmark_handoff.price_sensitivity,
        benchmark_handoff.delivery_sensitivity, 0.0,
    )
    prepared = prepare_simulation_run(
        config=config, handoff=benchmark_handoff, initialization=population,
        delivery_reference=delivery_reference, scenario=scenario,
        master_seed=request.seed, emit_final_states=False, trace_level=TraceLevel.NONE,
    )
    preparation_ns = time.perf_counter_ns() - preparation_start
    tracemalloc.start()
    engine_start = time.perf_counter_ns()
    result = run_simulation(prepared)
    engine_ns = time.perf_counter_ns() - engine_start
    _, py_peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
    serialization_start = time.perf_counter_ns()
    json.dumps({"run_metrics": asdict(result.run_metrics), "diagnostics": asdict(result.diagnostics)},
               sort_keys=True, allow_nan=False)
    serialization_ns = time.perf_counter_ns() - serialization_start
    _, working_peak = windows_process_memory_bytes(os.getpid())
    end_to_end_ns = time.perf_counter_ns() - end_to_end_start
    events = result.diagnostics.processed_event_count
    engine_seconds = engine_ns / 1e9
    measurement = BenchmarkMeasurement(
        request.request_id, BenchmarkStatus.COMPLETE, request.subset_size, request.seed,
        request.opportunity_registry_id, request.trace_mode, request.output_mode,
        preparation_ns, engine_ns, serialization_ns, end_to_end_ns,
        working_peak, "windows_peak_working_set", py_peak, events,
        result.run_metrics.realised_opportunity_count, result.run_metrics.repeat_purchase_count,
        result.run_metrics.realised_delivery_count, result.run_metrics.pending_delivery_count_at_end,
        result.diagnostics.maximum_queue_size, events / engine_seconds if engine_seconds else float("inf"),
        _git_commit(root), sha256(config_bytes).hexdigest(), request.subset_sha256,
        f"Python {platform.python_version()} on {platform.platform()}", "complete",
    )
    atomic_write_text(result_path, json.dumps(_jsonable(measurement), sort_keys=True, indent=2) + "\n")
    return measurement


def _resolve(root: Path, configured: str) -> Path:
    path = Path(configured); return path if path.is_absolute() else root / path


def _git_commit(root: Path) -> str:
    completed = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                               text=True, check=True, shell=False)
    return completed.stdout.strip()


def _jsonable(value: object) -> object:
    if isinstance(value, BenchmarkMeasurement):
        raw = asdict(value); raw["status"] = value.status.value; return raw
    raise TypeError(type(value).__name__)


def _windows_memory_query(pid: int) -> tuple[int, int]:
    import ctypes
    from ctypes import wintypes

    class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]
    process = ctypes.windll.kernel32.OpenProcess(0x0410, False, pid)
    if not process:
        raise PerformanceVerificationError("OpenProcess failed for memory measurement")
    try:
        counters = PROCESS_MEMORY_COUNTERS_EX(); counters.cb = ctypes.sizeof(counters)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            process, ctypes.byref(counters), counters.cb
        )
        if not ok:
            raise PerformanceVerificationError("GetProcessMemoryInfo failed")
        return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)
    finally:
        ctypes.windll.kernel32.CloseHandle(process)


def _main() -> int:
    if len(sys.argv) != 4 or sys.argv[1] != "child":
        raise SystemExit("usage: python -m sme_sim.simulation.performance_verification child REQUEST RESULT")
    run_benchmark_child(Path(sys.argv[2]), Path(sys.argv[3])); return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())

