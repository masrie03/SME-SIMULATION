"""Canonical behavioural replay evidence for Phase 4D certification."""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from enum import Enum
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from typing import Mapping

from sme_sim.simulation.results import SimulationResult


@dataclass(frozen=True)
class ReplayEquality:
    byte_equal: bool
    numerical_equal: bool
    semantic_equal: bool
    left_digest: str
    right_digest: str
    mismatches: tuple[str, ...]


@dataclass(frozen=True)
class ReplayAuditRecord:
    check: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class FreshProcessReplayRequest:
    command: tuple[str, ...]
    cwd: Path
    python_hash_seed: str
    timeout_seconds: float = 60.0


@dataclass(frozen=True)
class FreshProcessReplayResult:
    returncode: int
    stdout: str
    stderr: str


def canonical_behavioural_payload(result: SimulationResult) -> dict[str, object]:
    """Return outputs determined by behaviour, excluding provenance/trace observability."""

    return {
        "weekly_metrics": _canonical(result.weekly_metrics),
        "run_metrics": _canonical(result.run_metrics),
        "diagnostics": {
            "processed_event_count": result.diagnostics.processed_event_count,
            "maximum_queue_size": result.diagnostics.maximum_queue_size,
            "rejected_delivery_draw_count": result.diagnostics.rejected_delivery_draw_count,
            "warnings": _canonical(result.diagnostics.warnings),
        },
        "final_states": _canonical(result.final_states),
        "horizon_days": result.horizon_days,
        "endpoint_convention": result.endpoint_convention,
    }


def canonical_behavioural_bytes(result: SimulationResult) -> bytes:
    return (json.dumps(
        canonical_behavioural_payload(result),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ) + "\n").encode("utf-8")


def behavioural_digest(result: SimulationResult) -> str:
    return sha256(canonical_behavioural_bytes(result)).hexdigest()


def compare_replays(left: SimulationResult, right: SimulationResult) -> ReplayEquality:
    left_payload = canonical_behavioural_payload(left)
    right_payload = canonical_behavioural_payload(right)
    mismatches = tuple(
        key for key in left_payload if left_payload[key] != right_payload.get(key)
    ) + tuple(key for key in right_payload if key not in left_payload)
    left_bytes = canonical_behavioural_bytes(left)
    right_bytes = canonical_behavioural_bytes(right)
    return ReplayEquality(
        byte_equal=left_bytes == right_bytes,
        numerical_equal=left_payload == right_payload,
        semantic_equal=not mismatches,
        left_digest=sha256(left_bytes).hexdigest(),
        right_digest=sha256(right_bytes).hexdigest(),
        mismatches=mismatches,
    )


def run_fresh_process_replay(request: FreshProcessReplayRequest) -> FreshProcessReplayResult:
    """Run one bounded replay command without a shell or process-local hash inheritance."""

    if not request.command or len(request.command) > 8:
        raise ValueError("fresh-process command must contain 1..8 arguments")
    if request.timeout_seconds <= 0 or request.timeout_seconds > 120:
        raise ValueError("fresh-process timeout must lie in (0, 120] seconds")
    if not request.python_hash_seed.isdigit():
        raise ValueError("PYTHONHASHSEED must be a decimal integer")
    environment = dict(os.environ)
    environment["PYTHONHASHSEED"] = request.python_hash_seed
    completed = subprocess.run(
        request.command,
        cwd=request.cwd,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="strict",
        timeout=request.timeout_seconds,
        shell=False,
        check=False,
    )
    if len(completed.stdout) > 1_000_000 or len(completed.stderr) > 1_000_000:
        raise RuntimeError("fresh-process replay output exceeded the bounded evidence limit")
    return FreshProcessReplayResult(completed.returncode, completed.stdout, completed.stderr)


def _canonical(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return _canonical(asdict(value))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in sorted(value.items(), key=lambda x: str(x[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unsupported replay evidence type: {type(value).__name__}")

