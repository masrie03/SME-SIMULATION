"""Behaviourally neutral, bounded trace observation for Phase 4C."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from sme_sim.simulation.engine_config import TraceLevel


class TraceContractError(ValueError):
    """Raised when an observation trace would violate its declared bounds."""


@dataclass(frozen=True)
class TraceRecord:
    event_time: float
    event_type: str
    agent_id: str
    event_id: str
    details: tuple[tuple[str, object], ...]

    def __post_init__(self) -> None:
        if isinstance(self.event_time, bool) or not isfinite(float(self.event_time)):
            raise TraceContractError("event_time must be finite")
        for name in ("event_type", "agent_id", "event_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise TraceContractError(f"{name} must be non-empty")


class TraceCollector:
    """Observe already-resolved events without owning RNG or mutable engine state."""

    def __init__(
        self,
        *,
        level: TraceLevel,
        full_trace_max_records: int,
        debug_agent_ids: tuple[str, ...] = (),
    ) -> None:
        if not isinstance(level, TraceLevel):
            raise TraceContractError("level must be a TraceLevel")
        if (
            isinstance(full_trace_max_records, bool)
            or not isinstance(full_trace_max_records, int)
            or full_trace_max_records < 1
        ):
            raise TraceContractError("trace cap must be positive")
        normalized = tuple(sorted(set(debug_agent_ids)))
        if level is TraceLevel.DEBUG_SAMPLE and not normalized:
            raise TraceContractError("debug_agent_ids are required for DEBUG_SAMPLE")
        if any(not isinstance(agent_id, str) or not agent_id for agent_id in normalized):
            raise TraceContractError("debug_agent_ids must be non-empty strings")
        self.level = level
        self.full_trace_max_records = full_trace_max_records
        self.debug_agent_ids = normalized
        self._debug_agents = frozenset(normalized)
        self._records: list[TraceRecord] = []
        self.observed_event_count = 0

    def record(self, record: TraceRecord) -> None:
        if not isinstance(record, TraceRecord):
            raise TypeError("record must be a TraceRecord")
        self.observed_event_count += 1
        persist = self.level is TraceLevel.FULL or (
            self.level is TraceLevel.DEBUG_SAMPLE and record.agent_id in self._debug_agents
        )
        if not persist:
            return
        if len(self._records) >= self.full_trace_max_records:
            raise TraceContractError("trace cap exceeded; silent truncation is prohibited")
        self._records.append(record)

    def records(self) -> tuple[TraceRecord, ...]:
        return tuple(self._records)
