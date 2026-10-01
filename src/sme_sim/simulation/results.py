"""Immutable output contracts for one Phase 4C simulation run."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class WeeklyMetrics:
    week_index: int
    period_start_day: float
    period_end_day: float
    realised_opportunity_count: int
    repeat_purchase_count: int
    realised_delivery_count: int
    opportunity_to_purchase_conversion_rate: float | None
    purchases_per_initial_customer: float
    cumulative_retained_customer_count: int
    cumulative_retention_rate: float
    cumulative_purchases_per_customer: float


@dataclass(frozen=True)
class RunMetrics:
    initial_customer_count: int
    realised_opportunity_count: int
    repeat_purchase_count: int
    retained_customer_count: int
    retention_rate: float
    opportunity_to_purchase_conversion_rate: float | None
    purchases_per_customer: float
    customers_with_zero_opportunities: int
    realised_delivery_count: int
    pending_delivery_count_at_end: int
    delivery_difference_valid_count: int
    delivery_difference_mean_days: float | None
    delivery_difference_min_days: float | None
    delivery_difference_max_days: float | None


@dataclass(frozen=True)
class SimulationDiagnostics:
    processed_event_count: int
    maximum_queue_size: int
    rejected_delivery_draw_count: int
    invariant_checks: tuple[str, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class ValidationAgentRecord:
    """Compact, behaviourally inert validation state for a bounded horizon."""

    agent_id: str
    initial_history_state: str
    first_repeat_day: float | None
    repeat_count: int


@dataclass(frozen=True)
class SimulationResult:
    run_identity: str
    trajectory_identity: str
    pairing_identity: str
    regime_id: str
    cohort_identity_hash: str
    artifact_hashes: tuple[tuple[str, str], ...]
    seed: int
    horizon_days: float
    endpoint_convention: str
    weekly_metrics: tuple[WeeklyMetrics, ...]
    run_metrics: RunMetrics
    diagnostics: SimulationDiagnostics
    final_states: tuple[Any, ...] | None
    trace_records: tuple[Any, ...]
    validation_records: tuple[ValidationAgentRecord, ...] | None = None
