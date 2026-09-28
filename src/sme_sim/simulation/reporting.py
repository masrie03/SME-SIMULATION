"""Compact online aggregation under the Phase 4C half-open horizon."""

from __future__ import annotations

from math import isfinite

from sme_sim.simulation.results import RunMetrics, WeeklyMetrics


HORIZON_DAYS = 364.0
REPORTING_PERIODS = 52
PERIOD_DAYS = 7.0


class ReportingContractError(ValueError):
    """Raised when aggregation inputs violate the production boundary."""


class WeeklyAccumulator:
    """Accumulate fixed-size counters without influencing engine behaviour."""

    def __init__(self, *, initial_customer_count: int) -> None:
        if (
            isinstance(initial_customer_count, bool)
            or not isinstance(initial_customer_count, int)
            or initial_customer_count <= 0
        ):
            raise ReportingContractError("initial_customer_count must be positive")
        self.initial_customer_count = initial_customer_count
        self._opportunities = [0] * REPORTING_PERIODS
        self._purchases = [0] * REPORTING_PERIODS
        self._deliveries = [0] * REPORTING_PERIODS
        self._opportunity_agents: set[str] = set()
        self._first_purchase_week: dict[str, int] = {}
        self._delivery_differences: list[float] = []

    def record_opportunity(self, agent_id: str, event_time: float, purchased: bool) -> None:
        week = _week_index(event_time)
        if not isinstance(agent_id, str) or not agent_id:
            raise ReportingContractError("agent_id must be non-empty")
        if not isinstance(purchased, bool):
            raise ReportingContractError("purchased must be boolean")
        self._opportunities[week] += 1
        self._opportunity_agents.add(agent_id)
        if purchased:
            self._purchases[week] += 1
            self._first_purchase_week.setdefault(agent_id, week)

    def record_delivery(self, event_time: float, *, signed_delivery_difference_days: float) -> None:
        week = _week_index(event_time)
        if isinstance(signed_delivery_difference_days, bool) or not isfinite(
            float(signed_delivery_difference_days)
        ):
            raise ReportingContractError("delivery difference must be finite")
        self._deliveries[week] += 1
        self._delivery_differences.append(float(signed_delivery_difference_days))

    def finalize(
        self, *, pending_delivery_count_at_end: int
    ) -> tuple[tuple[WeeklyMetrics, ...], RunMetrics]:
        if (
            isinstance(pending_delivery_count_at_end, bool)
            or not isinstance(pending_delivery_count_at_end, int)
            or pending_delivery_count_at_end < 0
        ):
            raise ReportingContractError("pending delivery count must be non-negative")

        cumulative_purchases = 0
        weekly: list[WeeklyMetrics] = []
        for index in range(REPORTING_PERIODS):
            opportunities = self._opportunities[index]
            purchases = self._purchases[index]
            cumulative_purchases += purchases
            cumulative_retained = sum(
                first_week <= index for first_week in self._first_purchase_week.values()
            )
            weekly.append(
                WeeklyMetrics(
                    week_index=index + 1,
                    period_start_day=index * PERIOD_DAYS,
                    period_end_day=(index + 1) * PERIOD_DAYS,
                    realised_opportunity_count=opportunities,
                    repeat_purchase_count=purchases,
                    realised_delivery_count=self._deliveries[index],
                    opportunity_to_purchase_conversion_rate=(
                        purchases / opportunities if opportunities else None
                    ),
                    purchases_per_initial_customer=purchases / self.initial_customer_count,
                    cumulative_retained_customer_count=cumulative_retained,
                    cumulative_retention_rate=cumulative_retained / self.initial_customer_count,
                    cumulative_purchases_per_customer=(
                        cumulative_purchases / self.initial_customer_count
                    ),
                )
            )

        total_opportunities = sum(self._opportunities)
        total_purchases = sum(self._purchases)
        retained = len(self._first_purchase_week)
        differences = self._delivery_differences
        run = RunMetrics(
            initial_customer_count=self.initial_customer_count,
            realised_opportunity_count=total_opportunities,
            repeat_purchase_count=total_purchases,
            retained_customer_count=retained,
            retention_rate=retained / self.initial_customer_count,
            opportunity_to_purchase_conversion_rate=(
                total_purchases / total_opportunities if total_opportunities else None
            ),
            purchases_per_customer=total_purchases / self.initial_customer_count,
            customers_with_zero_opportunities=(
                self.initial_customer_count - len(self._opportunity_agents)
            ),
            realised_delivery_count=sum(self._deliveries),
            pending_delivery_count_at_end=pending_delivery_count_at_end,
            delivery_difference_valid_count=len(differences),
            delivery_difference_mean_days=(sum(differences) / len(differences) if differences else None),
            delivery_difference_min_days=min(differences) if differences else None,
            delivery_difference_max_days=max(differences) if differences else None,
        )
        return tuple(weekly), run


def _week_index(event_time: float) -> int:
    if isinstance(event_time, bool) or not isfinite(float(event_time)):
        raise ReportingContractError("event time must be finite")
    value = float(event_time)
    if not 0.0 <= value < HORIZON_DAYS:
        raise ReportingContractError("event time must lie in the half-open [0, 364) horizon")
    index = int(value // PERIOD_DAYS)
    if not 0 <= index < REPORTING_PERIODS:
        raise ReportingContractError("event would create an invalid reporting week")
    return index
