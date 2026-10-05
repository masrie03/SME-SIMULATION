"""Pure scenario-selection and interpretation logic for the Streamlit UI."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Iterator

import pandas as pd


class ScenarioRegistryError(ValueError):
    """Raised when primary scenario evidence is malformed or inconsistent."""


class ScenarioNotAvailableError(ScenarioRegistryError):
    """Raised when a requested combination was not simulated and validated."""


PRIMARY_SCENARIO_IDS = frozenset(
    {
        "P-10_D0", "P-5_D0", "P0_D0", "P+5_D0", "P+10_D0",
        "P0_D-5", "P0_D-2", "P0_D+2", "P0_D+5",
        "P-10_D-5", "P-10_D+5", "P+10_D-5", "P+10_D+5",
    }
)

_SCENARIO_RE = re.compile(r"^P(?P<price>-10|-5|0|\+5|\+10)_D(?P<delivery>-5|-2|0|\+2|\+5)$")


def parse_scenario_id(scenario_id: str) -> tuple[float, int]:
    match = _SCENARIO_RE.fullmatch(str(scenario_id))
    if match is None:
        raise ScenarioRegistryError(f"Malformed or unsupported scenario ID: {scenario_id}")
    return int(match.group("price")) / 100.0, int(match.group("delivery"))


def _normalized_key(price_change: float, delivery_shift: float) -> tuple[float, int]:
    price = round(float(price_change), 8)
    delivery_float = float(delivery_shift)
    if not math.isfinite(price) or not delivery_float.is_integer():
        raise ScenarioRegistryError("Scenario values must be finite and delivery must be whole days")
    return price, int(delivery_float)


def build_primary_evidence(artifacts: dict[str, pd.DataFrame | dict]) -> pd.DataFrame:
    """Assemble the three canonical Phase 5D tables without inventing cells."""
    frames = [artifacts[name] for name in ("price_axis", "delivery_axis", "joint_conditions")]
    if not all(isinstance(frame, pd.DataFrame) for frame in frames):
        raise ScenarioRegistryError("Primary Phase 5D evidence tables are unavailable")
    combined = pd.concat(frames, ignore_index=True)
    duplicate_ids = combined[combined.duplicated("scenario_id", keep=False)]
    duplicate_counts = duplicate_ids["scenario_id"].value_counts().to_dict()
    if duplicate_counts and duplicate_counts != {"P0_D0": 2}:
        raise ScenarioRegistryError(
            f"Unexpected duplicate primary scenario IDs: {duplicate_counts}"
        )
    for scenario_id, rows in duplicate_ids.groupby("scenario_id"):
        for column in combined.columns:
            if rows[column].nunique(dropna=False) != 1:
                raise ScenarioRegistryError(
                    f"Conflicting primary evidence for {scenario_id}"
                )
    return combined.drop_duplicates("scenario_id", keep="first").reset_index(drop=True)


@dataclass(frozen=True)
class BaselineComparison:
    selected_scenario_id: str
    selected_retention: float
    baseline_retention: float
    absolute_change: float
    percentage_point_change: float
    relative_change: float


class ScenarioRegistry:
    def __init__(self, rows: dict[tuple[float, int], pd.Series]) -> None:
        self._rows = rows

    @classmethod
    def from_primary_evidence(cls, evidence: pd.DataFrame) -> "ScenarioRegistry":
        required = {"scenario_id", "price_change", "delivery_shift_days", "mean"}
        missing = sorted(required.difference(evidence.columns))
        if missing:
            raise ScenarioRegistryError(f"Primary evidence is missing columns: {missing}")
        if evidence["scenario_id"].duplicated().any():
            raise ScenarioRegistryError("Primary evidence contains duplicate scenario IDs")
        if set(evidence["scenario_id"].astype(str)) != PRIMARY_SCENARIO_IDS:
            missing_ids = sorted(PRIMARY_SCENARIO_IDS.difference(evidence["scenario_id"].astype(str)))
            extra_ids = sorted(set(evidence["scenario_id"].astype(str)).difference(PRIMARY_SCENARIO_IDS))
            raise ScenarioRegistryError(
                f"Primary scenario registry must contain exactly 13 validated IDs; missing={missing_ids}, extra={extra_ids}"
            )

        rows: dict[tuple[float, int], pd.Series] = {}
        for _, row in evidence.iterrows():
            parsed = parse_scenario_id(str(row["scenario_id"]))
            declared = _normalized_key(row["price_change"], row["delivery_shift_days"])
            if parsed != declared:
                raise ScenarioRegistryError(
                    f"Scenario ID {row['scenario_id']} does not match its declared values"
                )
            if declared in rows:
                raise ScenarioRegistryError(f"Primary evidence contains duplicate combination {declared}")
            retention = float(row["mean"])
            if not math.isfinite(retention) or not 0.0 <= retention <= 1.0:
                raise ScenarioRegistryError(f"Invalid retention for {row['scenario_id']}")
            rows[declared] = row.copy()
        return cls(rows)

    def __len__(self) -> int:
        return len(self._rows)

    def __iter__(self) -> Iterator[pd.Series]:
        return iter(self._rows.values())

    def available_price_changes(self) -> tuple[float, ...]:
        return tuple(sorted({price for price, _ in self._rows}))

    def available_delivery_shifts(self, price_change: float) -> tuple[int, ...]:
        price = round(float(price_change), 8)
        shifts = tuple(sorted(delivery for candidate, delivery in self._rows if candidate == price))
        if not shifts:
            raise ScenarioNotAvailableError(f"No validated scenarios for price change {price_change}")
        return shifts

    def get(self, price_change: float, delivery_shift: float) -> pd.Series:
        key = _normalized_key(price_change, delivery_shift)
        try:
            return self._rows[key].copy()
        except KeyError as exc:
            raise ScenarioNotAvailableError(
                "This price and delivery combination is not available in the validated Phase 5D evidence."
            ) from exc

    def baseline(self) -> pd.Series:
        return self.get(0.0, 0)

    def compare_to_baseline(self, price_change: float, delivery_shift: float) -> BaselineComparison:
        selected = self.get(price_change, delivery_shift)
        baseline = self.baseline()
        selected_retention = float(selected["mean"])
        baseline_retention = float(baseline["mean"])
        absolute = selected_retention - baseline_retention
        relative = absolute / baseline_retention if baseline_retention else math.nan
        return BaselineComparison(
            selected_scenario_id=str(selected["scenario_id"]),
            selected_retention=selected_retention,
            baseline_retention=baseline_retention,
            absolute_change=absolute,
            percentage_point_change=absolute * 100.0,
            relative_change=relative,
        )


def price_label(value: float) -> str:
    percent = round(float(value) * 100)
    if percent == 0:
        return "No price change"
    return f"{abs(percent)}% {'lower' if percent < 0 else 'higher'}"


def delivery_label(value: int | float) -> str:
    days = int(value)
    if days == 0:
        return "No delivery change"
    return f"{abs(days)} {'day' if abs(days) == 1 else 'days'} {'faster' if days < 0 else 'slower'}"


def format_percentage(value: float) -> str:
    return f"{float(value) * 100:.3f}%"


def format_percentage_points(value: float) -> str:
    return f"{float(value):+.3f} pp"


def format_relative_change(value: float) -> str:
    return f"{float(value) * 100:+.1f}%"


def interpret_scenario(comparison: BaselineComparison) -> str:
    if math.isclose(comparison.absolute_change, 0.0, abs_tol=1e-15):
        direction = "unchanged from the reference scenario"
    else:
        adjective = "higher" if comparison.absolute_change > 0 else "lower"
        direction = (
            f"{adjective} by {abs(comparison.percentage_point_change):.3f} "
            "percentage points"
        )
    return (
        f"Under this validated simulation condition, 52-week retention was "
        f"{format_percentage(comparison.selected_retention)}, compared with "
        f"{format_percentage(comparison.baseline_retention)} under the reference "
        f"scenario. Simulated retention was {direction}.\n\n"
        "This difference is conditional on the implemented model, population, "
        "parameter assumptions and opportunity process. It should not be "
        "interpreted as a causal business effect."
    )
