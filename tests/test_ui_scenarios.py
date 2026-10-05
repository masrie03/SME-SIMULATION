from __future__ import annotations

import pandas as pd
import pytest

from sme_sim.ui_data import load_phase5_artifacts
from sme_sim.ui_scenarios import (
    ScenarioNotAvailableError,
    ScenarioRegistry,
    ScenarioRegistryError,
    delivery_label,
    format_percentage,
    format_percentage_points,
    format_relative_change,
    interpret_scenario,
    parse_scenario_id,
    price_label,
    build_primary_evidence,
)


PRIMARY_ROWS = [
    ("P-10_D-5", -0.10, -5, 0.02957),
    ("P-10_D+5", -0.10, 5, 0.02957),
    ("P-10_D0", -0.10, 0, 0.02957),
    ("P-5_D0", -0.05, 0, 0.0257933333333333),
    ("P0_D-5", 0.0, -5, 0.02271),
    ("P0_D-2", 0.0, -2, 0.02271),
    ("P0_D0", 0.0, 0, 0.02271),
    ("P0_D+2", 0.0, 2, 0.02271),
    ("P0_D+5", 0.0, 5, 0.02271),
    ("P+5_D0", 0.05, 0, 0.0202266666666666),
    ("P+10_D-5", 0.10, -5, 0.01806),
    ("P+10_D0", 0.10, 0, 0.01806),
    ("P+10_D+5", 0.10, 5, 0.01806),
]


def primary_frame() -> pd.DataFrame:
    return pd.DataFrame(
        PRIMARY_ROWS,
        columns=["scenario_id", "price_change", "delivery_shift_days", "mean"],
    )


def test_parse_scenario_id_uses_exact_phase5_notation() -> None:
    assert parse_scenario_id("P-10_D+5") == (-0.10, 5)
    assert parse_scenario_id("P0_D0") == (0.0, 0)
    assert parse_scenario_id("P+5_D-2") == (0.05, -2)

    for malformed in ("P10_D0", "P+10D0", "P+3_D0", "P0_D-3", "anything"):
        with pytest.raises(ScenarioRegistryError):
            parse_scenario_id(malformed)


def test_primary_registry_exposes_only_validated_combinations() -> None:
    registry = ScenarioRegistry.from_primary_evidence(primary_frame())

    assert len(registry) == 13
    assert registry.available_price_changes() == (-0.10, -0.05, 0.0, 0.05, 0.10)
    assert registry.available_delivery_shifts(-0.10) == (-5, 0, 5)
    assert registry.available_delivery_shifts(-0.05) == (0,)
    assert registry.available_delivery_shifts(0.0) == (-5, -2, 0, 2, 5)
    assert registry.available_delivery_shifts(0.05) == (0,)
    assert registry.get(0.0, 0)["scenario_id"] == "P0_D0"

    with pytest.raises(ScenarioNotAvailableError):
        registry.get(-0.05, -2)


def test_registry_rejects_duplicate_or_inconsistent_evidence() -> None:
    duplicate = pd.concat([primary_frame(), primary_frame().iloc[[0]]], ignore_index=True)
    with pytest.raises(ScenarioRegistryError, match="duplicate"):
        ScenarioRegistry.from_primary_evidence(duplicate)

    inconsistent = primary_frame()
    inconsistent.loc[0, "price_change"] = 0.10
    with pytest.raises(ScenarioRegistryError, match="does not match"):
        ScenarioRegistry.from_primary_evidence(inconsistent)


def test_baseline_comparison_and_interpretation_are_deterministic() -> None:
    registry = ScenarioRegistry.from_primary_evidence(primary_frame())
    comparison = registry.compare_to_baseline(-0.10, 0)

    assert comparison.absolute_change == pytest.approx(0.00686)
    assert comparison.percentage_point_change == pytest.approx(0.686)
    assert comparison.relative_change == pytest.approx(0.3020695728753853)
    assert format_percentage(comparison.selected_retention) == "2.957%"
    assert format_percentage_points(comparison.percentage_point_change) == "+0.686 pp"
    assert format_relative_change(comparison.relative_change) == "+30.2%"

    text = interpret_scenario(comparison)
    assert "2.957%" in text
    assert "2.271%" in text
    assert "higher by 0.686 percentage points" in text
    assert "causal business effect" in text


def test_human_readable_control_labels() -> None:
    assert price_label(-0.10) == "10% lower"
    assert price_label(0.0) == "No price change"
    assert price_label(0.05) == "5% higher"
    assert delivery_label(-5) == "5 days faster"
    assert delivery_label(0) == "No delivery change"
    assert delivery_label(2) == "2 days slower"


def test_real_primary_evidence_exposes_exact_validated_registry() -> None:
    project_root = __import__("pathlib").Path(__file__).resolve().parents[1]
    registry = ScenarioRegistry.from_primary_evidence(
        build_primary_evidence(load_phase5_artifacts(project_root))
    )

    assert len(registry) == 13
    with pytest.raises(ScenarioNotAvailableError):
        registry.get(-0.05, -2)


def test_primary_evidence_builder_rejects_unexpected_duplicate() -> None:
    price = primary_frame().query("delivery_shift_days == 0").copy()
    delivery = primary_frame().query("price_change == 0").copy()
    joint = primary_frame().query(
        "price_change != 0 and delivery_shift_days != 0"
    ).copy()
    price = pd.concat([price, price.iloc[[0]]], ignore_index=True)

    with pytest.raises(ScenarioRegistryError, match="Unexpected duplicate"):
        build_primary_evidence(
            {
                "price_axis": price,
                "delivery_axis": delivery,
                "joint_conditions": joint,
            }
        )
