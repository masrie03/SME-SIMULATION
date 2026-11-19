from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sme_sim.simulation.comparative_evaluation import (
    build_cohort_comparator_rows,
    cohort_draw_identity,
    draw_cohort_repeat_indicators,
    load_comparative_evaluation_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_comparative_evaluation_config(ROOT / "configs/comparative_evaluation.yaml")


def _population(size: int = 10_000) -> pd.DataFrame:
    return pd.DataFrame({
        "customer_unique_id": [f"customer-{index:05d}" for index in range(size)],
        "research_population_id": ["phase5_research_population_v1"] * size,
    })


def test_cohort_draw_is_boolean_deterministic_and_input_order_independent() -> None:
    population = _population()
    ids = population["customer_unique_id"].tolist()
    first = draw_cohort_repeat_indicators(CONFIG, ids, 51001)
    second = draw_cohort_repeat_indicators(CONFIG, list(reversed(ids)), 51001)

    assert first.dtype == np.bool_
    assert len(first) == 10_000
    assert np.array_equal(first, second)
    assert cohort_draw_identity(CONFIG, 51001) == cohort_draw_identity(CONFIG, 51001)


def test_one_seed_reuses_exact_vector_and_realized_outcome_across_scenarios() -> None:
    rows = build_cohort_comparator_rows(CONFIG, _population())
    seed_rows = rows.loc[rows["seed"].eq(51001)]

    assert len(seed_rows) == 5
    assert seed_rows["draw_identity"].nunique() == 1
    assert seed_rows["draw_vector_sha256"].nunique() == 1
    assert seed_rows["retained_customer_count"].nunique() == 1
    assert seed_rows["retention_rate_52w"].nunique() == 1
    assert seed_rows["total_repeat_purchases"].nunique() == 1


def test_seed_variation_is_allowed_without_exact_probability_requirement() -> None:
    rows = build_cohort_comparator_rows(CONFIG, _population())
    per_seed = rows.loc[rows["scenario_id"].eq("P0_D0")]

    assert per_seed["retention_rate_52w"].nunique() > 1
    assert not per_seed["retention_rate_52w"].eq(CONFIG.cohort_probability).all()
    assert per_seed["retained_customer_count"].between(0, 10_000).all()


def test_cohort_metrics_preserve_one_incidence_and_not_applicable_conversion() -> None:
    rows = build_cohort_comparator_rows(CONFIG, _population())

    assert len(rows) == 150
    assert rows["total_repeat_purchases"].equals(rows["retained_customer_count"])
    assert np.allclose(rows["purchases_per_customer"], rows["retention_rate_52w"])
    assert rows["opportunity_conversion_rate"].isna().all()
    assert rows["opportunity_conversion_applicable"].eq(False).all()
    assert rows["representation"].eq("cohort_bernoulli_baseline").all()


def test_scenario_is_not_part_of_draw_identity() -> None:
    rows = build_cohort_comparator_rows(CONFIG, _population())
    assert rows.groupby("seed")["draw_identity"].nunique().eq(1).all()
    assert rows.groupby("seed")["draw_vector_sha256"].nunique().eq(1).all()
