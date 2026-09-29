from __future__ import annotations

from hashlib import sha256

import pandas as pd
import pytest


def _source() -> pd.DataFrame:
    identities = [f"customer-{index:05d}" for index in range(52_230)]
    history = ["first_purchase"] * 48_000 + ["returning"] * 4_230
    return pd.DataFrame({
        "customer_unique_id": identities,
        "history_state": history,
        "has_lagged_delivery_experience": [index % 3 != 0 for index in range(52_230)],
        "last_purchase_time": [float(index % 100) for index in range(52_230)],
        "future_repeat_outcome": [index % 2 for index in range(52_230)],
    })


def _spec():
    from sme_sim.simulation.experiment_config import load_phase5_experiment_config

    return load_phase5_experiment_config("configs/phase5_experiment.yaml").population


def test_selection_is_exact_unique_parent_only_and_stratified() -> None:
    from sme_sim.simulation.experiment_population import select_phase5_research_population

    source = _source()
    result = select_phase5_research_population(source, _spec())
    selected = result.population
    assert len(selected) == 10_000
    assert selected["customer_unique_id"].is_unique
    assert set(selected["customer_unique_id"]).issubset(set(source["customer_unique_id"]))
    assert result.stratum_allocations == {"first_purchase": 9190, "returning": 810}
    assert selected["history_state"].value_counts().to_dict() == result.stratum_allocations


def test_selection_is_permutation_invariant_and_repeatable() -> None:
    from sme_sim.simulation.experiment_population import select_phase5_research_population

    source = _source()
    first = select_phase5_research_population(source, _spec())
    second = select_phase5_research_population(
        source.sample(frac=1.0, random_state=91).reset_index(drop=True), _spec(),
    )
    assert first.population["customer_unique_id"].tolist() == second.population["customer_unique_id"].tolist()
    assert first.population_identity_sha256 == second.population_identity_sha256


def test_rank_uses_exact_namespaced_stratum_and_persistent_identity_bytes() -> None:
    from sme_sim.simulation.experiment_population import phase5_selection_digest

    expected = sha256(
        b"phase5-research-population-v1\x00returning\x00customer-00001"
    ).hexdigest()
    assert phase5_selection_digest(
        "phase5-research-population-v1", "returning", "customer-00001"
    ) == expected


def test_future_or_post_t0_values_cannot_change_selection() -> None:
    from sme_sim.simulation.experiment_population import select_phase5_research_population

    source = _source()
    first = select_phase5_research_population(source, _spec())
    mutated = source.copy()
    mutated["future_repeat_outcome"] = 1 - mutated["future_repeat_outcome"]
    mutated["post_t0_purchase_count"] = list(reversed(range(len(mutated))))
    second = select_phase5_research_population(mutated, _spec())
    assert first.population["customer_unique_id"].tolist() == second.population["customer_unique_id"].tolist()


def test_phase4d_benchmark_ranking_is_not_reused() -> None:
    from sme_sim.simulation.benchmark_subsets import canonical_benchmark_rank
    from sme_sim.simulation.experiment_population import select_phase5_research_population

    source = _source()
    selected = select_phase5_research_population(source, _spec()).population
    benchmark_ids = sorted(
        source["customer_unique_id"],
        key=lambda value: canonical_benchmark_rank("phase4d-benchmark-v1", value),
    )[:10_000]
    assert set(selected["customer_unique_id"]) != set(benchmark_ids)
    assert selected["selection_namespace"].eq("phase5-research-population-v1").all()


@pytest.mark.parametrize("defect", ["duplicate", "missing_identity", "bad_state", "wrong_count"])
def test_invalid_parent_population_fails_explicitly(defect: str) -> None:
    from sme_sim.simulation.experiment_population import (
        Phase5PopulationError,
        select_phase5_research_population,
    )

    source = _source()
    if defect == "duplicate":
        source.loc[1, "customer_unique_id"] = source.loc[0, "customer_unique_id"]
    elif defect == "missing_identity":
        source.loc[0, "customer_unique_id"] = ""
    elif defect == "bad_state":
        source.loc[0, "history_state"] = "unknown"
    else:
        source = source.iloc[:-1].copy()
    with pytest.raises(Phase5PopulationError):
        select_phase5_research_population(source, _spec())
