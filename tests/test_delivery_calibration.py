"""Tests for coherent delivery-reference construction and transformations."""

from __future__ import annotations

import pandas as pd
import pytest

from sme_sim.random_utils import RandomStreamKey
from sme_sim.simulation.delivery_calibration import (
    DeliveryTransformationError,
    build_delivery_pair_reference,
    build_delivery_uncertainty_set,
    delivery_refit_intercept_as_alpha,
    fit_central_delivery_proxy,
    sample_delivery_pair,
    transform_delivery_pair,
)


def _inputs():
    episodes = pd.DataFrame(
        {"customer_unique_id": ["A", "B"], "episode_index": [1, 1], "order_ids": ["o2|o1", "o3"]}
    )
    orders = pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3"],
            "order_purchase_timestamp": pd.to_datetime(["2020-01-01"] * 3),
            "order_estimated_delivery_date": pd.to_datetime(["2020-01-11", "2020-01-13", None]),
            "order_delivered_customer_date": pd.to_datetime(["2020-01-13", "2020-01-15", "2020-01-09"]),
        }
    )
    return episodes, orders


def test_reference_preserves_coherent_triples_and_selects_maximum_deviation() -> None:
    result = build_delivery_pair_reference(*_inputs())
    assert result.valid_count == 1
    assert result.excluded_count == 1
    row = result.pairs.iloc[0]
    assert row["source_order_id"] == "o1"  # D ties at +2; stable order_id tie-break
    assert row["estimated_duration_days"] == 10.0
    assert row["signed_deviation_days"] == 2.0
    assert row["actual_duration_days"] == 12.0
    assert row["actual_duration_days"] == row["estimated_duration_days"] + row["signed_deviation_days"]
    assert result.exclusions.iloc[0]["reason"] == "incomplete_delivery_triple"


def test_pair_sampling_is_keyed_and_never_recombines_components() -> None:
    pairs = pd.DataFrame(
        {"source_order_id": ["a", "b"], "estimated_duration_days": [10.0, 20.0], "signed_deviation_days": [2.0, -3.0], "actual_duration_days": [12.0, 17.0]}
    )
    key = RandomStreamKey(42, 0, "A", 1, "delivery_pair")
    first = sample_delivery_pair(pairs, key)
    second = sample_delivery_pair(pairs.iloc[::-1], key)
    assert first == second
    assert first.actual_duration_days == first.estimated_duration_days + first.signed_deviation_days


def test_additive_transform_preserves_e_and_updates_d_and_a() -> None:
    pair = sample_delivery_pair(build_delivery_pair_reference(*_inputs()).pairs, RandomStreamKey(1, 0, "A", 1, "delivery_pair"))
    shifted = transform_delivery_pair(pair, signed_day_shift=-1.5)
    assert shifted.estimated_duration_days == pair.estimated_duration_days
    assert shifted.signed_deviation_days == pair.signed_deviation_days - 1.5
    assert shifted.actual_duration_days == pair.actual_duration_days - 1.5


def test_infeasible_transform_is_rejected_not_clamped() -> None:
    pair = sample_delivery_pair(build_delivery_pair_reference(*_inputs()).pairs, RandomStreamKey(1, 0, "A", 1, "delivery_pair"))
    with pytest.raises(DeliveryTransformationError, match="strictly positive"):
        transform_delivery_pair(pair, signed_day_shift=-100.0)


def test_sampling_resamples_deterministically_and_surfaces_exhaustion() -> None:
    pairs = pd.DataFrame(
        {"source_order_id": ["bad"], "estimated_duration_days": [1.0], "signed_deviation_days": [-0.5], "actual_duration_days": [0.5]}
    )
    key = RandomStreamKey(42, 0, "A", 1, "delivery_pair")
    with pytest.raises(DeliveryTransformationError, match="2 rejected attempts"):
        sample_delivery_pair(pairs, key, signed_day_shift=-1.0, max_attempts=2)


def _refit_frame() -> pd.DataFrame:
    rows = 120
    return pd.DataFrame(
        {
            "customer_unique_id": [f"c{i // 2}" for i in range(rows)],
            "primary_outcome_observable": [True] * rows,
            "repeat_within_180d": [1 if i % 11 == 0 else 0 for i in range(rows)],
            "signed_delivery_difference_days": [float((i % 13) - 6) for i in range(rows)],
        }
    )


def test_delivery_refit_is_exact_ordinary_mle_clustered_delivery_only_specification() -> None:
    result = fit_central_delivery_proxy(_refit_frame())
    assert result.term_names == ("const", "signed_delivery_difference_days")
    assert result.estimator == "ordinary_mle_logit"
    assert result.cluster_variable == "customer_unique_id"
    assert result.n_observations == 120
    assert result.positives == 11
    assert result.used_fallback_estimator is False


def test_delivery_refit_intercept_is_explicitly_not_simulator_alpha() -> None:
    result = fit_central_delivery_proxy(_refit_frame())
    record = result.to_record()
    assert "delivery_refit_intercept" in record
    assert "theta_delivery_signed_days" in record
    assert record["delivery_refit_intercept_simulator_consumable"] is False
    assert "alpha" not in record
    with pytest.raises(DeliveryTransformationError, match="not simulator alpha"):
        delivery_refit_intercept_as_alpha(result)


def test_uncertainty_set_is_same_scale_finite_and_nonprobabilistic() -> None:
    result = fit_central_delivery_proxy(_refit_frame())
    temporal = pd.DataFrame(
        {
            "specification_id": ["T10", "T15", "T20", "T25"],
            "delivery_feature": ["signed_delivery_difference_days"] * 4,
            "delivery_coefficient": [-0.01, -0.02, result.theta_delivery_signed_days, 0.01],
            "fit_succeeded": [True] * 4,
        }
    )
    entries = build_delivery_uncertainty_set(result, temporal)
    sources = {source for entry in entries for source in entry.provenance}
    assert {"central_refit", "clustered_ci_lower", "clustered_ci_upper", "T10", "T15", "T20", "T25", "zero_effect"}.issubset(sources)
    assert any(entry.value == 0.0 for entry in entries)
    assert any(entry.value > 0 for entry in entries)
    assert all(not hasattr(entry, field) for entry in entries for field in ("probability", "weight", "rank", "score", "distribution", "winner"))
    with pytest.raises(DeliveryTransformationError, match="same signed-days scale"):
        build_delivery_uncertainty_set(result, temporal.assign(delivery_feature="delivery_binary_late"))
