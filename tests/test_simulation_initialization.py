"""Tests for fixed-T0, one-row-per-customer initialization."""

from __future__ import annotations

import pandas as pd
import pytest

from sme_sim.simulation.initialization import (
    InitializationError,
    audit_initialization_population,
    build_snapshot_repeat_target,
    derive_t0,
    materialize_initialization_records,
    select_initialization_snapshot,
)
from sme_sim.simulation.semantics import load_simulation_semantics


@pytest.fixture
def semantics():
    return load_simulation_semantics("configs/simulation_semantics.yaml")


@pytest.fixture
def cutoff() -> pd.Timestamp:
    return pd.Timestamp("2020-02-01")


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_unique_id": ["A", "A", "A", "B", "B", "C", "D"],
            "index_timestamp": pd.to_datetime(
                [
                    "2020-01-01",
                    "2020-01-20",
                    "2020-03-01",
                    "2020-01-10",
                    "2020-01-25",
                    "2020-01-15",
                    "2020-03-03",
                ]
            ),
            "primary_index_eligible": [True, True, True, True, False, False, True],
            "episode_index": [1, 2, 3, 1, 2, 1, 1],
            "prior_episode_count": [0, 1, 2, 0, 1, 0, 0],
            "repeat_within_180d": [0, 1, 1, 0, 1, 0, 1],
        },
        index=[100, 101, 102, 200, 201, 300, 400],
    )


def test_selects_latest_eligible_row_at_or_before_t0(
    frame: pd.DataFrame, cutoff: pd.Timestamp, semantics
) -> None:
    snapshot = select_initialization_snapshot(frame, cutoff, semantics)
    selected = snapshot.rows.set_index("customer_unique_id")

    assert selected.loc["A", "episode_index"] == 2
    assert selected.loc["B", "episode_index"] == 1
    assert set(selected.index) == {"A", "B"}
    assert snapshot.rows["customer_unique_id"].is_unique


def test_post_t0_mutation_cannot_change_snapshot(
    frame: pd.DataFrame, cutoff: pd.Timestamp, semantics
) -> None:
    before = select_initialization_snapshot(frame, cutoff, semantics).rows
    changed = frame.copy()
    changed.loc[changed["index_timestamp"] > cutoff, "prior_episode_count"] = 999
    changed.loc[changed["index_timestamp"] > cutoff, "repeat_within_180d"] = 999
    after = select_initialization_snapshot(changed, cutoff, semantics).rows

    pd.testing.assert_frame_equal(before, after)


def test_duplicate_latest_timestamp_for_customer_is_rejected(
    frame: pd.DataFrame, cutoff: pd.Timestamp, semantics
) -> None:
    duplicate = frame.loc[[101]].copy()
    duplicate.index = [999]
    duplicated = pd.concat([frame, duplicate])

    with pytest.raises(InitializationError, match="ambiguous latest eligible row"):
        select_initialization_snapshot(duplicated, cutoff, semantics)


def test_customer_id_cannot_substitute_for_persistent_identity(
    frame: pd.DataFrame, cutoff: pd.Timestamp, semantics
) -> None:
    wrong = frame.rename(columns={"customer_unique_id": "customer_id"})

    with pytest.raises(InitializationError, match="customer_unique_id"):
        select_initialization_snapshot(wrong, cutoff, semantics)


def test_ineligible_rows_and_customers_without_pre_t0_history_are_excluded(
    frame: pd.DataFrame, cutoff: pd.Timestamp, semantics
) -> None:
    rows = select_initialization_snapshot(frame, cutoff, semantics).rows

    assert set(rows["customer_unique_id"]) == {"A", "B"}
    assert rows["primary_index_eligible"].eq(True).all()  # noqa: E712
    assert rows["index_timestamp"].le(cutoff).all()


def test_input_order_does_not_change_selected_rows(
    frame: pd.DataFrame, cutoff: pd.Timestamp, semantics
) -> None:
    first = select_initialization_snapshot(frame, cutoff, semantics).rows
    shuffled = frame.sample(frac=1.0, random_state=42)
    second = select_initialization_snapshot(shuffled, cutoff, semantics).rows

    pd.testing.assert_frame_equal(first, second)


def test_source_frame_is_not_mutated(
    frame: pd.DataFrame, cutoff: pd.Timestamp, semantics
) -> None:
    before = frame.copy(deep=True)
    select_initialization_snapshot(frame, cutoff, semantics)
    pd.testing.assert_frame_equal(frame, before)


def test_eligibility_must_contain_only_booleans(
    frame: pd.DataFrame, cutoff: pd.Timestamp, semantics
) -> None:
    invalid = frame.copy()
    invalid["primary_index_eligible"] = invalid["primary_index_eligible"].astype(object)
    invalid.loc[100, "primary_index_eligible"] = "yes"

    with pytest.raises(InitializationError, match="boolean"):
        select_initialization_snapshot(invalid, cutoff, semantics)


def test_timezone_mismatch_fails_clearly(
    frame: pd.DataFrame, semantics
) -> None:
    aware_cutoff = pd.Timestamp("2020-02-01", tz="UTC")

    with pytest.raises(InitializationError, match="timezone"):
        select_initialization_snapshot(frame, aware_cutoff, semantics)


def test_duplicate_source_index_is_rejected(
    frame: pd.DataFrame, cutoff: pd.Timestamp, semantics
) -> None:
    duplicated_index = frame.copy()
    duplicated_index.index = [100, 100, 102, 200, 201, 300, 400]

    with pytest.raises(InitializationError, match="source index"):
        select_initialization_snapshot(duplicated_index, cutoff, semantics)


def test_provenance_records_cutoff_counts_and_source_rows(
    frame: pd.DataFrame, cutoff: pd.Timestamp, semantics
) -> None:
    snapshot = select_initialization_snapshot(frame, cutoff, semantics)

    assert snapshot.provenance.cutoff == cutoff
    assert snapshot.provenance.identity_field == "customer_unique_id"
    assert snapshot.provenance.timestamp_field == "index_timestamp"
    assert snapshot.provenance.eligibility_field == "primary_index_eligible"
    assert snapshot.provenance.source_row_count == 7
    assert snapshot.provenance.eligible_pre_cutoff_count == 3
    assert snapshot.provenance.selected_customer_count == 2
    assert snapshot.provenance.source_row_ids == (101, 200)


def test_outcome_values_are_not_used_for_row_selection(
    frame: pd.DataFrame, cutoff: pd.Timestamp, semantics
) -> None:
    first = select_initialization_snapshot(frame, cutoff, semantics).rows
    changed = frame.copy()
    changed["repeat_within_180d"] = list(reversed(changed["repeat_within_180d"].tolist()))
    second = select_initialization_snapshot(changed, cutoff, semantics).rows

    assert first["_source_row_id"].tolist() == second["_source_row_id"].tolist()


def _phase4b_episodes() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_unique_id": ["A", "A", "A", "B", "C", "C", "D", "D"],
            "episode_index": [1, 2, 3, 1, 1, 2, 1, 2],
            "episode_start_timestamp": pd.to_datetime(
                [
                    "2020-01-01", "2020-01-20", "2020-03-01",
                    "2020-01-10", "2020-01-15", "2020-02-02",
                    "2020-01-05", "2020-01-25",
                ]
            ),
            "episode_completion_timestamp": pd.to_datetime(
                [
                    "2020-01-05", None, "2020-03-05", "2020-01-15",
                    "2020-01-20", "2020-02-05", "2020-01-10", "2020-01-28",
                ]
            ),
        }
    )


def _phase4b_features() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_unique_id": ["A", "B", "C", "D"],
            "episode_index": [1, 1, 1, 2],
            "index_timestamp": pd.to_datetime(
                ["2020-01-05", "2020-01-15", "2020-01-20", "2020-01-28"]
            ),
            "primary_index_eligible": [True, True, True, True],
            "prior_episode_count": [0, 0, 0, 1],
            "index_episode_max_delivery_difference_days": [-2.0, 0.0, float("nan"), 3.0],
        }
    )


def test_phase4b_actual_latest_unresolved_episode_excludes_without_backtracking(semantics) -> None:
    audit = audit_initialization_population(
        _phase4b_episodes(), _phase4b_features(), pd.Timestamp("2020-02-01"), semantics
    )

    assert set(audit.rows["customer_unique_id"]) == {"B", "C", "D"}
    assert audit.exclusions.loc[0, "customer_unique_id"] == "A"
    assert audit.exclusions.loc[0, "episode_index"] == 2
    assert audit.exclusions.loc[0, "reason"] == "latest_pre_t0_delivery_unresolved"


def test_phase4b_post_t0_purchase_cannot_change_initialization(semantics) -> None:
    episodes = _phase4b_episodes()
    before = audit_initialization_population(
        episodes, _phase4b_features(), pd.Timestamp("2020-02-01"), semantics
    ).rows
    changed = episodes.copy()
    changed.loc[changed["episode_start_timestamp"].gt("2020-02-01"), "episode_completion_timestamp"] = "2099-01-01"
    after = audit_initialization_population(
        changed, _phase4b_features(), pd.Timestamp("2020-02-01"), semantics
    ).rows
    pd.testing.assert_frame_equal(before, after)


def test_phase4b_uses_feature_index_timestamp_when_episode_stream_also_has_column(semantics) -> None:
    episodes = _phase4b_episodes()
    episodes["index_timestamp"] = episodes["episode_completion_timestamp"].astype("string")
    audit = audit_initialization_population(
        episodes, _phase4b_features(), pd.Timestamp("2020-02-01"), semantics
    )
    assert pd.api.types.is_datetime64_any_dtype(audit.rows["index_timestamp"])
    assert audit.rows["index_timestamp"].le(pd.Timestamp("2020-02-01")).all()


def test_phase4b_latest_tie_is_rejected(semantics) -> None:
    episodes = _phase4b_episodes()
    duplicate = episodes.loc[episodes["customer_unique_id"].eq("B")].copy()
    duplicate["episode_index"] = 99
    with pytest.raises(InitializationError, match="ambiguous latest purchase"):
        audit_initialization_population(
            pd.concat([episodes, duplicate], ignore_index=True),
            _phase4b_features(),
            pd.Timestamp("2020-02-01"),
            semantics,
        )


def test_derive_t0_uses_timestamp_arithmetic_only() -> None:
    assert derive_t0(pd.Timestamp("2020-12-31 12:00"), 180) == pd.Timestamp("2020-07-04 12:00")


def test_snapshot_target_uses_open_closed_window_and_counts_customers_once(semantics) -> None:
    audit = audit_initialization_population(
        _phase4b_episodes(), _phase4b_features(), pd.Timestamp("2020-02-01"), semantics
    )
    future = pd.DataFrame(
        {
            "customer_unique_id": ["B", "B", "C", "D", "D"],
            "episode_start_timestamp": pd.to_datetime(
                    ["2020-02-01", "2020-02-02", "2020-07-31", "2020-03-01", "2020-08-01"]
            ),
        }
    )
    target = build_snapshot_repeat_target(audit, future, 180)
    assert target.population_count == 3
    assert target.repeat_customer_count == 2
    assert target.repeat_rate == pytest.approx(2 / 3)


def test_materialization_preserves_missing_delivery_semantics_and_cooldown(semantics) -> None:
    audit = audit_initialization_population(
        _phase4b_episodes(), _phase4b_features(), pd.Timestamp("2020-02-01"), semantics
    )
    rows = materialize_initialization_records(audit, cooldown_days=30)
    customer_c = rows.set_index("customer_unique_id").loc["C"]
    assert pd.isna(customer_c["lagged_delivery_difference_days"])
    assert customer_c["has_lagged_delivery_experience"] == False  # noqa: E712
    assert customer_c["delivery_utility_input"] == 0.0
    assert (rows["eligibility_not_before"] == rows["last_purchase_time"] + pd.Timedelta(days=30)).all()
    assert rows["initially_eligible"].eq(False).all()
