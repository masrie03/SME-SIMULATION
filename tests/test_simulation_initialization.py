"""Tests for fixed-T0, one-row-per-customer initialization."""

from __future__ import annotations

import pandas as pd
import pytest

from sme_sim.simulation.initialization import (
    InitializationError,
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
