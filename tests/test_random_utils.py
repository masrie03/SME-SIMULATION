"""Tests for deterministic random-number utilities."""

import subprocess
import sys

import numpy as np

import pytest

from sme_sim.random_utils import (
    RandomStreamKey,
    create_child_seeds,
    create_keyed_rng,
    create_rng,
    derive_keyed_seed,
)


def test_same_seed_produces_identical_random_sequence() -> None:
    first = create_rng(42).random(20)
    second = create_rng(42).random(20)

    np.testing.assert_array_equal(first, second)


def test_different_child_seeds_produce_different_sequences() -> None:
    first_seed, second_seed = create_child_seeds(42, 2)
    first = create_rng(int(first_seed)).random(20)
    second = create_rng(int(second_seed)).random(20)

    assert not np.array_equal(first, second)


def test_child_seeds_are_reproducible_from_same_master_seed() -> None:
    first = create_child_seeds(8675309, 10)
    second = create_child_seeds(8675309, 10)

    np.testing.assert_array_equal(first, second)
    assert len(np.unique(first)) == len(first)


def test_keyed_rng_is_stable_across_request_order() -> None:
    keys = [
        RandomStreamKey(42, 1, "A", 1, "purchase"),
        RandomStreamKey(42, 1, "B", 1, "purchase"),
    ]
    forward = {key: create_keyed_rng(key).random() for key in keys}
    reverse = {key: create_keyed_rng(key).random() for key in reversed(keys)}
    assert forward == reverse


def test_draw_domains_and_scenario_scopes_are_isolated() -> None:
    purchase = RandomStreamKey(42, 1, "A", 1, "purchase")
    delivery = RandomStreamKey(42, 1, "A", 1, "delivery")
    scenario = RandomStreamKey(42, 1, "A", 1, "delivery", "scenario-a")
    assert derive_keyed_seed(purchase) != derive_keyed_seed(delivery)
    assert derive_keyed_seed(delivery) != derive_keyed_seed(scenario)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"master_seed": -1},
        {"run_id": -1},
        {"opportunity_index": -1},
        {"agent_id": ""},
        {"draw_type": ""},
        {"scenario_scope": ""},
    ],
)
def test_random_stream_key_rejects_invalid_components(kwargs: dict[str, object]) -> None:
    values = dict(
        master_seed=42,
        run_id=1,
        agent_id="A",
        opportunity_index=1,
        draw_type="purchase",
        scenario_scope="common",
    )
    values.update(kwargs)
    with pytest.raises(ValueError):
        RandomStreamKey(**values)


def test_keyed_seed_is_stable_across_fresh_processes() -> None:
    script = (
        "from sme_sim.random_utils import RandomStreamKey, derive_keyed_seed; "
        "print(derive_keyed_seed(RandomStreamKey(42, 1, 'A', 1, 'purchase')))"
    )
    outputs = [
        subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        for _ in range(2)
    ]
    assert outputs[0]
    assert outputs[0] == outputs[1]
