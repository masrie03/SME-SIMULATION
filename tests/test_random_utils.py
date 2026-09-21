"""Tests for deterministic random-number utilities."""

import numpy as np

from sme_sim.random_utils import create_child_seeds, create_rng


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

