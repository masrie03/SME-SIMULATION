"""Deterministic random-number utilities for reproducible experiments.

Seed policy: every run uses its own ``numpy.random.Generator``. Child seeds are
spawned deterministically from a master seed using ``numpy.random.SeedSequence``;
the same master seed and child count therefore reproduce the same ordered seeds.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _validate_seed(seed: int, name: str = "seed") -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"{name} must be a non-negative integer.")


def create_rng(seed: int) -> np.random.Generator:
    """Return an independent NumPy generator initialized with ``seed``."""
    _validate_seed(seed)
    return np.random.default_rng(seed)


def create_child_seeds(master_seed: int, count: int) -> NDArray[np.uint64]:
    """Create a reproducible ordered array of independent child/run seeds."""
    _validate_seed(master_seed, "master_seed")
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("count must be a positive integer.")

    children = np.random.SeedSequence(master_seed).spawn(count)
    return np.asarray(
        [child.generate_state(1, dtype=np.uint64)[0] for child in children],
        dtype=np.uint64,
    )

