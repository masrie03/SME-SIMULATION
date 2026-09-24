"""Deterministic random-number utilities for reproducible experiments.

Seed policy: every run uses its own ``numpy.random.Generator``. Child seeds are
spawned deterministically from a master seed using ``numpy.random.SeedSequence``;
the same master seed and child count therefore reproduce the same ordered seeds.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass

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


@dataclass(frozen=True)
class RandomStreamKey:
    """Stable identity for one simulation draw domain."""

    master_seed: int
    run_id: int
    agent_id: str
    opportunity_index: int
    draw_type: str
    scenario_scope: str = "common"

    def __post_init__(self) -> None:
        _validate_seed(self.master_seed, "master_seed")
        _validate_seed(self.run_id, "run_id")
        _validate_seed(self.opportunity_index, "opportunity_index")
        for name in ("agent_id", "draw_type", "scenario_scope"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")


def derive_keyed_seed(key: RandomStreamKey) -> int:
    """Derive a stable seed without depending on draw-request order."""

    if not isinstance(key, RandomStreamKey):
        raise TypeError("key must be a RandomStreamKey.")
    encoded = json.dumps(
        dataclasses.asdict(key), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    words = np.frombuffer(hashlib.sha256(encoded).digest(), dtype="<u4")
    sequence = np.random.SeedSequence([key.master_seed, *map(int, words)])
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def create_keyed_rng(key: RandomStreamKey) -> np.random.Generator:
    """Create the generator for one stable simulation draw key."""

    return create_rng(derive_keyed_seed(key))
