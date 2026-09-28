"""Hash identities and isolated keyed RNG domains for Phase 4C."""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from enum import Enum
from hashlib import sha256
import json
from math import isfinite
from typing import Mapping

from sme_sim.random_utils import RandomStreamKey, create_keyed_rng


class RandomDomain(str, Enum):
    OPPORTUNITY_WAIT = "opportunity_wait"
    PURCHASE_BERNOULLI = "purchase_bernoulli"
    DELIVERY_REFERENCE = "delivery_reference"
    DELIVERY_RESAMPLE_ATTEMPT = "delivery_resample_attempt"


@dataclass(frozen=True)
class RunIdentities:
    run_identity: str
    trajectory_identity: str
    pairing_identity: str


def derive_run_identities(
    *,
    behavioural_inputs: Mapping[str, object],
    pairing_inputs: Mapping[str, object],
    observability_inputs: Mapping[str, object] | None = None,
) -> RunIdentities:
    """Hash behavioural inputs while intentionally ignoring observability settings."""

    del observability_inputs
    trajectory = _digest({"kind": "trajectory", "inputs": behavioural_inputs})
    pairing = _digest({"kind": "pairing", "inputs": pairing_inputs})
    return RunIdentities(
        run_identity=trajectory,
        trajectory_identity=trajectory,
        pairing_identity=pairing,
    )


class EngineRandomService:
    """Order-independent facade over stable repository keyed random streams."""

    def __init__(self, *, master_seed: int, pairing_identity: str) -> None:
        if isinstance(master_seed, bool) or not isinstance(master_seed, int) or master_seed < 0:
            raise ValueError("master_seed must be a non-negative integer")
        if not _is_sha256(pairing_identity):
            raise ValueError("pairing_identity must be a SHA-256 digest")
        self.master_seed = master_seed
        self.pairing_identity = pairing_identity
        self._run_id = int(pairing_identity[:16], 16)

    def uniform(
        self,
        domain: RandomDomain,
        agent_id: str,
        sequence: int,
        *,
        subdraw_index: int = 0,
    ) -> float:
        if not isinstance(domain, RandomDomain):
            raise TypeError("domain must be a RandomDomain")
        if isinstance(subdraw_index, bool) or not isinstance(subdraw_index, int) or subdraw_index < 0:
            raise ValueError("subdraw_index must be a non-negative integer")
        key = RandomStreamKey(
            master_seed=self.master_seed,
            run_id=self._run_id,
            agent_id=agent_id,
            opportunity_index=sequence,
            draw_type=f"{domain.value}:{subdraw_index}",
            scenario_scope=self.pairing_identity,
        )
        return float(create_keyed_rng(key).random())


def _digest(value: object) -> str:
    encoded = json.dumps(
        _canonical(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def _canonical(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return _canonical(asdict(value))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError("identity inputs must be finite")
        return value
    if value is None or isinstance(value, (str, int, bool)):
        return value
    raise TypeError(f"unsupported identity input type: {type(value).__name__}")


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value.lower())
    )
