"""Stable, nested computational benchmark cohorts for Phase 4D only."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import pandas as pd


class BenchmarkSubsetError(ValueError):
    """Raised when a deterministic benchmark cohort cannot be constructed."""


@dataclass(frozen=True)
class BenchmarkSubset:
    namespace: str
    subset_size: int
    subset_kind: str
    ordered_customer_ids: tuple[str, ...]
    ordered_identity_sha256: str
    source_cohort_sha256: str
    rows: pd.DataFrame


def canonical_benchmark_rank(namespace: str, customer_unique_id: str) -> str:
    if not isinstance(namespace, str) or not namespace:
        raise BenchmarkSubsetError("namespace must be non-empty")
    if not isinstance(customer_unique_id, str) or not customer_unique_id:
        raise BenchmarkSubsetError("customer_unique_id must be a non-empty string")
    payload = namespace.encode("utf-8") + b"\x00" + customer_unique_id.encode("utf-8")
    return sha256(payload).hexdigest()


def build_nested_benchmark_subsets(
    frame: pd.DataFrame,
    sizes: tuple[int, ...],
    namespace: str,
) -> tuple[BenchmarkSubset, ...]:
    if "customer_unique_id" not in frame.columns:
        raise BenchmarkSubsetError("source cohort requires customer_unique_id")
    identities = frame["customer_unique_id"]
    if identities.isna().any() or not identities.map(lambda value: isinstance(value, str) and bool(value)).all():
        raise BenchmarkSubsetError("customer_unique_id must be a non-empty string")
    if identities.duplicated().any():
        raise BenchmarkSubsetError("customer_unique_id must be unique")
    if not sizes or any(isinstance(size, bool) or not isinstance(size, int) or size <= 0 for size in sizes):
        raise BenchmarkSubsetError("subset sizes must be positive integers")
    if tuple(sorted(set(sizes))) != sizes:
        raise BenchmarkSubsetError("subset sizes must be unique and strictly increasing")
    if sizes[-1] > len(frame):
        raise BenchmarkSubsetError("subset size exceeds source cohort")

    ranked = sorted(
        ((canonical_benchmark_rank(namespace, customer), customer) for customer in identities),
        key=lambda item: (item[0], item[1]),
    )
    ordered = tuple(customer for _, customer in ranked)
    source_ids = tuple(sorted(identities))
    source_digest = sha256(b"\x00".join(item.encode("utf-8") for item in source_ids)).hexdigest()
    indexed = frame.copy(deep=True).set_index("customer_unique_id", drop=False)
    output: list[BenchmarkSubset] = []
    for size in sizes:
        selected_ids = ordered[:size]
        selected = indexed.loc[list(selected_ids)].reset_index(drop=True).copy(deep=True)
        identity_digest = sha256(
            b"\x00".join(item.encode("utf-8") for item in selected_ids)
        ).hexdigest()
        output.append(BenchmarkSubset(
            namespace=namespace,
            subset_size=size,
            subset_kind="deterministic_benchmark_subset",
            ordered_customer_ids=selected_ids,
            ordered_identity_sha256=identity_digest,
            source_cohort_sha256=source_digest,
            rows=selected,
        ))
    return tuple(output)

