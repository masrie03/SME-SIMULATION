from __future__ import annotations

from hashlib import sha256
import inspect

import pandas as pd
import pytest


def _frame(count: int = 30) -> pd.DataFrame:
    return pd.DataFrame({
        "customer_unique_id": [f"customer-{index:03d}" for index in range(count)],
        "value": list(range(count)),
    })


def test_rank_is_exact_namespaced_nul_delimited_sha256_and_unicode_safe() -> None:
    from sme_sim.simulation.benchmark_subsets import canonical_benchmark_rank

    namespace = "phase4d-benchmark-v1"
    customer = "pelanggan-雪"
    expected = sha256(namespace.encode("utf-8") + b"\x00" + customer.encode("utf-8")).hexdigest()
    assert canonical_benchmark_rank(namespace, customer) == expected


def test_nested_subsets_are_permutation_invariant_and_prefix_nested() -> None:
    from sme_sim.simulation.benchmark_subsets import build_nested_benchmark_subsets

    frame = _frame()
    original = frame.copy(deep=True)
    sizes = (3, 10, 20, 30)
    first = build_nested_benchmark_subsets(frame, sizes, "phase4d-benchmark-v1")
    second = build_nested_benchmark_subsets(
        frame.sample(frac=1.0, random_state=99).reset_index(drop=True),
        sizes,
        "phase4d-benchmark-v1",
    )
    assert tuple(item.ordered_customer_ids for item in first) == tuple(
        item.ordered_customer_ids for item in second
    )
    for smaller, larger in zip(first, first[1:]):
        assert larger.ordered_customer_ids[: smaller.subset_size] == smaller.ordered_customer_ids
        assert set(smaller.ordered_customer_ids) < set(larger.ordered_customer_ids)
    pd.testing.assert_frame_equal(frame, original)
    assert all(item.subset_kind == "deterministic_benchmark_subset" for item in first)
    assert len({item.source_cohort_sha256 for item in first}) == 1


def test_subset_metadata_hashes_exact_ordered_identity_and_selected_rows() -> None:
    from sme_sim.simulation.benchmark_subsets import build_nested_benchmark_subsets

    subset = build_nested_benchmark_subsets(_frame(8), (5,), "phase4d-benchmark-v1")[0]
    expected = sha256(b"\x00".join(item.encode("utf-8") for item in subset.ordered_customer_ids)).hexdigest()
    assert subset.ordered_identity_sha256 == expected
    assert tuple(subset.rows["customer_unique_id"].astype(str)) == subset.ordered_customer_ids
    assert subset.namespace == "phase4d-benchmark-v1"


@pytest.mark.parametrize(
    "frame, message",
    (
        (pd.DataFrame({"other": ["a"]}), "customer_unique_id"),
        (pd.DataFrame({"customer_unique_id": ["a", "a"]}), "unique"),
        (pd.DataFrame({"customer_unique_id": ["a", ""]}), "non-empty"),
    ),
)
def test_missing_duplicate_or_empty_persistent_identity_fails(frame: pd.DataFrame, message: str) -> None:
    from sme_sim.simulation.benchmark_subsets import BenchmarkSubsetError, build_nested_benchmark_subsets

    with pytest.raises(BenchmarkSubsetError, match=message):
        build_nested_benchmark_subsets(frame, (1,), "phase4d-benchmark-v1")


def test_oversized_or_invalid_subset_request_fails() -> None:
    from sme_sim.simulation.benchmark_subsets import BenchmarkSubsetError, build_nested_benchmark_subsets

    with pytest.raises(BenchmarkSubsetError, match="source cohort"):
        build_nested_benchmark_subsets(_frame(5), (6,), "phase4d-benchmark-v1")
    with pytest.raises(BenchmarkSubsetError, match="strictly increasing"):
        build_nested_benchmark_subsets(_frame(5), (3, 2), "phase4d-benchmark-v1")


def test_implementation_does_not_use_process_randomized_builtin_hash() -> None:
    import sme_sim.simulation.benchmark_subsets as module

    source = inspect.getsource(module)
    assert " hash(" not in source
    assert "__hash__" not in source

