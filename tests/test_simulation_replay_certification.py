from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import json


def test_canonical_replay_detects_exact_match_and_hidden_trajectory_mutation() -> None:
    from sme_sim.simulation.engine import run_simulation
    from sme_sim.simulation.replay_verification import compare_replays
    from test_simulation_engine import _prepared

    left = run_simulation(_prepared(seed=44001))
    right = run_simulation(_prepared(seed=44001))
    assert compare_replays(left, right).semantic_equal
    mutated = replace(
        right,
        run_metrics=replace(right.run_metrics, repeat_purchase_count=right.run_metrics.repeat_purchase_count + 1),
    )
    comparison = compare_replays(left, mutated)
    assert not comparison.semantic_equal
    assert "run_metrics" in comparison.mismatches


def test_fresh_process_replay_ignores_python_hash_randomization() -> None:
    from sme_sim.simulation.replay_verification import FreshProcessReplayRequest, run_fresh_process_replay

    root = Path(__file__).resolve().parents[1]
    code = (
        "import sys; sys.path.insert(0, 'tests'); "
        "from test_simulation_engine import _prepared; "
        "from sme_sim.simulation.engine import run_simulation; "
        "from sme_sim.simulation.replay_verification import behavioural_digest; "
        "print(behavioural_digest(run_simulation(_prepared(seed=44002))))"
    )
    first = run_fresh_process_replay(FreshProcessReplayRequest(
        command=(sys.executable, "-c", code), cwd=root, python_hash_seed="1"
    ))
    second = run_fresh_process_replay(FreshProcessReplayRequest(
        command=(sys.executable, "-c", code), cwd=root, python_hash_seed="99991"
    ))
    assert first.returncode == second.returncode == 0
    assert first.stdout == second.stdout
    assert len(first.stdout.strip()) == 64


def test_trace_levels_and_noop_output_rendering_preserve_behavioural_digest(tmp_path: Path) -> None:
    from sme_sim.simulation.engine import run_simulation
    from sme_sim.simulation.engine_config import TraceLevel
    from sme_sim.simulation.engine_runner import write_simulation_outputs
    from sme_sim.simulation.replay_verification import behavioural_digest
    from test_simulation_engine import _prepared

    digests = {}
    for level in (TraceLevel.NONE, TraceLevel.SUMMARY, TraceLevel.DEBUG_SAMPLE, TraceLevel.FULL):
        prepared = _prepared(seed=44003, trace_level=(TraceLevel.FULL if level is TraceLevel.DEBUG_SAMPLE else level))
        if level is TraceLevel.DEBUG_SAMPLE:
            from sme_sim.simulation.trace import TraceCollector
            prepared = replace(
                prepared,
                trace_collector=TraceCollector(
                    level=TraceLevel.DEBUG_SAMPLE,
                    full_trace_max_records=10000,
                    debug_agent_ids=("a",),
                ),
            )
        result = run_simulation(prepared)
        digests[level] = behavioural_digest(result)
        write_simulation_outputs(
            result,
            summary_path=tmp_path / f"{level.value}.json",
            weekly_path=tmp_path / f"{level.value}.csv",
        )
        assert behavioural_digest(result) == digests[level]
    assert len(set(digests.values())) == 1


def test_crn_inert_price_change_and_rng_domains_are_isolated() -> None:
    from dataclasses import asdict

    import pandas as pd

    from sme_sim.simulation.engine import prepare_simulation_run, run_simulation
    from sme_sim.simulation.engine_rng import EngineRandomService, RandomDomain
    from sme_sim.simulation.replay_verification import behavioural_digest
    from test_simulation_engine import _prepared

    base = _prepared(seed=44004)
    changed = prepare_simulation_run(
        config=base.config,
        handoff=base.handoff,
        initialization=base.initialization,
        delivery_reference=pd.DataFrame([asdict(record) for record in base.delivery_reference]),
        scenario=replace(base.scenario, price_adjustment=0.10),
        master_seed=base.master_seed,
    )
    assert behavioural_digest(run_simulation(base)) == behavioural_digest(run_simulation(changed))

    random = EngineRandomService(master_seed=44004, pairing_identity=base.identities.pairing_identity)
    purchase_before = random.uniform(RandomDomain.PURCHASE_BERNOULLI, "a", 2)
    _ = [random.uniform(RandomDomain.DELIVERY_RESAMPLE_ATTEMPT, "a", 2, subdraw_index=i) for i in range(10)]
    assert random.uniform(RandomDomain.PURCHASE_BERNOULLI, "a", 2) == purchase_before


def test_full_trace_bounds_are_rejected_before_execution() -> None:
    import pytest

    from sme_sim.simulation.engine_config import TraceLevel
    from sme_sim.simulation.verification_config import (
        Phase4DVerificationConfigError,
        load_phase4d_verification_config,
        validate_trace_request,
    )

    config = load_phase4d_verification_config("configs/simulation_verification.yaml")
    with pytest.raises(Phase4DVerificationConfigError, match="agent limit"):
        validate_trace_request(config, level=TraceLevel.FULL, agents=257, retained_events=10)
    with pytest.raises(Phase4DVerificationConfigError, match="event limit"):
        validate_trace_request(config, level=TraceLevel.FULL, agents=2, retained_events=50001)


def test_real_replay_suite_covers_both_regime_families_multiple_seeds_and_none_full() -> None:
    from sme_sim.simulation.verification_runner import certify_replay_suite

    frame = certify_replay_suite(Path.cwd())
    fresh = frame.loc[frame["check"] == "fresh_process_hashseed"].iloc[0]
    detail = json.loads(fresh["detail"])
    assert detail["regimes"] == ["periodic_c7_i30", "shifted_c7_m30"]
    assert detail["seeds"] == [44002, 44003]
    assert detail["trace_levels"] == ["NONE", "FULL"]
    assert detail["case_count"] == 8
    assert detail["process_run_count"] == 16
    assert bool(fresh["passed"])


def test_real_rng_isolation_evidence_compares_complete_records_for_all_domains() -> None:
    from sme_sim.simulation.verification_runner import certify_replay_suite

    frame = certify_replay_suite(Path.cwd())
    rng = frame.loc[frame["check"] == "rng_domain_isolation"].iloc[0]
    detail = json.loads(rng["detail"])
    assert detail["domains"] == [
        "opportunity_wait",
        "purchase_bernoulli",
        "delivery_reference",
        "delivery_resample_attempt",
    ]
    assert detail["record_fields"] == [
        "domain", "agent", "sequence", "subdraw", "pairing_identity", "value"
    ]
    assert detail["isolation_cases"] == 4
    assert detail["compared_other_domain_records"] == 36
    assert bool(rng["passed"])

