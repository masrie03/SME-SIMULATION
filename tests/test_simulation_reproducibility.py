from __future__ import annotations


def test_run_identities_ignore_observability_but_track_behaviour() -> None:
    from sme_sim.simulation.engine_rng import derive_run_identities

    behavioural = {"seed": 7, "regime": "shifted_c7_m30", "price_adjustment": 0.0}
    pairing = {"seed": 7, "regime": "shifted_c7_m30", "cohort": "abc"}
    first = derive_run_identities(behavioural_inputs=behavioural, pairing_inputs=pairing)
    replay = derive_run_identities(behavioural_inputs=dict(behavioural), pairing_inputs=dict(pairing))
    assert first == replay

    changed = derive_run_identities(
        behavioural_inputs={**behavioural, "price_adjustment": 0.1},
        pairing_inputs=pairing,
    )
    assert changed.run_identity != first.run_identity
    assert changed.trajectory_identity != first.trajectory_identity
    assert changed.pairing_identity == first.pairing_identity

    for observability_change in (
        {"trace_level": "FULL"},
        {"output_path": "elsewhere"},
        {"trace_cap": 3},
        {"format": "json"},
    ):
        ignored = derive_run_identities(
            behavioural_inputs=behavioural,
            pairing_inputs=pairing,
            observability_inputs=observability_change,
        )
        assert ignored == first


def test_rng_domains_are_order_independent_and_replay_exactly() -> None:
    from sme_sim.simulation.engine_rng import EngineRandomService, RandomDomain

    service = EngineRandomService(master_seed=11, pairing_identity="a" * 64)
    purchase = service.uniform(RandomDomain.PURCHASE_BERNOULLI, "agent", 2)
    _ = service.uniform(RandomDomain.DELIVERY_REFERENCE, "agent", 2)
    assert service.uniform(RandomDomain.PURCHASE_BERNOULLI, "agent", 2) == purchase

    values = {
        service.uniform(domain, "agent", 2)
        for domain in (
            RandomDomain.OPPORTUNITY_WAIT,
            RandomDomain.PURCHASE_BERNOULLI,
            RandomDomain.DELIVERY_REFERENCE,
            RandomDomain.DELIVERY_RESAMPLE_ATTEMPT,
        )
    }
    assert len(values) == 4
    assert service.uniform(
        RandomDomain.DELIVERY_RESAMPLE_ATTEMPT, "agent", 2, subdraw_index=1
    ) != service.uniform(
        RandomDomain.DELIVERY_RESAMPLE_ATTEMPT, "agent", 2, subdraw_index=2
    )


def test_rng_key_includes_agent_sequence_and_pairing_identity() -> None:
    from sme_sim.simulation.engine_rng import EngineRandomService, RandomDomain

    one = EngineRandomService(master_seed=5, pairing_identity="1" * 64)
    two = EngineRandomService(master_seed=5, pairing_identity="2" * 64)
    base = one.uniform(RandomDomain.OPPORTUNITY_WAIT, "a", 1)
    assert base != one.uniform(RandomDomain.OPPORTUNITY_WAIT, "b", 1)
    assert base != one.uniform(RandomDomain.OPPORTUNITY_WAIT, "a", 2)
    assert base != two.uniform(RandomDomain.OPPORTUNITY_WAIT, "a", 1)
