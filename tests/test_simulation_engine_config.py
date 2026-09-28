from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import sme_sim.simulation as simulation

from sme_sim.simulation.engine_config import (
    SimulationEngineConfig,
    SimulationEngineConfigError,
    TraceLevel,
    load_simulation_engine_config,
)


CONFIG = Path("configs/simulation_engine.yaml")


def valid_mapping() -> dict[str, object]:
    return {
        "schema_version": 1,
        "clock": {"horizon_days": 364, "reporting_interval_days": 7, "periods": 52, "endpoint": "half_open"},
        "queue": {"architecture": "global_min_heap", "production_event_types": ["delivery_realization", "purchase_opportunity"]},
        "approved_opportunity_registry_ids": ["shifted_c7_m30", "shifted_c14_m60", "periodic_c7_i30", "periodic_c14_i60"],
        "price_sensitivity": {"registry_id": "zero_effect", "theta_price": 0.0, "provenance": "phase3d_scenario_controlled_reference"},
        "trace": {"default_level": "SUMMARY", "full_trace_max_records": 100000},
        "protected_inputs": {"handoff": {"path": "handoff.json", "sha256": "a" * 64}},
        "outputs": {"smoke_result": "outputs/simulation/phase4c_smoke_result.json"},
    }


def test_repository_engine_config_freezes_phase4c_contract() -> None:
    config = load_simulation_engine_config(CONFIG)
    assert config.clock.horizon_days == 364
    assert config.clock.periods == 52
    assert config.queue_architecture == "global_min_heap"
    assert config.production_event_types == ("delivery_realization", "purchase_opportunity")
    assert config.approved_opportunity_registry_ids == (
        "shifted_c7_m30", "shifted_c14_m60", "periodic_c7_i30", "periodic_c14_i60"
    )
    assert config.price_sensitivity.theta_price == 0.0
    assert config.trace.default_level is TraceLevel.SUMMARY
    assert simulation.load_simulation_engine_config is load_simulation_engine_config


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("clock", "horizon_days"), 365, "364"),
        (("clock", "endpoint"), "closed", "half_open"),
        (("queue", "architecture"), "calendar", "global_min_heap"),
        (("price_sensitivity", "theta_price"), -0.2, "nonzero"),
    ],
)
def test_engine_config_rejects_changed_frozen_values(path, value, message) -> None:
    raw = deepcopy(valid_mapping())
    raw[path[0]][path[1]] = value
    with pytest.raises(SimulationEngineConfigError, match=message):
        SimulationEngineConfig.from_mapping(raw)


def test_engine_config_rejects_unknown_registry_or_event_type() -> None:
    raw = valid_mapping()
    raw["approved_opportunity_registry_ids"] = [*raw["approved_opportunity_registry_ids"], "extra"]
    with pytest.raises(SimulationEngineConfigError, match="registry"):
        SimulationEngineConfig.from_mapping(raw)
    raw = valid_mapping()
    raw["queue"]["production_event_types"].append("reporting_boundary")
    with pytest.raises(SimulationEngineConfigError, match="event types"):
        SimulationEngineConfig.from_mapping(raw)

