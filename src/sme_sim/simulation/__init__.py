"""Typed Phase 4A semantic contracts; no simulation engine is implemented."""

from sme_sim.simulation.semantics import (
    BaselinePolicyClass,
    EventType,
    HistoryState,
    OpportunityProcessClass,
    SimulationSemantics,
    load_simulation_semantics,
    validate_semantics_with_experiment,
)
from sme_sim.simulation.initialization import (
    InitializationError,
    InitializationProvenance,
    InitializationSnapshot,
    select_initialization_snapshot,
)
from sme_sim.simulation.state import (
    CustomerState,
    StateTransitionError,
    advance_opportunity_sequence,
    realize_delivery_state,
    record_successful_repeat,
    state_from_initialization_row,
    transition_history_state,
)

__all__ = [
    "BaselinePolicyClass",
    "CustomerState",
    "EventType",
    "HistoryState",
    "InitializationError",
    "InitializationProvenance",
    "InitializationSnapshot",
    "OpportunityProcessClass",
    "SimulationSemantics",
    "StateTransitionError",
    "advance_opportunity_sequence",
    "load_simulation_semantics",
    "realize_delivery_state",
    "record_successful_repeat",
    "select_initialization_snapshot",
    "state_from_initialization_row",
    "transition_history_state",
    "validate_semantics_with_experiment",
]
