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
from sme_sim.simulation.events import (
    DeliveryCoherenceError,
    DeliveryPlan,
    EventContractError,
    SimulationEvent,
    build_delivery_plan,
    ordered_events,
    validate_event_order,
    validate_new_event_after_trigger,
)
from sme_sim.simulation.decision import (
    ConditionalDecision,
    DecisionContractError,
    DecisionInputs,
    evaluate_conditional_decision_probability,
    price_exposure_from_adjustment,
    validate_opportunity_for_decision,
)

__all__ = [
    "BaselinePolicyClass",
    "CustomerState",
    "ConditionalDecision",
    "DecisionContractError",
    "DecisionInputs",
    "DeliveryCoherenceError",
    "DeliveryPlan",
    "EventType",
    "EventContractError",
    "HistoryState",
    "InitializationError",
    "InitializationProvenance",
    "InitializationSnapshot",
    "OpportunityProcessClass",
    "SimulationSemantics",
    "SimulationEvent",
    "StateTransitionError",
    "advance_opportunity_sequence",
    "build_delivery_plan",
    "evaluate_conditional_decision_probability",
    "load_simulation_semantics",
    "ordered_events",
    "price_exposure_from_adjustment",
    "realize_delivery_state",
    "record_successful_repeat",
    "select_initialization_snapshot",
    "state_from_initialization_row",
    "transition_history_state",
    "validate_event_order",
    "validate_new_event_after_trigger",
    "validate_opportunity_for_decision",
    "validate_semantics_with_experiment",
]
