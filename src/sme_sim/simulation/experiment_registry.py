"""Non-executable Phase 5A scenario and robustness registry builders."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Mapping

from sme_sim.simulation.experiment_config import Phase5ExperimentConfig
from sme_sim.simulation.engine_config import (
    SimulationEngineConfig,
    load_simulation_engine_config,
)
from sme_sim.simulation.handoff import load_and_validate_handoff
from sme_sim.simulation.price_sensitivity import (
    price_exposure,
    price_utility_contribution,
)


class Phase5RegistryError(ValueError):
    """Raised when a Phase 5 registry violates the frozen targeted design."""


@dataclass(frozen=True)
class PrimaryScenarioCell:
    scenario_id: str
    price_change: float
    price_exposure: float
    delivery_shift_days: float
    role: str
    price_sensitivity_id: str = "central"
    locked_pending_phase5b: bool = False


@dataclass(frozen=True)
class OpportunityRobustnessCell:
    cell_id: str
    context_id: str
    price_change: float
    price_exposure: float
    delivery_shift_days: float
    opportunity_registry_id: str
    alpha_binding: str = "exact_protected_regime_alpha"
    price_sensitivity_id: str = "central"


@dataclass(frozen=True)
class DeliveryUncertaintyCell:
    cell_id: str
    price_change: float
    delivery_shift_days: float
    delivery_sensitivity_id: str


@dataclass(frozen=True)
class PriceUncertaintyCell:
    cell_id: str
    price_sensitivity_id: str
    theta_price: float
    provenance_class: str
    interpretation: str
    price_change: float
    price_exposure: float
    delivery_shift_days: float
    opportunity_registry_id: str
    price_utility_contribution: float
    locked: bool


@dataclass(frozen=True)
class OpportunityAlphaBinding:
    opportunity_registry_id: str
    regime_id: str
    alpha: float
    provenance: str
    handoff_sha256: str


@dataclass(frozen=True)
class Phase5ExperimentDesignRegistry:
    primary: tuple[PrimaryScenarioCell, ...]
    opportunity_robustness: tuple[OpportunityRobustnessCell, ...]
    delivery_uncertainty: tuple[DeliveryUncertaintyCell, ...]
    price_uncertainty: tuple[PriceUncertaintyCell, ...]
    opportunity_alpha_bindings: tuple[OpportunityAlphaBinding, ...]
    price_uncertainty_locked: bool
    execution_enabled: bool


def build_primary_scenario_registry(
    config: Phase5ExperimentConfig,
) -> tuple[PrimaryScenarioCell, ...]:
    raw = _list(config.raw["primary_scenarios"], "primary_scenarios")
    cells = tuple(PrimaryScenarioCell(
        scenario_id=_text(item, "scenario_id"),
        price_change=_number(item, "price_change"),
        price_exposure=price_exposure(_number(item, "price_change")),
        delivery_shift_days=_number(item, "delivery_shift_days"),
        role=_text(item, "role"),
        price_sensitivity_id=config.primary_price_sensitivity,
    ) for item in (_mapping(value, "primary scenario") for value in raw))
    expected_ids = (
        "P-10_D0", "P-5_D0", "P0_D0", "P+5_D0", "P+10_D0",
        "P0_D-5", "P0_D-2", "P0_D+2", "P0_D+5",
        "P-10_D-5", "P-10_D+5", "P+10_D-5", "P+10_D+5",
    )
    if tuple(cell.scenario_id for cell in cells) != expected_ids:
        raise Phase5RegistryError("primary registry must contain the exact 13 scenarios")
    if len({cell.scenario_id for cell in cells}) != 13:
        raise Phase5RegistryError("primary scenario identifiers must be unique")
    return cells


def build_opportunity_robustness_registry(
    config: Phase5ExperimentConfig,
) -> tuple[OpportunityRobustnessCell, ...]:
    raw = _mapping(config.raw["opportunity_robustness"], "opportunity_robustness")
    contexts = _list(raw["contexts"], "opportunity_robustness.contexts")
    regimes = (config.primary_opportunity_regime, *config.opportunity_robustness_regimes)
    cells = tuple(
        OpportunityRobustnessCell(
            cell_id=f"{_text(context, 'context_id')}__{regime}",
            context_id=_text(context, "context_id"),
            price_change=_number(context, "price_change"),
            price_exposure=price_exposure(_number(context, "price_change")),
            delivery_shift_days=_number(context, "delivery_shift_days"),
            opportunity_registry_id=regime,
        )
        for context in (_mapping(value, "opportunity context") for value in contexts)
        for regime in regimes
    )
    if len(cells) != 12 or int(raw["expected_cells"]) != 12:
        raise Phase5RegistryError("opportunity robustness must contain exactly 12 cells")
    return cells


def build_delivery_uncertainty_registry(
    config: Phase5ExperimentConfig,
) -> tuple[DeliveryUncertaintyCell, ...]:
    raw = _mapping(config.raw["delivery_uncertainty"], "delivery_uncertainty")
    price_change = _number(raw, "price_change")
    shifts = tuple(float(value) for value in _list(raw["delivery_shift_days"], "delivery shifts"))
    cells = tuple(
        DeliveryUncertaintyCell(
            cell_id=f"D{shift:+g}__{sensitivity}",
            price_change=price_change,
            delivery_shift_days=shift,
            delivery_sensitivity_id=sensitivity,
        )
        for shift in shifts
        for sensitivity in config.delivery_sensitivity_entries
    )
    if len(cells) != 24 or int(raw["expected_cells"]) != 24:
        raise Phase5RegistryError("delivery uncertainty must contain exactly 24 cells")
    return cells


def build_price_uncertainty_registry(
    config: Phase5ExperimentConfig,
) -> tuple[PriceUncertaintyCell, ...]:
    raw = _mapping(config.raw["price_uncertainty"], "price_uncertainty")
    locked = raw.get("locked") is True
    levels = tuple(str(value) for value in _list(raw["sensitivity_levels"], "price levels"))
    changes = tuple(float(value) for value in _list(raw["price_changes"], "price changes"))
    cells = tuple(
        PriceUncertaintyCell(
            cell_id=f"{level.upper()}__P{change:+g}",
            price_sensitivity_id=level,
            theta_price=config.price_sensitivity_registry[level].theta_price,
            provenance_class=config.price_sensitivity_registry[level].provenance_class,
            interpretation=config.price_sensitivity_registry[level].interpretation,
            price_change=change,
            price_exposure=price_exposure(change),
            delivery_shift_days=float(raw["delivery_shift_days"]),
            opportunity_registry_id=config.primary_opportunity_regime,
            price_utility_contribution=price_utility_contribution(
                config.price_sensitivity_registry[level].theta_price, change,
            ),
            locked=locked,
        )
        for level in levels
        for change in changes
    )
    if locked or len(cells) != 9 or int(raw["expected_cells"]) != 9:
        raise Phase5RegistryError("price uncertainty must be the unlocked nine-cell Phase 5B structure")
    if set(levels) != {"low", "central", "high"} or "zero_reference" in levels:
        raise Phase5RegistryError("price uncertainty must exclude the zero-reference ablation")
    return cells


def require_executable_price_sensitivity(
    config: Phase5ExperimentConfig, registry_id: str
) -> float:
    try:
        entry = config.price_sensitivity_registry[registry_id]
    except KeyError as exc:
        raise Phase5RegistryError(f"unknown price sensitivity: {registry_id}") from exc
    if entry.status != "APPROVED":
        raise Phase5RegistryError(
            f"price sensitivity {registry_id} is not approved"
        )
    return entry.theta_price


def build_experiment_design_registry(
    config: Phase5ExperimentConfig,
    opportunity_alpha_bindings: tuple[OpportunityAlphaBinding, ...],
) -> Phase5ExperimentDesignRegistry:
    expected_ids = (
        config.primary_opportunity_regime, *config.opportunity_robustness_regimes,
    )
    if tuple(item.opportunity_registry_id for item in opportunity_alpha_bindings) != expected_ids:
        raise Phase5RegistryError("opportunity alpha bindings must exactly cover the four approved regimes")
    if any(
        not math.isfinite(item.alpha)
        or not item.regime_id
        or item.provenance != "protected_phase4b_handoff"
        or len(item.handoff_sha256) != 64
        for item in opportunity_alpha_bindings
    ):
        raise Phase5RegistryError("opportunity alpha binding provenance is incomplete")
    return Phase5ExperimentDesignRegistry(
        primary=build_primary_scenario_registry(config),
        opportunity_robustness=build_opportunity_robustness_registry(config),
        delivery_uncertainty=build_delivery_uncertainty_registry(config),
        price_uncertainty=build_price_uncertainty_registry(config),
        opportunity_alpha_bindings=opportunity_alpha_bindings,
        price_uncertainty_locked=False,
        execution_enabled=False,
    )


def bind_protected_opportunity_alphas(
    config: Phase5ExperimentConfig,
    repository_root: str | Path,
    *,
    engine_config: SimulationEngineConfig | None = None,
) -> tuple[OpportunityAlphaBinding, ...]:
    """Resolve exact regime-specific alphas through the tested Phase 4C handoff."""

    root = Path(repository_root).resolve()
    if engine_config is None:
        engine_path = Path(config.protected_inputs["phase4c_engine_config"].path)
        if not engine_path.is_absolute():
            engine_path = root / engine_path
        engine_config = load_simulation_engine_config(engine_path)
    handoff_spec = engine_config.protected_inputs.get("handoff_manifest")
    if handoff_spec is None:
        raise Phase5RegistryError("engine configuration lacks protected handoff provenance")
    if handoff_spec.sha256 != config.protected_inputs["handoff_manifest"].sha256:
        raise Phase5RegistryError("Phase 5A and engine handoff hashes differ")
    registry_ids = (config.primary_opportunity_regime, *config.opportunity_robustness_regimes)
    bindings: list[OpportunityAlphaBinding] = []
    for registry_id in registry_ids:
        bound = load_and_validate_handoff(engine_config, root, registry_id)
        bindings.append(OpportunityAlphaBinding(
            opportunity_registry_id=bound.opportunity_regime.member_id,
            regime_id=bound.opportunity_regime.regime_id,
            alpha=bound.opportunity_regime.alpha,
            provenance="protected_phase4b_handoff",
            handoff_sha256=handoff_spec.sha256,
        ))
    if len({item.regime_id for item in bindings}) != len(registry_ids):
        raise Phase5RegistryError("opportunity regime bindings must be one-to-one")
    return tuple(bindings)


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise Phase5RegistryError(f"{name} must be a mapping")
    return value


def _list(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise Phase5RegistryError(f"{name} must be a list")
    return value


def _text(raw: Mapping[str, object], name: str) -> str:
    value = raw.get(name)
    if not isinstance(value, str) or not value:
        raise Phase5RegistryError(f"{name} must be non-empty")
    return value


def _number(raw: Mapping[str, object], name: str) -> float:
    value = raw.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Phase5RegistryError(f"{name} must be numeric")
    value = float(value)
    if not math.isfinite(value) or value <= -1.0 and name == "price_change":
        raise Phase5RegistryError(f"{name} is invalid")
    return value
