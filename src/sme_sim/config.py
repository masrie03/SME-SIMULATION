"""Typed, transparent loading and validation of project YAML files."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any, Mapping

import yaml


class ConfigError(ValueError):
    """Raised when configuration content is missing or invalid."""


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping, with clear errors for missing or malformed files."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    try:
        with config_path.open("r", encoding="utf-8") as config_file:
            loaded = yaml.safe_load(config_file)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in configuration file {config_path}: {exc}") from exc

    if not isinstance(loaded, dict):
        raise ConfigError(f"Configuration file {config_path} must contain a YAML mapping.")
    return loaded


def _required(config: Mapping[str, Any], field: str) -> Any:
    if field not in config:
        raise ConfigError(f"Missing required configuration field: {field}")
    return config[field]


def _positive_int(config: Mapping[str, Any], field: str) -> int:
    value = _required(config, field)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"Configuration field '{field}' must be a positive integer.")
    return value


def _non_negative_int(config: Mapping[str, Any], field: str) -> int:
    value = _required(config, field)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"Configuration field '{field}' must be a non-negative integer.")
    return value


def _non_empty_string(config: Mapping[str, Any], field: str) -> str:
    value = _required(config, field)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"Configuration field '{field}' must be a non-empty string.")
    return value


@dataclass(frozen=True)
class ModelConfig:
    """Phase 0 model metadata; no behavioral equations are represented."""

    time_unit: str
    target_outcome: str
    baseline_segment_fixed: bool

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> ModelConfig:
        """Validate and construct model configuration from a mapping."""
        fixed = _required(config, "baseline_segment_fixed")
        if not isinstance(fixed, bool):
            raise ConfigError("Configuration field 'baseline_segment_fixed' must be boolean.")
        return cls(
            time_unit=_non_empty_string(config, "time_unit"),
            target_outcome=_non_empty_string(config, "target_outcome"),
            baseline_segment_fixed=fixed,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> ModelConfig:
        """Load model configuration from YAML."""
        return cls.from_mapping(load_yaml_config(path))


@dataclass(frozen=True)
class ExperimentConfig:
    """Controls experiment scale and deterministic seed policy."""

    population_size: int
    periods: int
    num_seeds: int
    master_seed: int

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> ExperimentConfig:
        """Validate and construct experiment configuration from a mapping."""
        return cls(
            population_size=_positive_int(config, "population_size"),
            periods=_positive_int(config, "periods"),
            num_seeds=_positive_int(config, "num_seeds"),
            master_seed=_non_negative_int(config, "master_seed"),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        """Load experiment configuration from YAML."""
        return cls.from_mapping(load_yaml_config(path))


@dataclass(frozen=True)
class ScenarioConfig:
    """Declarative scenario inputs without implementing scenario behavior."""

    price_adjustment: float
    delivery_condition: str

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> ScenarioConfig:
        """Validate and construct one scenario configuration."""
        adjustment = _required(config, "price_adjustment")
        if isinstance(adjustment, bool) or not isinstance(adjustment, (int, float)):
            raise ConfigError("Configuration field 'price_adjustment' must be numeric.")
        adjustment = float(adjustment)
        if not isfinite(adjustment):
            raise ConfigError("Configuration field 'price_adjustment' must be finite.")
        return cls(
            price_adjustment=adjustment,
            delivery_condition=_non_empty_string(config, "delivery_condition"),
        )

    @classmethod
    def from_yaml(cls, path: str | Path, scenario: str = "baseline") -> ScenarioConfig:
        """Load a named scenario from a YAML mapping of scenarios."""
        scenarios = load_yaml_config(path)
        if scenario not in scenarios:
            raise ConfigError(f"Scenario '{scenario}' not found in configuration file: {path}")
        selected = scenarios[scenario]
        if not isinstance(selected, dict):
            raise ConfigError(f"Scenario '{scenario}' must contain a YAML mapping.")
        return cls.from_mapping(selected)

