"""Tests for YAML loading and typed configuration validation."""

from pathlib import Path

import pytest

from sme_sim.config import ConfigError, ExperimentConfig, load_yaml_config


def test_valid_yaml_configuration_loads(tmp_path: Path) -> None:
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(
        "population_size: 10000\nperiods: 52\nnum_seeds: 30\nmaster_seed: 42\n",
        encoding="utf-8",
    )

    raw_config = load_yaml_config(config_path)
    config = ExperimentConfig.from_mapping(raw_config)

    assert config == ExperimentConfig(
        population_size=10000,
        periods=52,
        num_seeds=30,
        master_seed=42,
    )


def test_missing_configuration_file_has_clear_error(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.yaml"

    with pytest.raises(FileNotFoundError, match="Configuration file not found"):
        load_yaml_config(missing_path)


def test_invalid_yaml_has_clear_error(tmp_path: Path) -> None:
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text("population_size: [10000\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="Invalid YAML"):
        load_yaml_config(config_path)


def test_required_fields_are_validated() -> None:
    with pytest.raises(ConfigError, match="periods"):
        ExperimentConfig.from_mapping(
            {"population_size": 10000, "num_seeds": 30, "master_seed": 42}
        )

