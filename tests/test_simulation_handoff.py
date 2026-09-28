from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path

import pytest

from sme_sim.simulation.engine_config import (
    ProtectedArtifactSpec,
    load_simulation_engine_config,
)
from sme_sim.simulation.handoff import (
    HandoffValidationError,
    hash_protected_inputs,
    load_and_validate_handoff,
    validate_output_isolation,
)
from phase4c_fixtures import synthetic_engine_config


def test_synthetic_handoff_binds_each_registry_to_its_own_alpha(tmp_path: Path) -> None:
    config = synthetic_engine_config(tmp_path)
    expected = {
        "shifted_c7_m30": -6.3231201171875,
        "shifted_c14_m60": -5.6016845703125,
        "periodic_c7_i30": -6.3170166015625,
        "periodic_c14_i60": -5.6114501953125,
    }
    for member_id, alpha in expected.items():
        bound = load_and_validate_handoff(config, Path.cwd(), member_id)
        assert bound.opportunity_regime.member_id == member_id
        assert bound.opportunity_regime.alpha == alpha
        assert bound.price_sensitivity.theta_price == 0.0
        assert bound.delivery_sensitivity.provenance == "central_refit"
        assert bound.delivery_sensitivity.theta_delivery == pytest.approx(-0.003483469387952793)
        assert bound.delivery_refit_intercept_simulator_consumable is False


@pytest.mark.parametrize(
    "provenance, expected",
    [
        ("central_refit", -0.003483469387952793),
        ("clustered_ci_lower", -0.009421888140993323),
        ("clustered_ci_upper", 0.002454949365087737),
        ("T10", -0.0072800839121016),
        ("T15", -0.0089930227920982),
        ("T20", -0.0076869081114151),
        ("T25", -0.0093104582479981),
        ("zero_effect", 0.0),
    ],
)
def test_handoff_selects_only_exact_protected_signed_days_entry(
    tmp_path: Path, provenance: str, expected: float
) -> None:
    config = synthetic_engine_config(tmp_path)
    bound = load_and_validate_handoff(
        config,
        Path.cwd(),
        "shifted_c7_m30",
        delivery_sensitivity_provenance=provenance,
    )
    assert bound.delivery_sensitivity.provenance == provenance
    assert bound.delivery_sensitivity.theta_delivery == expected
    assert bound.opportunity_regime.alpha == -6.3231201171875


def test_handoff_rejects_unknown_delivery_sensitivity_provenance(tmp_path: Path) -> None:
    config = synthetic_engine_config(tmp_path)
    with pytest.raises(HandoffValidationError, match="delivery sensitivity"):
        load_and_validate_handoff(
            config,
            Path.cwd(),
            "shifted_c7_m30",
            delivery_sensitivity_provenance="invented",
        )


def test_handoff_rejects_hash_mutation(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.txt"
    artifact.write_text("original", encoding="utf-8")
    config = load_simulation_engine_config("configs/simulation_engine.yaml")
    altered = replace(
        config,
        protected_inputs={
            "artifact": ProtectedArtifactSpec("artifact", str(artifact), sha256(b"different").hexdigest())
        },
    )
    with pytest.raises(HandoffValidationError, match="hash mismatch"):
        hash_protected_inputs(altered, Path.cwd())


def test_output_isolation_rejects_direct_and_hard_link_aliases(tmp_path: Path) -> None:
    protected = tmp_path / "protected.txt"
    protected.write_text("evidence", encoding="utf-8")
    with pytest.raises(HandoffValidationError, match="aliases protected"):
        validate_output_isolation([protected], [protected])
    alias = tmp_path / "alias.txt"
    try:
        os.link(protected, alias)
    except OSError:
        pytest.skip("hard links unavailable on this filesystem")
    with pytest.raises(HandoffValidationError, match="aliases protected"):
        validate_output_isolation([alias], [protected])


def test_handoff_rejects_alpha_registry_mismatch(tmp_path: Path) -> None:
    config = synthetic_engine_config(tmp_path)
    manifest_path = Path(config.protected_inputs["handoff_manifest"].path)
    source = json.loads(manifest_path.read_text())
    source["opportunity_regimes"][0]["simulation_baseline"]["alpha"] = source["opportunity_regimes"][1]["simulation_baseline"]["alpha"]
    path = tmp_path / "handoff.json"
    path.write_text(json.dumps(source), encoding="utf-8")
    specs = dict(config.protected_inputs)
    specs["handoff_manifest"] = ProtectedArtifactSpec("handoff_manifest", str(path), sha256(path.read_bytes()).hexdigest())
    altered = replace(config, protected_inputs=specs)
    with pytest.raises(HandoffValidationError, match="regime identity|alpha"):
        load_and_validate_handoff(altered, Path.cwd(), "shifted_c7_m30")
