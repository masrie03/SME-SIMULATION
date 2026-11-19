from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from sme_sim.ui_data import (
    ArtifactNotFoundError,
    ArtifactSchemaError,
    load_phase5_artifacts,
    validate_artifact_schemas,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_real_phase5_evidence_package_loads_with_required_schemas() -> None:
    artifacts = load_phase5_artifacts(REPO_ROOT)

    assert len(artifacts["price_axis"]) == 5
    assert len(artifacts["delivery_axis"]) == 5
    assert len(artifacts["joint_conditions"]) == 4
    assert len(artifacts["price_uncertainty"]) == 9
    assert len(artifacts["delivery_uncertainty"]) == 24
    assert len(artifacts["opportunity_robustness"]) == 12
    assert artifacts["reproducibility_manifest"]["final_seed_count"] == 30


def test_missing_required_evidence_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(ArtifactNotFoundError, match="Required Phase 5 evidence"):
        load_phase5_artifacts(tmp_path)


def test_malformed_primary_evidence_is_rejected() -> None:
    artifacts = load_phase5_artifacts(REPO_ROOT)
    artifacts["price_axis"] = pd.DataFrame({"scenario_id": ["P0_D0"]})

    with pytest.raises(ArtifactSchemaError, match="price_axis"):
        validate_artifact_schemas(artifacts)


def test_reproducibility_manifest_must_be_a_mapping() -> None:
    with pytest.raises(ArtifactSchemaError, match="reproducibility_manifest"):
        validate_artifact_schemas({"reproducibility_manifest": ["not", "a", "mapping"]})
