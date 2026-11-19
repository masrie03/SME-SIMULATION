from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from sme_sim.simulation.comparative_evaluation import (
    ComparativeEvaluationConfigError,
    load_comparative_evaluation_config,
    load_full_model_reference_rows,
    reconcile_full_model_reference,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_comparative_evaluation_config(ROOT / "configs/comparative_evaluation.yaml")


def _selected() -> pd.DataFrame:
    scenarios = {item.scenario_id for item in CONFIG.scenarios}
    frame = pd.read_csv(ROOT / CONFIG.full_model_source_path, float_precision="round_trip")
    return frame.loc[frame["scenario_id"].isin(scenarios)].copy()


def _canonical() -> pd.DataFrame:
    return pd.read_csv(ROOT / "outputs/synthesis/phase5_canonical_results.csv", float_precision="round_trip")


def _manifest() -> dict[str, object]:
    return json.loads((ROOT / "outputs/experiments/phase5d/phase5d_manifest.json").read_text(encoding="utf-8"))


def test_loads_exact_150_protected_full_model_rows_without_execution(monkeypatch) -> None:
    import sme_sim.simulation.engine as engine

    monkeypatch.setattr(engine, "run_simulation", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("must not run")))
    rows = load_full_model_reference_rows(ROOT, CONFIG)

    assert len(rows) == 150
    assert not rows.duplicated(["scenario_id", "seed"]).any()
    assert set(rows["scenario_id"]) == {item.scenario_id for item in CONFIG.scenarios}
    assert set(rows["seed"].astype(int)) == set(CONFIG.seeds)
    assert rows["representation"].eq("full_event_model").all()
    assert rows["execution_source"].eq("phase5d_reuse").all()
    assert rows["source_artifact_sha256"].nunique() == 1


def test_reconciliation_matches_phase5f_baseline_and_phase5d_manifest() -> None:
    audit = reconcile_full_model_reference(
        _selected(),
        config=CONFIG,
        canonical_results=_canonical(),
        phase5d_manifest=_manifest(),
    )
    assert audit.row_count == 150
    assert audit.reference_mean_retention == pytest.approx(0.022710, abs=1e-15)
    assert audit.full_model_rerun_count == 0
    assert audit.reconciled is True


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("population_hash", "wrong", "population"),
        ("engine_config_sha256", "wrong", "engine"),
        ("regime_id", "wrong", "regime"),
        ("alpha_value", -9.0, "alpha"),
        ("theta_price_id", "low", "price"),
        ("theta_price_value", -1.0, "price"),
        ("delivery_sensitivity_id", "zero_effect", "delivery"),
        ("completion_status", "PARTIAL", "completion"),
    ],
)
def test_reconciliation_rejects_identity_mismatch(field: str, value: object, message: str) -> None:
    rows = _selected()
    rows.loc[rows.index[0], field] = value
    with pytest.raises(ComparativeEvaluationConfigError, match=message):
        reconcile_full_model_reference(
            rows, config=CONFIG, canonical_results=_canonical(), phase5d_manifest=_manifest()
        )


def test_reconciliation_rejects_missing_duplicate_or_wrong_scenario_value() -> None:
    rows = _selected()
    with pytest.raises(ComparativeEvaluationConfigError, match="150|matrix"):
        reconcile_full_model_reference(
            rows.iloc[:-1], config=CONFIG, canonical_results=_canonical(), phase5d_manifest=_manifest()
        )
    duplicated = pd.concat([rows, rows.iloc[[0]]], ignore_index=True)
    with pytest.raises(ComparativeEvaluationConfigError, match="duplicate|150"):
        reconcile_full_model_reference(
            duplicated, config=CONFIG, canonical_results=_canonical(), phase5d_manifest=_manifest()
        )
    rows.loc[rows.index[0], "price_change"] = 0.123
    with pytest.raises(ComparativeEvaluationConfigError, match="scenario values"):
        reconcile_full_model_reference(
            rows, config=CONFIG, canonical_results=_canonical(), phase5d_manifest=_manifest()
        )


def test_reconciliation_failure_is_a_hard_stop_not_a_rerun(monkeypatch) -> None:
    import sme_sim.simulation.engine as engine

    called = False

    def forbidden(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("full model rerun attempted")

    monkeypatch.setattr(engine, "run_simulation", forbidden)
    rows = _selected()
    rows.loc[rows.index[0], "population_hash"] = "wrong"
    with pytest.raises(ComparativeEvaluationConfigError):
        reconcile_full_model_reference(
            rows, config=CONFIG, canonical_results=_canonical(), phase5d_manifest=_manifest()
        )
    assert called is False
