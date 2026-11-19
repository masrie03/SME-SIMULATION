from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sme_sim.simulation.comparative_evaluation import (
    AblationCampaignResult,
    ComparativeEvaluationConfigError,
    build_capability_comparison,
    build_cohort_comparator_rows,
    load_comparative_evaluation_config,
    load_full_model_reference_rows,
    render_comparative_report,
    run_comparative_evaluation,
    summarize_comparative_rows,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_comparative_evaluation_config(ROOT / "configs/comparative_evaluation.yaml")


def _cohort() -> pd.DataFrame:
    population = pd.read_csv(ROOT / CONFIG.population_path)
    return build_cohort_comparator_rows(CONFIG, population)


def test_summary_preserves_monte_carlo_statistics_and_not_applicable_metrics() -> None:
    rows = _cohort()
    summary = summarize_comparative_rows(rows)
    baseline = summary.loc[
        summary["representation"].eq("cohort_bernoulli_baseline")
        & summary["scenario_id"].eq("P0_D0")
    ].iloc[0]

    values = rows.loc[rows["scenario_id"].eq("P0_D0"), "retention_rate_52w"]
    assert baseline["n"] == 30
    assert baseline["mean"] == pytest.approx(values.mean())
    assert baseline["sd"] == pytest.approx(values.std(ddof=1))
    assert baseline["mcse"] == pytest.approx(values.std(ddof=1) / np.sqrt(30))
    assert bool(baseline["opportunity_conversion_applicable"]) is False
    assert pd.isna(baseline["opportunity_conversion_rate_mean"])


def test_cohort_not_applicable_conversion_survives_csv_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "cohort.csv"
    _cohort().to_csv(path, index=False)
    restored = pd.read_csv(path)
    assert restored["opportunity_conversion_rate"].isna().all()
    assert restored["opportunity_conversion_applicable"].eq(False).all()


def test_capability_table_is_qualitative_and_contains_no_ranking_fields() -> None:
    table = build_capability_comparison()
    assert set(table["representation"]) == {
        "full_event_model", "cohort_bernoulli_baseline", "delivery_state_ablation"
    }
    assert {
        "persistent_identity", "continuous_event_time", "multiple_opportunities",
        "dynamic_delivery_state", "price_scenarios", "delivery_scenarios",
    }.issubset(table.columns)
    forbidden = {"score", "rank", "winner", "recommendation", "accuracy"}
    assert forbidden.isdisjoint({column.lower() for column in table.columns})


def test_report_preserves_provenance_crn_and_claim_boundaries() -> None:
    full = load_full_model_reference_rows(ROOT, CONFIG)
    cohort = _cohort()
    ablation = full.copy()
    ablation["representation"] = "delivery_state_ablation"
    combined = pd.concat([full, cohort, ablation], ignore_index=True, sort=False)
    summary = summarize_comparative_rows(combined)
    report = render_comparative_report(
        summary=summary,
        capabilities=build_capability_comparison(),
        manifest={
            "full_model_reused_rows": 150,
            "ablation_rows": 150,
            "cohort_rows": 150,
            "cohort_generation_seconds": 0.12,
            "full_model_source_runtime_seconds": 100.0,
            "ablation_simulator_runtime_seconds": 200.0,
            "ablation_peak_working_set_bytes": 180_000_000,
        },
    )
    assert "protected Phase 5D simulated baseline reference" in report
    assert "not an empirical probability estimate" in report
    assert "150 protected Phase 5D rows were reused" in report
    assert "corresponding logical events" in report
    assert "downstream trajectory divergence" in report
    assert "does not establish that delivery is unimportant" in report
    assert "not applicable" in report
    assert "Retention was identical between the full model and delivery-state ablation" in report
    assert "all seed-level comparisons" not in report
    assert "Resource and runtime evidence" in report
    assert "not directly comparable wall-clock benchmarks" in report


def test_runner_fails_integrity_gate_before_creating_outputs(tmp_path: Path) -> None:
    bad_input = replace(CONFIG.protected_inputs[0], sha256="0" * 64)
    outputs = replace(
        CONFIG.outputs,
        run_directory=str(tmp_path / "runs"),
        cohort_runs=str(tmp_path / "cohort.csv"),
        ablation_runs=str(tmp_path / "ablation.csv"),
        summary=str(tmp_path / "summary.csv"),
        capability_comparison=str(tmp_path / "capability.csv"),
        manifest=str(tmp_path / "manifest.json"),
        report=str(tmp_path / "report.md"),
    )
    config = replace(
        CONFIG,
        protected_inputs=(bad_input, *CONFIG.protected_inputs[1:]),
        outputs=outputs,
    )
    with pytest.raises(ComparativeEvaluationConfigError, match="hash mismatch"):
        run_comparative_evaluation(ROOT, config=config)
    assert not any(tmp_path.iterdir())


def test_successful_runner_atomically_writes_all_canonical_outputs(
    tmp_path: Path, monkeypatch
) -> None:
    import sme_sim.simulation.comparative_evaluation as module

    outputs = replace(
        CONFIG.outputs,
        run_directory=str(tmp_path / "runs"),
        cohort_runs=str(tmp_path / "cohort.csv"),
        ablation_runs=str(tmp_path / "ablation.csv"),
        summary=str(tmp_path / "summary.csv"),
        capability_comparison=str(tmp_path / "capability.csv"),
        manifest=str(tmp_path / "manifest.json"),
        report=str(tmp_path / "report.md"),
    )
    config = replace(CONFIG, outputs=outputs)
    ablation = load_full_model_reference_rows(ROOT, CONFIG).copy()
    ablation["representation"] = "delivery_state_ablation"
    ablation["opportunity_conversion_applicable"] = True
    ablation["peak_working_set_bytes"] = 123

    monkeypatch.setattr(
        module,
        "run_ablation_campaign",
        lambda *_args, **_kwargs: AblationCampaignResult(
            tuple(ablation.to_dict("records")), 0, 150, 0, 1.0
        ),
    )
    manifest = run_comparative_evaluation(ROOT, config=config)

    assert manifest["ablation_rows"] == 150
    for path in (
        outputs.cohort_runs,
        outputs.ablation_runs,
        outputs.summary,
        outputs.capability_comparison,
        outputs.manifest,
        outputs.report,
    ):
        assert Path(path).is_file()
