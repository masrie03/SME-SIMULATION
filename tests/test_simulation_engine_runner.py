from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def test_smoke_output_writer_uses_canonical_schema(tmp_path: Path) -> None:
    from sme_sim.simulation.engine import run_simulation
    from sme_sim.simulation.engine_runner import write_simulation_outputs
    from test_simulation_engine import _prepared

    result = run_simulation(_prepared(trace_level=__import__(
        "sme_sim.simulation.engine_config", fromlist=["TraceLevel"]
    ).TraceLevel.SUMMARY))
    summary = tmp_path / "summary.json"
    weekly = tmp_path / "weekly.csv"
    write_simulation_outputs(result, summary_path=summary, weekly_path=weekly)
    payload = json.loads(summary.read_text(encoding="utf-8"))
    table = pd.read_csv(weekly)
    assert payload["smoke_only"] is True
    assert payload["run_metrics"]["retention_rate"] == result.run_metrics.retention_rate
    assert "opportunity_to_purchase_conversion_rate" in payload["run_metrics"]
    assert len(table) == 52
    assert table.iloc[-1]["period_end_day"] == 364.0
    assert "repeat_purchase_rate" not in table.columns


def test_atomic_smoke_writer_preserves_behavioural_payload(tmp_path: Path) -> None:
    from sme_sim.simulation.engine import run_simulation
    from sme_sim.simulation.engine_runner import write_simulation_outputs
    from test_simulation_engine import _prepared

    result = run_simulation(_prepared())
    summary = tmp_path / "summary.json"
    weekly = tmp_path / "weekly.csv"
    write_simulation_outputs(result, summary_path=summary, weekly_path=weekly)
    first_summary = summary.read_bytes()
    first_weekly = weekly.read_bytes()

    write_simulation_outputs(result, summary_path=summary, weekly_path=weekly)

    assert summary.read_bytes() == first_summary
    assert weekly.read_bytes() == first_weekly
    assert not list(tmp_path.glob(".*.tmp"))


def test_runner_cli_has_one_explicit_member_and_no_grid_or_calibration_modes() -> None:
    from sme_sim.simulation.engine_runner import build_parser

    parser = build_parser()
    destinations = {action.dest for action in parser._actions}
    assert {"opportunity_registry_id", "seed", "synthetic_smoke"}.issubset(destinations)
    assert not ({"scenario_grid", "calibrate", "refit", "rank", "phase5"} & destinations)


def test_output_isolation_is_checked_before_writing(tmp_path: Path) -> None:
    from sme_sim.simulation.engine_runner import RunnerIntegrityError, guarded_write_outputs
    from test_simulation_engine import _prepared
    from sme_sim.simulation.engine import run_simulation

    protected = tmp_path / "protected.json"
    protected.write_text("protected", encoding="utf-8")
    result = run_simulation(_prepared())
    try:
        guarded_write_outputs(
            result,
            summary_path=protected,
            weekly_path=tmp_path / "weekly.csv",
            protected_paths=(protected,),
        )
    except RunnerIntegrityError as exc:
        assert "protected" in str(exc)
    else:
        raise AssertionError("protected output alias was accepted")
    assert protected.read_text(encoding="utf-8") == "protected"


def test_synthetic_smoke_fixture_exercises_purchase_and_delivery_wiring() -> None:
    """Regression: a tiny fixture must still cover successful engine paths."""

    from dataclasses import asdict, replace

    from sme_sim.simulation.decision_runtime import ScenarioInputs
    from sme_sim.simulation.engine import prepare_simulation_run, run_simulation
    from sme_sim.simulation.engine_runner import _synthetic_smoke_population
    from test_simulation_engine import _prepared

    template = _prepared(seed=43001)
    production_like = replace(
        template.handoff,
        opportunity_regime=replace(
            template.handoff.opportunity_regime,
            alpha=-6.3231201171875,
        ),
    )
    smoke_handoff, population = _synthetic_smoke_population(production_like)
    scenario = ScenarioInputs(
        0.0,
        smoke_handoff.price_sensitivity,
        smoke_handoff.delivery_sensitivity,
        0.0,
    )
    result = run_simulation(
        prepare_simulation_run(
            config=template.config,
            handoff=smoke_handoff,
            initialization=population,
            delivery_reference=pd.DataFrame(
                [asdict(record) for record in template.delivery_reference]
            ),
            scenario=scenario,
            master_seed=43001,
            emit_final_states=False,
        )
    )
    assert result.run_metrics.repeat_purchase_count > 0
    assert (
        result.run_metrics.realised_delivery_count
        + result.run_metrics.pending_delivery_count_at_end
        == result.run_metrics.repeat_purchase_count
    )
