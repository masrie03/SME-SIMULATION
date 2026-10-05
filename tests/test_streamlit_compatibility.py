from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def test_dataframe_height_is_optional_and_explicit_height_remains_valid() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
    assert len(app.exception) == 0

    assert app.radio[0].value == "Scenario Explorer"
    assert any("Explore how different price" in item.value for item in app.markdown)

    app.radio[0].set_value("Robustness Analysis").run()
    assert len(app.exception) == 0

    app.radio[0].set_value("RQ / RO Traceability").run()
    assert len(app.exception) == 0


def test_all_navigation_sections_render_from_validated_evidence() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=15).run()

    for page in (
        "Compare Scenarios",
        "Results & Trends",
        "How the Model Works",
        "Robustness Analysis",
        "Monte Carlo Stability",
        "Evidence Boundaries",
        "RQ / RO Traceability",
        "Reproducibility",
    ):
        app.radio[0].set_value(page).run()
        assert len(app.exception) == 0, page


def test_streamlit_app_has_no_simulator_execution_imports() -> None:
    source = APP_PATH.read_text(encoding="utf-8")

    assert "run_simulation" not in source
    assert "ProductionSimulationEngine" not in source
    assert "sme_sim.simulation" not in source
