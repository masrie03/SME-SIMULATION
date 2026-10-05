from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def test_dataframe_height_is_optional_and_explicit_height_remains_valid() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
    assert len(app.exception) == 0

    app.radio[0].set_value("RQ / RO Traceability").run()
    assert len(app.exception) == 0
