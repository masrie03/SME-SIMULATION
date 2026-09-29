from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from sme_sim.simulation.atomic_io import atomic_write_dataframe_csv, atomic_write_text


def _temporary_siblings(path: Path) -> list[Path]:
    return list(path.parent.glob(f".{path.name}.*.tmp"))


def test_atomic_writer_replaces_complete_destination(tmp_path: Path) -> None:
    destination = tmp_path / "result.json"
    destination.write_text("old\n", encoding="utf-8")
    validated: list[str] = []

    atomic_write_text(
        destination,
        "new complete\n",
        validator=lambda path: validated.append(path.read_text(encoding="utf-8")),
    )

    assert destination.read_bytes() == b"new complete\n"
    assert validated == ["new complete\n"]
    assert _temporary_siblings(destination) == []


def test_failed_pre_replace_write_preserves_existing_destination(tmp_path: Path) -> None:
    destination = tmp_path / "result.json"
    destination.write_bytes(b"known-good\n")

    def reject(_path: Path) -> None:
        raise ValueError("synthetic validation failure")

    with pytest.raises(ValueError, match="synthetic validation failure"):
        atomic_write_text(destination, "incomplete\n", validator=reject)

    assert destination.read_bytes() == b"known-good\n"
    assert _temporary_siblings(destination) == []


def test_atomic_csv_is_canonical_and_complete(tmp_path: Path) -> None:
    destination = tmp_path / "weekly.csv"
    frame = pd.DataFrame([{"week": 1, "purchases": 2}, {"week": 2, "purchases": 0}])

    atomic_write_dataframe_csv(destination, frame)

    assert destination.read_text(encoding="utf-8").replace("\r\n", "\n") == (
        "week,purchases\n1,2\n2,0\n"
    )
    assert _temporary_siblings(destination) == []


def test_temporary_file_is_removed_after_handled_failure(tmp_path: Path) -> None:
    destination = tmp_path / "evidence.txt"

    with pytest.raises(RuntimeError, match="stop before replace"):
        atomic_write_text(
            destination,
            "candidate",
            validator=lambda _path: (_ for _ in ()).throw(RuntimeError("stop before replace")),
        )

    assert not destination.exists()
    assert _temporary_siblings(destination) == []
