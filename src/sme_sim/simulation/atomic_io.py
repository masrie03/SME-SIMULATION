"""Small sibling-file atomic writers for regenerable simulation evidence."""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
import tempfile

import pandas as pd


PathValidator = Callable[[Path], None]


def atomic_write_text(
    path: str | Path,
    text: str,
    *,
    validator: PathValidator | None = None,
) -> None:
    """Write complete UTF-8 text to a sibling and atomically replace ``path``."""

    destination = Path(path)

    def writer(temporary: Path) -> None:
        temporary.write_text(text, encoding="utf-8", newline="")

    _atomic_replace(destination, writer, validator)


def atomic_write_dataframe_csv(
    path: str | Path,
    frame: pd.DataFrame,
    *,
    validator: PathValidator | None = None,
) -> None:
    """Write a canonical UTF-8 CSV to a sibling and atomically replace ``path``."""

    destination = Path(path)

    def writer(temporary: Path) -> None:
        frame.to_csv(temporary, index=False, encoding="utf-8", lineterminator="\n")

    _atomic_replace(destination, writer, validator)


def _atomic_replace(
    destination: Path,
    writer: Callable[[Path], None],
    validator: PathValidator | None,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        writer(temporary)
        # Windows' CRT rejects fsync on a read-only descriptor. Reopen the
        # completed sibling file read/write so its buffered content can be
        # durably flushed before the atomic replacement.
        with temporary.open("r+b") as handle:
            os.fsync(handle.fileno())
        if validator is not None:
            validator(temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
