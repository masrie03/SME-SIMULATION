"""Project logging configuration."""

from __future__ import annotations

import logging
import sys

_HANDLER_MARKER = "sme_sim_console_handler"


def configure_logging(level: str | int = "INFO") -> logging.Logger:
    """Configure and return the package logger without duplicate handlers."""
    logger = logging.getLogger("sme_sim")
    resolved_level = logging._nameToLevel.get(level.upper()) if isinstance(level, str) else level
    if not isinstance(resolved_level, int):
        raise ValueError(f"Invalid logging level: {level}")

    logger.setLevel(resolved_level)
    logger.propagate = False

    handler = next(
        (item for item in logger.handlers if getattr(item, "name", None) == _HANDLER_MARKER),
        None,
    )
    if handler is None:
        handler = logging.StreamHandler(sys.stderr)
        handler.name = _HANDLER_MARKER
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        logger.addHandler(handler)
    handler.setLevel(resolved_level)
    return logger

