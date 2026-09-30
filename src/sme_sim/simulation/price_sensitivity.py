"""Phase 5 price-sensitivity arithmetic for declared scenario assumptions."""

from __future__ import annotations

import math
from numbers import Real


class PriceSensitivityError(ValueError):
    """Raised when declared price-scenario arithmetic is not finite."""


def price_exposure(proportional_price_change: float) -> float:
    """Return ``log(P1 / P0)`` for an approved proportional price change."""

    change = _finite(proportional_price_change, "proportional_price_change")
    if change <= -1.0:
        raise PriceSensitivityError("proportional_price_change must be greater than -1")
    return math.log1p(change)


def price_utility_contribution(theta_price: float, proportional_price_change: float) -> float:
    """Return the declared contribution to conditional purchase log odds."""

    return _finite(theta_price, "theta_price") * price_exposure(proportional_price_change)


def price_odds_multiplier(theta_price: float, proportional_price_change: float) -> float:
    """Return ``exp(theta_price * log(1 + change))`` without rounded inputs."""

    value = math.exp(price_utility_contribution(theta_price, proportional_price_change))
    if not math.isfinite(value):
        raise PriceSensitivityError("price odds multiplier must be finite")
    return value


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise PriceSensitivityError(f"{name} must be numeric and finite")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise PriceSensitivityError(f"{name} must be numeric and finite")
    return parsed
