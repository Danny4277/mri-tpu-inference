"""Cost arithmetic for ``scripts/cost_analysis.py``.

Pure functions, no I/O. All times are in seconds and all prices in currency units per hour,
so every conversion between the two happens here, once:

* prorated cost of a time at an hourly price;
* billed cost of one VM session under a minimum duration and a billing increment, applied to the
  whole session, never to each inference inside it;
* the hourly-price ratio and the workload size at which two chips cost the same;
* USC CARC System Units for a job's reserved resources (never converted to money).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

SECONDS_PER_HOUR = 3600.0


class MissingPrice(LookupError):
    """No verified price exists for the requested resource; never filled in silently."""


def prorated_cost(hourly: float, seconds: float) -> float:
    """Cost of ``seconds`` of use at ``hourly`` per hour, with no rounding or minimum."""
    if hourly < 0:
        raise ValueError(f"price must not be negative, got {hourly}")
    if seconds < 0:
        raise ValueError(f"time must not be negative, got {seconds}")
    return hourly * seconds / SECONDS_PER_HOUR


def cost_per_items(hourly: float, seconds: float, items: float, per: float = 1.0) -> float:
    """Cost of ``per`` items when ``items`` items take ``seconds`` (prorated)."""
    if items <= 0:
        raise ValueError(f"items must be positive, got {items}")
    return prorated_cost(hourly, seconds) * per / items


def billed_seconds(session_s: float, minimum_s: float | None, increment_s: float | None) -> float:
    """Billable seconds for one session: at least ``minimum_s``, then rounded up to ``increment_s``.

    ``None`` means the rule was not stated by the provider, so no minimum or rounding is applied;
    callers label such results as prorated, not billed.
    """
    if session_s < 0:
        raise ValueError("session time must not be negative")
    s = session_s
    if minimum_s is not None:
        s = max(s, minimum_s)
    if increment_s:
        s = math.ceil(round(s / increment_s, 9)) * increment_s
    return s


def billed_session_cost(
    hourly: float, session_s: float, minimum_s: float | None, increment_s: float | None
) -> float:
    """Billed cost of one continuous VM session (the minimum applies once, to the session)."""
    return prorated_cost(hourly, billed_seconds(session_s, minimum_s, increment_s))


def breakeven_price_ratio(tpu_s_per_item: float, a100_s_per_item: float) -> float:
    """TPU hourly price / A100 hourly price at which both cost the same per item.

    Cost per item is ``price * time``, so they are equal when
    ``tpu_price / a100_price = a100_time / tpu_time``. Below this ratio the TPU is cheaper.
    """
    if tpu_s_per_item <= 0 or a100_s_per_item <= 0:
        raise ValueError("times must be positive")
    return a100_s_per_item / tpu_s_per_item


@dataclass(frozen=True)
class Breakeven:
    n: float | None  # workload size (items) where the costs are equal; None if none at n >= 1
    cheaper_small: str  # which side is cheaper at n = 1 ("a", "b" or "equal")
    cheaper_large: str  # which side is cheaper as n grows without bound
    note: str


def breakeven_items(
    first_a: float, warm_a: float, price_a: float, first_b: float, warm_b: float, price_b: float
) -> Breakeven:
    """Workload size at which compile-once costs of two configurations are equal.

    Compile-once cost of n items is ``price * (first + (n - 1) * warm)`` (the first inference is
    inside ``first``). The difference is linear in n, so there is at most one crossing. Reports
    ``n = None`` when the costs never cross at n >= 1 (one side is cheaper, or equal, for every
    workload size).
    """
    for v in (first_a, warm_a, first_b, warm_b):
        if v <= 0:
            raise ValueError("times must be positive")

    def cost(n: float, first: float, warm: float, price: float) -> float:
        return price * (first + (n - 1) * warm)

    def side(diff: float) -> str:
        if math.isclose(diff, 0.0, abs_tol=1e-12):
            return "equal"
        return "b" if diff > 0 else "a"  # diff = cost_a - cost_b

    d1 = cost(1, first_a, warm_a, price_a) - cost(1, first_b, warm_b, price_b)
    slope = price_a * warm_a - price_b * warm_b
    small = side(d1)
    large = side(slope) if not math.isclose(slope, 0.0, abs_tol=1e-15) else small
    if math.isclose(slope, 0.0, abs_tol=1e-15):
        return Breakeven(None, small, large, "same marginal cost per item: no crossing")
    n = 1 - d1 / slope
    if n < 1 or math.isclose(n, 1.0):
        return Breakeven(
            None,
            small,
            large,
            "no break-even at n >= 1: the same side is cheaper (or equal) for every workload size",
        )
    return Breakeven(n, small, large, "costs are equal at this workload size")


def carc_su_per_minute(reserved: Mapping[str, float], rates: Mapping[str, float]) -> float:
    """CARC System Units charged per minute for a job's *reserved* resources.

    ``reserved`` has ``gpus``, ``cpus`` and ``memory_gb``; ``rates`` has ``a100_gpu``, ``cpu``
    and ``memory_4gb`` (SU per resource-minute). Memory is charged per 4 GB.
    """
    return (
        reserved["gpus"] * rates["a100_gpu"]
        + reserved["cpus"] * rates["cpu"]
        + reserved["memory_gb"] / 4.0 * rates["memory_4gb"]
    )


def carc_su(minutes: float, su_per_minute: float) -> float:
    """System Units for ``minutes`` of a reservation (a unit of allocation, not money)."""
    if minutes < 0:
        raise ValueError("minutes must not be negative")
    return minutes * su_per_minute
