"""Throughput arithmetic for the analysis in ``scripts/throughput_analysis.py``.

Pure functions, no I/O, so the rules the analysis applies are unit-tested on their own:
* throughput from a timing, and a time confidence interval turned into a throughput interval;
* compile-amortized throughput for N items, without counting the first item twice;
* worst-case eligibility for an agreement threshold, and the fastest eligible candidate;
* the descriptive convention for small TPU-vs-A100 differences.

All times are in seconds. Counts are items (patches, scans or windows) per call.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")

# The two compile-amortization scenarios.
COMPILE_ONCE = "compile_once"
COLD_EVERY_RUN = "cold_every_run"

# Descriptive labels for a TPU-vs-A100 difference (see ``classify_difference``).
TIE = "tie (descriptive)"
SMALL = "small observed advantage / near tie"
CLEAR = "faster"


def ms_to_s(ms: float) -> float:
    return ms / 1000.0


def per_second(count: float, seconds: float) -> float:
    """Items per second for ``count`` items processed in ``seconds``."""
    if seconds <= 0:
        raise ValueError(f"time must be positive, got {seconds}")
    return count / seconds


def per_hour(count: float, seconds: float) -> float:
    """Equivalent sequential items per hour (a derived rate, not a sustained measurement)."""
    return per_second(count, seconds) * 3600.0


def throughput_interval(count: float, time_interval_s: Sequence[float]) -> tuple[float, float]:
    """Turn a (low, high) interval on time into a (low, high) interval on throughput.

    Throughput is ``count / time``, so the slow end of the time interval gives the low end of
    the throughput interval: the bounds swap.
    """
    lo, hi = time_interval_s
    if lo > hi:
        raise ValueError(f"interval is reversed: {time_interval_s}")
    return per_second(count, hi), per_second(count, lo)


def amortized_total_s(n: int, first_call_s: float, warm_s: float, scenario: str) -> float:
    """Total time for ``n`` sequential items under a compile-reuse scenario.

    ``first_call_s`` is a recorded first call, which already includes one complete inference
    (compilation plus the first item); ``warm_s`` is the warm time per item.

    * ``compile_once``: one process compiles once and reuses the program, so the first item costs
      ``first_call_s`` and each later item ``warm_s``: ``first + (n - 1) * warm``. The first
      inference is counted once, inside ``first_call_s``.
    * ``cold_every_run``: every item runs in a fresh process that compiles again, so every item
      costs ``first_call_s``: ``n * first``.
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    if first_call_s <= 0 or warm_s <= 0:
        raise ValueError("times must be positive")
    if scenario == COMPILE_ONCE:
        return first_call_s + (n - 1) * warm_s
    if scenario == COLD_EVERY_RUN:
        return n * first_call_s
    raise ValueError(f"unknown scenario {scenario!r}")


def amortized_per_second(n: int, first_call_s: float, warm_s: float, scenario: str) -> float:
    """Aggregate items per second for ``n`` items: ``n / total time`` (a derived estimate)."""
    return per_second(n, amortized_total_s(n, first_call_s, warm_s, scenario))


def aggregate_per_second(counts: Iterable[float], times_s: Iterable[float]) -> float:
    """Aggregate throughput over several items: total count over total time.

    This is not the mean of per-item throughputs, which would overweight fast items.
    """
    counts, times_s = list(counts), list(times_s)
    if len(counts) != len(times_s) or not counts:
        raise ValueError("need one count per time, and at least one")
    return per_second(sum(counts), sum(times_s))


def eligible(values: Sequence[float | None], limit: float) -> bool | None:
    """Whether every value is at most ``limit`` (the worst case decides).

    Returns ``None`` when any value is missing: eligibility is then unknown, not assumed.
    """
    if not values:
        return None
    if any(v is None for v in values):
        return None
    return max(values) <= limit


def fastest(candidates: Iterable[T], time_s: Callable[[T], float]) -> T | None:
    """The candidate with the lowest time, or ``None`` when there are no candidates.

    Ties keep the first candidate, so the result does not depend on dict or set order as long as
    the caller passes a deterministic sequence.
    """
    best, best_t = None, None
    for c in candidates:
        t = time_s(c)
        if best_t is None or t < best_t:
            best, best_t = c, t
    return best


def ranges_overlap(a: Sequence[float], b: Sequence[float]) -> bool:
    """Whether the closed intervals ``a`` = (lo, hi) and ``b`` = (lo, hi) overlap."""
    return a[0] <= b[1] and b[0] <= a[1]


@dataclass(frozen=True)
class Difference:
    faster: str  # "TPU", "A100" or "equal"
    ratio: float  # slower time / faster time, >= 1
    label: str  # TIE, SMALL or CLEAR


def classify_difference(
    tpu_time: float,
    a100_time: float,
    tpu_range: Sequence[float],
    a100_range: Sequence[float],
) -> Difference:
    """Descriptive convention for a TPU-vs-A100 difference in time per item.

    * ratio below 1.02, or overlapping min-max ranges: ``TIE``;
    * ratio below 1.10: ``SMALL`` (a small observed advantage / near tie);
    * otherwise: ``CLEAR``.

    This is a reporting convention, not a statistical test: overlapping ranges do not establish
    equivalence, and non-overlapping ranges from one session per chip do not establish a
    difference. Callers report the ratio, both ranges and the session counts alongside it.
    """
    if tpu_time <= 0 or a100_time <= 0:
        raise ValueError("times must be positive")
    if tpu_time == a100_time:
        return Difference("equal", 1.0, TIE)
    faster = "TPU" if tpu_time < a100_time else "A100"
    ratio = max(tpu_time, a100_time) / min(tpu_time, a100_time)
    if ratio < 1.02 or ranges_overlap(tpu_range, a100_range):
        label = TIE
    elif ratio < 1.10:
        label = SMALL
    else:
        label = CLEAR
    return Difference(faster, ratio, label)


def pct(part: float, total: float) -> float:
    """``part`` as a percentage of ``total``."""
    if total <= 0:
        raise ValueError("total must be positive")
    return 100.0 * part / total


def within(a: float, b: float, rel: float = 0.0, abs_: float = 0.0) -> bool:
    """``|a - b| <= max(rel * max(|a|, |b|), abs_)``: the validation tolerance check."""
    return abs(a - b) <= max(rel * max(abs(a), abs(b)), abs_)
