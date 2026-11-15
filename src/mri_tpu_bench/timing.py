"""Benchmark harness: first-call (compile) time, warm-up, and interleaved timed rounds."""

from __future__ import annotations

import random
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, field

Clock = Callable[[], float]


@dataclass
class Candidate:
    """One configuration to benchmark.

    ``run`` executes the workload once and must return only after the result is
    available on the host (so every framework is timed to the same end point).
    """

    name: str
    run: Callable[[], object]
    first_call_s: float | None = None
    times_ms: list[float] = field(default_factory=list)

    def summary(self, num_items: int) -> dict:
        t = self.times_ms
        median = statistics.median(t)
        return {
            "name": self.name,
            "first_call_s": self.first_call_s,
            "run_times_ms": t,
            "median_ms": median,
            "mean_ms": statistics.fmean(t),
            "std_ms": statistics.stdev(t) if len(t) > 1 else 0.0,
            "min_ms": min(t),
            "max_ms": max(t),
            "ci95_ms": bootstrap_ci_median(t),
            "throughput_per_s": num_items / (median / 1000.0),
        }


def bootstrap_ci_median(
    samples: list[float], n_boot: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% bootstrap confidence interval for the median."""
    if len(samples) < 2:
        return (samples[0], samples[0])
    rng = random.Random(seed)
    medians = sorted(statistics.median(rng.choices(samples, k=len(samples))) for _ in range(n_boot))
    return (medians[int(0.025 * n_boot)], medians[int(0.975 * n_boot) - 1])


def run_interleaved(
    candidates: list[Candidate],
    repeats: int = 10,
    warmup: int = 2,
    seed: int = 0,
    clock: Clock = time.perf_counter,
) -> list[Candidate]:
    """Benchmark candidates fairly.

    1. First call of each candidate is timed separately (includes compilation).
    2. ``warmup`` untimed calls each.
    3. ``repeats`` rounds; each round runs every candidate once in a freshly
       shuffled order, so drift over the session affects all candidates equally.
    """
    for c in candidates:
        start = clock()
        c.run()
        c.first_call_s = clock() - start
    for _ in range(warmup):
        for c in candidates:
            c.run()
    rng = random.Random(seed)
    for _ in range(repeats):
        order = candidates[:]
        rng.shuffle(order)
        for c in order:
            start = clock()
            c.run()
            c.times_ms.append((clock() - start) * 1000.0)
    return candidates
