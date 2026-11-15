import pytest

from mri_tpu_bench.timing import Candidate, bootstrap_ci_median, run_interleaved


class FakeClock:
    """Each call advances time by 1 ms."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 0.001
        return self.t


def test_run_interleaved_counts_and_first_call():
    calls = {"a": 0, "b": 0}

    def make(name):
        def run():
            calls[name] += 1

        return Candidate(name, run)

    cands = run_interleaved([make("a"), make("b")], repeats=5, warmup=2, clock=FakeClock())
    # 1 first call + 2 warm-up + 5 timed
    assert calls == {"a": 8, "b": 8}
    for c in cands:
        assert len(c.times_ms) == 5
        assert c.first_call_s is not None
        s = c.summary(num_items=100)
        assert s["median_ms"] > 0
        assert s["throughput_per_s"] == 100 / (s["median_ms"] / 1000)


def test_bootstrap_ci_contains_median():
    samples = [10.0, 10.1, 9.9, 10.05, 9.95, 10.2, 9.8]
    lo, hi = bootstrap_ci_median(samples)
    assert lo <= 10.0 <= hi


def _counter_candidate(name, calls, fail_on=None, exc=None):
    def run():
        calls[name] += 1
        if fail_on is not None and calls[name] == fail_on:
            raise exc

    return Candidate(name, run)


def test_out_of_memory_candidate_is_dropped_and_others_finish():
    calls = {"ok": 0, "big": 0}
    released = []
    oom = RuntimeError("CUDA out of memory. Tried to allocate 2.93 GiB")
    cands = run_interleaved(
        [_counter_candidate("ok", calls), _counter_candidate("big", calls, fail_on=4, exc=oom)],
        repeats=3,
        warmup=2,
        clock=FakeClock(),
        after_failure=lambda: released.append(True),
    )
    ok, big = cands
    assert calls == {"ok": 6, "big": 4}  # big fails on its first timed call, then stops
    assert ok.error is None and len(ok.times_ms) == 3
    assert big.failed_stage == "timed" and "out of memory" in big.error
    assert big.times_ms == []
    assert released == [True]


def test_xla_resource_exhausted_on_first_call():
    calls = {"x": 0}
    exc = RuntimeError("RESOURCE_EXHAUSTED: Out of memory while trying to allocate")
    (c,) = run_interleaved([_counter_candidate("x", calls, 1, exc)], clock=FakeClock())
    assert c.failed_stage == "first_call" and c.first_call_s is None and calls == {"x": 1}


def test_other_errors_still_raise():
    calls = {"x": 0}
    with pytest.raises(ValueError):
        run_interleaved([_counter_candidate("x", calls, 1, ValueError("bug"))], clock=FakeClock())
