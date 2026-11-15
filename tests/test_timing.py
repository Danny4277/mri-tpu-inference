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
