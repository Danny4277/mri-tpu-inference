import pytest

from mri_tpu_bench import throughput as tp


def test_per_second_and_per_hour():
    assert tp.per_second(10_000, 0.05) == pytest.approx(200_000)
    assert tp.per_hour(1, 3.6) == pytest.approx(1000)
    with pytest.raises(ValueError):
        tp.per_second(1, 0)


def test_recorded_exp1_throughput_matches_definition():
    # carc-a100-20261130-459e320 jax w1 bs250: median 43.8437 ms, recorded 228083.2 patches/s
    assert tp.per_second(10_000, tp.ms_to_s(43.843650026246905)) == pytest.approx(
        228083.2000532237, rel=1e-12
    )


def test_throughput_interval_swaps_bounds():
    lo, hi = tp.throughput_interval(100, (2.0, 4.0))
    assert (lo, hi) == (25.0, 50.0)
    with pytest.raises(ValueError):
        tp.throughput_interval(100, (4.0, 2.0))


def test_compile_once_counts_first_inference_once():
    # The first call (60 s) already contains one inference, so 1 item costs exactly 60 s.
    assert tp.amortized_total_s(1, 60.0, 4.0, tp.COMPILE_ONCE) == 60.0
    assert tp.amortized_total_s(6, 60.0, 4.0, tp.COMPILE_ONCE) == 60.0 + 5 * 4.0
    assert tp.amortized_per_second(1, 60.0, 4.0, tp.COMPILE_ONCE) == pytest.approx(1 / 60)


def test_compile_once_approaches_warm_rate():
    warm = 1 / 4.0
    rates = [tp.amortized_per_second(n, 60.0, 4.0, tp.COMPILE_ONCE) for n in (1, 10, 100, 10**6)]
    assert rates == sorted(rates)
    assert rates[-1] == pytest.approx(warm, rel=1e-4)
    assert rates[-1] < warm


def test_cold_every_run_pays_first_call_each_time():
    assert tp.amortized_total_s(10, 60.0, 4.0, tp.COLD_EVERY_RUN) == 600.0
    assert tp.amortized_per_second(10, 60.0, 4.0, tp.COLD_EVERY_RUN) == pytest.approx(1 / 60)


def test_amortized_rejects_bad_input():
    with pytest.raises(ValueError):
        tp.amortized_total_s(0, 60.0, 4.0, tp.COMPILE_ONCE)
    with pytest.raises(ValueError):
        tp.amortized_total_s(1, 60.0, 4.0, "warm")


def test_aggregate_is_total_over_total_not_mean_of_rates():
    agg = tp.aggregate_per_second([1, 1], [1.0, 3.0])
    assert agg == pytest.approx(0.5)  # 2 scans in 4 s
    mean_of_rates = (1 / 1.0 + 1 / 3.0) / 2
    assert agg != pytest.approx(mean_of_rates)
    with pytest.raises(ValueError):
        tp.aggregate_per_second([1], [1.0, 2.0])


def test_eligibility_uses_the_worst_case():
    assert tp.eligible([0.01, 0.02, 0.03], 0.03) is True  # boundary is inclusive
    assert tp.eligible([0.01, 0.031], 0.03) is False
    assert tp.eligible([10, None], 20) is None  # missing data: unknown, not assumed
    assert tp.eligible([], 20) is None


def test_fastest_picks_lowest_time_and_handles_empty():
    cands = [("a", 3.0), ("b", 2.0), ("c", 2.0)]
    assert tp.fastest(cands, lambda c: c[1]) == ("b", 2.0)  # first of a tie
    assert tp.fastest([], lambda c: c) is None


def test_classify_difference_convention():
    # SwinUNETR-24 below 1e-4: TPU "high" 50.66 ms (50.60-50.72) vs A100 "highest" 53.58 ms
    d = tp.classify_difference(50.66, 53.58, (50.60, 50.72), (53.06, 54.18))
    assert d.faster == "TPU"
    assert d.ratio == pytest.approx(53.58 / 50.66)
    assert d.label == tp.SMALL
    # Overlapping ranges are reported as a tie, whatever the ratio.
    assert tp.classify_difference(10.0, 10.5, (9.0, 11.0), (10.4, 10.6)).label == tp.TIE
    # Under 2% is a tie.
    assert tp.classify_difference(10.0, 10.1, (10.0, 10.0), (10.1, 10.1)).label == tp.TIE
    d = tp.classify_difference(130.45, 86.7, (129.96, 131.4), (86.6, 86.8))
    assert (d.faster, d.label) == ("A100", tp.CLEAR)
    assert tp.classify_difference(5.0, 5.0, (5, 5), (5, 5)).faster == "equal"


def test_pct_and_tolerance():
    assert tp.pct(20, 10_223_616) == pytest.approx(0.000195626, rel=1e-5)
    assert tp.within(1.00004, 1.0, abs_=5e-5)
    assert not tp.within(1.0001, 1.0, abs_=5e-5)
    assert tp.within(1e6, 1e6 + 1e-4, rel=1e-9)
