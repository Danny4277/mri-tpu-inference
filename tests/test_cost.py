import pytest

from mri_tpu_bench import cost


def test_prorated_cost_units():
    assert cost.prorated_cost(3.6, 3600) == pytest.approx(3.6)  # one hour
    assert cost.prorated_cost(3.6, 1) == pytest.approx(0.001)  # one second
    assert cost.prorated_cost(2.70, 12.2561) == pytest.approx(2.70 * 12.2561 / 3600)
    with pytest.raises(ValueError):
        cost.prorated_cost(-1, 1)
    with pytest.raises(ValueError):
        cost.prorated_cost(1, -1)


def test_cost_per_items_exp1_example():
    # 10,000 patches at 215,629 patches/s on a $2.70/h TPU: 10000/215629 s of TPU time.
    secs = 10_000 / 215_629
    got = cost.cost_per_items(2.70, secs, 10_000, per=10_000)
    assert got == pytest.approx(2.70 / 3600 * secs)
    assert got == pytest.approx(3.478e-5, rel=1e-3)
    with pytest.raises(ValueError):
        cost.cost_per_items(1.0, 1.0, 0)


def test_billing_minimum_applies_to_the_session_once():
    # Compute Engine: 1-minute minimum, then 1-second increments.
    assert cost.billed_seconds(30, 60, 1) == 60
    assert cost.billed_seconds(61.2, 60, 1) == 62
    assert cost.billed_seconds(120.0, 60, 1) == 120
    # Six 10-second inferences in one session cost one 60 s minimum, not six.
    session = cost.billed_session_cost(3.6, 6 * 10.0, 60, 1)
    per_inference = 6 * cost.billed_session_cost(3.6, 10.0, 60, 1)
    assert session == pytest.approx(0.06)
    assert per_inference == pytest.approx(0.36)
    # Rule not stated: no minimum, no rounding.
    assert cost.billed_seconds(30.4, None, None) == 30.4


def test_breakeven_price_ratio():
    # TPU 12.26 s/scan vs A100 10.94 s/scan: equal cost when TPU price is 0.892x the A100's.
    r = cost.breakeven_price_ratio(12.26, 10.94)
    assert r == pytest.approx(10.94 / 12.26)
    tpu_cost = 0.5 * r * 12.26  # TPU price = r * A100 price (A100 at 0.5/h)
    assert tpu_cost == pytest.approx(0.5 * 10.94)
    with pytest.raises(ValueError):
        cost.breakeven_price_ratio(0, 1)


def test_breakeven_items_crossing():
    # a: slow to compile, cheap per item; b: fast to compile, dearer per item.
    b = cost.breakeven_items(first_a=400, warm_a=1, price_a=1, first_b=40, warm_b=5, price_b=1)
    assert b.cheaper_small == "b" and b.cheaper_large == "a"
    assert b.n == pytest.approx(1 + 360 / 4)
    n = b.n
    assert 400 + (n - 1) * 1 == pytest.approx(40 + (n - 1) * 5)


def test_breakeven_items_real_pairs():
    # <=0.003%: TPU fp32 high vs A100 fp32 highest at us-east1 list prices. The TPU's warm cost
    # per scan is lower (2.70 x 12.2561 < 3.673385 x 10.9356), its first call much dearer, so
    # the costs cross once.
    b = cost.breakeven_items(406.25, 12.2561, 2.70, 38.3576, 10.9356, 3.673385)
    assert (b.cheaper_small, b.cheaper_large) == ("b", "a")
    d1 = 2.70 * 406.25 - 3.673385 * 38.3576
    slope = 2.70 * 12.2561 - 3.673385 * 10.9356
    assert b.n == pytest.approx(1 - d1 / slope)
    assert 135 < b.n < 137


def test_breakeven_items_none_when_one_side_always_cheaper():
    # <=0.03%: TPU fp32 high vs A100 fp32 high: A100 cheaper both at n = 1 and per extra scan.
    b = cost.breakeven_items(406.25, 12.2561, 2.70, 23.068, 3.08861, 3.673385)
    assert b.n is None
    assert (b.cheaper_small, b.cheaper_large) == ("b", "b")
    assert "no break-even" in b.note
    # Identical marginal cost: no crossing.
    same = cost.breakeven_items(10, 2, 1, 20, 2, 1)
    assert same.n is None and same.cheaper_small == "a"


def test_carc_su_matches_published_examples():
    rates = {"a100_gpu": 8, "cpu": 1, "memory_4gb": 1}
    # CARC examples: 1 CPU + 8 GB for 1 hour = 180 SU; 8 CPUs + 320 GB + 8 A100 = 9,120 SU.
    assert (
        cost.carc_su(60, cost.carc_su_per_minute({"gpus": 0, "cpus": 1, "memory_gb": 8}, rates))
        == 180
    )
    assert (
        cost.carc_su(60, cost.carc_su_per_minute({"gpus": 8, "cpus": 8, "memory_gb": 320}, rates))
        == 9120
    )
    # The benchmark jobs: 1 A100, 4 CPUs, 24 GB = 18 SU per minute.
    assert cost.carc_su_per_minute({"gpus": 1, "cpus": 4, "memory_gb": 24}, rates) == 18
