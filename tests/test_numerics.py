import numpy as np
import pytest

from mri_tpu_bench.numerics import compare_outputs


def test_identical_outputs():
    a = np.random.default_rng(0).normal(size=(10, 4)).astype(np.float32)
    r = compare_outputs(a, a)
    assert r["max_abs_diff"] == 0.0
    assert r["pct_within_tol"] == 100.0
    assert r["num_exact_equal"] == a.size
    assert r["patches_over_threshold"] == 0


def test_detects_single_outlier():
    ref = np.zeros((10, 4))
    cand = ref.copy()
    cand[3, 2] = 0.002
    r = compare_outputs(cand, ref)
    assert r["max_abs_diff"] == pytest.approx(0.002)
    assert r["num_outside_tol"] == 1
    assert r["patches_over_threshold"] == 1


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        compare_outputs(np.zeros((2, 3)), np.zeros((3, 2)))


def test_rel_l2():
    ref = np.array([[3.0, 4.0]])  # norm 5
    cand = np.array([[3.0, 4.5]])
    assert compare_outputs(cand, ref)["rel_l2"] == pytest.approx(0.5 / 5.0)
    assert compare_outputs(ref, ref)["rel_l2"] == 0.0
    z = np.zeros((1, 2))
    assert compare_outputs(z, z)["rel_l2"] == 0.0
    assert compare_outputs(np.ones((1, 2)), z)["rel_l2"] == float("inf")


def test_existing_columns_keep_their_order():
    keys = list(compare_outputs(np.zeros((2, 2)), np.zeros((2, 2))))
    assert keys[:13] == [
        "max_abs_diff", "mean_abs_diff", "median_abs_diff", "p99_abs_diff", "p999_abs_diff",
        "max_rel_diff", "pct_within_tol", "num_outside_tol", "num_exact_equal",
        "patches_over_threshold", "rtol", "atol", "patch_threshold",
    ]  # fmt: skip
    assert keys[13:] == ["rel_l2"]
