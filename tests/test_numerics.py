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
