import numpy as np
import pytest

from mri_tpu_bench.data import extract_patches, normalize, sample_coords


def test_normalize_range_and_dtype():
    v = normalize(np.array([[[-5.0, 0.0], [5.0, 15.0]]]))
    assert v.dtype == np.float32
    assert v.min() == pytest.approx(0.0)
    assert v.max() == pytest.approx(1.0, abs=1e-6)


def test_coords_in_bounds_and_deterministic():
    shape = (256, 156, 256)
    a = sample_coords(shape, num_patches=1000)
    b = sample_coords(shape, num_patches=1000)
    np.testing.assert_array_equal(a, b)
    assert a.dtype == np.int32
    assert (a >= 0).all()
    assert (a < np.array(shape) - 32).all()


def test_coords_match_legacy_global_seed():
    """Coordinates must equal the notebook's np.random.seed(42) sequence."""
    shape = (256, 156, 256)
    np.random.seed(42)  # noqa: NPY002 - deliberately reproducing the legacy notebook
    legacy = np.stack(
        [np.random.randint(0, d - 32, 100) for d in shape],  # noqa: NPY002
        axis=1,
    )
    np.testing.assert_array_equal(sample_coords(shape, num_patches=100), legacy)


def test_volume_too_small_raises():
    with pytest.raises(ValueError):
        sample_coords((16, 64, 64))


def test_extract_patches_shape(small_volume, small_coords):
    assert extract_patches(small_volume, small_coords).shape == (len(small_coords), 32, 32, 32)
