import numpy as np
import pytest

from mri_tpu_bench.data import sample_coords


@pytest.fixture(scope="session")
def small_volume():
    """Synthetic stand-in for the MRI (no download needed in tests)."""
    rng = np.random.default_rng(0)
    return rng.uniform(0, 1, (48, 40, 44)).astype(np.float32)


@pytest.fixture(scope="session")
def small_coords(small_volume):
    return sample_coords(small_volume.shape, num_patches=24, patch_size=32, seed=42)
