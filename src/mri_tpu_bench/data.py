"""MRI loading, normalisation and patch-coordinate sampling (NumPy only, framework-agnostic)."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import numpy as np

# The pilot scan: same file nipraxis fetches, pinned by checksum for reproducibility.
DEFAULT_SCAN = "ds114_sub009_highres.nii"
SCAN_URL = "https://raw.githubusercontent.com/nipraxis/nipraxis-data/0.5/ds114_sub009_highres.nii"
SCAN_SHA256 = "e09e091882d64bbfb220ee74d2c83c9260470aa24e869d48158de6f573fb9b06"
CACHE_DIR = Path("data")

PATCH_SIZE = 32
NUM_PATCHES = 10_000
SEED = 42


def normalize(volume: np.ndarray) -> np.ndarray:
    """Min-max scale a volume to [0, 1] as float32, matching the original notebook."""
    volume = volume.astype(np.float32)
    lo, hi = volume.min(), volume.max()
    return ((volume - lo) / (hi - lo + 1e-8)).astype(np.float32)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_default_scan(cache_dir: Path = CACHE_DIR) -> Path:
    """Download the pilot scan once into ``cache_dir`` and verify its checksum."""
    path = Path(cache_dir) / DEFAULT_SCAN
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(SCAN_URL, tmp)
        tmp.rename(path)
    digest = _sha256(path)
    if digest != SCAN_SHA256:
        raise RuntimeError(f"{path} checksum {digest} does not match expected {SCAN_SHA256}")
    return path


def load_mri(path: str | Path | None = None) -> np.ndarray:
    """Load a NIfTI scan and normalise it.

    With no path, uses the pilot scan ``ds114_sub009_highres.nii`` (shape (256, 156, 256)).
    """
    import nibabel as nib

    if path is None:
        path = fetch_default_scan()
    return normalize(nib.load(path).get_fdata())


def sample_coords(
    volume_shape: tuple[int, ...],
    num_patches: int = NUM_PATCHES,
    patch_size: int = PATCH_SIZE,
    seed: int = SEED,
) -> np.ndarray:
    """Sample patch start coordinates, reproducing the notebook's sampling exactly.

    Uses the legacy global ``np.random.seed`` + ``randint`` sequence on purpose so
    coordinates match the earlier baseline results (seed 42).
    """
    max_z, max_y, max_x = (dim - patch_size for dim in volume_shape)
    if min(max_z, max_y, max_x) <= 0:
        raise ValueError(f"volume {volume_shape} is smaller than patch size {patch_size}")
    rng = np.random.RandomState(seed)  # same stream as np.random.seed(seed)
    return np.stack(
        [
            rng.randint(0, max_z, size=num_patches),
            rng.randint(0, max_y, size=num_patches),
            rng.randint(0, max_x, size=num_patches),
        ],
        axis=1,
    ).astype(np.int32)


def extract_patches(volume: np.ndarray, coords: np.ndarray, patch_size: int = PATCH_SIZE):
    """Reference patch extraction in NumPy: returns (N, P, P, P)."""
    return np.stack(
        [volume[z : z + patch_size, y : y + patch_size, x : x + patch_size] for z, y, x in coords]
    )
