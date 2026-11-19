"""Framework-neutral model weights.

Weights are stored as a flat ``.npz`` in Flax layout so the JAX and PyTorch
models load *identical* parameters without either framework importing the other.

The channel counts are not fixed: a width-``k`` model (``export-weights --width k``) has
``k`` times the channels of every conv layer, and both models read them from the file.

Keys (Flax layout):
    conv{i}.kernel  (3, 3, 3, C_in, C_out)
    conv{i}.bias    (C_out,)
    ln{i}.scale     (C_out,)
    ln{i}.bias      (C_out,)
    dense.kernel    (C_last, features_dim)
    dense.bias      (features_dim,)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

NUM_CONV = 3
FILTERS = (16, 32, 64)  # conv channels of the original (width-1) model


def filters_from_weights(flat: dict[str, np.ndarray]) -> tuple[int, ...]:
    """Output channels of each conv layer, read from the weights (sets the model width)."""
    return tuple(int(flat[f"conv{i}.kernel"].shape[-1]) for i in range(NUM_CONV))


def flax_params_to_flat(params) -> dict[str, np.ndarray]:
    """Flatten a Flax ``{'params': {...}}`` tree into the npz key layout."""
    p = params["params"]
    flat: dict[str, np.ndarray] = {}
    for i in range(NUM_CONV):
        flat[f"conv{i}.kernel"] = np.asarray(p[f"Conv_{i}"]["kernel"])
        flat[f"conv{i}.bias"] = np.asarray(p[f"Conv_{i}"]["bias"])
        flat[f"ln{i}.scale"] = np.asarray(p[f"LayerNorm_{i}"]["scale"])
        flat[f"ln{i}.bias"] = np.asarray(p[f"LayerNorm_{i}"]["bias"])
    flat["dense.kernel"] = np.asarray(p["Dense_0"]["kernel"])
    flat["dense.bias"] = np.asarray(p["Dense_0"]["bias"])
    return flat


def flat_to_flax_params(flat: dict[str, np.ndarray]):
    """Inverse of :func:`flax_params_to_flat` (returns NumPy leaves)."""
    p = {}
    for i in range(NUM_CONV):
        p[f"Conv_{i}"] = {"kernel": flat[f"conv{i}.kernel"], "bias": flat[f"conv{i}.bias"]}
        p[f"LayerNorm_{i}"] = {"scale": flat[f"ln{i}.scale"], "bias": flat[f"ln{i}.bias"]}
    p["Dense_0"] = {"kernel": flat["dense.kernel"], "bias": flat["dense.bias"]}
    return {"params": p}


def flat_to_torch_state_dict(flat: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Convert Flax-layout arrays to the PyTorch model's state_dict layout (NumPy)."""
    sd: dict[str, np.ndarray] = {}
    for i in range(NUM_CONV):
        # Flax (kz, ky, kx, in, out) -> PyTorch Conv3d (out, in, kz, ky, kx)
        kernel = flat[f"conv{i}.kernel"]
        sd[f"convs.{i}.weight"] = np.ascontiguousarray(kernel.transpose(4, 3, 0, 1, 2))
        sd[f"convs.{i}.bias"] = flat[f"conv{i}.bias"]
        sd[f"norms.{i}.weight"] = flat[f"ln{i}.scale"]
        sd[f"norms.{i}.bias"] = flat[f"ln{i}.bias"]
    # Flax Dense (in, out) -> PyTorch Linear (out, in)
    sd["dense.weight"] = np.ascontiguousarray(flat["dense.kernel"].T)
    sd["dense.bias"] = flat["dense.bias"]
    return sd


def save_weights(path: str | Path, flat: dict[str, np.ndarray]) -> None:
    np.savez(path, **flat)


def load_weights(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as f:
        return {k: f[k].astype(np.float32) for k in f.files}
