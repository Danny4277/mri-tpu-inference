"""JAX/Flax 3D patch CNN and pipelines (same architecture as the original notebook)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn

from .weights import FILTERS, filters_from_weights, flat_to_flax_params, flax_params_to_flat


class BrainPatchCNN3D(nn.Module):
    """3 x (Conv3d stride 2 -> LayerNorm -> GELU) -> global mean -> Dense.

    Takes one patch of shape (P, P, P, 1); batch it with vmap / lax.map.
    """

    features_dim: int = 64
    filters: tuple[int, ...] = FILTERS

    @nn.compact
    def __call__(self, x):
        for filters in self.filters:
            x = nn.Conv(features=filters, kernel_size=(3, 3, 3), strides=(2, 2, 2))(x)
            x = nn.LayerNorm()(x)
            x = nn.gelu(x)
        x = jnp.mean(x, axis=(0, 1, 2))
        return nn.Dense(features=self.features_dim)(x)


def init_flat_weights(seed: int = 0, patch_size: int = 32, width: int = 1) -> dict[str, np.ndarray]:
    """Initialise weights exactly as the notebook did (``jax.random.key(0)``).

    ``width`` multiplies every conv layer's channels (1 = the original 16/32/64 model).
    """
    model = BrainPatchCNN3D(filters=tuple(f * width for f in FILTERS))
    params = model.init(jax.random.key(seed), jnp.zeros((patch_size, patch_size, patch_size, 1)))
    return flax_params_to_flat(params)


def make_pipeline(
    volume,
    flat_weights,
    patch_size: int = 32,
    batch_size: int | None = None,
    dtype=jnp.float32,
):
    """Build a jitted ``fn(coords) -> (N, 64)`` float32 output.

    ``batch_size=None`` vectorises all patches with ``vmap`` (the original baseline);
    an integer uses ``lax.map(..., batch_size=...)`` (chunked execution).
    ``dtype`` sets the precision of weights, input and compute (e.g. ``jnp.bfloat16``).
    """
    model = BrainPatchCNN3D(filters=filters_from_weights(flat_weights))
    params = jax.tree_util.tree_map(
        lambda a: jnp.asarray(a, dtype=dtype), flat_to_flax_params(flat_weights)
    )
    volume = jnp.asarray(volume, dtype=dtype)

    def one_patch(coord):
        patch = jax.lax.dynamic_slice(volume, (coord[0], coord[1], coord[2]), (patch_size,) * 3)
        return model.apply(params, patch[..., None]).astype(jnp.float32)

    if batch_size is None:
        return jax.jit(jax.vmap(one_patch))
    return jax.jit(lambda coords: jax.lax.map(one_patch, coords, batch_size=batch_size))


def peak_memory_bytes() -> int | None:
    """Peak device memory reported by JAX, if the backend exposes it."""
    stats = jax.devices()[0].memory_stats()
    return None if stats is None else stats.get("peak_bytes_in_use")
