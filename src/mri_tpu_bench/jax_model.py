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


GATHERS = ("slice", "index", "rows", "planes", "block")


def gather_patches(volume, coords, patch_size: int, how: str):
    """(N, P, P, P) patches at ``coords`` (N, 3) with one ``lax.gather`` of the given granularity.

    ``how`` is ``index``, ``rows``, ``planes`` or ``block`` (see :func:`make_pipeline`). Coordinates
    come from :func:`mri_tpu_bench.data.sample_coords`, so every patch lies inside the volume.
    """
    p = patch_size
    r = jnp.arange(p, dtype=coords.dtype)
    zero = jnp.zeros((), coords.dtype)
    z, y, x = coords[:, 0], coords[:, 1], coords[:, 2]
    if how == "index":
        return volume[
            (z[:, None] + r)[:, :, None, None],
            (y[:, None] + r)[:, None, :, None],
            (x[:, None] + r)[:, None, None, :],
        ]
    if how == "rows":  # start (z+i, y+j, x), slice (1, 1, P)
        zz = jnp.broadcast_to((z[:, None] + r)[:, :, None], (len(coords), p, p))
        yy = jnp.broadcast_to((y[:, None] + r)[:, None, :], (len(coords), p, p))
        xx = jnp.broadcast_to(x[:, None, None], (len(coords), p, p))
        starts, sizes, collapsed, offset = jnp.stack([zz, yy, xx], -1), (1, 1, p), (0, 1), (3,)
    elif how == "planes":  # start (z+i, y, x), slice (1, P, P)
        zz = z[:, None] + r
        yy = jnp.broadcast_to(y[:, None], zz.shape)
        xx = jnp.broadcast_to(x[:, None], zz.shape)
        starts, sizes, collapsed, offset = jnp.stack([zz, yy, xx], -1), (1, p, p), (0,), (2, 3)
    elif how == "block":  # start (z, y, x), slice (P, P, P)
        starts, sizes, collapsed, offset = coords + zero, (p, p, p), (), (1, 2, 3)
    else:
        raise ValueError(f"unknown gather {how!r}")
    dnums = jax.lax.GatherDimensionNumbers(
        offset_dims=offset, collapsed_slice_dims=collapsed, start_index_map=(0, 1, 2)
    )
    return jax.lax.gather(
        volume, starts, dnums, sizes, mode=jax.lax.GatherScatterMode.PROMISE_IN_BOUNDS
    )


def make_pipeline(
    volume,
    flat_weights,
    patch_size: int = 32,
    batch_size: int | None = None,
    dtype=jnp.float32,
    gather: str = "slice",
):
    """Build a jitted ``fn(coords) -> (N, 64)`` float32 output.

    ``batch_size=None`` vectorises all patches with ``vmap`` (the original baseline);
    an integer uses ``lax.map(..., batch_size=...)`` (chunked execution).
    ``dtype`` sets the precision of weights, input and compute (e.g. ``jnp.bfloat16``).

    ``gather`` sets how patches are cut from the volume:

    * ``"slice"`` (the original): ``lax.dynamic_slice`` per patch under ``vmap``. On a TPU v6e
      XLA lowers this to a serial loop of one slice per patch, a fixed ~3.1-3.4 us per patch
      (31-34 ms per 10,000) whatever the model size (XProf, 2026-11-19).
    * One ``lax.gather`` per batch, in one of four granularities (all give bit-identical patches;
      ``batch_size`` must divide the number of patches):

      - ``"index"``: every voxel separately (advanced indexing, as the PyTorch pipeline does);
      - ``"rows"``: contiguous 32-voxel rows along the last axis;
      - ``"planes"``: 32 x 32 planes;
      - ``"block"``: the whole 32^3 patch.

      Which one XLA lowers best on a given chip is measured, not assumed.
    """
    model = BrainPatchCNN3D(filters=filters_from_weights(flat_weights))
    params = jax.tree_util.tree_map(
        lambda a: jnp.asarray(a, dtype=dtype), flat_to_flax_params(flat_weights)
    )
    volume = jnp.asarray(volume, dtype=dtype)

    def one_patch(coord):
        patch = jax.lax.dynamic_slice(volume, (coord[0], coord[1], coord[2]), (patch_size,) * 3)
        return model.apply(params, patch[..., None]).astype(jnp.float32)

    if gather == "slice":
        if batch_size is None:
            return jax.jit(jax.vmap(one_patch))
        return jax.jit(lambda coords: jax.lax.map(one_patch, coords, batch_size=batch_size))
    if gather not in GATHERS:
        raise ValueError(f"gather must be one of {GATHERS}, got {gather!r}")

    apply = jax.vmap(lambda patch: model.apply(params, patch[..., None]))

    def batch_of_patches(coords):
        return apply(gather_patches(volume, coords, patch_size, gather)).astype(jnp.float32)

    if batch_size is None:
        return jax.jit(batch_of_patches)

    def chunked(coords):
        n = coords.shape[0]
        if n % batch_size:
            raise ValueError(f"batch_size {batch_size} must divide num_patches {n}")
        out = jax.lax.map(batch_of_patches, coords.reshape(n // batch_size, batch_size, 3))
        return out.reshape(n, -1)

    return jax.jit(chunked)


def peak_memory_bytes() -> int | None:
    """Peak device memory reported by JAX, if the backend exposes it."""
    stats = jax.devices()[0].memory_stats()
    return None if stats is None else stats.get("peak_bytes_in_use")
