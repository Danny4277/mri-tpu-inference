"""PyTorch port of the 3D patch CNN, numerically matched to the Flax model.

Matching details (each covered by a test against the Flax model):

* Flax ``Conv`` uses XLA "SAME" padding. With stride 2 and kernel 3 on even sizes
  this pads 0 voxels before and 1 after each spatial axis, which PyTorch's
  symmetric ``padding=1`` would not reproduce, so we pad explicitly.
* Flax ``LayerNorm`` normalises over the channel axis only, with eps=1e-6.
* ``flax.linen.gelu`` defaults to the tanh approximation.

TorchTPU usage follows the official docs: device ``"tpu"`` and
``torch.compile(model, backend="tpu")``
(https://github.com/google-pytorch/torch_tpu/blob/main/docs/get_started_on_a_vm.md,
https://github.com/google-pytorch/torch_tpu/blob/main/docs/torchtpu_execution_model.md).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .weights import FILTERS, filters_from_weights, flat_to_torch_state_dict

KERNEL = 3
STRIDE = 2
LN_EPS = 1e-6


def same_padding(size: int, kernel: int = KERNEL, stride: int = STRIDE) -> tuple[int, int]:
    """(before, after) padding that XLA 'SAME' applies for one spatial axis."""
    out = -(-size // stride)
    total = max((out - 1) * stride + kernel - size, 0)
    return total // 2, total - total // 2


class TorchBrainPatchCNN3D(nn.Module):
    """Batched model: input (B, P, P, P) -> output (B, features_dim)."""

    def __init__(self, features_dim: int = 64, filters: tuple[int, ...] = FILTERS):
        super().__init__()
        chans = (1, *filters)
        self.convs = nn.ModuleList(
            nn.Conv3d(chans[i], chans[i + 1], KERNEL, stride=STRIDE) for i in range(len(filters))
        )
        self.norms = nn.ModuleList(nn.LayerNorm(c, eps=LN_EPS) for c in filters)
        self.dense = nn.Linear(filters[-1], features_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)  # (B, 1, D, H, W)
        for conv, norm in zip(self.convs, self.norms, strict=True):
            pads: list[int] = []
            for size in reversed(x.shape[2:]):  # F.pad wants last dim first
                pads.extend(same_padding(size))
            x = conv(F.pad(x, pads))
            x = norm(x.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)  # LN over channels
            x = F.gelu(x, approximate="tanh")
        return self.dense(x.mean(dim=(2, 3, 4)))


def build_model(flat_weights: dict[str, np.ndarray], device="cpu", dtype=torch.float32):
    model = TorchBrainPatchCNN3D(filters=filters_from_weights(flat_weights))
    state = flat_to_torch_state_dict(flat_weights)
    sd = {k: torch.from_numpy(np.array(v)) for k, v in state.items()}
    model.load_state_dict(sd)
    return model.to(device=device, dtype=dtype).eval()


def gather_patches(volume: torch.Tensor, coords: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Extract (N, P, P, P) patches with static-shape advanced indexing."""
    r = torch.arange(patch_size, device=volume.device)
    z = (coords[:, 0:1] + r)[:, :, None, None]
    y = (coords[:, 1:2] + r)[:, None, :, None]
    x = (coords[:, 2:3] + r)[:, None, None, :]
    return volume[z, y, x]


class PatchModel(nn.Module):
    """Patch extraction and CNN in one module: ``forward(coords) -> (B, features_dim)``.

    This mirrors the JAX pipeline, which slices each patch with ``lax.dynamic_slice``
    inside the jitted function, so under ``torch.compile`` extraction is compiled and
    fused together with the model instead of running as a separate step.

    The volume is kept in float32 and each patch is cast to the compute dtype after it
    is extracted. Extraction only copies values, so this gives bit-for-bit the same
    patches as JAX, which casts the whole volume first. It also avoids a slow path:
    on TorchTPU 0.3.0, advanced indexing into a bfloat16 volume took about 0.55 ms
    per patch from 1,000 patches up (5.5 s per 10,000), versus 6.8 ms per 1,000 in
    float32.
    """

    def __init__(self, cnn: TorchBrainPatchCNN3D, volume: torch.Tensor, patch_size: int):
        super().__init__()
        self.cnn = cnn
        self.patch_size = patch_size
        self.register_buffer("volume", volume.float(), persistent=False)
        self.register_buffer("offsets", torch.arange(patch_size), persistent=False)
        self.compute_dtype = next(cnn.parameters()).dtype

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        r = self.offsets
        z = (coords[:, 0:1] + r)[:, :, None, None]
        y = (coords[:, 1:2] + r)[:, None, :, None]
        x = (coords[:, 2:3] + r)[:, None, None, :]
        return self.cnn(self.volume[z, y, x].to(self.compute_dtype))


class TorchPipeline:
    """Runs patch extraction and the model over all coordinates in fixed-size chunks.

    Every chunk has the same shape, so a compiled model is reused across chunks.
    ``batch_size`` must divide the number of patches.
    """

    def __init__(
        self,
        volume: np.ndarray,
        coords: np.ndarray,
        flat_weights: dict[str, np.ndarray],
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        batch_size: int | None = None,
        compile_backend: str | None = None,
        patch_size: int = 32,
        compile_dynamic: bool | None = None,
    ):
        n = len(coords)
        self.batch_size = batch_size or n
        if n % self.batch_size:
            raise ValueError(f"batch_size {self.batch_size} must divide num_patches {n}")
        self.device = torch.device(device)
        coords_t = torch.from_numpy(coords.astype(np.int64)).to(self.device)
        # Each chunk is its own tensor (storage offset 0). Slicing one coords tensor gives every
        # chunk a different storage offset, and on TorchTPU Dynamo guards on that offset, so it
        # recompiled once per chunk until it hit the recompile limit and then ran eagerly.
        self.chunks = [c.clone() for c in coords_t.split(self.batch_size)]
        vol = torch.from_numpy(np.asarray(volume, dtype=np.float32)).to(self.device)
        model = PatchModel(build_model(flat_weights, self.device, dtype), vol, patch_size)
        model = model.to(self.device).eval()
        if compile_backend:
            model = torch.compile(model, backend=compile_backend, dynamic=compile_dynamic)
        self.model = model

    @torch.inference_mode()
    def __call__(self) -> np.ndarray:
        """Run all chunks; returns the output on the host (this is the sync point)."""
        outs = [self.model(chunk) for chunk in self.chunks]
        return torch.cat(outs).float().cpu().numpy()


# Every compiled pipeline is its own PatchModel instance, so each one is a separate Dynamo
# cache entry for PatchModel.forward. A sweep builds one per (batch size, dtype), more than
# Dynamo's default limit of 8, after which it silently runs the remaining configs eagerly.
RECOMPILE_LIMIT = 64


def configure_dynamo(limit: int = RECOMPILE_LIMIT) -> None:
    """Raise Dynamo's per-function recompile limit so no sweep config falls back to eager."""
    import torch._dynamo

    cfg = torch._dynamo.config
    for name in ("recompile_limit", "cache_size_limit", "accumulated_recompile_limit"):
        if hasattr(cfg, name):
            setattr(cfg, name, max(getattr(cfg, name), limit))


def configure_cuda(matmul_precision: str) -> dict:
    """Set cuDNN autotuning and TF32 for a CUDA run; returns the flags to record.

    ``set_float32_matmul_precision`` covers matmuls only. cuDNN convolutions have their own
    TF32 switch, on by default, so "highest" must turn it off to get true fp32 convolutions.
    """
    torch.backends.cudnn.benchmark = True
    if matmul_precision == "highest":
        torch.backends.cudnn.allow_tf32 = False
    return cuda_flags()


def cuda_flags() -> dict:
    return {
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cuda_matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
    }


def dynamo_counters() -> dict:
    """Dynamo's own counters (graphs compiled, recompiles, fallbacks) for run.json."""
    from torch._dynamo.utils import counters

    return {group: dict(c) for group, c in counters.items() if c}


def peak_memory_bytes(device: str) -> int | None:
    if device.startswith("cuda") and torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated())
    return None  # not exposed for CPU; TorchTPU memory stats not yet wired in


def release_memory() -> None:
    """Free cached accelerator memory after a configuration fails (e.g. out of memory)."""
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
