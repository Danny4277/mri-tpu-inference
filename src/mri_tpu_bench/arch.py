"""Architecture pilot: 3D segmentation networks built to one interface (1 -> 133 channels, 96^3).

Used by ``scripts/arch_pilot.py``. Every network except UNesT gets random weights from a fixed
seed: timing does not depend on the weight values, and the numerics are measured against a CPU
fp32 run of the same weights, not against anatomy. UNesT keeps its trained bundle weights.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from . import seg

ROI = seg.ROI
OUT_CHANNELS = seg.NUM_CLASSES

# name -> (builder kwargs); SwinUNETR at three widths is the in-model width knob.
MODELS = {
    "segresnet": {},
    "swinunetr12": {"feature_size": 12},
    "swinunetr24": {"feature_size": 24},
    "swinunetr48": {"feature_size": 48},
    "unetr": {},
    "unest": {},
}

MATMUL_OPS = ("mm", "bmm", "addmm", "baddbmm", "_scaled_dot_product")
CONV_OPS = ("convolution",)


def build(name: str, seed: int = 0) -> nn.Module:
    """The network ``name`` on the CPU in eval mode (fp32)."""
    from monai.networks import nets

    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    if name == "unest":
        return seg.load_unest(seg.fetch_bundle())
    torch.manual_seed(seed)
    if name == "segresnet":  # the MONAI brats_mri_segmentation bundle's layout
        net = nets.SegResNet(
            spatial_dims=3,
            init_filters=16,
            in_channels=1,
            out_channels=OUT_CHANNELS,
            blocks_down=(1, 2, 2, 4),
            blocks_up=(1, 1, 1),
        )
    elif name.startswith("swinunetr"):
        net = nets.SwinUNETR(in_channels=1, out_channels=OUT_CHANNELS, **MODELS[name])
    else:  # unetr, ViT-B/16 encoder as in the MONAI tutorials
        net = nets.UNETR(in_channels=1, out_channels=OUT_CHANNELS, img_size=ROI)
    return net.eval()


def num_params(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


def flop_split(counts: dict) -> dict:
    """GFLOPs by kind from ``FlopCounterMode.get_flop_counts()['Global']`` (op -> flops)."""
    out = {"matmul": 0.0, "conv": 0.0, "other": 0.0}
    for op, flops in counts.items():
        name = str(getattr(op, "__name__", op))
        kind = (
            "matmul"
            if any(m in name for m in MATMUL_OPS)
            else "conv"
            if any(c in name for c in CONV_OPS)
            else "other"
        )
        out[kind] += flops / 1e9
    total = sum(out.values())
    return {
        **{f"{k}_gflops": round(v, 3) for k, v in out.items()},
        "total_gflops": round(total, 3),
        "matmul_share": round(out["matmul"] / total, 4) if total else 0.0,
    }


def count_flops(net: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """One forward pass under ``FlopCounterMode``; returns the output and ``flop_split``."""
    from torch.utils.flop_counter import FlopCounterMode

    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        y = net(x)
    return y, flop_split(fc.get_flop_counts()["Global"])


def window_starts(shape: tuple[int, ...], k: int) -> list[tuple[int, int, int]]:
    """``k`` of the sliding-window positions MONAI would use, spread over the volume."""
    from monai.data.utils import dense_patch_slices
    from monai.inferers.utils import _get_scan_interval

    interval = _get_scan_interval(shape, ROI, 3, (seg.OVERLAP,) * 3)
    slices = dense_patch_slices(shape, ROI, interval, return_slice=False)
    starts = [tuple(int(a[0]) for a in s) for s in slices]
    picks = np.linspace(len(starts) // 4, 3 * len(starts) // 4, k).round().astype(int)
    return [starts[i] for i in picks]


def compare_logits(pred: torch.Tensor, ref: torch.Tensor) -> dict:
    """Error of ``pred`` against ``ref`` (both (N, C, D, H, W)), computed in float64."""
    p = pred.double()
    r = ref.double()
    d = p - r
    labels_differ = (p.argmax(1) != r.argmax(1)).sum().item()
    return {
        "rel_l2": (torch.linalg.vector_norm(d) / torch.linalg.vector_norm(r)).item(),
        "max_abs": d.abs().max().item(),
        "voxels_label_differs": int(labels_differ),
        "pct_label_differs": 100 * labels_differ / r[:, 0].numel(),
    }
