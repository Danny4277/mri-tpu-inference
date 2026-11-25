"""Profile workload: compiled UNesT whole-brain segmentation on TPU (fp32, 1 window per batch).

Self-contained so a profiler can run it on a fresh job directory: it mirrors
``mri_tpu_bench.seg`` (whole network compiled with backend "tpu", window batches padded to a
fixed size and copied before the network, overlap 0.7, 96^3 windows) without importing the
package. The input is a synthetic volume the size of the pilot scan (256 x 156 x 256): the
window count (196) and so the work per volume do not depend on voxel values.

Runs 1 warm-up volume (compiles), then ``--volumes`` timed volumes (default 2).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

BUNDLE_NAME = "wholeBrainSeg_Large_UNEST_segmentation"
MODEL_SHA256 = "79a52ccd77bc35d05410f39788a1b063af3eb3b809b42241335c18aed27ec422"
UNEST_ARGS = dict(
    in_channels=1,
    out_channels=133,
    patch_size=4,
    depths=[2, 2, 8],
    embed_dim=[128, 256, 512],
    num_heads=[4, 8, 16],
)
SHAPE = (256, 156, 256)


class PaddedPredictor(nn.Module):
    def __init__(self, net: nn.Module, sw_batch_size: int):
        super().__init__()
        self.net = net
        self.sw_batch_size = sw_batch_size

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        n = windows.shape[0]
        if n < self.sw_batch_size:
            pad = windows.new_zeros((self.sw_batch_size - n, *windows.shape[1:]))
            windows = torch.cat([windows, pad])
        return self.net(windows.contiguous().clone())[:n].float()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-root", type=Path, default=Path.home() / ".cache" / "mri_bundles")
    ap.add_argument("--sw-batch-size", type=int, default=1)
    ap.add_argument("--volumes", type=int, default=2)
    args = ap.parse_args()

    import torch_tpu  # noqa: F401  registers the "tpu" device
    from monai.bundle import download
    from monai.inferers import sliding_window_inference

    bundle = args.bundle_root / BUNDLE_NAME
    weights = bundle / "models" / "model.pt"
    if not weights.exists():
        download(name=BUNDLE_NAME, bundle_dir=str(args.bundle_root))
    if hashlib.sha256(weights.read_bytes()).hexdigest() != MODEL_SHA256:
        raise RuntimeError(f"unexpected weights checksum in {weights}")
    sys.path.insert(0, str(bundle.resolve()))
    from scripts.networks.unest_base_patch_4 import UNesT

    net = UNesT(**UNEST_ARGS)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    net.load_state_dict(state.get("model", state), strict=True)

    device = torch.device("tpu")
    net = torch.compile(net.to(device).eval(), backend="tpu", dynamic=False)
    model = PaddedPredictor(net, args.sw_batch_size)
    gen = torch.Generator().manual_seed(0)
    image = torch.randn((1, 1, *SHAPE), generator=gen).to(device)

    @torch.inference_mode()
    def run_volume() -> float:
        t0 = time.perf_counter()
        logits = sliding_window_inference(
            image,
            roi_size=(96, 96, 96),
            sw_batch_size=args.sw_batch_size,
            predictor=model,
            overlap=0.7,
        )
        logits.argmax(dim=1)[0].to(torch.uint8).cpu().numpy()
        return time.perf_counter() - t0

    warm = run_volume()
    times = [run_volume() for _ in range(args.volumes)]
    print(json.dumps({"warmup_s": warm, "times_s": times, "sw_batch_size": args.sw_batch_size}))


if __name__ == "__main__":
    main()
