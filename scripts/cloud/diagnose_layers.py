"""Per-layer timing and precision check for PyTorch on TorchTPU (eager mode).

A. Median time of each step (patch gather, pad, conv, LayerNorm, GELU, mean, dense,
   copy to host) in fp32 and bf16 at 250, 500, 1000 and 2000 patches.
B. Error of each conv layer and of the whole model against a float64 CPU reference
   with ``torch.set_float32_matmul_precision("highest")``, at 500 and 2000 patches,
   in eager mode and under ``torch.compile(backend="tpu")``.

Part A gathers with ``gather_patches`` from a volume in the compute dtype, the
extraction the pipeline used before ``PatchModel``; that is the setup in which bf16
gathers of 1000+ patches took ~0.55 ms per patch on torch_tpu 0.3.0.

Run on the TPU VM next to an unpacked ``git archive`` of this repo:
    python diagnose_layers.py --repo repo
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BATCHES_A = (250, 500, 1000, 2000)
BATCHES_B = (500, 2000)


def stages(model, x):
    """Return [(name, fn)] for each stage, each fn taking that stage's real input."""
    from mri_tpu_bench.torch_model import same_padding

    out = []
    h = x.unsqueeze(1)
    for i, (conv, norm) in enumerate(zip(model.convs, model.norms, strict=True)):
        pads: list[int] = []
        for size in reversed(h.shape[2:]):
            pads.extend(same_padding(size))
        hp = F.pad(h, pads)
        hc = conv(hp)
        hn = norm(hc.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
        out += [
            (f"pad{i}", lambda h=h, pads=pads: F.pad(h, pads)),
            (f"conv{i}", lambda hp=hp, conv=conv: conv(hp)),
            (f"ln{i}", lambda hc=hc, n=norm: n(hc.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)),
            (f"gelu{i}", lambda hn=hn: F.gelu(hn, approximate="tanh")),
        ]
        h = F.gelu(hn, approximate="tanh")
    pooled = h.mean(dim=(2, 3, 4))
    out += [
        ("mean", lambda h=h: h.mean(dim=(2, 3, 4))),
        ("dense", lambda pooled=pooled: model.dense(pooled)),
    ]
    return out


def median_ms(fn, reps: int = 5) -> float:
    """First call (compile) and two warm-ups untimed, then the median of ``reps`` calls."""
    for _ in range(3):
        fn()
        torch.accelerator.synchronize()
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        fn()
        torch.accelerator.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
    return float(np.median(times))


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.cpu().double() - b.double()).abs().max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from mri_tpu_bench import data
    from mri_tpu_bench.torch_model import build_model, gather_patches
    from mri_tpu_bench.weights import load_weights

    print("torch", torch.__version__, "| sync: torch.accelerator.synchronize", flush=True)
    vol_np = data.load_mri()
    coords_np = data.sample_coords(vol_np.shape, max(BATCHES_A), 32, 42).astype(np.int64)
    weights = load_weights(args.repo / "weights" / "brain_cnn_seed0.npz")
    dev = torch.device("tpu")

    print("\n=== A. per-stage median ms (eager)", flush=True)
    for name, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        model = build_model(weights, dev, dtype)
        vol = torch.from_numpy(vol_np).to(dev, dtype)
        for bs in BATCHES_A:
            c = torch.from_numpy(coords_np[:bs]).to(dev)
            with torch.inference_mode():
                row = {"gather": median_ms(lambda c=c, vol=vol: gather_patches(vol, c, 32))}
                x = gather_patches(vol, c, 32)
                row.update({stage: median_ms(fn) for stage, fn in stages(model, x)})
                row["to_host"] = median_ms(lambda x=x, m=model: m(x).float().cpu(), reps=3)
            cells = " ".join(f"{k}={v:8.2f}" for k, v in row.items())
            print(f"{name} bs{bs:>5} {cells}", flush=True)

    print("\n=== B. max abs error vs float64 CPU, matmul precision 'highest'", flush=True)
    torch.set_float32_matmul_precision("highest")
    print("get_float32_matmul_precision ->", torch.get_float32_matmul_precision(), flush=True)
    ref_model = build_model(weights, "cpu", torch.float64)
    vol64 = torch.from_numpy(vol_np).double()
    for bs in BATCHES_B:
        c = torch.from_numpy(coords_np[:bs])
        with torch.inference_mode():
            x64 = gather_patches(vol64, c, 32)
            ref = {k: fn() for k, fn in stages(ref_model, x64) if k.startswith(("conv", "dense"))}
            ref["model"] = ref_model(x64)
            model = build_model(weights, dev, torch.float32)
            x = x64.float().to(dev)
            got = {k: fn() for k, fn in stages(model, x) if k.startswith(("conv", "dense"))}
            got["model"] = model(x)
            compiled = torch.compile(build_model(weights, dev, torch.float32), backend="tpu")
            got_compiled = compiled(x)
        # Each layer's input comes from the TPU chain, so per-layer errors compound;
        # conv0 is the clean single-layer comparison.
        cells = " ".join(f"{k}={max_abs(got[k], ref[k]):.2e}" for k in got)
        compiled_err = max_abs(got_compiled, ref["model"])
        print(f"bs{bs:>5} eager {cells} | compiled model={compiled_err:.2e}", flush=True)


if __name__ == "__main__":
    main()
