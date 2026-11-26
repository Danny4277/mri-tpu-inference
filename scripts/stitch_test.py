"""Experiment 2: sliding-window stitching that avoids rewriting the whole output per window.

The 2026-11-25 profile showed MONAI's ``out[idx] += p`` runs eagerly on TPU as programs that
copy the full (1, 133, D, H, W) fp32 accumulator (5.4 GB) for every one of the 196 windows: 58%
of device time. The network is the same in every variant (compiled whole, 1 window per
batch, padded and copied as in ``mri_tpu_bench.seg``); only the stitching changes:

* ``monai``            MONAI ``sliding_window_inference`` as in the benchmark (the baseline)
* ``monai_buf1``       same, ``buffer_steps=1, buffer_dim=-1`` (MONAI's slab buffer)
* ``monai_buf4``       same, ``buffer_steps=4, buffer_dim=-1``
* ``compiled_static``  own window loop; the add is a torch.compile'd in-place slice add with the
                       offsets as Python ints (one small graph per offset, like eager)
* ``compiled_dynamic`` same, compiled with dynamic=True so the offsets are symbolic

The own-loop variants use MONAI's window positions (``dense_patch_slices``) and constant
blending, so they compute the same sum; the count map is built once on the host.
``--dtype bf16`` runs the network in bf16 (as ``seg --dtypes bf16``: windows cast to bf16, logits
back to fp32, so the stitching is fp32 either way). ``--scan`` picks the volume. ``--device cuda``
runs the same test on a GPU (Inductor instead of the "tpu" backend); ``--sw-batch-size`` sets the
windows per network call (MONAI variants only; the own-loop variants always use 1).
``--precision`` sets ``torch.set_float32_matmul_precision`` before compiling (TPU: default is one
bf16 pass, "high" 3, "highest" 6; CUDA: "highest" also turns cuDNN TF32 off, as ``seg`` does).
Writes ``timings.json`` and ``label.npy`` (uint8, D x H x W) into ``--out``.
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch

ROI = (96, 96, 96)
OVERLAP = 0.7


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--volumes", type=int, default=2)
    ap.add_argument("--scan", default=None, help="NIfTI path (default: the pilot scan)")
    ap.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--device", choices=("tpu", "cuda"), default="tpu")
    ap.add_argument("--sw-batch-size", type=int, default=1)
    ap.add_argument("--precision", choices=("default", "high", "highest"), default="default")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    record = {
        "variant": args.variant,
        "dtype": args.dtype,
        "scan": Path(args.scan).name if args.scan else "pilot",
        "device": args.device,
        "sw_batch_size": args.sw_batch_size,
        "precision": args.precision,
        "status": "error",
        "error": None,
    }
    try:
        record.update(run(args))
        record["status"] = "ok"
    except Exception as e:  # recorded, then re-raised so the exit code shows it
        record["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
        raise
    finally:
        (args.out / "timings.json").write_text(json.dumps(record, indent=1))
        print(json.dumps(record))


def run(args) -> dict:
    import torch._dynamo
    from monai.data.utils import dense_patch_slices
    from monai.inferers import sliding_window_inference
    from monai.inferers.utils import _get_scan_interval

    from mri_tpu_bench import seg

    torch._dynamo.config.cache_size_limit = 1024
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = 1024
    if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
        torch._dynamo.config.accumulated_recompile_limit = 4096

    if args.device == "tpu":
        import torch_tpu  # noqa: F401  registers the "tpu" device
    backend = {"tpu": "tpu", "cuda": "inductor"}[args.device]
    if args.precision != "default":
        torch.set_float32_matmul_precision(args.precision)
    flags = {"float32_matmul_precision": torch.get_float32_matmul_precision()}
    if args.device == "cuda":
        from mri_tpu_bench import torch_model

        flags.update(torch_model.configure_cuda(args.precision))
    dev = torch.device(args.device)
    image_np = seg.preprocess(seg.load_raw_scan(args.scan))  # (1, D, H, W)
    image = torch.from_numpy(image_np[None]).to(dev)  # (1, 1, D, H, W)
    spatial = tuple(image.shape[2:])
    if any(s < r for s, r in zip(spatial, ROI, strict=True)):
        raise RuntimeError("volume smaller than the window; this test does not pad")
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    net = seg.load_unest(seg.fetch_bundle()).to(dev, dtype).eval()
    net = torch.compile(net, backend=backend, dynamic=False)
    v = args.variant
    sw = args.sw_batch_size if v.startswith("monai") else 1
    model = seg.PaddedPredictor(net, sw, dtype)

    if v.startswith("monai"):
        kw = {}
        if v == "monai_buf1":
            kw = dict(buffer_steps=1, buffer_dim=-1)
        elif v == "monai_buf4":
            kw = dict(buffer_steps=4, buffer_dim=-1)
        elif v != "monai":
            raise ValueError(v)

        def volume() -> torch.Tensor:
            return sliding_window_inference(
                image, roi_size=ROI, sw_batch_size=sw, predictor=model, overlap=OVERLAP, **kw
            )

    elif v in ("compiled_static", "compiled_dynamic"):
        interval = _get_scan_interval(spatial, ROI, 3, (OVERLAP,) * 3)
        slices = dense_patch_slices(spatial, ROI, interval, return_slice=False)
        starts = [tuple(int(a[0]) for a in s) for s in slices]
        count = np.zeros(spatial, np.float32)
        for z, y, x in starts:
            count[z : z + ROI[0], y : y + ROI[1], x : x + ROI[2]] += 1
        count_t = torch.from_numpy(count[None, None]).to(dev)

        def add_window(out: torch.Tensor, p: torch.Tensor, z: int, y: int, x: int) -> None:
            out[:, :, z : z + ROI[0], y : y + ROI[1], x : x + ROI[2]] += p

        add = torch.compile(add_window, backend=backend, dynamic=(v == "compiled_dynamic"))

        def volume() -> torch.Tensor:
            out = None
            for z, y, x in starts:
                win = image[:, :, z : z + ROI[0], y : y + ROI[1], x : x + ROI[2]]
                p = model(win)
                if out is None:
                    out = torch.zeros((1, p.shape[1], *spatial), dtype=p.dtype, device=dev)
                add(out, p, z, y, x)
            return out / count_t

        record_windows = len(starts)
    else:
        raise ValueError(v)

    @torch.inference_mode()
    def timed() -> tuple[float, np.ndarray]:
        t0 = time.perf_counter()
        label = volume().argmax(dim=1)[0].to(torch.uint8).cpu().numpy()
        return time.perf_counter() - t0, label

    warm, _ = timed()
    times, label = [], None
    for _ in range(args.volumes):
        t, label = timed()
        times.append(t)
    np.save(args.out / "label.npy", label)
    rec = {
        "warmup_s": warm,
        "times_s": times,
        "median_s": float(np.median(times)),
        "shape": list(label.shape),
        "torch": torch.__version__,
        "flags": flags,
    }
    if v.startswith("compiled"):
        rec["windows"] = record_windows
    return rec


if __name__ == "__main__":
    main()
