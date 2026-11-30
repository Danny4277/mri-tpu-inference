"""Architecture pilot: network-only time per 96^3 window, and its error against CPU fp32.

One network (``--model``, see ``mri_tpu_bench.arch.MODELS``), one precision, one process:

1. Builds the network on the CPU (fixed-seed random weights; UNesT keeps its trained weights)
   and takes ``--windows`` real windows from the pilot scan (MONAI's window positions).
2. CPU fp32 reference for those windows, counting FLOPs by kind (matmul / conv / other) on the
   first one. The reference runs before any precision flag is set.
3. ``torch.compile`` on ``--device`` at ``--precision`` and ``--dtype``; the first call (compile)
   is timed apart, then 2 warm-up calls per window and ``--repeats`` timed calls cycling over
   the windows, each ending with a 1-element copy to the host (the sync point).
4. Error of the device output against the reference: relative L2 of the logits, max absolute
   difference and voxels whose argmax label differs (labels from random weights are near ties,
   so the logit error is the main measure).

No stitching: the whole-volume time is about windows-per-volume x this (196 on the pilot) plus
the stitching measured in ``scripts/stitch_test.py``. ``--device cpu`` writes the FLOP counts
and the reference timing only. Writes ``result.json`` into ``--out``.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import traceback
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", choices=("tpu", "cuda", "cpu"), default="tpu")
    ap.add_argument("--precision", choices=("default", "high", "highest"), default="default")
    ap.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--windows", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rec = {k: getattr(args, k) for k in ("model", "device", "precision", "dtype", "windows")}
    rec.update(status="error", error=None)
    try:
        rec.update(run(args))
        rec["status"] = "ok"
    except Exception as e:  # recorded, then re-raised so the exit code shows it
        rec["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
        raise
    finally:
        (args.out / "result.json").write_text(json.dumps(rec, indent=1))
        print(json.dumps({k: v for k, v in rec.items() if k != "times_ms"}))


def run(args) -> dict:
    from mri_tpu_bench import arch, seg

    # Use the CPUs this process may run on (a Slurm job's allocation), not every core on the node.
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    torch.set_num_threads(min(32, cpus or 1))
    net = arch.build(args.model)
    image = seg.preprocess(seg.load_raw_scan())[0]  # (D, H, W)
    starts = arch.window_starts(image.shape, args.windows)
    r = arch.ROI
    wins = [
        torch.from_numpy(np.ascontiguousarray(image[z : z + r[0], y : y + r[1], x : x + r[2]]))[
            None, None
        ]
        for z, y, x in starts
    ]

    t0 = time.perf_counter()
    ref0, flops = arch.count_flops(net, wins[0])
    with torch.no_grad():
        refs = [ref0] + [net(w) for w in wins[1:]]
    rec = {
        "params": arch.num_params(net),
        "flops": flops,
        "window_starts": starts,
        "cpu_reference_s": time.perf_counter() - t0,
        "torch": torch.__version__,
    }
    if args.device == "cpu":
        return rec

    import torch._dynamo as dynamo

    dynamo.config.cache_size_limit = 64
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
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    dnet = torch.compile(net.to(dev, dtype), backend=backend, dynamic=False)
    dwins = [w.to(dev, dtype) for w in wins]

    @torch.inference_mode()
    def call(x: torch.Tensor) -> torch.Tensor:
        y = dnet(x)
        y[0, 0, 0, 0, :1].cpu()  # sync: returns once the whole output exists
        return y

    t0 = time.perf_counter()
    call(dwins[0])
    first = time.perf_counter() - t0
    for _ in range(2):
        for w in dwins:
            call(w)
    times = []
    for i in range(args.repeats):
        t0 = time.perf_counter()
        call(dwins[i % len(dwins)])
        times.append((time.perf_counter() - t0) * 1000)
    with torch.inference_mode():
        outs = torch.cat([dnet(w).float().cpu() for w in dwins])
    err = arch.compare_logits(outs, torch.cat(refs))
    return {
        **rec,
        "flags": flags,
        "first_call_s": first,
        "times_ms": times,
        "median_ms": statistics.median(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "error_vs_cpu_fp32": err,
    }


if __name__ == "__main__":
    main()
