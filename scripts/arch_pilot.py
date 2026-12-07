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

Optional (off by default, so the default run is unchanged):

* ``--batch N``: N windows per network call (default 1, the original behaviour). ``--windows``
  must be a multiple of N; the windows are grouped in order into batches, timing cycles over
  the batches, and ``median_ms`` is per call (``median_ms_per_window`` divides by N). The error
  is computed over every window, as before.
* ``--record-memory`` (CUDA): peak device memory of the first call and of the timed calls, and
  peak host RSS, read outside the timed region from counters the allocator always keeps.
* ``--profile-dir`` (CUDA): after the timed calls, ``--profile-calls`` extra calls under
  ``torch.profiler``; the record is marked ``profiled``. ``--nvtx`` adds NVTX ranges.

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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The command line, checked (also used by the CARC job tests to validate commands)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", choices=("tpu", "cuda", "cpu"), default="tpu")
    ap.add_argument("--precision", choices=("default", "high", "highest"), default="default")
    ap.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--windows", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=1, help="windows per network call")
    ap.add_argument("--record-memory", action="store_true", help="CUDA: peak memory")
    ap.add_argument("--profile-dir", type=Path, default=None, help="CUDA: torch.profiler output")
    ap.add_argument("--profile-calls", type=int, default=5)
    ap.add_argument("--nvtx", action="store_true", help="NVTX ranges for Nsight Systems")
    args = ap.parse_args(argv)
    if args.batch < 1 or args.windows % args.batch:
        ap.error("--windows must be a positive multiple of --batch")
    if (args.record_memory or args.profile_dir or args.nvtx) and args.device != "cuda":
        ap.error("--record-memory, --profile-dir and --nvtx are CUDA-only")
    return args


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rec = {k: getattr(args, k) for k in ("model", "device", "precision", "dtype", "windows")}
    if args.batch != 1:
        rec["batch"] = args.batch
    if args.record_memory or args.profile_dir or args.nvtx:
        rec["instrumentation"] = {
            "record_memory": args.record_memory,
            "profiled": args.profile_dir is not None,
            "nvtx": args.nvtx,
        }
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
    dwins = batch_windows([w.to(dev, dtype) for w in wins], args.batch)

    @torch.inference_mode()
    def call(x: torch.Tensor) -> torch.Tensor:
        y = dnet(x)
        y[0, 0, 0, 0, :1].cpu()  # sync: returns once the whole output exists
        return y

    if args.nvtx:
        call = _nvtx(call)
    t0 = time.perf_counter()
    call(dwins[0])
    first = time.perf_counter() - t0
    mem = {}
    if args.record_memory:
        torch.cuda.synchronize()
        mem["first_call_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        mem["first_call_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    for _ in range(2):
        for w in dwins:
            call(w)
    if args.record_memory:
        torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(args.repeats):
        t0 = time.perf_counter()
        call(dwins[i % len(dwins)])
        times.append((time.perf_counter() - t0) * 1000)
    if args.record_memory:
        torch.cuda.synchronize()
        mem["timed_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        mem["timed_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        mem["device_total_bytes"] = torch.cuda.get_device_properties(0).total_memory
        mem["host_peak_rss_bytes"] = _peak_rss_bytes()
    if args.profile_dir is not None:
        _profile(call, dwins, args.profile_calls, args.profile_dir)
    with torch.inference_mode():
        outs = torch.cat([dnet(w).float().cpu() for w in dwins])
    err = arch.compare_logits(outs, torch.cat(refs))
    extra = {}
    if args.batch != 1:
        extra["median_ms_per_window"] = statistics.median(times) / args.batch
    if mem:
        extra["memory"] = mem
    return {
        **rec,
        "flags": flags,
        "first_call_s": first,
        "times_ms": times,
        "median_ms": statistics.median(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "error_vs_cpu_fp32": err,
        **extra,
    }


def batch_windows(wins: list, batch: int) -> list:
    """Group (1, C, D, H, W) windows in order into (batch, C, D, H, W); batch 1 returns ``wins``."""
    if batch == 1:
        return wins
    if len(wins) % batch:
        raise ValueError(f"{len(wins)} windows do not split into batches of {batch}")
    return [torch.cat(wins[i : i + batch]) for i in range(0, len(wins), batch)]


def _nvtx(fn):
    def wrapped(*a, **k):
        torch.cuda.nvtx.range_push("network")
        try:
            return fn(*a, **k)
        finally:
            torch.cuda.nvtx.range_pop()

    return wrapped


def _peak_rss_bytes() -> int:
    import resource
    import sys

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)  # Linux reports KiB


def _profile(call, batches: list, calls: int, out: Path) -> None:
    from torch.profiler import ProfilerActivity, profile, record_function

    out.mkdir(parents=True, exist_ok=True)
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
    ) as prof:
        for i in range(calls):
            with record_function("network"):
                call(batches[i % len(batches)])
    prof.export_chrome_trace(str(out / "trace.json"))
    table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=60)
    (out / "kernels.txt").write_text(table)


if __name__ == "__main__":
    main()
