"""Command-line entry point: ``mri-bench <command>`` or ``python -m mri_tpu_bench <command>``.

Commands
    export-weights  Create the shared weights file from the Flax initialisation (needs JAX).
    reference       Compute float64 CPU reference outputs (needs PyTorch).
    bench           Benchmark one framework on one device across batch sizes and dtypes.
    compare         Compare saved outputs against a reference and write a CSV.

Run each ``bench`` in its own process so only one framework holds the accelerator.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import data, environment
from .numerics import compare_outputs
from .timing import Candidate, is_out_of_memory, run_interleaved
from .weights import load_weights, save_weights

DEFAULT_WEIGHTS = Path("weights/brain_cnn_seed0.npz")
DTYPES = ("fp32", "bf16")


def _load_inputs(args):
    volume = data.load_mri(args.scan)
    coords = data.sample_coords(volume.shape, args.num_patches, args.patch_size, args.seed)
    return volume, coords


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--scan", default=None, help="NIfTI path (default: nipraxis sample scan)")
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--num-patches", type=int, default=data.NUM_PATCHES)
    p.add_argument("--patch-size", type=int, default=data.PATCH_SIZE)
    p.add_argument("--seed", type=int, default=data.SEED)


# ---------------------------------------------------------------- export-weights
def cmd_export_weights(args) -> None:
    from .jax_model import init_flat_weights

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_weights(args.out, init_flat_weights(seed=args.init_seed))
    print(f"wrote {args.out}")


# --------------------------------------------------------------------- reference
def cmd_reference(args) -> None:
    import torch

    from .torch_model import build_model, gather_patches

    volume, coords = _load_inputs(args)
    model = build_model(load_weights(args.weights), dtype=torch.float64)
    vol = torch.from_numpy(volume).double()
    c = torch.from_numpy(coords.astype(np.int64))
    outs = []
    with torch.inference_mode():
        for s in range(0, len(c), 500):
            outs.append(model(gather_patches(vol, c[s : s + 500], args.patch_size)))
    out = torch.cat(outs).numpy()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, out)
    print(f"wrote {args.out} {out.shape} float64")


# ------------------------------------------------------------------------- bench
def _jax_candidates(args, volume, coords, weights):
    import jax
    import jax.numpy as jnp

    from . import jax_model

    backend = {"cuda": "gpu"}.get(args.device, args.device)
    if jax.default_backend() != backend:
        sys.exit(f"requested {args.device} but JAX backend is {jax.default_backend()}")
    if args.matmul_precision != "default":
        jax.config.update("jax_default_matmul_precision", args.matmul_precision)

    dev_coords = jnp.asarray(coords)
    cands = []
    for bs, dt in itertools.product(args.batch_sizes, args.dtypes):
        fn = jax_model.make_pipeline(
            volume,
            weights,
            args.patch_size,
            batch_size=None if bs >= len(coords) else bs,
            dtype={"fp32": jnp.float32, "bf16": jnp.bfloat16}[dt],
        )
        # np.asarray copies to host: same end point as the PyTorch runs.
        cands.append(Candidate(f"bs{bs}-{dt}", lambda fn=fn: np.asarray(fn(dev_coords))))
    return cands, jax_model.peak_memory_bytes, str(jax.devices()[0].device_kind), None, None


def _torch_candidates(args, volume, coords, weights):
    if args.mode == "defer_fuse":
        # Must be set before torch is imported (TorchTPU optimized eager mode).
        os.environ["TORCH_TPU_DEFER_AND_FUSE"] = "1"
    import torch

    from . import torch_model

    if args.matmul_precision != "default":
        torch.set_float32_matmul_precision(args.matmul_precision)
    backend = None
    if args.mode == "compile":
        backend = "tpu" if args.device == "tpu" else "inductor"
        torch_model.configure_dynamo()
    if args.device == "cuda":
        # cuDNN autotuning on; "highest" also turns off TF32 for convolutions.
        torch_model.configure_cuda(args.matmul_precision)
    dynamic = {"auto": None, "false": False, "true": True}[args.compile_dynamic]

    cands = []
    for bs, dt in itertools.product(args.batch_sizes, args.dtypes):
        pipe = torch_model.TorchPipeline(
            volume,
            coords,
            weights,
            device=args.device,
            dtype={"fp32": torch.float32, "bf16": torch.bfloat16}[dt],
            batch_size=min(bs, len(coords)),
            compile_backend=backend,
            patch_size=args.patch_size,
            compile_dynamic=dynamic,
        )
        cands.append(Candidate(f"bs{bs}-{dt}", pipe))
    kind = torch.cuda.get_device_name() if args.device == "cuda" else args.device
    peak = lambda: torch_model.peak_memory_bytes(args.device)  # noqa: E731
    return cands, peak, kind, torch_model.release_memory, torch_model.dynamo_counters


def cmd_bench(args) -> None:
    volume, coords = _load_inputs(args)
    weights = load_weights(args.weights)
    build = _jax_candidates if args.framework == "jax" else _torch_candidates
    cands, peak_mem, device_kind, release, counters = build(args, volume, coords, weights)

    run_interleaved(
        cands, repeats=args.repeats, warmup=args.warmup, seed=args.seed, after_failure=release
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    mode = args.mode
    if args.framework == "torch" and mode == "compile" and args.compile_dynamic != "false":
        mode = f"compile_dynamic-{args.compile_dynamic}"
    run_dir = args.out / f"{args.framework}-{args.device}-{mode}-{stamp}"
    (run_dir / "outputs").mkdir(parents=True, exist_ok=True)
    env = environment.collect({"device_kind": device_kind})
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config.pop("func", None)

    with open(run_dir / "summary.jsonl", "w") as f:
        for c in cands:
            base = {
                "framework": args.framework,
                "device": args.device,
                "mode": args.mode,
                "matmul_precision": args.matmul_precision,
            }
            if args.framework == "torch":
                base["compile_dynamic"] = args.compile_dynamic if args.mode == "compile" else None
                if args.device == "cuda":
                    from .torch_model import cuda_flags

                    base.update(cuda_flags())
            if c.error is None:
                try:
                    np.save(run_dir / "outputs" / f"{c.name}.npy", c.run())
                except Exception as exc:
                    if not is_out_of_memory(exc):
                        raise
                    c.error, c.failed_stage = f"{type(exc).__name__}: {exc}", "save_output"
                    if release is not None:
                        release()
            if c.error is not None:
                row = {
                    **base,
                    "name": c.name,
                    "status": "failed",
                    "error": c.error,
                    "failed_stage": c.failed_stage,
                    "first_call_s": c.first_call_s,
                }
                f.write(json.dumps(row) + "\n")
                print(f"{c.name:>14}  FAILED at {c.failed_stage}: {c.error[:120]}")
                continue
            row = {**base, "status": "ok", **c.summary(num_items=len(coords))}
            f.write(json.dumps(row) + "\n")
            print(
                f"{c.name:>14}  median {row['median_ms']:9.2f} ms  "
                f"first call {row['first_call_s']:.2f} s  "
                f"{row['throughput_per_s']:,.0f} patches/s"
            )
    meta = {"config": config, "environment": env, "peak_memory_bytes_session": peak_mem()}
    if counters is not None:
        meta["dynamo_counters"] = counters()
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2))
    print(f"results in {run_dir}")


# ----------------------------------------------------------------------- compare
def cmd_compare(args) -> None:
    reference = np.load(args.reference)
    rows = []
    for path in sorted(args.results.rglob("outputs/*.npy")):
        run = path.parent.parent.name
        rows.append({"run": run, "config": path.stem, **compare_outputs(np.load(path), reference)})
    if not rows:
        sys.exit(f"no outputs found under {args.results}")
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(
            f"{r['run']:<45} {r['config']:>12}  max {r['max_abs_diff']:.2e}  "
            f"within tol {r['pct_within_tol']:.2f}%"
        )
    print(f"wrote {args.out}")


# -------------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mri-bench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("export-weights", help="create the shared weights file (JAX)")
    p.add_argument("--out", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--init-seed", type=int, default=0)
    p.set_defaults(func=cmd_export_weights)

    p = sub.add_parser("reference", help="float64 CPU reference outputs (PyTorch)")
    _add_common(p)
    p.add_argument("--out", type=Path, default=Path("results/reference_fp64.npy"))
    p.set_defaults(func=cmd_reference)

    p = sub.add_parser("bench", help="benchmark one framework on one device")
    _add_common(p)
    p.add_argument("--framework", choices=("jax", "torch"), required=True)
    p.add_argument("--device", choices=("tpu", "cuda", "cpu"), required=True)
    p.add_argument(
        "--mode",
        choices=("compile", "eager", "defer_fuse"),
        default="compile",
        help="torch only: eager, TorchTPU DeferAndFuse eager, or torch.compile",
    )
    p.add_argument(
        "--compile-dynamic",
        choices=("auto", "false", "true"),
        default="false",
        help="torch compile only: torch.compile(dynamic=...). Default false (static shapes); "
        "auto lets Dynamo make shapes dynamic, which on TorchTPU 0.3.0 was 1.7-380x slower",
    )
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[10_000])
    p.add_argument("--dtypes", choices=DTYPES, nargs="+", default=["fp32"])
    p.add_argument("--matmul-precision", choices=("default", "high", "highest"), default="default")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("compare", help="compare saved outputs with a reference")
    p.add_argument("--reference", type=Path, default=Path("results/reference_fp64.npy"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("results/numerics.csv"))
    p.set_defaults(func=cmd_compare)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "bench" and args.framework == "jax" and args.mode != "compile":
        sys.exit("--mode applies to torch only; JAX always uses jax.jit")
    args.func(args)


if __name__ == "__main__":
    main()
