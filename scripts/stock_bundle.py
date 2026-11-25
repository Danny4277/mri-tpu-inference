"""Experiment 2, stock version: the MONAI bundle's own inference config, run on a TPU with the
fewest changes a user would make (the DevLab claim that vanilla PyTorch runs reasonably).

Changes to the bundle, and nothing else:
  * ``import torch_tpu`` (registers the "tpu" device);
  * the config's ``device`` set to ``torch.device("tpu")``;
  * the checkpoint loaded with ``map_location="cpu"`` (the bundle's weights were saved from a
    GPU; any machine without CUDA needs this);
  * with ``--compile``: the evaluator's network wrapped in ``torch.compile(backend="tpu")``.
The bundle's own preprocessing, SlidingWindowInferer (96^3, 4 windows per batch, overlap 0.7),
postprocessing (softmax, Invertd, argmax) and SaveImaged run as shipped. Per-scan times are
end to end, including postprocessing and writing the NIfTI file, unlike `mri-bench seg`, which
times the sliding-window inference only.

Usage: python stock_bundle.py --bundle <bundle dir> --scan <nii> --copies 4 --out <dir> [--compile]
The scan is linked ``copies`` times so the evaluator runs it repeatedly: the first pass includes
any compile, the rest are timed. Writes timings.json and the label maps under <out>.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--scan", type=Path, required=True)
    p.add_argument("--copies", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--device", default="tpu", help="tpu (default), cuda or cpu")
    args = p.parse_args(argv)

    import torch

    if args.device == "tpu":
        import torch_tpu  # noqa: F401  the one import TorchTPU needs
    from ignite.engine import Events
    from monai.bundle import ConfigParser

    bundle = args.bundle.resolve()
    sys.path.insert(0, str(bundle))  # the config's network_def is scripts.networks.unest...
    data = args.out / "dataset"
    data.mkdir(parents=True, exist_ok=True)
    stem = args.scan.name.split(".")[0]
    suffix = ".nii.gz" if args.scan.name.endswith(".gz") else ".nii"
    for i in range(args.copies):
        link = data / f"{stem}_copy{i}{suffix}"
        if not link.exists():
            os.symlink(args.scan.resolve(), link)

    parser = ConfigParser()
    parser.read_config(bundle / "configs" / "inference.json")
    parser["bundle_root"] = str(bundle)
    parser["dataset_dir"] = str(data)
    parser["output_dir"] = str(args.out / "eval")
    parser["device"] = f"$torch.device('{args.device}')"
    # The glob matches *.nii.gz only; an uncompressed scan needs the pattern widened.
    parser["datalist"] = "$list(sorted(glob.glob(@dataset_dir + '/*.nii*')))"
    parser["handlers#0#map_location"] = "cpu"
    evaluator = parser.get_parsed_content("evaluator")
    if args.compile:
        backend = "tpu" if args.device == "tpu" else "inductor"
        evaluator.network = torch.compile(evaluator.network, backend=backend)

    times, mark = [], {}

    @evaluator.on(Events.ITERATION_STARTED)
    def _start(engine):
        mark["t"] = time.perf_counter()

    @evaluator.on(Events.ITERATION_COMPLETED)
    def _stop(engine):  # SaveImaged has written the label map, so the device work is done
        times.append(time.perf_counter() - mark["t"])
        print(f"scan {len(times)}: {times[-1]:.2f} s", flush=True)

    t0 = time.perf_counter()
    status, error = "ok", None
    try:
        evaluator.run()
    except Exception as exc:  # record the failure (e.g. a compiler error) and re-raise
        status, error = "failed", f"{type(exc).__name__}: {exc}"[:2000]
        raise
    finally:
        steady = sorted(times[1:])
        out = {
            "mode": "compile" if args.compile else "eager",
            "device": args.device,
            "status": status,
            "error": error,
            "scan": args.scan.name,
            "copies": args.copies,
            "first_s": times[0] if times else None,
            "steady_median_s": steady[len(steady) // 2] if steady else None,
            "times_s": times,
            "total_s": time.perf_counter() - t0,
            "torch": torch.__version__,
            "sw_batch_size": parser["inferer"]["sw_batch_size"],
        }
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "timings.json").write_text(json.dumps(out, indent=2))
        print(json.dumps({k: v for k, v in out.items() if k != "times_s"}), flush=True)


if __name__ == "__main__":
    main()
