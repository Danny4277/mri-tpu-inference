# ruff: noqa: E501  (long labels and descriptive strings)
"""Build the compact evidence folder for the final A100-PCIe job (2026-12-08).

    python scripts/carc/ingest_final_20261208.py --extracted <dir> --archive-sums <file> \
        --fp64-refs <dir> [--out results/carc-a100-final-20261208-e14acb6]

Runs offline on files already retrieved and checksum-verified; it measures nothing. Inputs:

* ``--extracted``: the job's archives extracted in order (``results/`` and ``logs/``); every file is
  checked against ``results/FINAL/SHA256SUMS`` first, and the script stops on any mismatch;
* ``--archive-sums``: the SHA256SUMS of the 69 transferred archives (copied as evidence);
* ``--fp64-refs``: the float64 CPU references ``reference_w{1,2,4,8}_fp64.npy`` built from the
  shared weights (hashes checked against the December 7 TPU run's ``inputs.json``);
* the CPU fp32 label maps and TPU label maps of earlier committed runs, read from ``results/``
  (git-ignored arrays that exist on the machine that ran those experiments).

Writes small, sanitized files only: no arrays, scans, profiler traces, host names, user names,
cluster paths or account names. Deterministic: sorted inputs, no timestamps.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mri_tpu_bench.numerics import compare_outputs  # noqa: E402
from mri_tpu_bench.seg import compare_labels  # noqa: E402

RES = ROOT / "results"
DEFAULT_OUT = RES / "carc-a100-final-20261208-e14acb6"
SCANS = ("pilot", "sub-01", "sub-02", "sub-03", "sub-04", "sub-05")
PRECISIONS = ("default", "high", "highest")
TPU_CNN = RES / "cloud-v6e-20261207-width-validation-f3c3994"

# CPU fp32 label references used by every earlier whole-brain agreement figure.
CPU_REF = {"pilot": RES / "exp2-unest-20261117/seg-cpu-eager-20261116T235626Z/outputs/fp32.npy"}
CPU_REF_PILOT_SW1 = "exp2-scans-20261123-1f991e0/cpu_reference/pilot-sw1"

PRIVATE = re.compile(r"/home1/[^\s\"']*|/apps/[^\s\"']*|/tmp/SLURM_[^\s\"']*")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scrub(obj):
    """Drop cluster paths from any string inside a JSON-like object."""
    if isinstance(obj, dict):
        return {k: scrub(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub(v) for v in obj]
    if isinstance(obj, str):
        return PRIVATE.sub("<cluster path>", obj)
    return obj


def write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")


def write_csv(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def g(x, sig=10):
    return float(f"{x:.{sig}g}") if isinstance(x, float) else x


def verify_final_sums(x: Path) -> int:
    n = 0
    for line in (x / "results/FINAL/SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        p = x / name.lstrip("./")
        if sha256(p) != digest:
            raise SystemExit(f"checksum mismatch: {name}")
        n += 1
    return n


def cpu_refs() -> dict[str, Path]:
    refs = dict(CPU_REF)
    for s in SCANS[1:]:
        (p,) = (RES / "exp2-scans-20261123-1f991e0/cpu_reference" / s).glob(
            "seg-cpu-eager-sw1-*/outputs/fp32.npy"
        )
        refs[s] = p
    return refs


def tpu_wholebrain_dir(scan: str, precision: str) -> Path:
    if precision == "default" and scan != "pilot":
        return RES / "exp2-stitch-scans-20261125-899564e" / scan / "monai_buf1-fp32"
    return RES / "exp2-stitch-precision-20261126-459e320" / scan / f"fix-{precision}"


def labels(p: Path) -> np.ndarray:
    return np.load(p).squeeze()


def environment(x: Path, out: Path) -> None:
    meta = json.loads((x / "results/S0/S0-meta/meta.json").read_text())
    verify = json.loads((x / "results/S0/S0-verify/verify.json").read_text())
    commit = next(c["detail"] for c in verify["checks"] if "commit" in c["check"])
    gpu = (x / "results/S0/S0-meta/gpu.txt").read_text().splitlines()[1].split(", ")
    smi = (x / "results/S0/S0-meta/nvidia-smi-q.txt").read_text()
    cuda = re.search(r"CUDA Version\s*:\s*(\S+)", smi).group(1)
    env = meta["env"]
    write_json(
        out / "environment.json",
        {
            "gpu": gpu[0],
            "gpu_memory_mib": int(gpu[2].split()[0]),
            "driver": gpu[1],
            "cuda_driver_api": cuda,
            "gpus": int(env["SLURM_GPUS_ON_NODE"]),
            "cpus": int(env["SLURM_CPUS_ON_NODE"]),
            "host_memory_reserved_mb": int(env["SLURM_MEM_PER_NODE"]),
            "python": meta["python"].split()[0],
            "platform": "Linux x86_64 (Rocky 8 kernel, glibc 2.28)",
            "packages": meta["versions"],
            "torch_build": "2.13.0+cu130",
            "thread_env": {k: env[k] for k in sorted(env) if k.endswith("_NUM_THREADS")},
            "torchinductor_caches": {
                "TORCHINDUCTOR_FX_GRAPH_CACHE": env.get("TORCHINDUCTOR_FX_GRAPH_CACHE"),
                "TORCHINDUCTOR_AUTOGRAD_CACHE": env.get("TORCHINDUCTOR_AUTOGRAD_CACHE"),
                "cache_dir": "fresh per step",
            },
            "execution_commit": commit,
        },
    )
    freeze = (x / "results/S0/S0-meta/pip-freeze.txt").read_text().splitlines()
    freeze = [
        "-e <repository snapshot at the execution commit>" if ln.startswith("-e ") else ln
        for ln in freeze
    ]
    (out / "pip-freeze.txt").write_text("\n".join(freeze) + "\n")
    rows = []
    for c in verify["checks"]:
        d = c["detail"]
        rows.append(
            {
                "check": c["check"],
                "ok": c["ok"],
                "expected": d.get("expected", "") if isinstance(d, dict) else "",
                "got": scrub(d.get("got", "")) if isinstance(d, dict) else scrub(str(d)),
            }
        )
    write_csv(out / "verification.csv", rows)
    rows = []
    for side in ("gpu", "cpu"):
        wc = json.loads(
            (x / f"results/S0/S0-weights-compare-{side}/weights_compare.json").read_text()
        )
        for f in wc["files"]:
            rows.append(
                {
                    "export_backend": "A100 GPU (JAX)" if side == "gpu" else "cluster CPU (JAX)",
                    "file": f["file"],
                    "export_sha256": f["a_sha256"],
                    "shared_sha256": f["b_sha256"],
                    "same_keys": f["same_keys"],
                    "bit_identical": f["bit_identical"],
                    "max_abs_diff": f["max_abs_diff"],
                }
            )
    write_csv(out / "weights_export_compare.csv", rows)
    (out / "step_log.tsv").write_text((x / "step_log.tsv").read_text())


def wholebrain(x: Path, out: Path) -> None:
    refs = {s: labels(p) for s, p in cpu_refs().items()}
    (ref_sw1_path,) = (RES / CPU_REF_PILOT_SW1).glob("*/outputs/fp32.npy")
    ref_sw1 = labels(ref_sw1_path)
    rows = []
    steps = sorted((x / "results/S1").iterdir()) + sorted(
        d for d in (x / "results/S4").iterdir() if d.name.startswith("S4-wb-")
    )
    for d in steps:
        t = json.loads((d / "timings.json").read_text())
        write_json(out / "wholebrain" / f"{d.name}.json", scrub(t))
        lab = labels(d / "label.npy")
        scan = "pilot" if t["scan"] == "pilot" else t["scan"].split("_")[0]
        a = compare_labels(lab, refs[scan])
        row = {
            "step": d.name,
            "scan": scan,
            "precision": t["precision"],
            "sw_batch_size": t["sw_batch_size"],
            "variant": t["variant"],
            "status": t["status"],
            "median_s": t["median_s"],
            "times_s": " ".join(repr(v) for v in t["times_s"]),
            "first_call_s": t["warmup_s"],
            "voxels_vs_cpu": a["voxels_differing"],
            "pct_vs_cpu": g(a["pct_voxels_differing"]),
            "dice_min": g(a["dice_min"]),
            "dice_mean": g(a["dice_mean"]),
            "label_sha256": sha256(d / "label.npy"),
        }
        if scan == "pilot":
            row["voxels_vs_cpu_pilot_sw1_reference"] = compare_labels(lab, ref_sw1)[
                "voxels_differing"
            ]
        if t["sw_batch_size"] == 1:
            tl = labels(tpu_wholebrain_dir(scan, t["precision"]) / "label.npy")
            row["voxels_vs_tpu_same_scan_precision"] = int((lab != tl).sum())
        for k, v in t["memory"].items():
            row[k] = v
        rows.append(row)
    write_csv(out / "wholebrain_agreement.csv", rows)
    write_json(
        out / "wholebrain_references.json",
        {
            "cpu_fp32_label_references": {
                s: {"path": str(p.relative_to(ROOT)), "sha256": sha256(p)}
                for s, p in cpu_refs().items()
            },
            "pilot_sensitivity_reference": {
                "path": str(ref_sw1_path.relative_to(ROOT)),
                "sha256": sha256(ref_sw1_path),
            },
            "tpu_label_maps": {
                f"{s}/{p}": str(tpu_wholebrain_dir(s, p).relative_to(ROOT))
                for s in SCANS
                for p in PRECISIONS
            },
        },
    )


def cnn(x: Path, fp64: Path, out: Path) -> None:
    pinned = json.loads((TPU_CNN / "inputs.json").read_text())["fp64_cpu_references"]
    refs = {}
    for w in (1, 2, 4, 8):
        p = fp64 / f"reference_w{w}_fp64.npy"
        if sha256(p) != pinned[p.name]:
            raise SystemExit(f"fp64 reference hash mismatch: {p.name}")
        refs[w] = np.load(p)
    rows, matrix = [], []
    for rj in sorted(
        list(x.glob("results/S2/*/*/run.json"))
        + list(x.glob("results/S3/*/*/run.json"))
        + list(x.glob("results/S6/*/*/run.json"))
    ):
        run, step = rj.parent, rj.parent.parent.name
        rec = scrub(json.loads(rj.read_text()))
        write_json(out / "cnn" / step / "run.json", rec)
        (out / "cnn" / step / "summary.jsonl").write_text((run / "summary.jsonl").read_text())
        cfg = rec["config"]
        wfile = Path(cfg["weights"]).name
        width = (
            1
            if wfile == "brain_cnn_seed0.npz"
            else int(wfile.removeprefix("width").removesuffix(".npz"))
        )
        for line in (run / "summary.jsonl").read_text().splitlines():
            s = json.loads(line)
            batch = int(s["name"].split("-")[0][2:])
            r = {
                "step": step,
                "framework": cfg["framework"],
                "width": width,
                "weights": cfg["weights"],
                "filters": " ".join(map(str, s["filters"])),
                "precision": cfg["matmul_precision"],
                "batch": batch,
                "status": s["status"],
                "error": (s.get("error") or "").split(". GPU 0")[0],
                "median_ms": s.get("median_ms", ""),
                "ci95_low_ms": s["ci95_ms"][0] if "ci95_ms" in s else "",
                "ci95_high_ms": s["ci95_ms"][1] if "ci95_ms" in s else "",
                "min_ms": s.get("min_ms", ""),
                "max_ms": s.get("max_ms", ""),
                "first_call_s": s.get("first_call_s", ""),
                "session_peak_memory_bytes": rec.get("peak_memory_bytes_session", ""),
            }
            o = run / "outputs" / f"{s['name']}.npy"
            if s["status"] == "ok":
                c = compare_outputs(np.load(o), refs[width])
                r.update(
                    max_abs_diff=c["max_abs_diff"],
                    rel_l2=c["rel_l2"],
                    patches_over_1e3=c["patches_over_threshold"],
                    output_sha256=sha256(o),
                )
            rows.append(r)
            matrix.append(
                {
                    "stage": step[:2],
                    "step": step,
                    "configuration": f"{cfg['framework']} w{width} {cfg['matmul_precision']} batch {batch}",
                    "status": s["status"],
                    "detail": r["error"],
                }
            )
    write_csv(out / "cnn_numerics.csv", rows)
    identity = []
    for w in (2, 4):
        for b in (250, 1000, 2000, 10000):
            (a,) = x.glob(f"results/S3/S3-jax-w{w}-default/*/outputs/bs{b}-fp32.npy")
            (h,) = x.glob(f"results/S3/S3-jax-w{w}-high/*/outputs/bs{b}-fp32.npy")
            A, H = np.load(a), np.load(h)
            identity.append(
                {
                    "width": w,
                    "batch": b,
                    "default_high_byte_identical": bool(np.array_equal(A, H)),
                    "max_abs_diff": float(np.abs(A.astype(np.float64) - H).max()),
                }
            )
    write_csv(out / "cnn_default_vs_high_identity.csv", identity)
    return matrix


def network(x: Path, out: Path) -> list[dict]:
    rows, matrix = [], []
    for f in sorted((x / "results/S4").glob("S4-arch-*/result.json")):
        r = scrub(json.loads(f.read_text()))
        write_json(out / "network" / f"{f.parent.name}.json", r)
        e = r.get("error_vs_cpu_fp32") or {}
        row = {
            "step": f.parent.name,
            "model": r["model"],
            "precision": r["precision"],
            "batch": r["batch"],
            "status": r["status"],
            "median_ms_per_batch": r["median_ms"],
            "median_ms_per_window": r["median_ms_per_window"],
            "min_ms": r["min_ms"],
            "max_ms": r["max_ms"],
            "first_call_s": r["first_call_s"],
            "rel_l2_vs_cpu_fp32": e.get("rel_l2"),
            "max_abs_vs_cpu_fp32": e.get("max_abs"),
            "voxels_label_differs": e.get("voxels_label_differs"),
        }
        row.update(r["memory"])
        rows.append(row)
        matrix.append(
            {
                "stage": "S4",
                "step": f.parent.name,
                "configuration": f"{r['model']} {r['precision']} batch {r['batch']}",
                "status": r["status"],
                "detail": r.get("error") or "",
            }
        )
    write_csv(out / "network_scaling.csv", rows)
    return matrix


MS = {"us": 1e-3, "ms": 1.0, "s": 1e3}


def _ms(v: str) -> float:
    m = re.fullmatch(r"([\d.]+)(us|ms|s)", v.strip())
    return float(m.group(1)) * MS[m.group(2)] if m else 0.0


def kernel_table(p: Path) -> dict:
    """Parse torch.profiler's key_averages table: self CUDA time per name, and the total."""
    lines = p.read_text().splitlines()
    header = re.split(r"\s{2,}", lines[1].strip())
    i_cuda = header.index("Self CUDA")
    rows = defaultdict(float)
    total = None
    for ln in lines[3:]:
        if ln.startswith("Self CUDA time total"):
            total = _ms(ln.split(":")[1])
            continue
        if ln.startswith("Self CPU time total") or ln.startswith("---") or not ln.strip():
            continue
        f = re.split(r"\s{2,}", ln.strip())
        if len(f) == len(header):
            rows[f[0]] += _ms(f[i_cuda])
    return {"rows": rows, "total_ms": total}


def trace_copies(p: Path) -> dict:
    ev = json.loads(p.read_text())
    ev = ev["traceEvents"] if isinstance(ev, dict) else ev
    out = defaultdict(float)
    n = defaultdict(int)
    for e in ev:
        if e.get("ph") != "X":
            continue
        cat, name = e.get("cat", ""), e.get("name", "")
        if cat == "kernel":
            out["kernel_ms"] += e.get("dur", 0) / 1000
        if cat == "gpu_memcpy":
            out[name] += e.get("dur", 0) / 1000
            n[name] += 1
    return {"ms": dict(out), "count": dict(n)}


def profiling(x: Path, out: Path) -> list[dict]:
    S5 = x / "results/S5"
    inv, summary, matrix = [], [], []
    for d in sorted(S5.iterdir()):
        for f in sorted(p for p in d.rglob("*") if p.is_file()):
            kind = (
                "Nsight Systems report"
                if f.suffix == ".nsys-rep"
                else "torch.profiler trace"
                if f.name == "trace.json"
                else "torch.profiler operator table"
                if f.name == "kernels.txt"
                else "JAX profiler trace"
                if f.name.endswith((".trace.json.gz", ".xplane.pb"))
                else "run record"
                if f.suffix in (".json", ".jsonl")
                else "output array"
                if f.suffix == ".npy"
                else "other"
            )
            analysed = {
                "Nsight Systems report": "preserved, not analysed (nsys not installed locally)",
                "torch.profiler trace": "read for copy events and kernel time",
                "torch.profiler operator table": "read",
                "JAX profiler trace": "read (trace.json.gz)"
                if f.name.endswith(".gz")
                else "preserved, not analysed",
            }.get(kind, "")
            name = re.sub(r"[a-z0-9-]+\.hpc\.usc\.edu", "<host>", str(f.relative_to(S5)))
            inv.append(
                {
                    "step": d.name,
                    "file": name,
                    "kind": kind,
                    "bytes": f.stat().st_size,
                    "sha256": sha256(f),
                    "status": analysed,
                }
            )
        tp = d / "torchprof"
        if tp.exists():
            res = json.loads(
                (
                    (d / "timings.json") if (d / "timings.json").exists() else (d / "result.json")
                ).read_text()
            )
            write_json(out / "profiling" / f"{d.name}.json", scrub(res))
            (out / "profiling" / f"{d.name}.kernels.txt").write_text(
                (tp / "kernels.txt").read_text()
            )
            k = kernel_table(tp / "kernels.txt")
            r = k["rows"]
            conv = r.get("aten::cudnn_convolution", 0.0)
            convt = r.get("aten::cudnn_convolution_transpose", 0.0)
            acc = r.get("aten::add_", 0.0) + r.get("aten::mul", 0.0)
            row = {
                "step": d.name,
                "workload": "whole-brain" if "-wb-" in d.name else "network only",
                "timed_wall_s": res.get("median_s", ""),
                "profiler_self_cuda_total_ms": k["total_ms"],
                "cudnn_convolution_self_cuda_ms": conv,
                "cudnn_convolution_pct_of_self_cuda_total": round(100 * conv / k["total_ms"], 2),
                "conv_transpose_self_cuda_ms": convt,
                "add_plus_mul_self_cuda_ms": acc,
                "add_plus_mul_pct_of_self_cuda_total": round(100 * acc / k["total_ms"], 2),
                "argmax_self_cuda_ms": r.get("aten::argmax", 0.0),
            }
            if "-wb-" in d.name:
                c = trace_copies(tp / "trace.json")
                row["trace_kernel_ms"] = round(c["ms"].get("kernel_ms", 0.0), 3)
                for key, label in (
                    ("Memcpy DtoH (Device -> Pageable)", "dtoh_pageable"),
                    ("Memcpy DtoH (Device -> Pinned)", "dtoh_pinned"),
                    ("Memcpy DtoD (Device -> Device)", "dtod"),
                ):
                    row[f"{label}_ms"] = round(c["ms"].get(key, 0.0), 4)
                    row[f"{label}_count"] = c["count"].get(key, 0)
            summary.append(row)
        for rj in sorted(d.glob("bench/*/run.json")):
            write_json(out / "profiling" / f"{d.name}.run.json", scrub(json.loads(rj.read_text())))
            (out / "profiling" / f"{d.name}.summary.jsonl").write_text(
                (rj.parent / "summary.jsonl").read_text()
            )
            (tr,) = d.glob("xprof/*/plugins/profile/*/*.trace.json.gz")
            ev = json.load(gzip.open(tr))["traceEvents"]
            pids = {
                e["pid"]: e["args"]["name"]
                for e in ev
                if e.get("ph") == "M" and e.get("name") == "process_name"
            }
            gpu = (
                sum(
                    e.get("dur", 0)
                    for e in ev
                    if e.get("ph") == "X" and "GPU" in pids.get(e["pid"], "")
                )
                / 1000
            )
            s = json.loads((rj.parent / "summary.jsonl").read_text().splitlines()[0])
            summary.append(
                {
                    "step": d.name,
                    "workload": "CNN 10,000 patches, batch 2,000",
                    "timed_wall_s": s["median_ms"] / 1000,
                    "trace_kernel_ms": round(gpu, 3),
                }
            )
        for f in sorted(d.rglob("timings.json")) + sorted(d.rglob("result.json")):
            if "nsys" in d.name:
                write_json(out / "profiling" / f"{d.name}.json", scrub(json.loads(f.read_text())))
        matrix.append(
            {
                "stage": "S5",
                "step": d.name,
                "configuration": d.name.removeprefix("S5-"),
                "status": "ok",
                "detail": "",
            }
        )
    for sid in ("S5-net-unest-highest-ncu", "S5-net-swinunetr48-highest-ncu"):
        matrix.append(
            {
                "stage": "S5",
                "step": sid,
                "configuration": sid.removeprefix("S5-"),
                "status": "skipped",
                "detail": "GPU performance counters not permitted (ERR_NVGPUCTRPERM)",
            }
        )
    probe = json.loads((x / "results/S0/S0-prof-probe/probe.json").read_text())
    write_json(
        out / "profiling" / "probe.json",
        {
            "torch_profiler_cuda_ok": probe["torch_profiler_cuda_ok"],
            "nsys_ok": probe["nsys_ok"],
            "ncu_counters_ok": probe["ncu_counters_ok"],
            "ncu_error": "ERR_NVGPUCTRPERM: no permission to access NVIDIA GPU performance counters",
        },
    )
    write_csv(out / "profiling_inventory.csv", inv)
    write_csv(out / "profiling_summary.csv", summary)
    return matrix


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--extracted", type=Path, required=True)
    ap.add_argument("--archive-sums", type=Path, required=True)
    ap.add_argument("--fp64-refs", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    x, out = a.extracted, a.out
    n = verify_final_sums(x)
    out.mkdir(parents=True, exist_ok=True)
    (out / "hashes").mkdir(exist_ok=True)
    (out / "hashes/archive_sha256sums.txt").write_text(a.archive_sums.read_text())
    sums = re.sub(
        r"[a-z0-9-]+\.hpc\.usc\.edu", "<host>", (x / "results/FINAL/SHA256SUMS").read_text()
    )
    (out / "hashes/final_result_sha256sums.txt").write_text(sums)
    environment(x, out)
    wholebrain(x, out)
    m = cnn(x, a.fp64_refs, out)
    m += network(x, out)
    m += profiling(x, out)
    for d in sorted((x / "results/S1").iterdir()) + sorted(
        p for p in (x / "results/S4").iterdir() if p.name.startswith("S4-wb-")
    ):
        t = json.loads((d / "timings.json").read_text())
        m.append(
            {
                "stage": d.name[:2],
                "step": d.name,
                "configuration": f"whole-brain {t['scan'].split('_')[0]} {t['precision']} {t['sw_batch_size']} window(s)/batch",
                "status": t["status"],
                "detail": t.get("error") or "",
            }
        )
    m.sort(key=lambda r: (r["stage"], r["step"], r["configuration"]))
    write_csv(out / "success_matrix.csv", m)
    print(f"verified {n} result files; wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
