"""Throughput analysis of the committed results (Task 2). No accelerator is used.

Reads only result files already in ``results/`` and writes
``results/throughput-analysis-20261206/`` (or ``--out``):

* Experiment 1: patches per second for every valid run and batch size, the best batch size per
  configuration, and TPU-vs-A100 ratios (primary: the same software; supporting: Colab and other
  versions).
* Experiment 2: whole-brain UNesT scans per second, equivalent scans per hour and windows per
  second, for (A) each chip's best available configuration on all six scans and (B) both chips
  at 1 window per batch on the pilot scan only; by precision label and by agreement threshold.
* Experiment 3: architecture-pilot windows per second, by precision label and below relative L2
  error 1e-3 and 1e-4.
* Compile-amortized throughput for 1-1,000 scans (derived estimates), Experiment 2 (A) only.
* Validation of every computed value against the recorded fields, a list of every excluded run,
  and SHA-256 hashes of every input file.

The output is deterministic: no timestamps or commit hashes, sorted inputs and fixed number
formatting, so running it again gives byte-identical files (``tests/test_throughput_outputs.py``).

    python scripts/throughput_analysis.py [--out DIR]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from mri_tpu_bench import throughput as tp
from mri_tpu_bench.seg import OVERLAP, ROI, num_windows

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DEFAULT_OUT = RES / "throughput-analysis-20261206"
SCANS = ["pilot", "sub-01", "sub-02", "sub-03", "sub-04", "sub-05"]
N_SCANS = (1, 6, 10, 100, 1000)

INPUTS: set[Path] = set()


# --------------------------------------------------------------------------- reading and format


def rel(p: Path) -> str:
    return p.resolve().relative_to(ROOT).as_posix()


def read_json(p: Path):
    INPUTS.add(p)
    return json.loads(p.read_text())


def read_jsonl(p: Path) -> list[dict]:
    INPUTS.add(p)
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def read_csv(p: Path) -> list[dict]:
    INPUTS.add(p)
    return list(csv.DictReader(io.StringIO(p.read_text())))


def g(x, sig: int = 6):
    """Round to ``sig`` significant digits, for stable output (None stays None)."""
    if x is None:
        return None
    if isinstance(x, bool) or not isinstance(x, float | int):
        return x
    return float(f"{x:.{sig}g}")


def median(xs) -> float:
    return float(statistics.median(xs))


# --------------------------------------------------------------------------- validation log

VALIDATION: list[dict] = []


def check(
    name: str, source: str, field: str, computed, recorded, rel_tol=0.0, abs_tol=0.0, note=""
):
    if recorded is None:
        status = "not recorded"
    else:
        status = "pass" if tp.within(computed, recorded, rel_tol, abs_tol) else "DISCREPANCY"
    VALIDATION.append(
        {
            "check": name,
            "source": source,
            "field": field,
            "computed": g(computed, 10),
            "recorded": g(recorded, 10),
            "rel_tol": rel_tol,
            "abs_tol": abs_tol,
            "status": status,
            "note": note,
        }
    )


EXCLUDED: list[dict] = []


def exclude(experiment: str, path: str, reason: str, present: bool | None = None):
    if present is None:  # glob the path's first word, relative to the repository
        present = any(ROOT.glob(path.split()[0].rstrip("/")))
    EXCLUDED.append({"experiment": experiment, "path": path, "in_repo": present, "reason": reason})


# --------------------------------------------------------------------------- Experiment 1

EXP1_SESSIONS = {
    "cpu-20261117": "CPU",
    "cloud-v6e-20261118-8194d4e": "TPU v6e-1",
    "cloud-v6e-20261119-width-e90a44e": "TPU v6e-1",
    "cloud-v6e-20261123-high-5ecfed0": "TPU v6e-1",
    "colab-a100-20261116": "A100 (Colab)",
    "colab-a100-20261119-width": "A100 (Colab)",
    "carc-a100-20261130-459e320": "A100 (USC CARC)",
    "carc-a100-20261203-459e320": "A100 (USC CARC)",
}
# Framework versions of the CARC A100 runs; a TPU or CARC run with the same version of its
# framework is "primary" evidence for a TPU-vs-A100 ratio.
REF_VERSIONS = {"jax": "0.12.1", "torch": "2.13.0"}
EXP1_EXCLUDED_SESSIONS = {
    "cloud-v6e-20261116-78ea3d2": "development session (2026-11-16): shape-generic graphs and "
    "older code; its static PyTorch numbers are reproduced by cloud-v6e-20261118-8194d4e",
    "cloud-v6e-20261116-83e026b": "development session: Dynamo recompiled per chunk and fell "
    "back to eager (superseded, per its README)",
    "cloud-v6e-20261116-95e74d8": "development session: recompile limit raised to 64, some batch "
    "sizes fell back to eager (superseded)",
    "cloud-v6e-20261116-ed9f795": "development session (superseded by later TPU sweeps)",
    "cloud-v6e-20261120-gather-a47ffa8": "Experiment 1c (batched patch extraction), a different "
    "variant of the benchmark, not the slice-based Experiment 1",
    "colab-a100-20261119-gather": "Experiment 1c (batched patch extraction) on the A100, a "
    "different variant of the benchmark",
}
EXP1_EXCLUDED_RUNS = {
    "cloud-v6e-20261118-8194d4e/torch-tpu-compile-20261118T012609Z": "PyTorch compile at "
    "'highest' ran after the default run and reused its program: default-precision outputs "
    "(max error 7.7e-3) and timings (README of the session). Its 'precision-test/' run is used.",
    "cloud-v6e-20261123-high-5ecfed0/high/torch-tpu-compile-": "every compiled PyTorch run of "
    "this session reused the first precision compiled (true-fp32 outputs and times at all "
    "three settings; README of the session)",
    "cloud-v6e-20261123-high-5ecfed0/high_w8/torch-tpu-compile-": "as above, width 8",
    "colab-a100-20261116/a100-80gb/torch-cuda-compile-20261116T232902Z": "ran on a stale Colab "
    "checkout (README of the session)",
}


def exp1_width(cfg: dict, run_dir: str) -> int:
    m = re.search(r"width(\d+)", str(cfg.get("weights") or ""))
    if m:
        return int(m.group(1))
    m = re.search(r"-w(\d+)-", run_dir)
    return int(m.group(1)) if m else 1


def exp1_excluded(path: str) -> str | None:
    for prefix, reason in EXP1_EXCLUDED_RUNS.items():
        if path.startswith(prefix):
            return reason
    return None


def exp1_numerics(session: Path) -> dict[tuple[str, str], float]:
    """(run dir name, config name) -> max abs error, from the session's numerics CSVs."""
    out = {}
    for p in sorted(session.rglob("numerics*.csv")):
        for r in read_csv(p):
            out[(r["run"], r["config"])] = float(r["max_abs_diff"])
    return out


def exp1_rows() -> list[dict]:
    for name, reason in EXP1_EXCLUDED_SESSIONS.items():
        exclude("1", f"results/{name}/", reason, (RES / name).exists())
    for prefix, reason in EXP1_EXCLUDED_RUNS.items():
        present = any(RES.glob(prefix.rstrip("-") + "*")) or (RES / prefix).exists()
        exclude(
            "1",
            f"results/{prefix}*" if prefix.endswith("-") else f"results/{prefix}/",
            reason,
            present,
        )
    rows = []
    for session, platform in EXP1_SESSIONS.items():
        sdir = RES / session
        numerics = exp1_numerics(sdir)
        for sp in sorted(sdir.rglob("summary.jsonl")):
            run_dir = sp.parent
            relrun = run_dir.relative_to(RES).as_posix()
            if "/exp2/" in relrun or "/stitch/" in relrun:
                continue
            if exp1_excluded(relrun):
                continue
            run = read_json(run_dir / "run.json")
            cfg, env = run["config"], run["environment"]
            pkgs = env.get("packages", {})
            fw = cfg["framework"]
            if platform == "CPU":
                tier = "reference (CPU)"
            elif "Colab" in platform:
                tier = "supporting (Colab)"
            elif pkgs.get(fw) == REF_VERSIONS[fw]:
                tier = "primary (same software)"
            else:
                tier = f"supporting ({fw} {pkgs.get(fw)})"
            n = cfg["num_patches"]
            width = exp1_width(cfg, run_dir.name)
            for r in read_jsonl(sp):
                bs, dtype = r["name"].split("-")
                base = {
                    "session": session,
                    "platform": platform,
                    "device_kind": env.get("device_kind"),
                    "tier": tier,
                    "framework": fw,
                    "framework_version": pkgs.get(fw),
                    "mode": r.get("mode", cfg.get("mode")),
                    "width": width,
                    "dtype": dtype,
                    "matmul_precision": r.get("matmul_precision", cfg.get("matmul_precision")),
                    "batch_size": int(bs[2:]),
                    "patches": n,
                    "status": r.get("status", "ok"),
                    "source": rel(sp),
                }
                if base["status"] != "ok" or r.get("median_ms") is None:
                    rows.append({**base, "note": (r.get("error") or "")[:120]})
                    continue
                times = [tp.ms_to_s(t) for t in r["run_times_ms"]]
                med = median(times)
                check(
                    "exp1 median",
                    rel(sp),
                    f"{r['name']}.median_ms",
                    med * 1000,
                    r["median_ms"],
                    rel_tol=1e-9,
                )
                thr = tp.per_second(n, med)
                check(
                    "exp1 throughput",
                    rel(sp),
                    f"{r['name']}.throughput_per_s",
                    thr,
                    r.get("throughput_per_s"),
                    rel_tol=1e-9,
                )
                ci = r.get("ci95_ms")
                ci_thr = tp.throughput_interval(n, [tp.ms_to_s(c) for c in ci]) if ci else None
                err = numerics.get((run_dir.name, r["name"])) if width == 1 else None
                rows.append(
                    {
                        **base,
                        "rounds": len(times),
                        "median_ms": g(med * 1000),
                        "min_ms": g(min(times) * 1000),
                        "max_ms": g(max(times) * 1000),
                        "std_ms": g(r.get("std_ms")),
                        "ci95_ms_lo": g(ci[0]) if ci else None,
                        "ci95_ms_hi": g(ci[1]) if ci else None,
                        "patches_per_s": g(thr),
                        "patches_per_s_ci95_lo": g(ci_thr[0]) if ci_thr else None,
                        "patches_per_s_ci95_hi": g(ci_thr[1]) if ci_thr else None,
                        "patches_per_s_min": g(tp.per_second(n, max(times))),
                        "patches_per_s_max": g(tp.per_second(n, min(times))),
                        "first_call_s": g(r.get("first_call_s")),
                        "numerics_validated": err is not None,
                        "max_abs_error_vs_fp64": g(err, 3) if err is not None else None,
                        "note": ""
                        if width == 1
                        else "throughput only: numerical agreement not measured above 1x width",
                    }
                )
    return rows


EXP1_KEY = (
    "session",
    "platform",
    "tier",
    "framework",
    "mode",
    "width",
    "dtype",
    "matmul_precision",
)


def exp1_best(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in EXP1_KEY)].append(r)
    out = []
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        rs = groups[key]
        ok = [r for r in rs if r["status"] == "ok"]
        failed = sorted(r["batch_size"] for r in rs if r["status"] != "ok")
        best = tp.fastest(sorted(ok, key=lambda r: r["batch_size"]), lambda r: r["median_ms"])
        row = dict(zip(EXP1_KEY, key, strict=True))
        row.update(
            {
                "batch_sizes_measured": " ".join(
                    str(r["batch_size"]) for r in sorted(rs, key=lambda r: r["batch_size"])
                ),
                "batch_sizes_failed": " ".join(map(str, failed)),
            }
        )
        if best is None:
            row["status"] = "no successful batch size"
        else:
            row.update(
                {
                    k: best[k]
                    for k in (
                        "batch_size",
                        "rounds",
                        "median_ms",
                        "min_ms",
                        "max_ms",
                        "ci95_ms_lo",
                        "ci95_ms_hi",
                        "patches_per_s",
                        "patches_per_s_ci95_lo",
                        "patches_per_s_ci95_hi",
                        "patches_per_s_min",
                        "patches_per_s_max",
                        "first_call_s",
                        "numerics_validated",
                        "max_abs_error_vs_fp64",
                        "source",
                    )
                }
            )
            row["status"] = "ok"
        out.append(row)
    return out


def exp1_comparisons(best: list[dict]) -> list[dict]:
    """TPU vs A100 for the same framework, mode, width, dtype and precision label."""
    ok = [b for b in best if b["status"] == "ok"]
    tpus = [b for b in ok if b["platform"].startswith("TPU")]
    a100s = [b for b in ok if b["platform"].startswith("A100")]
    out = []
    for t in tpus:
        for a in a100s:
            if any(
                t[k] != a[k] for k in ("framework", "mode", "width", "dtype", "matmul_precision")
            ):
                continue
            primary = t["tier"].startswith("primary") and a["tier"].startswith("primary")
            d = tp.classify_difference(
                t["median_ms"],
                a["median_ms"],
                (t["min_ms"], t["max_ms"]),
                (a["min_ms"], a["max_ms"]),
            )
            out.append(
                {
                    "evidence": "primary (same software)" if primary else "supporting",
                    "framework": t["framework"],
                    "mode": t["mode"],
                    "width": t["width"],
                    "dtype": t["dtype"],
                    "matmul_precision": t["matmul_precision"],
                    "tpu_session": t["session"],
                    "a100_session": a["session"],
                    "tpu_batch": t["batch_size"],
                    "a100_batch": a["batch_size"],
                    "tpu_patches_per_s": t["patches_per_s"],
                    "a100_patches_per_s": a["patches_per_s"],
                    "faster": d.faster,
                    "ratio": g(d.ratio, 4),
                    "label": d.label,
                    "numerics_validated_both": bool(
                        t["numerics_validated"] and a["numerics_validated"]
                    ),
                    "tpu_source": t["source"],
                    "a100_source": a["source"],
                }
            )
    out.sort(
        key=lambda r: (
            r["evidence"] != "primary (same software)",
            r["framework"],
            r["width"],
            r["dtype"],
            str(r["matmul_precision"]),
            r["tpu_session"],
            r["a100_session"],
        )
    )
    return out


# --------------------------------------------------------------------------- Experiment 2

# What each precision label means as arithmetic (TorchTPU numerical-precision doc; the A100
# meaning is read from each run's recorded cuda_matmul_tf32 / cudnn_tf32 flags where present).
ARITHMETIC = {
    ("TPU", "fp32", "default"): "fp32 storage; matmuls and convolutions as 1 bf16 pass",
    ("TPU", "fp32", "high"): "fp32 storage; 3 bf16 passes",
    ("TPU", "fp32", "highest"): "fp32 storage; 6 bf16 passes",
    ("TPU", "bf16", "default"): "bf16 storage and compute",
    ("A100", "fp32", "default"): "convolutions TF32 (cuDNN default), matmuls fp32",
    ("A100", "fp32", "high"): "convolutions and matmuls TF32",
    ("A100", "fp32", "highest"): "no TF32 (full fp32)",
    ("A100", "bf16", "default"): "bf16 storage and compute",
}
SW_NOTE = (
    "not recorded in timings.json; scripts/stitch_test.py at {c} calls "
    "sliding_window_inference with sw_batch_size=1"
)
PREC_NOTE = "not recorded; scripts/stitch_test.py at {c} sets no matmul precision (default)"
README_23051 = (
    "results/exp2-stitch-20261125-8f459e9/README.md (text: every variant 'differs "
    "from the CPU fp32 reference in 23,051 voxels'); no agreement.csv in that session"
)

THRESHOLDS = [
    ("<=0.03% voxels", lambda v, p: p <= 0.03),
    ("<=0.003% voxels", lambda v, p: p <= 0.003),
    ("<=20 voxels", lambda v, p: v <= 20),
]


def a100_agreement() -> dict[tuple[str, str], tuple[int, float]]:
    p = RES / "carc-a100-20261203-459e320/agreement.csv"
    return {
        (r["scan"], r["run"]): (int(r["voxels_differ_vs_cpu_fp32"]), float(r["pct_voxels_differ"]))
        for r in read_csv(p)
    }


def tpu_prec_agreement() -> dict[tuple[str, str], tuple[int, float, float]]:
    p = RES / "exp2-stitch-precision-20261126-459e320/agreement.csv"
    return {
        (r["scan"], r["precision"]): (
            int(r["voxels_vs_cpu"]),
            float(r["pct_vs_cpu"]),
            float(r["median_s"]),
        )
        for r in read_csv(p)
    }


def tpu_scans_agreement() -> dict[tuple[str, str, str], tuple[int, float, float]]:
    p = RES / "exp2-stitch-scans-20261125-899564e/agreement.csv"
    return {
        (r["scan"], r["variant"], r["dtype"]): (
            int(r["voxels_vs_cpu"]),
            float(r["pct_vs_cpu"]),
            float(r["median_s"]),
        )
        for r in read_csv(p)
    }


def tpu_seg_agreement() -> dict[tuple[str, str], tuple[int, float]]:
    p = RES / "exp2-unest-20261123-compile-5ecfed0/seg_agreement.csv"
    return {
        (r["run"], r["config"]): (int(r["voxels_differing"]), float(r["pct_voxels_differing"]))
        for r in read_csv(p)
    }


def scan_row(**kw) -> dict:
    """Fill the derived fields of one scan measurement."""
    shape = tuple(kw["shape"])
    win = num_windows(shape, ROI, OVERLAP)
    total = 1
    for s in shape:
        total *= s
    times = kw.pop("times_s")
    med = median(times)
    if kw.get("windows_recorded") is not None:
        check("exp2 windows", kw["timing_source"], "windows", win, kw["windows_recorded"])
    if kw.get("median_recorded_s") is not None:
        check(
            "exp2 median",
            kw["timing_source"],
            kw.pop("median_field"),
            med,
            kw.pop("median_recorded_s"),
            rel_tol=1e-9,
        )
    else:
        kw.pop("median_field", None)
        kw.pop("median_recorded_s", None)
    pct_c = tp.pct(kw["voxels_vs_cpu"], total) if kw.get("voxels_vs_cpu") is not None else None
    if kw.get("pct_recorded") is not None:
        check(
            "exp2 agreement pct",
            kw["agreement_source"],
            "pct (rounded in source)",
            pct_c,
            kw["pct_recorded"],
            abs_tol=kw.pop("pct_tol"),
        )
    else:
        kw.pop("pct_tol", None)
    chip = kw["chip"]
    return {
        **kw,
        "shape": "x".join(map(str, shape)),
        "windows": win,
        "total_voxels": total,
        "pct_vs_cpu": g(pct_c, 4) if pct_c is not None else None,
        "timed_scans": len(times),
        "median_s": g(med),
        "min_s": g(min(times)),
        "max_s": g(max(times)),
        "scans_per_s": g(tp.per_second(1, med)),
        "scans_per_hour_equiv": g(tp.per_hour(1, med)),
        "windows_per_s": g(tp.per_second(win, med)),
        "arithmetic": ARITHMETIC[(chip, kw["dtype"], kw["precision"])],
    }


def tpu_stitch_row(
    config,
    comparison,
    tdir: Path,
    scan,
    dtype,
    precision,
    commit,
    agreement,
    variant,
    sw_recorded=None,
    prec_recorded=None,
):
    t = read_json(tdir / "timings.json")
    if t.get("status") != "ok":
        raise RuntimeError(f"{tdir} status {t.get('status')}")
    vox, pct_rec, agree_src, pct_tol, agree_median = agreement
    if agree_median is not None:
        check(
            "exp2 agreement median_s",
            agree_src,
            f"{scan}.median_s (3 decimals)",
            t["median_s"],
            agree_median,
            abs_tol=5e-4,
        )
    sw = t.get("sw_batch_size", sw_recorded)
    return scan_row(
        comparison=comparison,
        config=config,
        chip="TPU",
        execution="scripts/stitch_test.py (whole network compiled, backend tpu)",
        stitching=variant,
        dtype=dtype,
        precision=t.get("precision") or precision,
        precision_source="recorded" if t.get("precision") else PREC_NOTE.format(c=commit),
        sw_batch_size=sw if sw is not None else 1,
        sw_source="recorded" if sw is not None else SW_NOTE.format(c=commit),
        scan=scan,
        session=tdir.relative_to(RES).parts[0],
        times_s=t["times_s"],
        median_field="median_s",
        median_recorded_s=t["median_s"],
        first_call_s=g(t["warmup_s"]),
        first_call_field="warmup_s (first full scan, includes compilation)",
        shape=t["shape"],
        windows_recorded=t.get("windows"),
        voxels_vs_cpu=vox,
        pct_recorded=pct_rec,
        pct_tol=pct_tol,
        ci95_lo_s=None,
        ci95_hi_s=None,
        timing_source=rel(tdir / "timings.json"),
        agreement_source=agree_src,
    )


def a100_seg_row(config, comparison, sp: Path, scan, name, agree_run, ag):
    r = next(x for x in read_jsonl(sp) if x["name"] == name)
    if r.get("status") != "ok":
        raise RuntimeError(f"{sp} {name} status {r.get('status')}")
    times = [tp.ms_to_s(t) for t in r["run_times_ms"]]
    med = median(times)
    check(
        "exp2 throughput",
        rel(sp),
        f"{name}.throughput_per_s",
        tp.per_second(1, med),
        r.get("throughput_per_s"),
        rel_tol=1e-9,
    )
    check(
        "exp2 windows_per_s",
        rel(sp),
        f"{name}.windows_per_s",
        tp.per_second(r["windows"], med),
        r.get("windows_per_s"),
        rel_tol=1e-9,
    )
    prec = r["matmul_precision"]
    flags = (r.get("cuda_matmul_tf32"), r.get("cudnn_tf32"))
    expected = {"default": (False, True), "high": (True, True), "highest": (False, False)}
    check(
        "exp2 A100 TF32 flags match label",
        rel(sp),
        f"{name}.cuda_matmul_tf32/cudnn_tf32",
        1.0 if flags == expected[prec] else 0.0,
        1.0,
    )
    vox, pct_rec = ag[(scan, agree_run)]
    ci = r.get("ci95_ms")
    return scan_row(
        comparison=comparison,
        config=config,
        chip="A100",
        execution="mri-bench seg (torch.compile, MONAI sliding_window_inference)",
        stitching="monai",
        dtype=name,
        precision=prec,
        precision_source="recorded",
        sw_batch_size=r["sw_batch_size"],
        sw_source="recorded",
        scan=scan,
        session="carc-a100-20261203-459e320",
        times_s=times,
        median_field=f"{name}.median_ms/1000",
        median_recorded_s=tp.ms_to_s(r["median_ms"]),
        first_call_s=g(r["first_call_s"]),
        first_call_field="first_call_s (first call, includes compilation)",
        shape=r["image_shape"],
        windows_recorded=r["windows"],
        voxels_vs_cpu=vox,
        pct_recorded=pct_rec,
        pct_tol=5e-5,
        ci95_lo_s=g(tp.ms_to_s(ci[0])) if ci else None,
        ci95_hi_s=g(tp.ms_to_s(ci[1])) if ci else None,
        timing_source=rel(sp),
        agreement_source=f"results/carc-a100-20261203-459e320/agreement.csv "
        f"({scan}, '{agree_run}')",
    )


def a100_stitch_row(config, comparison, tdir: Path, scan, agree_run, ag):
    t = read_json(tdir / "timings.json")
    vox, pct_rec = ag[(scan, agree_run)]
    return scan_row(
        comparison=comparison,
        config=config,
        chip="A100",
        execution="scripts/stitch_test.py (torch.compile, cuda)",
        stitching=t["variant"],
        dtype=t["dtype"],
        precision=t["precision"],
        precision_source="recorded",
        sw_batch_size=t["sw_batch_size"],
        sw_source="recorded",
        scan=scan,
        session="carc-a100-20261203-459e320",
        times_s=t["times_s"],
        median_field="median_s",
        median_recorded_s=t["median_s"],
        first_call_s=g(t["warmup_s"]),
        first_call_field="warmup_s (first full scan, includes compilation)",
        shape=t["shape"],
        windows_recorded=t.get("windows"),
        voxels_vs_cpu=vox,
        pct_recorded=pct_rec,
        pct_tol=5e-5,
        ci95_lo_s=None,
        ci95_hi_s=None,
        timing_source=rel(tdir / "timings.json"),
        agreement_source=f"results/carc-a100-20261203-459e320/agreement.csv "
        f"({scan}, '{agree_run}')",
    )


def a100_seg_dir(scan: str, prefix: str) -> Path:
    """The run folder ``seg-cuda-<prefix>-<UTC timestamp>`` (the prefix must match exactly)."""
    base = RES / "carc-a100-20261203-459e320/exp2" / scan
    hits = [
        p
        for p in sorted(base.glob(f"seg-cuda-{prefix}-2026*"))
        if re.fullmatch(rf"seg-cuda-{re.escape(prefix)}-\d{{8}}T\d{{6}}Z", p.name)
    ]
    if len(hits) != 1:
        raise RuntimeError(f"expected one seg-cuda-{prefix} run for {scan}, found {hits}")
    return hits[0] / "summary.jsonl"


def exp2_rows() -> list[dict]:
    rows = []
    aa, tpa, tsa, tga = (
        a100_agreement(),
        tpu_prec_agreement(),
        tpu_scans_agreement(),
        tpu_seg_agreement(),
    )
    prec = RES / "exp2-stitch-precision-20261126-459e320"
    scans = RES / "exp2-stitch-scans-20261125-899564e"
    early = RES / "exp2-stitch-20261125-8f459e9"
    prec_src = rel(prec / "agreement.csv")
    scans_src = rel(scans / "agreement.csv")
    seg5 = RES / "exp2-unest-20261123-compile-5ecfed0"

    def pa(scan, p):  # TPU precision-session agreement
        v, pc, m = tpa[(scan, p)]
        return v, pc, f"{prec_src} ({scan}, {p})", 5e-5, m

    def sa(scan, variant, dtype):  # TPU six-scan stitching-session agreement
        v, pc, m = tsa[(scan, variant, dtype)]
        return v, pc, f"{scans_src} ({scan}, {variant}, {dtype})", 5e-5, m

    readme = (23051, None, README_23051, None, None)

    # ---- (A) best available configuration, all six scans
    for p in ("high", "highest"):
        for s in SCANS:
            rows.append(
                tpu_stitch_row(
                    f"TPU buf1 fp32 {p} sw1",
                    "A",
                    prec / s / f"fix-{p}",
                    s,
                    "fp32",
                    p,
                    "459e320",
                    pa(s, p),
                    "monai_buf1",
                )
            )
    rows.append(
        tpu_stitch_row(
            "TPU buf1 fp32 default sw1",
            "A",
            prec / "pilot/fix-default",
            "pilot",
            "fp32",
            "default",
            "459e320",
            pa("pilot", "default"),
            "monai_buf1",
        )
    )
    for s in SCANS[1:]:
        rows.append(
            tpu_stitch_row(
                "TPU buf1 fp32 default sw1",
                "A",
                scans / s / "monai_buf1-fp32",
                s,
                "fp32",
                "default",
                "899564e",
                sa(s, "monai_buf1", "fp32"),
                "monai_buf1",
            )
        )
    for s in SCANS:
        rows.append(
            tpu_stitch_row(
                "TPU buf1 bf16 default sw1",
                "A",
                scans / s / "monai_buf1-bf16",
                s,
                "bf16",
                "default",
                "899564e",
                sa(s, "monai_buf1", "bf16"),
                "monai_buf1",
            )
        )
    rows.append(
        tpu_stitch_row(
            "TPU monai fp32 default sw1",
            "A",
            early / "monai",
            "pilot",
            "fp32",
            "default",
            "8f459e9",
            readme,
            "monai",
        )
    )
    for s in SCANS[1:]:
        rows.append(
            tpu_stitch_row(
                "TPU monai fp32 default sw1",
                "A",
                scans / s / "monai-fp32",
                s,
                "fp32",
                "default",
                "899564e",
                sa(s, "monai", "fp32"),
                "monai",
            )
        )
    for prefix, p, run in (
        ("compile", "default", "compile fp32"),
        ("compile-high", "high", "compile-high fp32"),
        ("compile-highest", "highest", "compile-highest fp32"),
    ):
        for s in SCANS:
            rows.append(
                a100_seg_row(
                    f"A100 monai fp32 {p} sw4", "A", a100_seg_dir(s, prefix), s, "fp32", run, aa
                )
            )
    for s in SCANS:
        rows.append(
            a100_stitch_row(
                "A100 buf1 fp32 default sw4",
                "A",
                RES / "carc-a100-20261203-459e320/stitch" / s / "monai_buf1-fp32-sw4-default",
                s,
                "stitch monai_buf1-fp32-sw4-default",
                aa,
            )
        )

    # ---- (B) both chips at 1 window per batch, pilot scan only
    for p in ("default", "high", "highest"):
        rows.append(
            tpu_stitch_row(
                f"TPU buf1 fp32 {p} sw1 [459e320]",
                "B",
                prec / f"pilot/fix-{p}",
                "pilot",
                "fp32",
                p,
                "459e320",
                pa("pilot", p),
                "monai_buf1",
            )
        )
    for variant, label in (
        ("monai_buf1", "buf1"),
        ("monai", "monai"),
        ("compiled_static", "own-loop"),
        ("monai_buf4", "buf4"),
    ):
        rows.append(
            tpu_stitch_row(
                f"TPU {label} fp32 default sw1 [8f459e9]",
                "B",
                early / variant,
                "pilot",
                "fp32",
                "default",
                "8f459e9",
                readme,
                variant,
            )
        )
    for variant, label in (("monai_buf1", "buf1"), ("monai", "monai")):
        rows.append(
            tpu_stitch_row(
                f"TPU {label} bf16 default sw1 [899564e]",
                "B",
                scans / f"pilot/{variant}-bf16",
                "pilot",
                "bf16",
                "default",
                "899564e",
                sa("pilot", variant, "bf16"),
                variant,
            )
        )
    sp = seg5 / "seg-tpu-compile-sw1-20261123T063058Z/summary.jsonl"
    for name in ("fp32", "bf16"):
        r = next(x for x in read_jsonl(sp) if x["name"] == name)
        v, pc = tga[("seg-tpu-compile-sw1-20261123T063058Z", name)]
        rows.append(
            scan_row(
                comparison="B",
                config=f"TPU monai {name} default sw1 [5ecfed0 seg]",
                chip="TPU",
                execution="mri-bench seg (whole network compiled, backend tpu)",
                stitching="monai",
                dtype=name,
                precision=r["matmul_precision"],
                precision_source="recorded",
                sw_batch_size=r["sw_batch_size"],
                sw_source="recorded",
                scan="pilot",
                session="exp2-unest-20261123-compile-5ecfed0",
                times_s=[tp.ms_to_s(t) for t in r["run_times_ms"]],
                median_field=f"{name}.median_ms/1000",
                median_recorded_s=tp.ms_to_s(r["median_ms"]),
                first_call_s=g(r["first_call_s"]),
                first_call_field="first_call_s (first call; this session's compile cache was warm: "
                "see its README)",
                shape=r["image_shape"],
                windows_recorded=r["windows"],
                voxels_vs_cpu=v,
                pct_recorded=pc,
                pct_tol=1e-9,
                ci95_lo_s=g(tp.ms_to_s(r["ci95_ms"][0])) if r.get("ci95_ms") else None,
                ci95_hi_s=g(tp.ms_to_s(r["ci95_ms"][1])) if r.get("ci95_ms") else None,
                timing_source=rel(sp),
                agreement_source=f"{rel(seg5 / 'seg_agreement.csv')} "
                f"(seg-tpu-compile-sw1-20261123T063058Z, {name})",
            )
        )
    for prefix, p, name, run in (
        ("compile-sw1", "default", "fp32", "compile-sw1 fp32"),
        ("compile-sw1", "default", "bf16", "compile-sw1 bf16"),
        ("compile-sw1-high", "high", "fp32", "compile-sw1-high fp32"),
        ("compile-sw1-highest", "highest", "fp32", "compile-sw1-highest fp32"),
    ):
        rows.append(
            a100_seg_row(
                f"A100 monai {name} {p} sw1",
                "B",
                a100_seg_dir("pilot", prefix),
                "pilot",
                name,
                run,
                aa,
            )
        )
    for variant in ("monai", "monai_buf1"):
        for dtype in ("fp32", "bf16"):
            d = f"{variant}-{dtype}-sw1-default"
            rows.append(
                a100_stitch_row(
                    f"A100 {variant.replace('monai_', '')} {dtype} default sw1 [stitch]",
                    "B",
                    RES / "carc-a100-20261203-459e320/stitch/pilot" / d,
                    "pilot",
                    f"stitch {d}",
                    aa,
                )
            )

    # ---- measured but outside both comparisons
    exclude(
        "2",
        "results/exp2-unest-20261123-compile-5ecfed0/seg-tpu-compile_regional-*/",
        "the only TPU runs at 4 windows per batch: regional compile (nestViT.levels eager) "
        "on the pilot only, before the stitching fix; 12.44 s fp32 default. Its 'high' and "
        "'highest' runs did not apply the precision (README). Not in (A): pilot only. Not in "
        "(B): 4 windows per batch.",
    )
    exclude(
        "2",
        "results/exp2-unest-20261123-compile-5ecfed0/seg-tpu-compile-sw1-high*/",
        "compiled TorchTPU ignored the precision setting: labels identical to default "
        "(README of the session)",
    )
    exclude(
        "2",
        "results/exp2-unest-20261123-compile-5ecfed0/probe/",
        "compile probes (2 and 8 windows per batch), 1 round or crashed",
    )
    exclude(
        "2",
        "results/exp2-unest-20261117/",
        "older software, pilot only, A100 runs before the matched CARC job; superseded by "
        "carc-a100-20261203-459e320",
    )
    exclude(
        "2",
        "results/exp2-scans-20261123-1f991e0/scans/*/seg-tpu-eager*",
        "eager mode: both comparisons are defined on compiled execution",
    )
    exclude(
        "2",
        "results/exp2-scans-20261123-1f991e0/scans/*/seg-tpu-compile-sw1*",
        "the same configuration (MONAI stitching, fp32 default, 1 window per batch) was "
        "measured again on these scans in exp2-stitch-scans-20261125-899564e with the "
        "script used for the other six-scan TPU rows; not combined, to keep one session "
        "per scan and configuration",
    )
    exclude(
        "2",
        "results/carc-a100-20261203-459e320/exp2/pilot/seg-cuda-eager-*",
        "eager mode (4.38 s): comparisons use compiled execution",
    )
    exclude(
        "2",
        "results/carc-a100-20261203-459e320/exp2/pilot/seg-cuda-compile-[0-9]* (bf16) "
        "and stitch/pilot/*-sw4-* other than monai_buf1-fp32",
        "A100 at 4 windows per batch measured on the pilot only: not complete across six "
        "scans for (A), and not 1 window per batch for (B)",
    )
    exclude(
        "2",
        "results/exp2-stitch-scans-20261125-899564e/pilot/monai-bf16 (from A only)",
        "TPU MONAI-default bf16 exists for the pilot only; used in (B), not in (A)",
    )
    exclude(
        "2",
        "results/exp2-stitch-precision-20261126-459e320/probe/",
        "cache-reuse probe (1 timed scan each); one run silently reused default precision",
    )
    exclude(
        "2",
        "results/exp2-stock-bundle-20261125-5828737/",
        "stock bundle on TPU: compile crashes at 4 windows per batch (documents the "
        "limitation); eager only",
    )
    return rows


CFG_KEYS = (
    "comparison",
    "config",
    "chip",
    "execution",
    "stitching",
    "dtype",
    "precision",
    "sw_batch_size",
    "arithmetic",
)


def exp2_configs(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["comparison"], r["config"])].append(r)
    out = []
    for (comp, _cfg), rs in sorted(groups.items()):
        rs.sort(key=lambda r: SCANS.index(r["scan"]))
        meds = [r["median_s"] for r in rs]
        wins = [r["windows"] for r in rs]
        vox = [r["voxels_vs_cpu"] for r in rs]
        pcts = [r["pct_vs_cpu"] for r in rs]
        scan_set = [r["scan"] for r in rs]
        complete = scan_set == SCANS if comp == "A" else scan_set == ["pilot"]
        firsts = [r["first_call_s"] for r in rs]
        mean_t = sum(meds) / len(meds)
        row = {k: rs[0][k] for k in CFG_KEYS}
        row.update(
            {
                "scans": " ".join(scan_set),
                "complete": complete and None not in vox,
                "sessions": " ".join(sorted({r["session"] for r in rs})),
                "total_median_s": g(sum(meds)),
                "mean_s_per_scan": g(mean_t),
                "per_scan_median_s_min": g(min(meds)),
                "per_scan_median_s_max": g(max(meds)),
                "timed_min_s": g(min(r["min_s"] for r in rs)),
                "timed_max_s": g(max(r["max_s"] for r in rs)),
                "aggregate_scans_per_s": g(tp.aggregate_per_second([1] * len(meds), meds)),
                "aggregate_scans_per_hour_equiv": g(
                    3600 * tp.aggregate_per_second([1] * len(meds), meds)
                ),
                "aggregate_windows_per_s": g(tp.aggregate_per_second(wins, meds)),
                "per_scan_scans_per_s_min": g(1 / max(meds)),
                "per_scan_scans_per_s_max": g(1 / min(meds)),
                "worst_voxels_vs_cpu": max(vox) if None not in vox else None,
                "worst_pct_vs_cpu": g(max(pcts), 4) if None not in pcts else None,
                "first_call_s_max": g(max(firsts)),
                "first_call_s_min": g(min(firsts)),
                "windows": " ".join(map(str, sorted(set(wins)))),
            }
        )
        for name, test in THRESHOLDS:
            row[name] = all(test(v, p) for v, p in zip(vox, pcts, strict=True))
        out.append(row)
    return out


def exp2_select(configs: list[dict]) -> tuple[list[dict], list[dict]]:
    """Fastest eligible configuration per comparison, chip and threshold / precision label."""
    by_thr, by_label = [], []
    for comp in ("A", "B"):
        pool = [c for c in configs if c["comparison"] == comp and c["complete"]]
        for chip in ("TPU", "A100"):
            mine = [c for c in pool if c["chip"] == chip]
            for name, _ in THRESHOLDS:
                best = tp.fastest([c for c in mine if c[name]], lambda c: c["mean_s_per_scan"])
                by_thr.append(_sel_row(comp, chip, "threshold", name, best))
            for dtype, prec in (
                ("fp32", "default"),
                ("fp32", "high"),
                ("fp32", "highest"),
                ("bf16", "default"),
            ):
                best = tp.fastest(
                    [c for c in mine if c["dtype"] == dtype and c["precision"] == prec],
                    lambda c: c["mean_s_per_scan"],
                )
                by_label.append(_sel_row(comp, chip, "label", f"{dtype} {prec}", best))
    return by_thr, by_label


def _sel_row(comp, chip, kind, criterion, best) -> dict:
    row = {"comparison": comp, "chip": chip, "selection": kind, "criterion": criterion}
    if best is None:
        row["config"] = "none measured / none eligible"
        return row
    for k in (
        "config",
        "dtype",
        "precision",
        "sw_batch_size",
        "arithmetic",
        "scans",
        "sessions",
        "mean_s_per_scan",
        "per_scan_median_s_min",
        "per_scan_median_s_max",
        "timed_min_s",
        "timed_max_s",
        "aggregate_scans_per_s",
        "aggregate_scans_per_hour_equiv",
        "aggregate_windows_per_s",
        "worst_voxels_vs_cpu",
        "worst_pct_vs_cpu",
        "first_call_s_max",
        "first_call_s_min",
    ):
        row[k] = best[k]
    return row


def exp2_compare(selected: list[dict]) -> list[dict]:
    out = []
    idx = {(s["comparison"], s["selection"], s["criterion"], s["chip"]): s for s in selected}
    for (comp, kind, crit, chip), s in idx.items():
        if chip != "TPU":
            continue
        a = idx[(comp, kind, crit, "A100")]
        row = {
            "comparison": comp,
            "selection": kind,
            "criterion": crit,
            "tpu_config": s["config"],
            "a100_config": a["config"],
        }
        if "mean_s_per_scan" not in s or "mean_s_per_scan" not in a:
            row["result"] = "not comparable: a chip has no eligible measured configuration"
            out.append(row)
            continue
        d = tp.classify_difference(
            s["mean_s_per_scan"],
            a["mean_s_per_scan"],
            (s["timed_min_s"], s["timed_max_s"]),
            (a["timed_min_s"], a["timed_max_s"]),
        )
        row.update(
            {
                "tpu_s_per_scan": s["mean_s_per_scan"],
                "a100_s_per_scan": a["mean_s_per_scan"],
                "tpu_scans_per_hour_equiv": s["aggregate_scans_per_hour_equiv"],
                "a100_scans_per_hour_equiv": a["aggregate_scans_per_hour_equiv"],
                "tpu_worst_voxels": s["worst_voxels_vs_cpu"],
                "a100_worst_voxels": a["worst_voxels_vs_cpu"],
                "faster": d.faster,
                "ratio": g(d.ratio, 4),
                "label": d.label,
                "result": "measured",
            }
        )
        out.append(row)
    return out


def amortized(selected: list[dict], configs: list[dict]) -> list[dict]:
    """Compile-amortized throughput for comparison (A) selections (derived estimates)."""
    by_cfg = {(c["comparison"], c["config"]): c for c in configs}
    seen, out = set(), []
    for s in selected:
        if s["comparison"] != "A" or "mean_s_per_scan" not in s:
            continue
        key = s["config"]
        if key in seen:
            continue
        seen.add(key)
        c = by_cfg[("A", key)]
        warm, first = c["mean_s_per_scan"], c["first_call_s_max"]
        for scen in (tp.COMPILE_ONCE, tp.COLD_EVERY_RUN):
            for n in N_SCANS:
                total = tp.amortized_total_s(n, first, warm, scen)
                out.append(
                    {
                        "config": key,
                        "chip": c["chip"],
                        "scenario": scen,
                        "primary": scen == tp.COMPILE_ONCE,
                        "n_scans": n,
                        "first_call_s_used": first,
                        "first_call_s_min_observed": c["first_call_s_min"],
                        "warm_s_per_scan": warm,
                        "total_s": g(total),
                        "mean_s_per_scan": g(total / n),
                        "aggregate_scans_per_s": g(n / total),
                        "aggregate_scans_per_hour_equiv": g(3600 * n / total),
                        "warm_scans_per_hour_equiv": g(3600 / warm),
                        "share_of_time_in_first_call": g(first / total, 4)
                        if scen == tp.COMPILE_ONCE
                        else 1.0,
                        "kind": "derived estimate (not a measured sustained rate)",
                    }
                )
    return out


# --------------------------------------------------------------------------- Experiment 3

MODELS = ["segresnet", "swinunetr12", "swinunetr24", "swinunetr48", "unetr", "unest"]
SETTINGS = [("fp32", "highest"), ("fp32", "high"), ("fp32", "default"), ("bf16", "default")]
EXP3_DIRS = {
    "TPU": RES / "arch-pilot-20261127-10c2263",
    "A100": RES / "carc-a100-arch-pilot-20261203-10a1189",
}
EXP3_THRESHOLDS = (1e-3, 1e-4)


def exp3_rows() -> list[dict]:
    rows = []
    for chip, d in EXP3_DIRS.items():
        summ = {(r["model"], r["dtype"], r["precision"]): r for r in read_csv(d / "summary.csv")}
        for m in MODELS:
            for dtype, prec in SETTINGS:
                p = d / m / f"{dtype}-{prec}" / "result.json"
                r = read_json(p)
                times = [tp.ms_to_s(t) for t in r["times_ms"]]
                med = median(times)
                check("exp3 median", rel(p), "median_ms", med * 1000, r["median_ms"], rel_tol=1e-9)
                check(
                    "exp3 summary.csv median (2 decimals)",
                    rel(d / "summary.csv"),
                    f"{m},{dtype},{prec}.median_ms",
                    med * 1000,
                    float(summ[(m, dtype, prec)]["median_ms"]),
                    abs_tol=0.005,
                )
                gfl = r["flops"]["total_gflops"]
                rows.append(
                    {
                        "chip": chip,
                        "model": m,
                        "dtype": dtype,
                        "precision": prec,
                        "timed_calls": len(times),
                        "sessions": 1,
                        "median_ms": g(med * 1000),
                        "min_ms": g(min(times) * 1000),
                        "max_ms": g(max(times) * 1000),
                        "windows_per_s": g(tp.per_second(1, med)),
                        "windows_per_s_min": g(tp.per_second(1, max(times))),
                        "windows_per_s_max": g(tp.per_second(1, min(times))),
                        "first_call_s": g(r["first_call_s"]),
                        "gflops_per_window": g(gfl),
                        "achieved_tflops": g(gfl / med / 1000, 4),
                        "rel_l2_vs_cpu_fp32": g(r["error_vs_cpu_fp32"]["rel_l2"], 4),
                        "scope": "network only, batch 1, no stitching"
                        + ("" if m == "unest" else ", random weights"),
                        "source": rel(p),
                    }
                )
    return rows


def exp3_compare(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    idx = {(r["chip"], r["model"], r["dtype"], r["precision"]): r for r in rows}
    by_label, by_thr = [], []
    for m in MODELS:
        for dtype, prec in SETTINGS:
            t, a = idx[("TPU", m, dtype, prec)], idx[("A100", m, dtype, prec)]
            by_label.append(_exp3_pair(m, f"{dtype} {prec}", t, a))
        for thr in EXP3_THRESHOLDS:
            picks = {}
            for chip in ("TPU", "A100"):
                cands = [
                    idx[(chip, m, dt, p)]
                    for dt, p in SETTINGS
                    if idx[(chip, m, dt, p)]["rel_l2_vs_cpu_fp32"] < thr
                ]
                picks[chip] = tp.fastest(cands, lambda r: r["median_ms"])
            row = _exp3_pair(m, f"rel L2 < {thr:g}", picks["TPU"], picks["A100"])
            by_thr.append(row)
    return by_label, by_thr


def _exp3_pair(model, criterion, t, a) -> dict:
    row = {"model": model, "criterion": criterion}
    for chip, r in (("tpu", t), ("a100", a)):
        if r is None:
            row[f"{chip}_setting"] = "none eligible"
            continue
        row.update(
            {
                f"{chip}_setting": f"{r['dtype']} {r['precision']}",
                f"{chip}_median_ms": r["median_ms"],
                f"{chip}_range_ms": f"{r['min_ms']}-{r['max_ms']}",
                f"{chip}_windows_per_s": r["windows_per_s"],
                f"{chip}_rel_l2": r["rel_l2_vs_cpu_fp32"],
            }
        )
    if t is None or a is None:
        row["label"] = "not comparable"
        return row
    d = tp.classify_difference(
        t["median_ms"], a["median_ms"], (t["min_ms"], t["max_ms"]), (a["min_ms"], a["max_ms"])
    )
    row.update(
        {
            "faster": d.faster,
            "ratio": g(d.ratio, 4),
            "label": d.label,
            "sessions_per_chip": 1,
            "timed_calls_per_chip": 20,
        }
    )
    return row


# --------------------------------------------------------------------------- SVG charts

TPU_C, A100_C, GRID, TXT, SUB = "#1a73e8", "#76b900", "#d0d7de", "#1f2328", "#59636e"


def _svg(w, h, title, body) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" '
        f'height="{h}" font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif">\n'
        f'<title>{title}</title>\n<rect width="{w}" height="{h}" fill="#ffffff"/>\n'
        + "\n".join(body)
        + "\n</svg>\n"
    )


def _t(x, y, s, size=12, color=TXT, anchor="start", weight="normal"):
    s = s.replace("&", "&amp;").replace("<", "&lt;")
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
        f'text-anchor="{anchor}" font-weight="{weight}">{s}</text>'
    )


def chart_exp1(best: list[dict]) -> str:
    import math

    series = [
        ("TPU v6e-1, default", "cloud-v6e-20261119-width-e90a44e", "default", TPU_C, ""),
        ("TPU v6e-1, highest", "cloud-v6e-20261119-width-e90a44e", "highest", TPU_C, "6 4"),
        ("A100 Colab, default", "colab-a100-20261119-width", "default", A100_C, ""),
        ("A100 Colab, highest", "colab-a100-20261119-width", "highest", A100_C, "6 4"),
    ]
    pts = {}
    for label, sess, prec, *_ in series:
        pts[label] = sorted(
            (b["width"], b["patches_per_s"])
            for b in best
            if b["session"] == sess
            and b["framework"] == "jax"
            and b["dtype"] == "fp32"
            and b["matmul_precision"] == prec
            and b["status"] == "ok"
        )
    carc = sorted(
        (b["width"], b["patches_per_s"], b["matmul_precision"])
        for b in best
        if b["session"] == "carc-a100-20261130-459e320"
        and b["framework"] == "jax"
        and b["status"] == "ok"
        and b["matmul_precision"] in ("default", "highest")
    )
    W, H, L, R, T, B = 760, 420, 90, 200, 60, 60
    lo, hi = 3e3, 3e5
    xs = {1: 0, 2: 1, 4: 2, 8: 3}

    def X(w):
        return L + xs[w] * (W - L - R) / 3

    def Y(v):
        return T + (math.log10(hi) - math.log10(v)) / (math.log10(hi) - math.log10(lo)) * (
            H - T - B
        )

    body = [
        _t(
            20,
            28,
            "Experiment 1: patches per second by CNN width (JAX, fp32, best batch)",
            16,
            weight="600",
        ),
        _t(
            20,
            46,
            "Lines: Colab A100 and TPU sweep (2026-11-19). Diamonds: CARC A100 with "
            "the same software as the TPU (run 1).",
            11,
            SUB,
        ),
    ]
    for v in (3e3, 1e4, 3e4, 1e5, 3e5):
        body.append(
            f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}"/>'
        )
        body.append(_t(L - 8, Y(v) + 4, f"{v:,.0f}", 11, SUB, "end"))
    for w in xs:
        body.append(_t(X(w), H - B + 20, f"{w}x", 12, SUB, "middle"))
    body.append(
        _t(
            (L + W - R) / 2,
            H - 14,
            "CNN width (numerical agreement measured at 1x only)",
            11,
            SUB,
            "middle",
        )
    )
    for i, (label, _, _, color, dash) in enumerate(series):
        p = pts[label]
        d = " ".join(f"{X(w):.1f},{Y(v):.1f}" for w, v in p)
        body.append(
            f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="2.5" '
            f'stroke-dasharray="{dash}"/>'
        )
        for w, v in p:
            body.append(f'<circle cx="{X(w):.1f}" cy="{Y(v):.1f}" r="3.5" fill="{color}"/>')
        y = T + 10 + i * 22
        body.append(
            f'<line x1="{W - R + 20}" x2="{W - R + 50}" y1="{y}" y2="{y}" '
            f'stroke="{color}" stroke-width="2.5" stroke-dasharray="{dash}"/>'
        )
        body.append(_t(W - R + 56, y + 4, label, 11))
    for w, v, _prec in carc:
        x, y = X(w), Y(v)
        body.append(
            f'<path d="M{x:.1f},{y - 6:.1f} L{x + 6:.1f},{y:.1f} L{x:.1f},{y + 6:.1f} '
            f'L{x - 6:.1f},{y:.1f} Z" fill="#ffffff" stroke="{A100_C}" stroke-width="2"/>'
        )
    y = T + 10 + 4 * 22
    body.append(
        f'<path d="M{W - R + 35},{y - 6} L{W - R + 41},{y} L{W - R + 35},{y + 6} '
        f'L{W - R + 29},{y} Z" fill="#ffffff" stroke="{A100_C}" stroke-width="2"/>'
    )
    body.append(_t(W - R + 56, y + 4, "A100 CARC", 11))
    return _svg(W, H, "Experiment 1 patches per second by CNN width", body)


def _bars(title, subtitle, groups, unit, W=760, note=""):
    """Horizontal grouped bars: groups = [(label, [(series_label, value, color, text), ...])]."""
    row_h, gap = 22, 18
    H = 80 + sum(len(b) * row_h + gap for _, b in groups) + 30
    vmax = max(v for _, b in groups for _, v, _, _ in b if v is not None)
    L, R = 250, 150
    body = [_t(20, 28, title, 16, weight="600"), _t(20, 46, subtitle, 11, SUB)]
    y = 70
    for label, bars in groups:
        body.append(_t(20, y + 15, label, 12, weight="600"))
        for sl, v, color, txt in bars:
            body.append(_t(L - 8, y + 15, sl, 11, SUB, "end"))
            if v is None:
                body.append(_t(L, y + 15, txt, 11, SUB))
            else:
                w = (W - L - R) * v / vmax
                body.append(
                    f'<rect x="{L}" y="{y + 3}" width="{w:.1f}" height="{row_h - 6}" '
                    f'rx="3" fill="{color}" fill-opacity="0.85"/>'
                )
                body.append(_t(L + w + 6, y + 15, txt, 11))
            y += row_h
        y += gap
    body.append(_t(20, H - 14, note or unit, 10, SUB))
    return _svg(W, H, title, body)


def chart_exp2(by_thr: list[dict]) -> str:
    groups = []
    for comp, _desc in (
        ("A", "A: best available (TPU 1, A100 4 windows/batch), 6 scans"),
        ("B", "B: both 1 window/batch, pilot scan only"),
    ):
        for name, _ in THRESHOLDS:
            bars = []
            for chip, color in (("TPU", TPU_C), ("A100", A100_C)):
                s = next(
                    x
                    for x in by_thr
                    if x["comparison"] == comp and x["chip"] == chip and x["criterion"] == name
                )
                v = s.get("aggregate_scans_per_hour_equiv")
                txt = (
                    f"{v:,.0f}/h ({s['dtype']} {s['precision']}, sw{s['sw_batch_size']})"
                    if v
                    else "none eligible"
                )
                bars.append((chip, v, color, txt))
            groups.append((f"{comp} {name}", bars))
    return _bars(
        "Experiment 2: whole-brain UNesT, equivalent scans per hour by agreement",
        "Fastest measured eligible configuration per chip. Agreement = voxels differing "
        "from the CPU fp32 output (worst scan), not clinical accuracy.",
        groups,
        "scans/hour",
        note="Derived from warm medians (3,600 / s per scan); excludes "
        "compilation. Sources: results/throughput-analysis-20261206/exp2_by_threshold.csv",
    )


def chart_exp3(by_label, by_thr) -> str:
    groups = []
    names = {
        "segresnet": "SegResNet",
        "swinunetr12": "SwinUNETR-12",
        "swinunetr24": "SwinUNETR-24",
        "swinunetr48": "SwinUNETR-48",
        "unetr": "UNETR",
        "unest": "UNesT",
    }
    for m in MODELS:
        bars = []
        for crit, rows, tag in (
            ("fp32 default", by_label, "default"),
            ("rel L2 < 0.0001", by_thr, "<1e-4"),
        ):
            r = next(x for x in rows if x["model"] == m and x["criterion"] == crit)
            for chip, color in (("tpu", TPU_C), ("a100", A100_C)):
                v = r.get(f"{chip}_windows_per_s")
                txt = f"{v:.1f}/s ({r.get(f'{chip}_setting')})" if v else "none eligible"
                bars.append((f"{chip.upper()} {tag}", v, color, txt))
        groups.append((names[m], bars))
    return _bars(
        "Experiment 3: windows per second, network only, batch 1",
        "Default precision, and the fastest setting with relative L2 error below 1e-4. "
        "One session per chip; 20 timed calls each.",
        groups,
        "windows/s",
        note="Sources: results/throughput-analysis-20261206/exp3_by_label.csv, "
        "exp3_by_threshold.csv",
    )


def chart_amortized(rows: list[dict], by_thr: list[dict]) -> str:
    import math

    want = [
        (s["config"], s["chip"])
        for s in by_thr
        if s["comparison"] == "A" and s["criterion"] == "<=0.003% voxels" and "mean_s_per_scan" in s
    ]
    W, H, L, R, T, B = 760, 400, 90, 230, 60, 60
    lo, hi = 1.0, 2000.0

    def X(n):
        return L + math.log10(n) / 3 * (W - L - R)

    def Y(v):
        return T + (math.log10(hi) - math.log10(v)) / (math.log10(hi) - math.log10(lo)) * (
            H - T - B
        )

    body = [
        _t(
            20,
            28,
            "Compile-amortized UNesT throughput at <=0.003% voxels (derived)",
            16,
            weight="600",
        ),
        _t(
            20,
            46,
            "Equivalent scans per hour for N sequential scans, (A) configurations. "
            "Solid: compile once. Dashed: cold compile every scan.",
            11,
            SUB,
        ),
    ]
    for v in (1, 10, 100, 1000):
        body.append(
            f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}"/>'
        )
        body.append(_t(L - 8, Y(v) + 4, f"{v:,}", 11, SUB, "end"))
    for n in N_SCANS:
        body.append(_t(X(n), H - B + 20, f"{n:,}", 11, SUB, "middle"))
    body.append(_t((L + W - R) / 2, H - 14, "Scans processed (N)", 11, SUB, "middle"))
    li = 0
    for cfg, chip in want:
        color = TPU_C if chip == "TPU" else A100_C
        for scen, dash in ((tp.COMPILE_ONCE, ""), (tp.COLD_EVERY_RUN, "6 4")):
            p = [
                (r["n_scans"], r["aggregate_scans_per_hour_equiv"])
                for r in rows
                if r["config"] == cfg and r["scenario"] == scen
            ]
            d = " ".join(f"{X(n):.1f},{Y(v):.1f}" for n, v in p)
            body.append(
                f'<polyline points="{d}" fill="none" stroke="{color}" '
                f'stroke-width="2.5" stroke-dasharray="{dash}"/>'
            )
            y = T + 10 + li * 22
            body.append(
                f'<line x1="{W - R + 15}" x2="{W - R + 45}" y1="{y}" y2="{y}" '
                f'stroke="{color}" stroke-width="2.5" stroke-dasharray="{dash}"/>'
            )
            body.append(
                _t(
                    W - R + 50,
                    y + 4,
                    f"{cfg.split(' sw')[0]} ({'once' if scen == tp.COMPILE_ONCE else 'cold'})",
                    10,
                )
            )
            li += 1
    return _svg(W, H, "Compile-amortized UNesT throughput (derived)", body)


# --------------------------------------------------------------------------- writing


def write_csv(path: Path, rows: list[dict]):
    cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})
    path.write_text(buf.getvalue())


def md_table(rows: list[dict], cols: list[str]) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append(
            "| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |"
        )
    return "\n".join(out)


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    INPUTS.clear()
    VALIDATION.clear()
    EXCLUDED.clear()

    e1 = exp1_rows()
    e1b = exp1_best(e1)
    e1c = exp1_comparisons(e1b)
    e2 = exp2_rows()
    e2c = exp2_configs(e2)
    thr, lab = exp2_select(e2c)
    e2cmp = exp2_compare(thr + lab)
    am = amortized(thr, e2c)
    e3 = exp3_rows()
    e3l, e3t = exp3_compare(e3)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "exp1_throughput": e1,
        "exp1_best": e1b,
        "exp1_comparison": e1c,
        "exp2_scans": e2,
        "exp2_configs": e2c,
        "exp2_by_threshold": thr,
        "exp2_by_label": lab,
        "exp2_comparison": e2cmp,
        "exp3_throughput": e3,
        "exp3_by_label": e3l,
        "exp3_by_threshold": e3t,
        "amortized": am,
        "validation": VALIDATION,
        "exclusions": EXCLUDED,
    }
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", rows)
    meta = {
        "generator": "scripts/throughput_analysis.py",
        "units": {
            "time": "seconds unless the column says ms",
            "throughput": "items per second; "
            "*_per_hour_equiv = 3600 x per-second rate (derived, not sustained)",
        },
        "thresholds_exp2": [t for t, _ in THRESHOLDS],
        "thresholds_exp3_rel_l2": list(EXP3_THRESHOLDS),
        "n_scans_amortized": list(N_SCANS),
        "validation_summary": {
            s: sum(v["status"] == s for v in VALIDATION)
            for s in sorted({v["status"] for v in VALIDATION})
        },
    }
    (out / "throughput.json").write_text(
        json.dumps({"meta": meta, **tables}, indent=1, sort_keys=True) + "\n"
    )
    (out / "exp1_throughput.svg").write_text(chart_exp1(e1b))
    (out / "exp2_thresholds.svg").write_text(chart_exp2(thr))
    (out / "exp3_windows.svg").write_text(chart_exp3(e3l, e3t))
    (out / "amortization.svg").write_text(chart_amortized(am, thr))

    INPUTS.discard(out)
    lines = []
    for p in sorted(INPUTS, key=rel):
        lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel(p)}")
    (out / "inputs.sha256").write_text("\n".join(lines) + "\n")

    write_tables_md(out, e1c, e2c, thr, lab, e2cmp, am, e3l, e3t, meta)
    return out


def write_tables_md(out, e1c, e2c, thr, lab, e2cmp, am, e3l, e3t, meta):
    prim = [r for r in e1c if r["evidence"].startswith("primary")]
    parts = [
        "# Throughput tables (generated)",
        "",
        "Generated by `scripts/throughput_analysis.py` from committed results; do not edit by "
        "hand. Methods, assumptions and limitations are in `README.md`. Every row's source "
        "file is in the matching CSV (`source`, `*_source`, `timing_source`, "
        "`agreement_source`).",
        "",
        f"Validation: {meta['validation_summary']} (`validation.csv`).",
        "",
        "## Experiment 1: TPU vs A100, same software (primary)",
        "",
        md_table(
            prim,
            [
                "framework",
                "width",
                "dtype",
                "matmul_precision",
                "tpu_session",
                "a100_session",
                "tpu_batch",
                "a100_batch",
                "tpu_patches_per_s",
                "a100_patches_per_s",
                "faster",
                "ratio",
                "label",
                "numerics_validated_both",
            ],
        ),
        "",
        "Supporting comparisons (Colab, other JAX version) are in `exp1_comparison.csv`.",
        "",
        "## Experiment 2: configurations",
        "",
        md_table(
            e2c,
            [
                "comparison",
                "config",
                "complete",
                "scans",
                "sessions",
                "mean_s_per_scan",
                "per_scan_median_s_min",
                "per_scan_median_s_max",
                "aggregate_scans_per_hour_equiv",
                "aggregate_windows_per_s",
                "worst_voxels_vs_cpu",
                "worst_pct_vs_cpu",
                "<=0.03% voxels",
                "<=0.003% voxels",
                "<=20 voxels",
                "first_call_s_max",
            ],
        ),
        "",
        "## Experiment 2: fastest eligible configuration, by threshold and by label",
        "",
        md_table(
            e2cmp,
            [
                "comparison",
                "selection",
                "criterion",
                "tpu_config",
                "a100_config",
                "tpu_s_per_scan",
                "a100_s_per_scan",
                "tpu_worst_voxels",
                "a100_worst_voxels",
                "faster",
                "ratio",
                "label",
                "result",
            ],
        ),
        "",
        "## Compile-amortized throughput, comparison A (derived estimates)",
        "",
        md_table(
            [r for r in am if r["n_scans"] in (1, 6, 100, 1000)],
            [
                "config",
                "scenario",
                "n_scans",
                "first_call_s_used",
                "warm_s_per_scan",
                "total_s",
                "mean_s_per_scan",
                "aggregate_scans_per_hour_equiv",
                "share_of_time_in_first_call",
            ],
        ),
        "",
        "## Experiment 3: by precision label",
        "",
        md_table(
            e3l,
            [
                "model",
                "criterion",
                "tpu_median_ms",
                "tpu_range_ms",
                "tpu_windows_per_s",
                "a100_median_ms",
                "a100_range_ms",
                "a100_windows_per_s",
                "faster",
                "ratio",
                "label",
            ],
        ),
        "",
        "## Experiment 3: by relative L2 error threshold",
        "",
        md_table(
            e3t,
            [
                "model",
                "criterion",
                "tpu_setting",
                "tpu_median_ms",
                "tpu_range_ms",
                "tpu_rel_l2",
                "a100_setting",
                "a100_median_ms",
                "a100_range_ms",
                "a100_rel_l2",
                "faster",
                "ratio",
                "label",
            ],
        ),
        "",
    ]
    (out / "TABLES.md").write_text("\n".join(parts))


if __name__ == "__main__":
    print(main())
