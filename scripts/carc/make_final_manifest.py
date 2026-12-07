"""Write ``final_manifest.json``: every step of the final CARC job, in the order it runs.

    python scripts/carc/make_final_manifest.py            # writes scripts/carc/final_manifest.json
    python scripts/carc/make_final_manifest.py --budget   # prints the time and SU budget

Placeholders filled in by ``final_driver.py``: {PY} the venv's Python, {REPO} the workspace's
repository (every step runs there), {RES} the results root, {OUT} this step's own result
directory, {SCANS} the ds000114 scans, {NSYS}/{NCU} the Nsight paths found by the probe.

Order (the approved plan): 0 checks, metadata and weight export; 1 Task 4A; 2-3 Task 4B (width
numerics and the width-2/4 sweep); 5 profiling; 4 batch scalability; 6 compiled PyTorch at
width 8; then the driver's final preservation. Stages 0-3 are essential and always run before
any optional step; optional steps run only while time is left (see the driver).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALL = ["primary", "reduced", "essential"]
OPTIONAL = ["primary", "reduced"]
PRIMARY = ["primary"]
PRECISIONS = ("default", "high", "highest")
SCANS = ["pilot"] + [f"sub-0{i}" for i in range(1, 6)]
PY = "{PY}"
STITCH = [PY, "scripts/stitch_test.py", "--device", "cuda", "--variant", "monai_buf1"]
ARCH = [PY, "scripts/arch_pilot.py", "--device", "cuda"]
BENCH = [PY, "-m", "mri_tpu_bench", "bench", "--device", "cuda"]
ALL_BATCHES = ["--batch-sizes", "250", "1000", "2000", "10000", "--repeats", "10", "--warmup", "2"]

PROFILES = {
    "primary": {"mem_gb": 64, "time": "03:00:00", "note": "all stages"},
    "reduced": {"mem_gb": 32, "time": "03:00:00", "note": "all but Stage 6"},
    "essential": {"mem_gb": 32, "time": "02:00:00", "note": "Stages 0-3 only"},
}
SU_PER_MIN = {64: 8 + 4 + 64 / 4, 32: 8 + 4 + 32 / 4}  # A100 + 4 CPUs + memory per 4 GB


def step(sid, stage, cmd, *, est, timeout, essential, profiles, title, **kw) -> dict:
    s = {
        "id": sid,
        "stage": stage,
        "title": title,
        "essential": essential,
        "profiles": profiles,
        "est_s": est,
        "timeout_s": timeout,
        "cmd": cmd,
        "depends_on": kw.pop("depends_on", ["S0-verify"]),
    }
    s.update(kw)
    return s


def scan_args(scan: str) -> list[str]:
    return [] if scan == "pilot" else ["--scan", "{SCANS}/" + f"{scan}_ses-test_T1w.nii.gz"]


def build() -> dict:
    steps = []
    add = steps.append
    # ---------------------------------------------------------------- 0: checks, metadata
    add(
        step(
            "S0-meta",
            "S0",
            [PY, "scripts/carc/final_checks.py", "meta", "--out", "{OUT}"],
            est=60,
            timeout=600,
            essential=True,
            profiles=ALL,
            depends_on=[],
            title="hardware, software, Slurm and cgroup metadata",
        )
    )
    add(
        step(
            "S0-verify",
            "S0",
            [
                PY,
                "scripts/carc/final_checks.py",
                "verify",
                "--repo",
                "{REPO}",
                "--scans",
                "{SCANS}",
                "--out",
                "{OUT}",
            ],
            est=60,
            timeout=900,
            essential=True,
            profiles=ALL,
            depends_on=[],
            critical=True,
            title="checksums, pinned versions, Python.h, compiler, import path",
        )
    )
    for where, env in (("gpu", {}), ("cpu", {"JAX_PLATFORMS": "cpu"})):
        cmd = [
            "bash",
            "-c",
            " && ".join(
                f"{PY} -m mri_tpu_bench export-weights --width {w} --out {{OUT}}/width{w}.npz"
                for w in (2, 4, 8)
            ),
        ]
        add(
            step(
                f"S0-weights-{where}",
                "S0",
                cmd,
                est=60,
                timeout=600,
                essential=True,
                profiles=ALL,
                env=env,
                title=f"export-weights --width 2/4/8 on the {where.upper()} backend "
                + ("(as run 2 did)" if where == "gpu" else "(as the shared files were made)"),
            )
        )
        add(
            step(
                f"S0-weights-compare-{where}",
                "S0",
                [
                    PY,
                    "scripts/carc/final_checks.py",
                    "weights-compare",
                    "--a",
                    "{RES}/S0/" + f"S0-weights-{where}",
                    "--b",
                    "{REPO}/weights",
                    "--out",
                    "{OUT}",
                ],
                est=20,
                timeout=300,
                essential=True,
                profiles=ALL,
                depends_on=[f"S0-weights-{where}"],
                title=f"{where.upper()} export vs the shared weight files: hashes, max diff",
            )
        )
    add(
        step(
            "S0-prof-probe",
            "S0",
            [PY, "scripts/carc/final_checks.py", "probe-profilers", "--out", "{OUT}"],
            est=120,
            timeout=900,
            essential=False,
            profiles=OPTIONAL,
            title="torch.profiler CUDA activity; nsys/ncu paths and counter permission",
        )
    )

    # ---------------------------------------------------------------- 1: Task 4A
    for prec in ("highest", "high", "default"):
        for scan in SCANS:
            add(
                step(
                    f"S1-{scan}-sw1-{prec}",
                    "S1",
                    STITCH
                    + [
                        "--sw-batch-size",
                        "1",
                        "--dtype",
                        "fp32",
                        "--precision",
                        prec,
                        "--volumes",
                        "3",
                        "--record-memory",
                        *scan_args(scan),
                        "--out",
                        "{OUT}",
                    ],
                    est=150 if prec == "highest" else 80,
                    timeout=900 if prec == "highest" else 600,
                    essential=True,
                    profiles=ALL,
                    title=f"Task 4A: UNesT {scan}, monai_buf1, 1 window/batch, fp32 {prec}",
                )
            )

    # ---------------------------------------------------------------- 2-3: Task 4B
    for w in (2, 4):
        for prec in PRECISIONS:
            add(
                step(
                    f"S3-jax-w{w}-{prec}",
                    "S3",
                    BENCH
                    + [
                        "--framework",
                        "jax",
                        "--weights",
                        f"weights/width{w}.npz",
                        *ALL_BATCHES,
                        "--dtypes",
                        "fp32",
                        "--matmul-precision",
                        prec,
                        "--out",
                        "{OUT}",
                    ],
                    est=180 if (w == 4 and prec == "highest") else 120,
                    timeout=1200,
                    essential=True,
                    profiles=ALL,
                    title=f"width sweep: JAX width {w}, fp32 {prec}, outputs saved",
                )
            )
    add(
        step(
            "S3-anchor-jax-w1-default",
            "S3",
            BENCH
            + [
                "--framework",
                "jax",
                *ALL_BATCHES,
                "--dtypes",
                "fp32",
                "--matmul-precision",
                "default",
                "--out",
                "{OUT}",
            ],
            est=120,
            timeout=1200,
            essential=True,
            profiles=ALL,
            title="anchor: JAX width 1 default, as run 2 (comparability across sessions)",
        )
    )
    add(
        step(
            "S2-anchor-jax-w8-highest",
            "S2",
            BENCH
            + [
                "--framework",
                "jax",
                "--weights",
                "weights/width8.npz",
                "--batch-sizes",
                "2000",
                "--repeats",
                "10",
                "--warmup",
                "2",
                "--dtypes",
                "fp32",
                "--matmul-precision",
                "highest",
                "--out",
                "{OUT}",
            ],
            est=150,
            timeout=1200,
            essential=True,
            profiles=ALL,
            title="anchor: JAX width 8 highest, batch 2,000 (A100's fastest in run 2), "
            "shared weights",
        )
    )

    # ---------------------------------------------------------------- 5: profiling
    def prof(sid, cmd, est, title, timeout=900, requires=()):
        add(
            step(
                sid,
                "S5",
                cmd,
                est=est,
                timeout=timeout,
                essential=False,
                profiles=OPTIONAL,
                requires=list(requires),
                title=title,
            )
        )

    prof(
        "S5-wb-unest-sw4-default-torchprof",
        STITCH
        + [
            "--sw-batch-size",
            "4",
            "--precision",
            "default",
            "--volumes",
            "1",
            "--profile-dir",
            "{OUT}/torchprof",
            "--out",
            "{OUT}",
        ],
        180,
        "whole-brain UNesT (pilot, buf1, 4/batch, default): torch.profiler",
    )
    prof(
        "S5-wb-unest-sw1-highest-torchprof",
        STITCH
        + [
            "--sw-batch-size",
            "1",
            "--precision",
            "highest",
            "--volumes",
            "1",
            "--profile-dir",
            "{OUT}/torchprof",
            "--out",
            "{OUT}",
        ],
        240,
        "whole-brain UNesT (pilot, buf1, 1/batch, highest): torch.profiler",
    )
    for model in ("unest", "swinunetr48"):
        for prec in ("highest", "default"):
            prof(
                f"S5-net-{model}-{prec}-torchprof",
                ARCH
                + [
                    "--model",
                    model,
                    "--precision",
                    prec,
                    "--repeats",
                    "10",
                    "--profile-dir",
                    "{OUT}/torchprof",
                    "--out",
                    "{OUT}",
                ],
                150,
                f"{model} network only, one window, {prec}: torch.profiler",
            )
    prof(
        "S5-wb-unest-sw4-default-nsys",
        [
            "{NSYS}",
            "profile",
            "-t",
            "cuda,nvtx,osrt",
            "--cuda-memory-usage=true",
            "-o",
            "{OUT}/nsys",
        ]
        + STITCH
        + [
            "--sw-batch-size",
            "4",
            "--precision",
            "default",
            "--volumes",
            "1",
            "--nvtx",
            "--out",
            "{OUT}/run",
        ],
        300,
        "whole-brain UNesT under Nsight Systems",
        timeout=1200,
        requires=["probe:nsys_ok"],
    )
    for model in ("unest", "swinunetr48"):
        prof(
            f"S5-net-{model}-highest-nsys",
            [
                "{NSYS}",
                "profile",
                "-t",
                "cuda,nvtx,osrt",
                "--cuda-memory-usage=true",
                "-o",
                "{OUT}/nsys",
            ]
            + ARCH
            + [
                "--model",
                model,
                "--precision",
                "highest",
                "--repeats",
                "10",
                "--nvtx",
                "--out",
                "{OUT}/run",
            ],
            200,
            f"{model} network only under Nsight Systems",
            timeout=1200,
            requires=["probe:nsys_ok"],
        )
    for model in ("unest", "swinunetr48"):
        prof(
            f"S5-net-{model}-highest-ncu",
            [
                "{NCU}",
                "--set",
                "roofline",
                "--nvtx",
                "--nvtx-include",
                "network/",
                "--launch-skip",
                "50",
                "--launch-count",
                "25",
                "-o",
                "{OUT}/ncu",
            ]
            + ARCH
            + [
                "--model",
                model,
                "--precision",
                "highest",
                "--repeats",
                "3",
                "--nvtx",
                "--out",
                "{OUT}/run",
            ],
            600,
            f"{model} network only: Nsight Compute roofline, 25 kernels",
            timeout=1500,
            requires=["probe:ncu_counters_ok"],
        )
    for w in (1, 8):
        weights = [] if w == 1 else ["--weights", "weights/width8.npz"]
        prof(
            f"S5-cnn-w{w}-default-jaxprof",
            BENCH
            + [
                "--framework",
                "jax",
                *weights,
                "--batch-sizes",
                "2000",
                "--repeats",
                "3",
                "--warmup",
                "2",
                "--dtypes",
                "fp32",
                "--matmul-precision",
                "default",
                "--profile-dir",
                "{OUT}/xprof",
                "--out",
                "{OUT}/bench",
            ],
            150,
            f"controlled CNN width {w}, default, batch 2,000: JAX profiler trace",
        )

    # ---------------------------------------------------------------- 4: batch scalability
    def scal(sid, cmd, est, title):
        add(
            step(
                sid,
                "S4",
                cmd,
                est=est,
                timeout=900,
                essential=False,
                profiles=OPTIONAL,
                title=title,
            )
        )

    for sw, prec in [
        (2, "default"),
        (8, "default"),
        (2, "highest"),
        (8, "highest"),
        (2, "high"),
        (4, "high"),
        (8, "high"),
    ]:
        scal(
            f"S4-wb-pilot-sw{sw}-{prec}",
            STITCH
            + [
                "--sw-batch-size",
                str(sw),
                "--dtype",
                "fp32",
                "--precision",
                prec,
                "--volumes",
                "3",
                "--record-memory",
                "--out",
                "{OUT}",
            ],
            150 if prec == "highest" else 100,
            f"whole-brain UNesT pilot, buf1, {sw} windows/batch, fp32 {prec}",
        )
    for prec in ("highest", "default"):
        for model in ("unest", "swinunetr48"):
            for b in (2, 4, 8):
                scal(
                    f"S4-arch-{model}-{prec}-b{b}",
                    ARCH
                    + [
                        "--model",
                        model,
                        "--precision",
                        prec,
                        "--windows",
                        str(b),
                        "--batch",
                        str(b),
                        "--repeats",
                        "20",
                        "--record-memory",
                        "--out",
                        "{OUT}",
                    ],
                    150,
                    f"{model} network only, {b} windows/call, fp32 {prec}",
                )
    for prec in ("default", "highest"):
        scal(
            f"S4-wb-pilot-sw4-{prec}-mem",
            STITCH
            + [
                "--sw-batch-size",
                "4",
                "--dtype",
                "fp32",
                "--precision",
                prec,
                "--volumes",
                "3",
                "--record-memory",
                "--out",
                "{OUT}",
            ],
            150 if prec == "highest" else 100,
            f"whole-brain UNesT pilot, buf1, 4/batch, {prec}: in-session repeat with memory",
        )

    # ---------------------------------------------------------------- 6: compiled PyTorch w8
    for prec in ("default", "highest", "high"):
        add(
            step(
                f"S6-torch-w8-{prec}",
                "S6",
                BENCH
                + [
                    "--framework",
                    "torch",
                    "--mode",
                    "compile",
                    "--weights",
                    "weights/width8.npz",
                    *ALL_BATCHES,
                    "--dtypes",
                    "fp32",
                    "--matmul-precision",
                    prec,
                    "--out",
                    "{OUT}",
                ],
                est=900,
                timeout=1500,
                essential=False,
                profiles=PRIMARY,
                min_mem_gb=60,
                depends_on=["S0-verify"] if prec == "default" else ["S6-torch-w8-default"],
                title=f"compiled PyTorch width 8, fp32 {prec} (failed in run 2 at 24 GB)",
            )
        )

    ids = [s["id"] for s in steps]
    assert len(ids) == len(set(ids)), "duplicate step id"
    return {
        "version": 1,
        "description": "Final CARC A100 job (approved 2026-12-06). Generated by "
        "scripts/carc/make_final_manifest.py; do not edit by hand.",
        "profiles": PROFILES,
        "steps": steps,
    }


def budget(m: dict) -> str:
    rows, lines = {}, []
    for s in m["steps"]:
        r = rows.setdefault(s["stage"], {"n": 0, "est": 0, "profiles": set()})
        r["n"] += 1
        r["est"] += s["est_s"]
        r["profiles"].update(s["profiles"])
    lines.append("stage  steps  est_min  SU@64GB  SU@32GB")
    for st in sorted(rows):
        r = rows[st]
        mins = r["est"] / 60
        lines.append(
            f"{st:<6} {r['n']:>5}  {mins:7.1f}  {mins * SU_PER_MIN[64]:7.0f}  "
            f"{mins * SU_PER_MIN[32]:7.0f}"
        )
    for name, p in PROFILES.items():
        mins = sum(s["est_s"] for s in m["steps"] if name in s["profiles"]) / 60
        h, mi, _ = (int(x) for x in p["time"].split(":"))
        limit = h * 60 + mi
        rate = SU_PER_MIN[p["mem_gb"]]
        expected = min(mins + 15, limit)
        lines.append(
            f"{name:<9} steps {mins:5.0f} min (+15 reserve) vs limit {limit} min -> "
            f"expected {expected * rate:5.0f} SU, max {limit * rate:5.0f} SU "
            f"({p['mem_gb']} GB, {rate:g} SU/min)"
            + ("; optional steps past the limit are skipped" if mins + 15 > limit else "")
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "final_manifest.json")
    ap.add_argument("--budget", action="store_true")
    args = ap.parse_args(argv)
    m = build()
    if args.budget:
        print(budget(m))
        return
    args.out.write_text(json.dumps(m, indent=1) + "\n")
    print(f"wrote {args.out} ({len(m['steps'])} steps)")


if __name__ == "__main__":
    main()
