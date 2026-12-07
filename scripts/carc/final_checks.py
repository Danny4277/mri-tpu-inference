"""Checks and metadata for the final CARC job (``final_driver.py`` runs these as steps).

Subcommands, each writing into ``--out``:

* ``meta``: hardware, software, Slurm and cgroup metadata (never fails the job).
* ``verify``: checksums of the scans, pilot scan, UNesT bundle and shared CNN weights, pinned
  package versions, ``Python.h``, a C compiler, and that ``mri_tpu_bench`` is imported from this
  workspace's repository. Exits 1 on any mismatch (the driver then stops the job: every later
  step depends on these).
* ``weights-compare``: hashes and largest differences between two sets of exported weights
  (the GPU export made the way run 2 made it, and the shared files).
* ``validate-manifest``: every manifest command parses with the argument parser of the script
  it runs (so a typo fails here, not two hours into the job); with ``--check-paths``, every
  repository file a command names also exists.
* ``probe-profilers``: whether ``torch.profiler`` sees CUDA activity, and whether Nsight
  Systems / Nsight Compute exist (after ``module load cuda`` in a login shell) and may read
  the GPU's performance counters. Never fails: the result decides which profiling steps run.

Standard library only, except where a check needs the package it checks.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _run(cmd: list[str] | str, timeout: float = 120, shell: bool = False) -> dict:
    try:
        p = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, shell=shell, check=False
        )
        return {"cmd": cmd, "rc": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"cmd": cmd, "rc": None, "error": f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------------------------- meta
def cmd_meta(args) -> int:
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    smi = _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"])
    (out / "gpu.txt").write_text(smi.get("stdout") or json.dumps(smi))
    (out / "nvidia-smi-q.txt").write_text(_run(["nvidia-smi", "-q"]).get("stdout") or "")
    versions = {}
    for pkg in ("torch", "jax", "jaxlib", "flax", "monai", "numpy", "einops", "nibabel"):
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            versions[pkg] = None
    (out / "versions.txt").write_text("".join(f"{k} {v}\n" for k, v in versions.items()))
    freeze = _run([sys.executable, "-m", "pip", "freeze"])
    (out / "pip-freeze.txt").write_text(freeze.get("stdout") or json.dumps(freeze))
    keep = ("SLURM_", "CUDA", "OMP_", "OPENBLAS_", "MKL_", "NUMEXPR_", "XLA_", "JAX_", "TORCH")
    env = {k: v for k, v in sorted(os.environ.items()) if k.startswith(keep)}
    meta = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "hostname": platform.node(),
        "cpu_affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "cgroup_memory_limit_bytes": cgroup_memory_limit(),
        "env": env,
        "versions": versions,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    for name, cmd in {
        "lscpu.txt": ["lscpu"],
        "free.txt": ["free", "-g"],
        "df.txt": ["df", "-h", str(Path.home()), "/tmp"],
        "sacct-start.txt": ["sacct", "-j", os.environ.get("SLURM_JOB_ID", "0"), "-l", "-P"],
    }.items():
        r = _run(cmd)
        (out / name).write_text(r.get("stdout") or json.dumps(r))
    return 0


def cgroup_memory_limit() -> int | None:
    """This process's cgroup memory limit in bytes (v2 or v1), or None if unknown/unlimited."""
    try:
        lines = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        _, controllers, path = line.split(":", 2)
        if controllers == "":  # cgroup v2
            f = Path("/sys/fs/cgroup") / path.lstrip("/") / "memory.max"
        elif "memory" in controllers.split(","):
            f = Path("/sys/fs/cgroup/memory") / path.lstrip("/") / "memory.limit_in_bytes"
        else:
            continue
        try:
            v = f.read_text().strip()
        except OSError:
            continue
        if v != "max" and int(v) < 1 << 60:
            return int(v)
    return None


# -------------------------------------------------------------------------------- verify
def cmd_verify(args) -> int:
    expected = json.loads(args.expected.read_text())
    repo = args.repo.resolve()
    checks = []

    def check(name: str, ok: bool, detail) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    for rel, digest in expected["repo_files"].items():
        p = repo / rel
        got = sha256(p) if p.exists() else None
        check(f"sha256 {rel}", got == digest, {"expected": digest, "got": got})
    for name, digest in expected["scans"].items():
        p = args.scans / name
        got = sha256(p) if p.exists() else None
        check(f"sha256 scans/{name}", got == digest, {"expected": digest, "got": got})
    meta = repo / expected["bundle_metadata"]
    version = json.loads(meta.read_text()).get("version") if meta.exists() else None
    check("UNesT bundle version", version == expected["bundle_version"], version)

    for pkg, want in expected["versions"].items():
        try:
            got = md.version(pkg)
        except md.PackageNotFoundError:
            got = None
        check(f"version {pkg}", got == want, {"expected": want, "got": got})
    inc = Path(sysconfig.get_paths()["include"]) / "Python.h"
    check("Python.h (Triton builds a launcher against it)", inc.exists(), str(inc))
    cc = shutil.which("gcc") or shutil.which("cc")
    check("C compiler", cc is not None, cc)
    try:
        import mri_tpu_bench

        where = Path(mri_tpu_bench.__file__).resolve()
        check("mri_tpu_bench imported from this workspace", repo in where.parents, str(where))
    except Exception as e:  # noqa: BLE001 - recorded
        check("mri_tpu_bench imports", False, f"{type(e).__name__}: {e}")
    commit = (repo / ".commit").read_text().strip() if (repo / ".commit").exists() else None
    check("repository snapshot commit recorded", bool(commit), commit)

    args.out.mkdir(parents=True, exist_ok=True)
    ok = all(c["ok"] for c in checks)
    (args.out / "verify.json").write_text(json.dumps({"ok": ok, "checks": checks}, indent=1))
    for c in checks:
        print(("ok    " if c["ok"] else "FAIL  ") + c["check"], "" if c["ok"] else c["detail"])
    return 0 if ok else 1


# ----------------------------------------------------------------------- weights-compare
def cmd_weights_compare(args) -> int:
    import numpy as np

    rows = []
    for a in sorted(args.a.glob("*.npz")):
        b = args.b / a.name
        row = {"file": a.name, "a_sha256": sha256(a), "b_sha256": sha256(b) if b.exists() else None}
        if b.exists():
            wa, wb = np.load(a), np.load(b)
            row["same_keys"] = sorted(wa.files) == sorted(wb.files)
            if row["same_keys"]:
                row["max_abs_diff"] = max(
                    float(np.max(np.abs(wa[k].astype(np.float64) - wb[k]))) for k in wa.files
                )
        row["bit_identical"] = row["a_sha256"] == row["b_sha256"]
        rows.append(row)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "weights_compare.json").write_text(
        json.dumps({"a": str(args.a), "b": str(args.b), "files": rows}, indent=1)
    )
    print(json.dumps(rows, indent=1))
    return 0


# ----------------------------------------------------------------------- probe-profilers
_TINY = "import torch; x = torch.ones(1024, device='cuda'); (x * 2).sum().item()"


def cmd_probe_profilers(args) -> int:
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    probe: dict = {}
    code = (
        "import torch, json\n"
        "from torch.profiler import profile, ProfilerActivity\n"
        "with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:\n"
        f"    {_TINY.split('; ', 1)[1]}\n"
        "print(json.dumps(any(e.device_type.name == 'CUDA' for e in p.events())))\n"
    )
    r = _run([sys.executable, "-c", "import torch\n" + code], timeout=300)
    probe["torch_profiler_cuda_ok"] = r.get("rc") == 0 and r.get("stdout", "").strip() == "true"
    probe["torch_profiler_detail"] = {k: r.get(k) for k in ("rc", "stderr")}

    # Nsight tools come from the cuda module; only their paths are taken, so the benchmark
    # processes keep the environment of every earlier run (no module is loaded for them).
    find = _run(
        "module load cuda >/dev/null 2>&1; command -v nsys; command -v ncu; true",
        shell=True,
        timeout=120,
    )
    paths = [p for p in (find.get("stdout") or "").split() if p.startswith("/")]
    probe["nsys"] = next((p for p in paths if p.endswith("/nsys")), shutil.which("nsys"))
    probe["ncu"] = next((p for p in paths if p.endswith("/ncu")), shutil.which("ncu"))
    probe["nsys_ok"] = False
    if probe["nsys"]:
        r = _run(
            [probe["nsys"], "profile", "-t", "cuda", "-o", str(out / "nsys_probe"),
             sys.executable, "-c", _TINY],
            timeout=300,
        )  # fmt: skip
        probe["nsys_ok"] = r.get("rc") == 0
        probe["nsys_detail"] = {k: r.get(k) for k in ("rc", "stdout", "stderr")}
    probe["ncu_counters_ok"] = False
    if probe["ncu"]:
        r = _run([probe["ncu"], "--launch-count", "1", sys.executable, "-c", _TINY], timeout=300)
        text = (r.get("stdout") or "") + (r.get("stderr") or "")
        probe["ncu_counters_ok"] = r.get("rc") == 0 and "ERR_NVGPUCTRPERM" not in text
        probe["ncu_detail"] = {"rc": r.get("rc"), "output": text[-4000:]}
    (out / "probe.json").write_text(json.dumps(probe, indent=1))
    print(json.dumps({k: v for k, v in probe.items() if not k.endswith("detail")}, indent=1))
    return 0


# --------------------------------------------------------------------- validate-manifest
DUMMY = {
    "PY": "python",
    "REPO": "/repo",
    "WS": "/ws",
    "RES": "/ws/results",
    "OUT": "/ws/results/S/step",
    "SCANS": "/scans",
    "NSYS": "/opt/nsys",
    "NCU": "/opt/ncu",
}


def python_argvs(cmd: list[str]) -> list[list[str]]:
    """The Python invocations in a manifest command (wrappers and ``bash -c`` chains unwrapped)."""
    import shlex

    cmd = [a.format(**DUMMY) for a in cmd]
    if cmd[:2] == ["bash", "-c"]:
        return [x for part in cmd[2].split("&&") for x in python_argvs(shlex.split(part))]
    if "python" not in cmd:
        raise ValueError(f"no Python invocation in {cmd}")
    return [cmd[cmd.index("python") + 1 :]]


def _load_script(path: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def validate_argv(argv: list[str], repo: Path) -> None:
    """Parse ``argv`` (after ``python``) exactly as the target would; raises on any error."""
    if argv[:2] == ["-m", "mri_tpu_bench"]:
        from mri_tpu_bench import cli

        args = cli.build_parser().parse_args(argv[2:])
        if args.command == "bench" and args.framework == "jax" and args.mode != "compile":
            raise ValueError("--mode applies to torch only")
        return
    script = argv[0]
    if script == "scripts/carc/final_checks.py":
        build_parser().parse_args(argv[1:])
        return
    if script in ("scripts/stitch_test.py", "scripts/arch_pilot.py"):
        _load_script(repo / script).parse_args(argv[1:])
        return
    raise ValueError(f"unknown target {script}")


def validate_manifest(manifest: Path, repo: Path, check_paths: bool = False) -> list[str]:
    errors = []
    m = json.loads(manifest.read_text())
    for step in m["steps"]:
        try:
            for argv in python_argvs(step["cmd"]):
                try:
                    validate_argv(argv, repo)
                except SystemExit as e:  # argparse reports and exits
                    raise ValueError(f"argument error (exit {e.code}) in {argv}") from None
                if check_paths:
                    for a in argv:
                        if a.startswith(("scripts/", "weights/")) and not (repo / a).exists():
                            raise ValueError(f"missing {a}")
        except Exception as e:  # noqa: BLE001 - collected
            errors.append(f"{step['id']}: {e}")
    return errors


def cmd_validate_manifest(args) -> int:
    errors = validate_manifest(args.manifest, args.repo.resolve(), args.check_paths)
    for e in errors:
        print("FAIL", e)
    n = len(json.loads(args.manifest.read_text())["steps"])
    print(f"{n - len(errors)}/{n} steps valid")
    return 1 if errors else 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("meta")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_meta)
    p = sub.add_parser("verify")
    p.add_argument("--expected", type=Path, default=HERE / "final_expected.json")
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--scans", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_verify)
    p = sub.add_parser("weights-compare")
    p.add_argument("--a", type=Path, required=True)
    p.add_argument("--b", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_weights_compare)
    p = sub.add_parser("probe-profilers")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_probe_profilers)
    p = sub.add_parser("validate-manifest")
    p.add_argument("--manifest", type=Path, default=HERE / "final_manifest.json")
    p.add_argument("--repo", type=Path, default=HERE.parents[1])
    p.add_argument("--check-paths", action="store_true")
    p.set_defaults(func=cmd_validate_manifest)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
