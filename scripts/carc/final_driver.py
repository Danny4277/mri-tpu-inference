"""Run the final CARC job's steps from a manifest, one process each, and keep every result.

Usage (inside the Slurm job; see ``final_job.sbatch`` and ``README.md``)::

    final_driver.py run    --manifest M --workspace W --profile primary
    final_driver.py run    --manifest M --workspace W --profile primary --dry-run
    final_driver.py run    ... --resume          # only steps not yet completed
    final_driver.py status --workspace W

What it guarantees:

* Steps run in manifest order. Essential steps always come before optional ones; an optional
  step starts only if the time left, less the final reserve, covers 1.5x its estimate.
* Each step runs in its own process group with its own Inductor/Triton cache directory, a
  per-step timeout (never past the final reserve), and a host-memory watchdog based on the
  cgroup limit (or the Slurm reservation) that kills the whole process group before the limit.
  The watchdog lowers the risk of a Slurm out-of-memory kill; it cannot rule it out.
* A step's results go to ``W/results/<stage>/<id>/``, which must not exist beforehand: nothing
  is ever overwritten. Its log goes to ``W/logs/<id>.log``.
* ``W/state.json`` (written atomically) and ``W/step_log.tsv`` are updated at every transition;
  after every step, that step's results and log are also packed into a new
  ``W/archive/part-NNN-<id>.tar`` with its checksum in ``W/archive/SHA256SUMS``. The plain
  files stay on disk too, so nothing depends on a final archive command.
* A failed step is recorded and the next one runs; steps that depend on it are skipped.
  A failed ``critical`` step skips everything after it.
* SIGUSR1 (sent by Slurm ``--signal=B:USR1@600``) or SIGTERM stops the running step, marks it
  ``interrupted``, skips the rest, and runs the final preservation, then exits 0.

Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from dataclasses import dataclass, field
from pathlib import Path

GIB = 1 << 30
TERMINAL = {
    "completed",
    "failed",
    "timeout",
    "killed_memory",
    "interrupted",
    "skipped",
    "dry-run",
}


# ------------------------------------------------------------------------------- helpers
def now() -> float:
    return time.time()


def atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parse_slurm_duration(s: str) -> int | None:
    """Seconds in a Slurm duration: ``[D-]HH:MM:SS``, ``MM:SS`` or ``M``; None if unparsable."""
    s = s.strip()
    m = re.fullmatch(r"(?:(\d+)-)?(\d+)(?::(\d+))?(?::(\d+))?", s)
    if not m or s in ("", "UNLIMITED", "INVALID", "NOT_SET"):
        return None
    d, a, b, c = m.groups()
    parts = [int(x) for x in (a, b, c) if x is not None]
    if d is not None:  # D-HH[:MM[:SS]]
        parts += [0] * (3 - len(parts))
        h, mi, se = parts
    elif len(parts) == 3:
        h, mi, se = parts
    elif len(parts) == 2:
        h, mi, se = 0, parts[0], parts[1]
    else:
        h, mi, se = 0, parts[0], 0
    return (int(d or 0) * 24 + h) * 3600 + mi * 60 + se


def slurm_time_left() -> int | None:
    job = os.environ.get("SLURM_JOB_ID")
    if not job or not shutil.which("squeue"):
        return None
    try:
        out = subprocess.run(
            ["squeue", "-h", "-j", job, "-o", "%L"], capture_output=True, text=True, timeout=30
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    return parse_slurm_duration(out)


def cgroup_memory() -> tuple[int | None, int | None]:
    """(limit, usage excluding inactive file cache) of this process's memory cgroup, if known."""
    try:
        lines = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        return None, None
    for line in lines:
        _, controllers, path = line.split(":", 2)
        if controllers == "":
            base = Path("/sys/fs/cgroup") / path.lstrip("/")
            names = ("memory.max", "memory.current", "memory.stat", "inactive_file")
        elif "memory" in controllers.split(","):
            base = Path("/sys/fs/cgroup/memory") / path.lstrip("/")
            names = (
                "memory.limit_in_bytes",
                "memory.usage_in_bytes",
                "memory.stat",
                "total_inactive_file",
            )
        else:
            continue
        try:
            raw = (base / names[0]).read_text().strip()
            limit = None if raw == "max" or int(raw) >= 1 << 60 else int(raw)
            usage = int((base / names[1]).read_text())
            for st in (base / names[2]).read_text().splitlines():
                k, v = st.split()
                if k == names[3]:
                    usage -= int(v)
            return limit, usage
        except (OSError, ValueError):
            continue
    return None, None


def group_rss(pgid: int) -> int:
    """Resident memory (bytes) of every process in process group ``pgid`` (Linux /proc)."""
    total = 0
    proc = Path("/proc")
    if not proc.is_dir():
        return 0
    for d in proc.iterdir():
        if not d.name.isdigit():
            continue
        try:
            stat = (d / "stat").read_text()
            fields = stat[stat.rindex(")") + 2 :].split()
            if int(fields[2]) != pgid:  # fields: state ppid pgrp ...
                continue
            for line in (d / "status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            continue
    return total


def kill_group(proc: subprocess.Popen, grace: float = 15.0) -> None:
    """SIGTERM the step's whole process group, then SIGKILL whatever is left."""
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 5.0)):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=wait)
            # the leader is gone; make sure no child outlives it
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            return
        except subprocess.TimeoutExpired:
            continue


# ------------------------------------------------------------------------------- driver
@dataclass
class Settings:
    manifest: Path
    workspace: Path
    profile: str
    repo: Path
    scans: Path
    python: str
    reserve_s: float = 900.0
    deadline: float | None = None  # epoch seconds; None = no time limit known
    mem_limit_bytes: int | None = None  # watchdog limit override (tests)
    mem_margin_bytes: int = 6 * GIB
    reserved_mem_gb: float | None = None  # what the job reserved (Slurm), for min_mem_gb
    poll_s: float = 2.0
    min_step_s: float = 60.0  # an essential step needs at least this before the reserve
    dry_run: bool = False
    resume: bool = False
    rss_fn: object = None  # tests: callable(pgid) -> bytes
    extra: dict = field(default_factory=dict)


class Driver:
    def __init__(self, s: Settings):
        self.s = s
        self.ws = s.workspace.resolve()
        self.results = self.ws / "results"
        self.logs = self.ws / "logs"
        self.archive = self.ws / "archive"
        self.state_path = self.ws / "state.json"
        self.tsv = self.ws / "step_log.tsv"
        self.manifest = json.loads(s.manifest.read_text())
        self.stop_reason: str | None = None
        self.virtual_s = 0.0  # dry run: estimated time the steps "run" so far
        self.current: subprocess.Popen | None = None
        for d in (self.results, self.logs, self.archive):
            d.mkdir(parents=True, exist_ok=True)
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text())
            if not s.resume and not s.dry_run:
                raise SystemExit(f"{self.state_path} exists: pass --resume, or use a new workspace")
        else:
            self.state = {"steps": {}}
        self.state.update(
            profile=s.profile,
            manifest=str(s.manifest),
            manifest_sha256=sha256(s.manifest),
            started=self.state.get("started", now()),
            slurm_job_id=os.environ.get("SLURM_JOB_ID"),
            deadline=s.deadline,
            reserve_s=s.reserve_s,
            dry_run=s.dry_run,
        )
        if not self.tsv.exists():
            self.tsv.write_text("id\tstage\tstatus\texit\tseconds\treason\n")
        self.save()

    # ---------------------------------------------------------------- bookkeeping
    def log(self, msg: str) -> None:
        """To ``logs/driver.log`` and stdout; a closed stdout never stops the driver."""
        with open(self.logs / "driver.log", "a") as f:
            f.write(msg + "\n")
        try:
            print(msg, flush=True)
        except OSError:
            pass

    def save(self) -> None:
        self.state["updated"] = now()
        atomic_write(self.state_path, json.dumps(self.state, indent=1, sort_keys=True))

    def mark(self, step: dict, status: str, **info) -> None:
        rec = self.state["steps"].setdefault(step["id"], {"stage": step["stage"]})
        rec.update(status=status, **info)
        self.save()
        if status in TERMINAL:
            secs = ""
            if "start" in rec and "end" in rec:
                secs = f"{rec['end'] - rec['start']:.1f}"
            reason = str(rec.get("reason", "")).replace("\t", " ").replace("\n", " ")
            with open(self.tsv, "a") as f:
                f.write(
                    f"{step['id']}\t{step['stage']}\t{status}\t{rec.get('rc', '')}\t{secs}\t"
                    f"{reason}\n"
                )
            self.log(f"=== {time.strftime('%H:%M:%S')} {step['id']}: {status} {reason}")

    def status_of(self, sid: str) -> str | None:
        return self.state["steps"].get(sid, {}).get("status")

    def time_left(self) -> float | None:
        if self.s.deadline is None:
            return None
        return self.s.deadline - now() - self.virtual_s

    def out_dir(self, step: dict) -> Path:
        return self.results / step["stage"] / step["id"]

    # ---------------------------------------------------------------- substitution
    def probe(self) -> dict:
        p = self.results / "S0" / "S0-prof-probe" / "probe.json"
        try:
            return json.loads(p.read_text())
        except (OSError, ValueError):
            return {}

    def expand(self, step: dict) -> list[str]:
        probe = self.probe()
        subs = {
            "PY": self.s.python,
            "REPO": str(self.s.repo),
            "WS": str(self.ws),
            "RES": str(self.results),
            "OUT": str(self.out_dir(step)),
            "SCANS": str(self.s.scans),
            "NSYS": probe.get("nsys") or "nsys",
            "NCU": probe.get("ncu") or "ncu",
        }
        return [a.format(**subs) for a in step["cmd"]]

    # ---------------------------------------------------------------- gating
    def why_not(self, step: dict) -> str | None:
        """Reason to skip ``step`` now, or None to run it."""
        if self.stop_reason:
            return f"job ending ({self.stop_reason})"
        if self.state.get("aborted"):
            return f"critical step failed: {self.state['aborted']}"
        if self.s.profile not in step["profiles"]:
            return f"not in profile {self.s.profile}"
        need = step.get("min_mem_gb")
        if need and self.s.reserved_mem_gb is not None and self.s.reserved_mem_gb < need:
            return f"needs {need} GB host memory; job reserved {self.s.reserved_mem_gb:g} GB"
        for dep in step.get("depends_on", []):
            st = self.status_of(dep)
            if st != "completed" and not (self.s.dry_run and st == "dry-run"):
                return f"prerequisite {dep} {st or 'not run'}"
        probe = None
        for req in step.get("requires", []):
            if req.startswith("probe:"):
                probe = self.probe() if probe is None else probe
                if not probe.get(req[6:]):
                    return f"requirement {req} not met"
        left = self.time_left()
        if left is not None:
            budget = left - self.s.reserve_s
            if step["essential"]:
                if budget <= self.s.min_step_s:
                    return f"only {left:.0f} s left before the final reserve"
            elif budget < 1.5 * step["est_s"]:
                return f"{budget:.0f} s left before the reserve < 1.5 x estimate {step['est_s']} s"
        return None

    # ---------------------------------------------------------------- running
    def watchdog_limit(self) -> int | None:
        if self.s.mem_limit_bytes is not None:
            return self.s.mem_limit_bytes
        limit, _ = cgroup_memory()
        if limit is None and self.s.reserved_mem_gb:
            limit = int(self.s.reserved_mem_gb * GIB)
        return limit

    def memory_in_use(self, pgid: int) -> int:
        if self.s.rss_fn is not None:
            return int(self.s.rss_fn(pgid))
        _, cg = cgroup_memory()
        return max(group_rss(pgid), cg or 0)

    def run_step(self, step: dict) -> None:
        out = self.out_dir(step)
        log = self.logs / f"{step['id']}.log"
        cmd = self.expand(step)
        if out.exists():
            if self.s.resume and self.status_of(step["id"]) != "completed":
                out.rename(out.with_name(f"{out.name}.partial-{int(now())}"))
            else:
                self.mark(step, "failed", reason=f"{out} exists; refusing to overwrite", rc=None)
                return
        if self.s.dry_run:
            self.log(f"[dry-run] {step['id']}: (cd {self.s.repo}; {' '.join(cmd)})")
            self.virtual_s += step["est_s"]
            self.mark(step, "dry-run", reason=f"would run (estimate {step['est_s']} s)", cmd=cmd)
            return
        out.mkdir(parents=True)
        cache = self.ws / "cache" / step["id"]
        shutil.rmtree(cache, ignore_errors=True)
        cache.mkdir(parents=True)
        env = dict(os.environ)
        env.update(
            TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
            TRITON_CACHE_DIR=str(cache / "triton"),
            TORCHINDUCTOR_FX_GRAPH_CACHE="0",
            TORCHINDUCTOR_AUTOGRAD_CACHE="0",
            FINAL_STEP_ID=step["id"],
        )
        env.update({k: v.format(OUT=str(out)) for k, v in step.get("env", {}).items()})
        left = self.time_left()
        timeout = step["timeout_s"]
        if left is not None:
            timeout = max(self.s.min_step_s / 2, min(timeout, left - self.s.reserve_s))
        limit = self.watchdog_limit()
        start = now()
        self.mark(step, "running", start=start, cmd=cmd, log=str(log), out=str(out))
        status, reason, peak = None, "", 0
        with open(log, "w") as lf:
            lf.write(f"# {' '.join(cmd)}\n# cwd {self.s.repo}\n# timeout {timeout:.0f} s\n")
            lf.flush()
            proc = subprocess.Popen(
                cmd, cwd=self.s.repo, env=env, stdout=lf, stderr=subprocess.STDOUT,
                start_new_session=True,
            )  # fmt: skip
            self.current = proc
            while True:
                try:
                    rc = proc.wait(timeout=self.s.poll_s)
                    break
                except subprocess.TimeoutExpired:
                    pass
                used = self.memory_in_use(proc.pid)
                peak = max(peak, used)
                if self.stop_reason:
                    status, reason = "interrupted", f"stopped by {self.stop_reason}"
                elif now() - start > timeout:
                    status, reason = "timeout", f"exceeded {timeout:.0f} s"
                elif limit is not None and used > limit - self.s.mem_margin_bytes:
                    status = "killed_memory"
                    reason = (
                        f"memory {used / GIB:.1f} GiB > limit {limit / GIB:.1f} GiB - margin "
                        f"{self.s.mem_margin_bytes / GIB:.0f} GiB"
                    )
                if status:
                    lf.write(f"\n# driver: {status}: {reason}\n")
                    lf.flush()
                    kill_group(proc)
                    rc = proc.returncode
                    break
            self.current = None
        shutil.rmtree(cache, ignore_errors=True)
        if status is None:
            status = "completed" if rc == 0 else "failed"
            reason = "" if rc == 0 else f"exit code {rc}"
        self.mark(step, status, rc=rc, end=now(), reason=reason, peak_watch_bytes=peak)
        if status != "completed" and step.get("critical"):
            self.state["aborted"] = step["id"]
            self.save()
        self.archive_step(step, out, log)

    def archive_step(self, step: dict, out: Path, log: Path) -> None:
        """Pack the step's results and log into a new tar part (never appends to an old one)."""
        n = len(list(self.archive.glob("part-*.tar")))
        part = self.archive / f"part-{n:03d}-{step['id']}.tar"
        tmp = part.with_name(part.name + ".tmp")
        with tarfile.open(tmp, "w") as tar:
            for p in (out, log, self.state_path, self.tsv):
                if p.exists():
                    tar.add(p, arcname=str(p.relative_to(self.ws)))
        os.replace(tmp, part)
        with open(self.archive / "SHA256SUMS", "a") as f:
            f.write(f"{sha256(part)}  {part.name}\n")

    # ---------------------------------------------------------------- main loop
    def run(self) -> int:
        steps = self.manifest["steps"]
        for step in steps:
            st = self.status_of(step["id"])
            if self.s.resume and st == "completed":
                continue
            reason = self.why_not(step)
            if reason:
                self.mark(step, "skipped", reason=reason)
                continue
            self.run_step(step)
        self.finalize()
        return 0

    def finalize(self) -> None:
        """Final preservation: sacct snapshot, checksums of every result, last archive part."""
        fin = self.results / "FINAL"
        fin.mkdir(exist_ok=True)
        job = os.environ.get("SLURM_JOB_ID")
        if job and shutil.which("sacct") and not self.s.dry_run:
            fmt = (
                "JobID,JobName,State,ExitCode,Elapsed,Start,End,AllocTRES%80,ReqMem,MaxRSS,NodeList"
            )
            try:
                r = subprocess.run(
                    ["sacct", "-j", job, "-P", "--format", fmt],
                    capture_output=True, text=True, timeout=60,
                )  # fmt: skip
                (fin / "sacct-at-end.txt").write_text(r.stdout + r.stderr)
            except (OSError, subprocess.TimeoutExpired) as e:
                (fin / "sacct-at-end.txt").write_text(repr(e))
        counts: dict[str, int] = {}
        for rec in self.state["steps"].values():
            counts[rec.get("status", "?")] = counts.get(rec.get("status", "?"), 0) + 1
        self.state.update(finished=now(), counts=counts, stop_reason=self.stop_reason)
        self.save()
        lines = []
        for p in sorted(self.results.rglob("*")):
            if p.is_file() and p.parent != fin:
                lines.append(f"{sha256(p)}  {p.relative_to(self.ws)}\n")
        (fin / "SHA256SUMS").write_text("".join(lines))
        self.archive_step({"id": "FINAL"}, fin, self.logs / "driver.log")
        self.log(f"=== done: {json.dumps(counts)}")

    def handle_signal(self, signum, _frame) -> None:
        self.stop_reason = signal.Signals(signum).name
        self.log(f"=== {time.strftime('%H:%M:%S')} received {self.stop_reason}")


# --------------------------------------------------------------------------------- CLI
def cmd_run(args) -> int:
    deadline = None
    if args.deadline_epoch:
        deadline = args.deadline_epoch
    elif args.time_left_s:
        deadline = now() + args.time_left_s
    else:
        left = slurm_time_left()
        deadline = now() + left if left is not None else None
    mem = args.reserved_mem_gb
    if mem is None and os.environ.get("SLURM_MEM_PER_NODE"):
        mem = int(os.environ["SLURM_MEM_PER_NODE"]) / 1024  # Slurm reports MB
    s = Settings(
        manifest=args.manifest,
        workspace=args.workspace,
        profile=args.profile,
        repo=args.repo.resolve(),
        scans=args.scans.resolve(),
        python=args.python,
        reserve_s=args.reserve_s,
        deadline=deadline,
        reserved_mem_gb=mem,
        mem_margin_bytes=int(args.mem_margin_gb * GIB),
        dry_run=args.dry_run,
        resume=args.resume,
    )
    d = Driver(s)
    signal.signal(signal.SIGUSR1, d.handle_signal)
    signal.signal(signal.SIGTERM, d.handle_signal)
    left = d.time_left()
    d.log(
        f"=== profile {s.profile}; time left {'unknown' if left is None else f'{left:.0f} s'}; "
        f"reserve {s.reserve_s:.0f} s; host memory reserved {mem} GB; "
        f"watchdog limit {d.watchdog_limit()}"
    )
    return d.run()


def cmd_status(args) -> int:
    state = json.loads((args.workspace / "state.json").read_text())
    print(f"profile {state.get('profile')}  job {state.get('slurm_job_id')}")
    for sid, rec in state["steps"].items():
        secs = f"{rec['end'] - rec['start']:7.0f}s" if "end" in rec and "start" in rec else " " * 8
        print(f"{sid:<40} {rec.get('status', '?'):<14} {secs}  {rec.get('reason', '')}")
    print(json.dumps(state.get("counts", {})))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--profile", choices=("primary", "reduced", "essential"), required=True)
    p.add_argument("--repo", type=Path, default=Path.cwd())
    p.add_argument("--scans", type=Path, required=True)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--reserve-s", type=float, default=900.0, help="kept for final preservation")
    p.add_argument("--deadline-epoch", type=float, default=None)
    p.add_argument("--time-left-s", type=float, default=None, help="instead of asking squeue")
    p.add_argument("--reserved-mem-gb", type=float, default=None, help="default: Slurm's")
    p.add_argument("--mem-margin-gb", type=float, default=6.0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("status")
    p.add_argument("--workspace", type=Path, required=True)
    p.set_defaults(func=cmd_status)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
