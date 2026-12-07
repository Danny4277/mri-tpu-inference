"""The final CARC job's driver: ordering, failures, timeouts, gating, signals, recovery.

Every test runs real subprocesses (tiny Python commands), no GPU and no Slurm.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CARC = ROOT / "scripts" / "carc"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, CARC / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


drv = _load("final_driver")
PY = sys.executable


def step(sid, code="pass", *, stage="S1", essential=True, timeout=60, est=1, **kw):
    s = {
        "id": sid,
        "stage": stage,
        "title": sid,
        "essential": essential,
        "profiles": kw.pop("profiles", ["primary", "reduced", "essential"]),
        "est_s": est,
        "timeout_s": timeout,
        "cmd": ["{PY}", "-c", code],
        "depends_on": kw.pop("depends_on", []),
    }
    s.update(kw)
    return s


def make(tmp_path, steps, **settings):
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps({"steps": steps}))
    defaults = dict(
        manifest=man,
        workspace=tmp_path / "ws",
        profile="primary",
        repo=tmp_path,
        scans=tmp_path,
        python=PY,
        reserve_s=0,
        poll_s=0.05,
    )
    defaults.update(settings)
    return drv.Driver(drv.Settings(**defaults))


def statuses(d) -> dict:
    return {k: v["status"] for k, v in d.state["steps"].items()}


def test_success_path_saves_everything(tmp_path):
    write = "import os, pathlib; pathlib.Path(os.environ['OUT_FILE']).write_text('x')"
    s = step("a", write, env={"OUT_FILE": "{OUT}/r.txt"})
    d = make(tmp_path, [s, step("b")])
    assert d.run() == 0
    assert statuses(d) == {"a": "completed", "b": "completed"}
    ws = tmp_path / "ws"
    assert (ws / "results/S1/a/r.txt").read_text() == "x"
    state = json.loads((ws / "state.json").read_text())
    assert state["counts"] == {"completed": 2}
    rows = (ws / "step_log.tsv").read_text().splitlines()
    assert rows[0].startswith("id\t") and [r.split("\t")[2] for r in rows[1:]] == ["completed"] * 2
    # one archive part per step plus the final one, each listed with a correct checksum
    sums = (ws / "archive/SHA256SUMS").read_text().splitlines()
    assert len(sums) == 3
    for line in sums:
        digest, name = line.split()
        assert hashlib.sha256((ws / "archive" / name).read_bytes()).hexdigest() == digest
    with tarfile.open(next((ws / "archive").glob("part-000-a.tar"))) as t:
        assert "results/S1/a/r.txt" in t.getnames()
    assert "results/S1/a/r.txt" in (ws / "results/FINAL/SHA256SUMS").read_text()


def test_failure_is_recorded_and_the_next_step_runs(tmp_path):
    d = make(tmp_path, [step("bad", "raise SystemExit(3)"), step("next")])
    d.run()
    assert statuses(d) == {"bad": "failed", "next": "completed"}
    assert d.state["steps"]["bad"]["rc"] == 3


def test_dependents_of_a_failed_step_are_skipped(tmp_path):
    d = make(
        tmp_path,
        [step("a", "raise SystemExit(1)"), step("b", depends_on=["a"]), step("c")],
    )
    d.run()
    assert statuses(d) == {"a": "failed", "b": "skipped", "c": "completed"}
    assert "prerequisite a failed" in d.state["steps"]["b"]["reason"]


def test_critical_failure_stops_everything_after_it(tmp_path):
    d = make(tmp_path, [step("verify", "raise SystemExit(1)", critical=True), step("x")])
    d.run()
    assert statuses(d) == {"verify": "failed", "x": "skipped"}
    assert "critical step failed" in d.state["steps"]["x"]["reason"]


def test_timeout_kills_the_whole_process_tree(tmp_path):
    pidfile = tmp_path / "child.pid"
    code = (
        "import subprocess, sys, time;"
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']);"
        f"open({str(pidfile)!r}, 'w').write(str(p.pid)); time.sleep(60)"
    )
    d = make(tmp_path, [step("slow", code, timeout=1.5), step("after")])
    t0 = time.time()
    d.run()
    assert time.time() - t0 < 30
    assert statuses(d) == {"slow": "timeout", "after": "completed"}
    child = int(pidfile.read_text())
    time.sleep(0.2)
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)


def test_memory_watchdog_kills_the_step(tmp_path):
    d = make(
        tmp_path,
        [step("hog", "import time; time.sleep(30)"), step("after")],
        mem_limit_bytes=10 * drv.GIB,
        mem_margin_bytes=2 * drv.GIB,
        rss_fn=lambda pgid: 9 * drv.GIB,
    )
    d.run()
    assert statuses(d) == {"hog": "killed_memory", "after": "completed"}
    assert "GiB" in d.state["steps"]["hog"]["reason"]


def test_optional_steps_wait_for_time_but_essential_ones_run(tmp_path):
    d = make(
        tmp_path,
        [
            step("ess", essential=True, est=10_000),
            step("opt", essential=False, est=100),
            step("opt-small", essential=False, est=1),
        ],
        deadline=time.time() + 120,
        reserve_s=50,
    )
    d.run()
    assert statuses(d) == {"ess": "completed", "opt": "skipped", "opt-small": "completed"}
    assert "estimate" in d.state["steps"]["opt"]["reason"]


def test_step_timeout_never_reaches_into_the_final_reserve(tmp_path):
    d = make(
        tmp_path,
        [step("long", "import time; time.sleep(60)", timeout=600)],
        deadline=time.time() + 63,
        reserve_s=60,
        min_step_s=1,
    )
    t0 = time.time()
    d.run()
    # capped at the time left before the reserve (about 3 s), not the step's 600 s
    assert statuses(d) == {"long": "timeout"} and time.time() - t0 < 20


def test_profiles_memory_and_requirements_filter_steps(tmp_path):
    steps = [
        step("everywhere"),
        step("primary-only", profiles=["primary"]),
        step("big", min_mem_gb=60, profiles=["primary", "reduced"]),
        step("needs-ncu", requires=["probe:ncu_counters_ok"]),
    ]
    d = make(tmp_path, steps, profile="reduced", reserved_mem_gb=32)
    d.run()
    assert statuses(d) == {
        "everywhere": "completed",
        "primary-only": "skipped",
        "big": "skipped",
        "needs-ncu": "skipped",
    }
    assert "needs 60 GB" in d.state["steps"]["big"]["reason"]


def test_never_overwrites_an_existing_result(tmp_path):
    (tmp_path / "ws/results/S1/a").mkdir(parents=True)
    (tmp_path / "ws/results/S1/a/keep.txt").write_text("old")
    d = make(tmp_path, [step("a")])
    d.run()
    assert statuses(d) == {"a": "failed"}
    assert (tmp_path / "ws/results/S1/a/keep.txt").read_text() == "old"


def test_refuses_a_used_workspace_without_resume(tmp_path):
    make(tmp_path, [step("a")]).run()
    with pytest.raises(SystemExit):
        make(tmp_path, [step("a")])


def test_resume_reruns_only_unfinished_steps(tmp_path):
    flag = tmp_path / "fixed"
    flaky = f"import pathlib, sys; sys.exit(0 if pathlib.Path({str(flag)!r}).exists() else 1)"
    counter = tmp_path / "count"
    once = f"open({str(counter)!r}, 'a').write('x')"
    steps = [step("once", once), step("flaky", flaky)]
    make(tmp_path, steps).run()
    flag.write_text("")
    d = make(tmp_path, steps, resume=True)
    d.run()
    assert statuses(d) == {"once": "completed", "flaky": "completed"}
    assert counter.read_text() == "x"  # the completed step did not run again
    partial = list((tmp_path / "ws/results/S1").glob("flaky.partial-*"))
    assert len(partial) == 1  # the failed attempt's directory is kept, renamed


def test_dry_run_runs_nothing_and_previews_the_schedule(tmp_path):
    marker = tmp_path / "ran"
    steps = [
        step("a", f"open({str(marker)!r}, 'w')", est=100),
        step("b", depends_on=["a"], est=100),
        step("opt-fits", essential=False, est=10),
        step("opt-late", essential=False, est=200),
    ]
    d = make(tmp_path, steps, dry_run=True, deadline=time.time() + 400, reserve_s=0)
    d.run()
    assert not marker.exists()
    # dependencies count as met; the virtual clock advances by each estimate
    assert statuses(d) == {
        "a": "dry-run",
        "b": "dry-run",
        "opt-fits": "dry-run",
        "opt-late": "skipped",
    }


def test_signal_stops_the_step_and_preserves_results(tmp_path):
    man = tmp_path / "manifest.json"
    man.write_text(
        json.dumps(
            {
                "steps": [
                    step("quick"),
                    step("long", "import time; time.sleep(120)", timeout=300),
                    step("later"),
                ]
            }
        )
    )
    ws = tmp_path / "ws"
    proc = subprocess.Popen(
        [PY, str(CARC / "final_driver.py"), "run", "--manifest", str(man), "--workspace",
         str(ws), "--profile", "primary", "--repo", str(tmp_path), "--scans", str(tmp_path),
         "--time-left-s", "3600", "--reserve-s", "0"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )  # fmt: skip
    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            st = json.loads((ws / "state.json").read_text())
            if st["steps"].get("long", {}).get("status") == "running":
                break
        except (OSError, ValueError):
            pass
        time.sleep(0.1)
    proc.send_signal(signal.SIGUSR1)
    out, _ = proc.communicate(timeout=60)
    assert proc.returncode == 0, out
    st = json.loads((ws / "state.json").read_text())
    assert {k: v["status"] for k, v in st["steps"].items()} == {
        "quick": "completed",
        "long": "interrupted",
        "later": "skipped",
    }
    assert st["stop_reason"] == "SIGUSR1"
    assert (ws / "results/FINAL/SHA256SUMS").exists()
    assert any(p.name.startswith("part-") for p in (ws / "archive").iterdir())


@pytest.mark.parametrize(
    "text,seconds",
    [
        ("2:59:58", 10798),
        ("1-00:00:00", 86400),
        ("45:10", 2710),
        ("7", 420),
        ("UNLIMITED", None),
        ("", None),
    ],
)
def test_parse_slurm_duration(text, seconds):
    assert drv.parse_slurm_duration(text) == seconds
