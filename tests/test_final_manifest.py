"""The final CARC job's manifest, and the opt-in options added to the benchmark scripts."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CARC = ROOT / "scripts" / "carc"


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    return mod


gen = _load(CARC / "make_final_manifest.py")
checks = _load(CARC / "final_checks.py")
COMMITTED = json.loads((CARC / "final_manifest.json").read_text())
STEPS = COMMITTED["steps"]


def test_committed_manifest_is_the_generated_one():
    assert COMMITTED == json.loads(json.dumps(gen.build()))


def test_every_command_parses_with_its_scripts_parser():
    assert checks.validate_manifest(CARC / "final_manifest.json", ROOT) == []


def test_task_4a_is_exactly_the_18_matched_configurations():
    s1 = [s for s in STEPS if s["stage"] == "S1"]
    assert len(s1) == 18
    seen = set()
    for s in s1:
        cmd = s["cmd"]
        assert cmd[1] == "scripts/stitch_test.py"
        assert cmd[cmd.index("--variant") + 1] == "monai_buf1"
        assert cmd[cmd.index("--sw-batch-size") + 1] == "1"
        assert cmd[cmd.index("--dtype") + 1] == "fp32"
        assert cmd[cmd.index("--volumes") + 1] == "3"
        scan = cmd[cmd.index("--scan") + 1].split("/")[-1][:6] if "--scan" in cmd else "pilot"
        seen.add((scan, cmd[cmd.index("--precision") + 1]))
        assert s["essential"] and s["profiles"] == ["primary", "reduced", "essential"]
    scans = {"pilot", "sub-01", "sub-02", "sub-03", "sub-04", "sub-05"}
    assert seen == {(sc, p) for sc in scans for p in ("default", "high", "highest")}


def test_stage_order_and_essential_first():
    order = [s["stage"] for s in STEPS]
    first = {st: order.index(st) for st in set(order)}
    # 0 checks, 1 Task 4A, 3 then 2 (Task 4B), 5 profiling, 4 scalability, 6 PyTorch w8
    assert sorted(first, key=first.get) == ["S0", "S1", "S3", "S2", "S5", "S4", "S6"]
    last_essential = max(i for i, s in enumerate(STEPS) if s["essential"])
    first_optional = min(
        i for i, s in enumerate(STEPS) if not s["essential"] and s["id"] != "S0-prof-probe"
    )
    assert last_essential < first_optional
    for s in STEPS:
        if s["essential"]:
            assert set(s["profiles"]) == {"primary", "reduced", "essential"}


def test_stage6_is_last_primary_only_and_chained():
    s6 = [s for s in STEPS if s["stage"] == "S6"]
    assert STEPS[-3:] == s6
    assert all(s["profiles"] == ["primary"] and s["min_mem_gb"] == 60 for s in s6)
    assert s6[0]["id"] == "S6-torch-w8-default"
    assert all(s["depends_on"] == ["S6-torch-w8-default"] for s in s6[1:])


def test_profiling_runs_are_separate_from_timing_runs():
    for s in STEPS:
        instrumented = any(a in s["cmd"] for a in ("--profile-dir", "--nvtx")) or s["cmd"][0] in (
            "{NSYS}",
            "{NCU}",
        )
        assert instrumented == (s["stage"] == "S5"), s["id"]


def test_width8_anchor_matches_the_principal_historical_configuration():
    (a,) = [s for s in STEPS if s["id"] == "S2-anchor-jax-w8-highest"]
    c = a["cmd"]
    assert c[c.index("--weights") + 1] == "weights/width8.npz"
    assert c[c.index("--batch-sizes") + 1 : c.index("--repeats")] == ["2000"]
    assert c[c.index("--matmul-precision") + 1] == "highest" and a["essential"]


def test_result_directories_are_unique():
    ids = [s["id"] for s in STEPS]
    assert len(ids) == len(set(ids))


# ---------------------------------------------------------------- benchmark script options
stitch = _load(ROOT / "scripts" / "stitch_test.py")
arch_pilot = _load(ROOT / "scripts" / "arch_pilot.py")


def test_stitch_test_defaults_are_unchanged():
    a = stitch.parse_args(["--variant", "monai", "--out", "x"])
    assert (a.volumes, a.dtype, a.device, a.sw_batch_size, a.precision) == (
        2,
        "fp32",
        "tpu",
        1,
        "default",
    )
    assert not a.record_memory and a.profile_dir is None and not a.nvtx


def test_instrumentation_is_cuda_only():
    with pytest.raises(SystemExit):
        stitch.parse_args(["--variant", "monai", "--out", "x", "--record-memory"])
    with pytest.raises(SystemExit):
        arch_pilot.parse_args(["--model", "unest", "--out", "x", "--profile-dir", "p"])


def test_arch_pilot_defaults_are_unchanged():
    a = arch_pilot.parse_args(["--model", "unest", "--out", "x"])
    assert (a.windows, a.repeats, a.batch, a.device) == (2, 20, 1, "tpu")


def test_arch_pilot_batch_must_divide_windows():
    with pytest.raises(SystemExit):
        arch_pilot.parse_args(["--model", "unest", "--out", "x", "--batch", "4"])
    arch_pilot.parse_args(["--model", "unest", "--out", "x", "--batch", "4", "--windows", "8"])


def test_batch_windows_groups_in_order_and_batch_1_is_identity():
    import torch

    wins = [torch.full((1, 1, 2, 2, 2), float(i)) for i in range(4)]
    assert arch_pilot.batch_windows(wins, 1) is wins
    b = arch_pilot.batch_windows(wins, 2)
    assert [t.shape[0] for t in b] == [2, 2]
    assert [float(t[j, 0, 0, 0, 0]) for t in b for j in range(2)] == [0, 1, 2, 3]
    with pytest.raises(ValueError):
        arch_pilot.batch_windows(wins, 3)


def test_ranged_wrapper_returns_the_same_result():
    f = stitch._ranged(lambda x, y=1: x + y, "network", nvtx=False)
    assert f(2, y=3) == 5


def test_peak_rss_is_positive():
    assert stitch._peak_rss_bytes() > 0 and arch_pilot._peak_rss_bytes() > 0


def test_profile_writes_trace_and_table(tmp_path):
    import torch

    stitch._profile(lambda: torch.ones(64).sum(), tmp_path)
    assert json.loads((tmp_path / "trace.json").read_text())
    assert (tmp_path / "kernels.txt").read_text()
