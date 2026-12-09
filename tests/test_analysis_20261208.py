"""The 2026-12-08 throughput and cost analyses regenerate byte-for-byte; headline figures hold."""

import csv
import filecmp
import importlib.util
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T8 = ROOT / "results" / "throughput-analysis-20261208"
C8 = ROOT / "results" / "cost-analysis-20261208"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _same(committed: Path, out: Path):
    generated = sorted(p.name for p in out.iterdir())
    assert generated == sorted(p.name for p in committed.iterdir() if p.name != "README.md")
    _, mismatch, errors = filecmp.cmpfiles(committed, out, generated, shallow=False)
    assert not mismatch and not errors, f"differs from the committed output: {mismatch + errors}"


def test_throughput_regenerates_identically(tmp_path):
    _same(T8, _load("throughput_analysis_20261208").main(tmp_path))


def test_cost_regenerates_identically(tmp_path):
    _same(C8, _load("cost_analysis_20261208").main(tmp_path))


def _rows(p):
    return list(csv.DictReader(p.open()))


def test_matched_wholebrain_headlines():
    by = {r["threshold"]: r for r in _rows(T8 / "wholebrain_matched_by_threshold.csv")}
    assert by["<=0.003% voxels"]["faster_aggregate"] == "TPU"
    assert math.isclose(float(by["<=0.003% voxels"]["ratio_aggregate"]), 1.284, abs_tol=5e-4)
    assert by["<=0.03% voxels"]["faster_aggregate"] == "A100"
    assert by["<=20 voxels"]["faster_aggregate"] == "A100"
    assert all(r["faster_on_every_scan"] == "True" for r in by.values())


def test_tpu_cache_hits_never_used_as_compile_cost():
    per = _rows(T8 / "wholebrain_matched_per_scan.csv")
    hits = [r for r in per if r["tpu_first_call_kind"].startswith("cache hit")]
    assert len(hits) == 4
    tpu_default = next(
        r
        for r in _rows(T8 / "wholebrain_matched_configs.csv")
        if r["chip"] == "TPU" and r["precision"] == "default"
    )
    assert float(tpu_default["first_call_cold_max_s"]) > 70
    assert int(tpu_default["cold_first_calls"]) == 2


def test_original_crossover_reproduced_and_matched_crossover():
    be = _rows(C8 / "breakeven_workload.csv")
    orig = next(r for r in be if r["comparison"].startswith("best-available"))
    assert math.isclose(float(orig["breakeven_scans"]), 136.04, abs_tol=0.01)
    m = [
        r
        for r in be
        if r["comparison"].startswith("matched")
        and r["threshold"] == "<=0.003% voxels"
        and r["tpu_config"].startswith("TPU high,")
    ]
    assert len(m) == 1 and math.isclose(float(m[0]["breakeven_scans"]), 37.99, abs_tol=0.01)
