"""The committed cost analysis regenerates byte-for-byte, offline, from committed inputs."""

import csv
import filecmp
import importlib.util
import json
import re
from pathlib import Path

import pytest

from mri_tpu_bench import cost

ROOT = Path(__file__).resolve().parents[1]
COMMITTED = ROOT / "results" / "cost-analysis-20261206"
SCRIPT = ROOT / "scripts" / "cost_analysis.py"
HAND_WRITTEN = {"README.md", "inputs"}


def _load_script():
    spec = importlib.util.spec_from_file_location("cost_analysis", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_regenerates_identically(tmp_path):
    out = _load_script().main(["--out", str(tmp_path)])
    generated = sorted(p.name for p in out.iterdir())
    committed = sorted(p.name for p in COMMITTED.iterdir() if p.name not in HAND_WRITTEN)
    assert generated == committed
    _, mismatch, errors = filecmp.cmpfiles(COMMITTED, out, generated, shallow=False)
    assert not mismatch and not errors, f"differs from the committed output: {mismatch + errors}"


def test_script_reads_no_live_prices():
    src = SCRIPT.read_text()
    assert not re.search(r"\b(urllib|requests|http\.client|socket|httpx)\b", src)


def test_every_cross_check_passes():
    rows = list(csv.DictReader((COMMITTED / "validation.csv").open()))
    assert len(rows) > 100
    assert {r["status"] for r in rows} == {"pass"}


def test_every_price_has_provenance():
    data = json.loads((COMMITTED / "inputs" / "prices.json").read_text())
    for p in data["prices"]:
        assert p["usd_per_hour"] > 0
        assert p["region"] and p["unit"] and p["includes"]
        assert p["sources"] and all(s["url"].startswith("https://") for s in p["sources"])
    assert data["accessed"] and data["currency"] == "USD"


def test_missing_price_is_not_filled_in():
    mod = _load_script()
    prices = mod.Prices(json.loads((COMMITTED / "inputs" / "prices.json").read_text()))
    with pytest.raises(cost.MissingPrice):
        prices.get("TPU", "us-central1")
    with pytest.raises(cost.MissingPrice):
        prices.get("A100", "us-east5")


def test_cpu_is_never_priced():
    rows = list(csv.DictReader((COMMITTED / "exp1_cost.csv").open()))
    cpu = [r for r in rows if r["platform"] == "CPU"]
    assert cpu and all(r["usd_per_10k_patches"] == "" for r in cpu)


def test_representative_costs_by_hand():
    # Independent recomputation of three headline figures from the Task 2 tables.
    t2 = json.loads(
        (ROOT / "results" / "throughput-analysis-20261206" / "throughput.json").read_text()
    )
    cfg = {(c["comparison"], c["config"]): c for c in t2["exp2_configs"]}
    tpu = cfg[("A", "TPU buf1 fp32 high sw1")]["mean_s_per_scan"]
    a100 = cfg[("A", "A100 monai fp32 highest sw4")]["mean_s_per_scan"]
    rows = {
        (r["comparison"], r["threshold"]): r
        for r in csv.DictReader((COMMITTED / "exp2_cost_by_threshold.csv").open())
    }
    r = rows[("A", "<=0.003% voxels")]
    assert float(r["tpu_usd_per_scan"]) == pytest.approx(2.70 * tpu / 3600, rel=1e-5)
    assert float(r["a100_usd_per_scan"]) == pytest.approx(3.673385 * a100 / 3600, rel=1e-5)
    # 1,000 scans compiled once: first call + 999 warm scans, at the hourly price.
    first = cfg[("A", "TPU buf1 fp32 high sw1")]["first_call_s_max"]
    am = [
        x
        for x in csv.DictReader((COMMITTED / "amortized_cost.csv").open())
        if x["config"] == "TPU buf1 fp32 high sw1"
        and x["scenario"] == "compile_once"
        and x["n_scans"] == "1000"
    ]
    assert float(am[0]["usd_total_prorated"]) == pytest.approx(
        2.70 * (first + 999 * tpu) / 3600, rel=1e-5
    )
