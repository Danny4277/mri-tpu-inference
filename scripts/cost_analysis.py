"""Computational cost analysis of the committed results (Task 3). No accelerator is used.

Reads the Task 2 throughput tables (``results/throughput-analysis-20261206/throughput.json``) and
the hand-recorded, versioned inputs in ``results/cost-analysis-20261206/inputs/``:

* ``prices.json``: Google Cloud list prices with their provenance (read by hand; never fetched
  here, so regeneration needs no network);
* ``carc_jobs.json``: reserved resources and elapsed times of the USC CARC jobs;
* ``expenditure.json``: what is (and is not) known about actual spending.

It keeps three cost categories apart:

* (A) projected commercial deployment cost: recorded benchmark times x Google Cloud list prices.
  A100 times were measured on USC CARC (A100-PCIE-40GB) or Colab, not on an a2-highgpu-1g VM, so
  every A100 dollar figure is a projection;
* (B) CARC System Units for the reserved resources (never converted to money);
* (C) actual expenditure, only where a billing record exists (none in the repository).

The output is deterministic (no timestamps or commit hashes, fixed number formatting), so a
second run gives byte-identical files (``tests/test_cost_outputs.py``).

    python scripts/cost_analysis.py [--out DIR]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

from mri_tpu_bench import cost as C
from mri_tpu_bench import throughput as tp

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DEFAULT_OUT = RES / "cost-analysis-20261206"
INPUTS_DIR = DEFAULT_OUT / "inputs"
TASK2 = RES / "throughput-analysis-20261206" / "throughput.json"
N_SCANS = (1, 6, 10, 100, 1000)
THRESHOLDS = ("<=0.03% voxels", "<=0.003% voxels", "<=20 voxels")
EXP3_THRESHOLDS = ("rel L2 < 0.001", "rel L2 < 0.0001")
OVERHEAD_H = (0.0, 0.25, 0.5, 1.0, 2.0)
PRICE_MULTIPLIERS = (0.5, 0.75, 1.0, 1.25, 1.5)
# Where the TPU sessions ran (zones recorded in each session's files).
TPU_EXPERIMENT_REGION = {"1": "us-east5", "2": "us-east5", "3": "asia-northeast1"}
A100_BASIS = {
    "carc": "projected: measured on USC CARC A100-PCIE-40GB, priced as GCP a2-highgpu-1g "
    "(A100-SXM4-40GB); not measured on an A2 VM",
    "colab": "projected: measured on Colab A100, priced as GCP a2-highgpu-1g; not measured on an "
    "A2 VM",
}
TPU_BASIS = "projected: measured on a Cloud TPU v6e-1 VM, priced at the list price"

INPUTS: set[Path] = set()
VALIDATION: list[dict] = []


# --------------------------------------------------------------------------- helpers


def rel(p: Path) -> str:
    return p.resolve().relative_to(ROOT).as_posix()


def read_json(p: Path):
    INPUTS.add(p)
    return json.loads(p.read_text())


def g(x, sig: int = 6):
    if x is None or isinstance(x, bool) or not isinstance(x, float | int):
        return x
    return float(f"{x:.{sig}g}")


def check(name, computed, expected, rel_tol=1e-9, abs_tol=0.0, note=""):
    ok = tp.within(computed, expected, rel_tol, abs_tol)
    VALIDATION.append(
        {
            "check": name,
            "computed": g(computed, 10),
            "expected": g(expected, 10),
            "rel_tol": rel_tol,
            "abs_tol": abs_tol,
            "status": "pass" if ok else "DISCREPANCY",
            "note": note,
        }
    )


class Prices:
    def __init__(self, data: dict):
        self.data = data
        self.by_key = {(p["chip"], p["region"], p["pricing_model"]): p for p in data["prices"]}

    def get(self, chip: str, region: str, model: str = "on_demand") -> dict:
        try:
            return self.by_key[(chip, region, model)]
        except KeyError:
            raise C.MissingPrice(f"no verified {model} price for {chip} in {region}") from None

    def hourly(self, chip, region, model="on_demand") -> float:
        return self.get(chip, region, model)["usd_per_hour"]

    def rule(self, chip: str) -> dict:
        key = "cloud_tpu" if chip == "TPU" else "compute_engine"
        return self.data["billing_rules"][key]


def chip_of(platform: str) -> str | None:
    if platform.startswith("TPU"):
        return "TPU"
    if platform.startswith("A100"):
        return "A100"
    return None


def basis(chip: str, platform_or_session: str) -> str:
    if chip == "TPU":
        return TPU_BASIS
    return A100_BASIS["colab" if "olab" in platform_or_session else "carc"]


# --------------------------------------------------------------------------- Experiment 1


def exp1(t2: dict, P: Prices, su_min: float):
    primary = P.data["primary_region"]
    rows = []
    for b in t2["exp1_best"]:
        chip = chip_of(b["platform"])
        base = {
            k: b[k]
            for k in (
                "session",
                "platform",
                "tier",
                "framework",
                "mode",
                "width",
                "dtype",
                "matmul_precision",
            )
        }
        base["batch_size"] = b.get("batch_size")
        if b["status"] != "ok":
            rows.append({**base, "status": "no successful batch size: not costed"})
            continue
        sec = 10_000 / b["patches_per_s"]  # one sweep of 10,000 patches, in seconds
        row = {**base, "patches_per_s": b["patches_per_s"], "s_per_10k_patches": g(sec)}
        if chip is None:
            row.update(
                {
                    "status": "not priced (no cloud equivalent for the local CPU)",
                    "basis": "not priced",
                }
            )
            rows.append(row)
            continue
        hourly = P.hourly(chip, primary)
        usd = C.cost_per_items(hourly, sec, 10_000, per=10_000)
        check(
            "exp1 cost per 10k, two routes",
            usd,
            hourly / (3600 * b["patches_per_s"] / 10_000),
            note=f"{b['session']} {b['framework']} w{b['width']} {b['matmul_precision']}",
        )
        lo, hi = b.get("patches_per_s_ci95_lo"), b.get("patches_per_s_ci95_hi")
        exp_region = TPU_EXPERIMENT_REGION["1"] if chip == "TPU" else primary
        row.update(
            {
                "status": "ok",
                "price_id": P.get(chip, primary)["id"],
                "usd_per_hour": hourly,
                "usd_per_10k_patches": g(usd),
                "usd_per_10k_patches_ci95_lo": g(hourly * 10_000 / hi / 3600) if hi else None,
                "usd_per_10k_patches_ci95_hi": g(hourly * 10_000 / lo / 3600) if lo else None,
                "usd_per_10k_patches_experiment_region": g(
                    C.cost_per_items(P.hourly(chip, exp_region), sec, 10_000, per=10_000)
                ),
                "experiment_region": exp_region,
                "usd_per_10k_patches_spot": g(
                    C.cost_per_items(P.hourly(chip, primary, "spot"), sec, 10_000, per=10_000)
                ),
                "carc_su_per_10k_patches": g(C.carc_su(sec / 60, su_min))
                if "CARC" in b["platform"]
                else None,
                "numerics_validated": b.get("numerics_validated"),
                "basis": basis(chip, b["platform"]),
                "note": ""
                if b["width"] == 1
                else "numerical agreement not measured above 1x width",
                "source": b["source"],
            }
        )
        rows.append(row)
    comps = []
    p_t, p_a = P.hourly("TPU", primary), P.hourly("A100", primary)
    for c in t2["exp1_comparison"]:
        st = 10_000 / c["tpu_patches_per_s"]
        sa = 10_000 / c["a100_patches_per_s"]
        ct, ca = C.prorated_cost(p_t, st), C.prorated_cost(p_a, sa)
        comps.append(
            {
                "evidence": c["evidence"],
                "framework": c["framework"],
                "mode": c["mode"],
                "width": c["width"],
                "dtype": c["dtype"],
                "matmul_precision": c["matmul_precision"],
                "tpu_session": c["tpu_session"],
                "a100_session": c["a100_session"],
                "tpu_usd_per_10k": g(ct),
                "a100_usd_per_10k": g(ca),
                "cheaper": "TPU" if ct < ca else "A100",
                "cost_ratio": g(max(ct, ca) / min(ct, ca), 4),
                "breakeven_tpu_over_a100_price": g(C.breakeven_price_ratio(st, sa), 4),
                "list_price_ratio": g(p_t / p_a, 4),
                "numerics_validated_both": c["numerics_validated_both"],
                "basis": "A100 " + basis("A100", c["a100_session"]),
            }
        )
    return rows, comps


# --------------------------------------------------------------------------- Experiment 2


def exp2(t2: dict, P: Prices, su_min: float):
    primary = P.data["primary_region"]
    cfgs = []
    for c in t2["exp2_configs"]:
        chip = c["chip"]
        hourly = P.hourly(chip, primary)
        warm = c["mean_s_per_scan"]
        per_scan = C.prorated_cost(hourly, warm)
        check(
            "exp2 cost per scan, two routes",
            per_scan,
            hourly / c["aggregate_scans_per_hour_equiv"],
            rel_tol=1e-5,
            note=f"{c['comparison']} {c['config']} (via scans/hour)",
        )
        exp_region = TPU_EXPERIMENT_REGION["2"] if chip == "TPU" else primary
        cfgs.append(
            {
                "comparison": c["comparison"],
                "config": c["config"],
                "chip": chip,
                "dtype": c["dtype"],
                "precision": c["precision"],
                "sw_batch_size": c["sw_batch_size"],
                "arithmetic": c["arithmetic"],
                "scans": c["scans"],
                "complete": c["complete"],
                "warm_s_per_scan": warm,
                "first_call_s_max": c["first_call_s_max"],
                "first_call_s_min": c["first_call_s_min"],
                "usd_per_hour": hourly,
                "usd_per_scan_warm": g(per_scan),
                "usd_per_1000_scans_warm": g(1000 * per_scan),
                "usd_first_call": g(C.prorated_cost(hourly, c["first_call_s_max"])),
                "usd_per_scan_warm_experiment_region": g(
                    C.prorated_cost(P.hourly(chip, exp_region), warm)
                ),
                "experiment_region": exp_region,
                "usd_per_scan_warm_spot": g(C.prorated_cost(P.hourly(chip, primary, "spot"), warm)),
                "carc_su_per_scan": g(C.carc_su(warm / 60, su_min)) if chip == "A100" else None,
                "worst_voxels_vs_cpu": c["worst_voxels_vs_cpu"],
                "worst_pct_vs_cpu": c["worst_pct_vs_cpu"],
                **{t: c[t] for t in THRESHOLDS},
                "basis": basis(chip, "carc"),
                "sessions": c["sessions"],
            }
        )
    by_thr = []
    for comp in ("A", "B"):
        for thr in THRESHOLDS:
            pick = {}
            for chip in ("TPU", "A100"):
                elig = [
                    c
                    for c in cfgs
                    if c["comparison"] == comp and c["chip"] == chip and c["complete"] and c[thr]
                ]
                pick[chip] = tp.fastest(elig, lambda c: c["usd_per_scan_warm"])
            t, a = pick["TPU"], pick["A100"]
            row = {
                "comparison": comp,
                "threshold": thr,
                "tpu_config": t["config"] if t else "none eligible",
                "a100_config": a["config"] if a else "none eligible",
            }
            if t and a:
                ct, ca = t["usd_per_scan_warm"], a["usd_per_scan_warm"]
                row.update(
                    {
                        "tpu_usd_per_scan": ct,
                        "a100_usd_per_scan": ca,
                        "tpu_usd_per_1000_scans": t["usd_per_1000_scans_warm"],
                        "a100_usd_per_1000_scans": a["usd_per_1000_scans_warm"],
                        "tpu_worst_voxels": t["worst_voxels_vs_cpu"],
                        "a100_worst_voxels": a["worst_voxels_vs_cpu"],
                        "cheaper": "TPU" if ct < ca else "A100",
                        "cost_ratio": g(max(ct, ca) / min(ct, ca), 4),
                        "breakeven_tpu_over_a100_price": g(
                            C.breakeven_price_ratio(t["warm_s_per_scan"], a["warm_s_per_scan"]), 4
                        ),
                        "list_price_ratio": g(
                            P.hourly("TPU", primary) / P.hourly("A100", primary), 4
                        ),
                        "tpu_usd_per_scan_spot": t["usd_per_scan_warm_spot"],
                        "a100_usd_per_scan_spot": a["usd_per_scan_warm_spot"],
                        "cheaper_spot": "TPU"
                        if t["usd_per_scan_warm_spot"] < a["usd_per_scan_warm_spot"]
                        else "A100",
                        "scope": "six scans" if comp == "A" else "pilot scan only (matched batch)",
                    }
                )
            by_thr.append(row)
    return cfgs, by_thr


def amortized(cfgs: list[dict], P: Prices):
    """Every comparison-A configuration, every N and scenario (derived estimates)."""
    rows = []
    for c in [c for c in cfgs if c["comparison"] == "A"]:
        chip, hourly = c["chip"], c["usd_per_hour"]
        rule = P.rule(chip)
        for scen in (tp.COMPILE_ONCE, tp.COLD_EVERY_RUN):
            for n in N_SCANS:
                total = tp.amortized_total_s(n, c["first_call_s_max"], c["warm_s_per_scan"], scen)
                pro = C.prorated_cost(hourly, total)
                billed = C.billed_session_cost(
                    hourly, total, rule["minimum_s"], rule["increment_s"]
                )
                sens = rule.get("sensitivity_assumption")
                billed_assumed = (
                    C.billed_session_cost(hourly, total, sens["minimum_s"], sens["increment_s"])
                    if sens
                    else None
                )
                warm_only = C.prorated_cost(hourly, n * c["warm_s_per_scan"])
                rows.append(
                    {
                        "config": c["config"],
                        "chip": chip,
                        "scenario": scen,
                        "primary_scenario": scen == tp.COMPILE_ONCE,
                        "n_scans": n,
                        "first_call_s_used": c["first_call_s_max"],
                        "warm_s_per_scan": c["warm_s_per_scan"],
                        "total_s": g(total),
                        "usd_warm_only": g(warm_only),
                        "usd_total_prorated": g(pro),
                        "usd_per_scan_prorated": g(pro / n),
                        "usd_total_billed_session": g(billed),
                        "billing_rule": "stated: 1-minute minimum, then per second"
                        if rule["stated"]
                        else "not stated for Cloud TPU: shown prorated",
                        "usd_total_billed_if_1min_minimum": g(billed_assumed)
                        if billed_assumed is not None
                        else None,
                        "first_call_overhead_share": g(c["first_call_s_max"] / total, 4)
                        if scen == tp.COMPILE_ONCE
                        else 1.0,
                        **{t: c[t] for t in THRESHOLDS},
                        "kind": "derived estimate; one VM session per workload",
                    }
                )
                if scen == tp.COMPILE_ONCE and n == 1:
                    check(
                        "compile-once N=1 equals the first-call cost",
                        pro,
                        c["usd_first_call"],
                        rel_tol=1e-5,
                        note=c["config"],
                    )
                if scen == tp.COLD_EVERY_RUN:
                    check(
                        "cold-every-run = N x first-call cost",
                        pro,
                        n * C.prorated_cost(hourly, c["first_call_s_max"]),
                        note=f"{c['config']} N={n}",
                    )
                check(
                    "billed session >= prorated",
                    1.0 if billed >= pro - 1e-12 else 0.0,
                    1.0,
                    note=f"{c['config']} {scen} N={n}",
                )
    return rows


def amortized_cheapest(am: list[dict]):
    out = []
    for thr in THRESHOLDS:
        for scen in (tp.COMPILE_ONCE, tp.COLD_EVERY_RUN):
            for n in N_SCANS:
                row = {"threshold": thr, "scenario": scen, "n_scans": n}
                picks = {}
                for chip in ("TPU", "A100"):
                    elig = [
                        r
                        for r in am
                        if r["chip"] == chip
                        and r[thr]
                        and r["scenario"] == scen
                        and r["n_scans"] == n
                    ]
                    best = tp.fastest(elig, lambda r: r["usd_total_prorated"])
                    fastest_warm = tp.fastest(elig, lambda r: r["warm_s_per_scan"])
                    picks[chip] = best
                    key = chip.lower()
                    if best is None:
                        row[f"{key}_config"] = "none eligible"
                        continue
                    row.update(
                        {
                            f"{key}_config": best["config"],
                            f"{key}_usd_total": best["usd_total_prorated"],
                            f"{key}_usd_per_scan": best["usd_per_scan_prorated"],
                            f"{key}_cheapest_is_fastest_warm": best["config"]
                            == fastest_warm["config"],
                        }
                    )
                t, a = picks["TPU"], picks["A100"]
                if t and a:
                    ct, ca = t["usd_total_prorated"], a["usd_total_prorated"]
                    row["cheaper"] = "TPU" if ct < ca else ("A100" if ca < ct else "equal")
                    row["cost_ratio"] = g(max(ct, ca) / min(ct, ca), 4)
                out.append(row)
    return out


def breakevens(cfgs: list[dict]):
    """Every eligible TPU x A100 pair in comparison A: workload break-even (compile once)."""
    out = []
    A = [c for c in cfgs if c["comparison"] == "A"]
    for thr in THRESHOLDS:
        for t in [c for c in A if c["chip"] == "TPU" and c[thr]]:
            for a in [c for c in A if c["chip"] == "A100" and c[thr]]:
                b = C.breakeven_items(
                    t["first_call_s_max"],
                    t["warm_s_per_scan"],
                    t["usd_per_hour"],
                    a["first_call_s_max"],
                    a["warm_s_per_scan"],
                    a["usd_per_hour"],
                )
                name = {"a": "TPU", "b": "A100", "equal": "equal"}
                row = {
                    "threshold": thr,
                    "tpu_config": t["config"],
                    "a100_config": a["config"],
                    "cheaper_at_1_scan": name[b.cheaper_small],
                    "cheaper_at_large_n": name[b.cheaper_large],
                    "breakeven_scans": g(b.n, 5) if b.n is not None else None,
                    "breakeven_scans_ceil": math.ceil(b.n) if b.n is not None else None,
                    "note": b.note,
                    "breakeven_tpu_over_a100_price_warm": g(
                        C.breakeven_price_ratio(t["warm_s_per_scan"], a["warm_s_per_scan"]), 4
                    ),
                }
                if b.n is not None:
                    ct = t["usd_per_hour"] * (
                        t["first_call_s_max"] + (b.n - 1) * t["warm_s_per_scan"]
                    )
                    ca = a["usd_per_hour"] * (
                        a["first_call_s_max"] + (b.n - 1) * a["warm_s_per_scan"]
                    )
                    check(
                        "break-even: costs equal at n*",
                        ct,
                        ca,
                        rel_tol=1e-9,
                        note=f"{thr}: {t['config']} vs {a['config']}",
                    )
                out.append(row)
    return out


def price_sensitivity(cfgs: list[dict], P: Prices):
    """TPU price that matches the A100's cost; and the cheaper chip as each price moves."""
    primary = P.data["primary_region"]
    p_t, p_a = P.hourly("TPU", primary), P.hourly("A100", primary)
    out = []
    A = [c for c in cfgs if c["comparison"] == "A"]
    for thr in THRESHOLDS:
        for n in (1, 100, 1000):
            best = {}
            for chip in ("TPU", "A100"):
                elig = [c for c in A if c["chip"] == chip and c[thr]]
                best[chip] = tp.fastest(
                    elig,
                    lambda c, n=n: (
                        tp.amortized_total_s(
                            n, c["first_call_s_max"], c["warm_s_per_scan"], tp.COMPILE_ONCE
                        )
                        * c["usd_per_hour"]
                    ),
                )
            t, a = best["TPU"], best["A100"]
            st = tp.amortized_total_s(
                n, t["first_call_s_max"], t["warm_s_per_scan"], tp.COMPILE_ONCE
            )
            sa = tp.amortized_total_s(
                n, a["first_call_s_max"], a["warm_s_per_scan"], tp.COMPILE_ONCE
            )
            for mt in PRICE_MULTIPLIERS:
                for ma in PRICE_MULTIPLIERS:
                    ct, ca = C.prorated_cost(p_t * mt, st), C.prorated_cost(p_a * ma, sa)
                    out.append(
                        {
                            "threshold": thr,
                            "n_scans": n,
                            "scenario": tp.COMPILE_ONCE,
                            "tpu_config": t["config"],
                            "a100_config": a["config"],
                            "tpu_price_multiplier": mt,
                            "a100_price_multiplier": ma,
                            "tpu_usd_per_hour": g(p_t * mt),
                            "a100_usd_per_hour": g(p_a * ma),
                            "tpu_usd_per_scan": g(ct / n),
                            "a100_usd_per_scan": g(ca / n),
                            "cheaper": "TPU" if ct < ca else ("A100" if ca < ct else "equal"),
                            "tpu_breakeven_usd_per_hour_at_a100_price": g(p_a * ma * sa / st),
                        }
                    )
    return out


def overhead_sensitivity(cfgs: list[dict]):
    """Fixed setup / idle VM time per session added to compile-once workloads (hypothetical)."""
    out = []
    A = [c for c in cfgs if c["comparison"] == "A"]
    for thr in THRESHOLDS:
        for h in OVERHEAD_H:
            for n in N_SCANS:
                row = {"threshold": thr, "overhead_hours": h, "n_scans": n}
                vals = {}
                for chip in ("TPU", "A100"):
                    elig = [c for c in A if c["chip"] == chip and c[thr]]

                    def total(c, n=n, h=h):
                        return h * 3600 + tp.amortized_total_s(
                            n, c["first_call_s_max"], c["warm_s_per_scan"], tp.COMPILE_ONCE
                        )

                    best = tp.fastest(elig, lambda c, total=total: total(c) * c["usd_per_hour"])
                    usd = C.prorated_cost(best["usd_per_hour"], total(best))
                    vals[chip] = usd
                    row[f"{chip.lower()}_config"] = best["config"]
                    row[f"{chip.lower()}_usd_per_scan"] = g(usd / n)
                    row[f"{chip.lower()}_overhead_share"] = g(h * 3600 / total(best), 4)
                row["cheaper"] = "TPU" if vals["TPU"] < vals["A100"] else "A100"
                out.append(row)
    return out


# --------------------------------------------------------------------------- Experiment 3


def exp3(t2: dict, P: Prices, su_min: float):
    primary = P.data["primary_region"]
    rows = []
    for r in t2["exp3_throughput"]:
        chip = r["chip"]
        sec = r["median_ms"] / 1000
        hourly = P.hourly(chip, primary)
        per_win = C.prorated_cost(hourly, sec)
        check(
            "exp3 cost per window, two routes",
            per_win,
            hourly / (3600 * r["windows_per_s"]),
            rel_tol=1e-5,
            note=f"{chip} {r['model']} {r['dtype']} {r['precision']}",
        )
        exp_region = TPU_EXPERIMENT_REGION["3"] if chip == "TPU" else primary
        rows.append(
            {
                "chip": chip,
                "model": r["model"],
                "dtype": r["dtype"],
                "precision": r["precision"],
                "median_ms": r["median_ms"],
                "windows_per_s": r["windows_per_s"],
                "usd_per_hour": hourly,
                "usd_per_window": g(per_win),
                "usd_per_1000_windows": g(1000 * per_win),
                "usd_per_1000_windows_min": g(1000 * C.prorated_cost(hourly, r["min_ms"] / 1000)),
                "usd_per_1000_windows_max": g(1000 * C.prorated_cost(hourly, r["max_ms"] / 1000)),
                "usd_per_1000_windows_experiment_region": g(
                    1000 * C.prorated_cost(P.hourly(chip, exp_region), sec)
                ),
                "experiment_region": exp_region,
                "usd_per_1000_windows_spot": g(
                    1000 * C.prorated_cost(P.hourly(chip, primary, "spot"), sec)
                ),
                "carc_su_per_1000_windows": g(1000 * C.carc_su(sec / 60, su_min))
                if chip == "A100"
                else None,
                "rel_l2_vs_cpu_fp32": r["rel_l2_vs_cpu_fp32"],
                "scope": r["scope"],
                "basis": basis(chip, "carc"),
                "source": r["source"],
            }
        )
    by_thr = []
    models = sorted({r["model"] for r in rows}, key=[r["model"] for r in rows].index)
    for m in models:
        for thr, lim in zip(EXP3_THRESHOLDS, (1e-3, 1e-4), strict=True):
            pick = {}
            for chip in ("TPU", "A100"):
                elig = [
                    r
                    for r in rows
                    if r["chip"] == chip and r["model"] == m and r["rel_l2_vs_cpu_fp32"] < lim
                ]
                pick[chip] = tp.fastest(elig, lambda r: r["usd_per_window"])
            t, a = pick["TPU"], pick["A100"]
            row = {"model": m, "threshold": thr}
            for k, r in (("tpu", t), ("a100", a)):
                row[f"{k}_setting"] = f"{r['dtype']} {r['precision']}" if r else "none eligible"
                if r:
                    row[f"{k}_usd_per_1000_windows"] = r["usd_per_1000_windows"]
            if t and a:
                row.update(
                    {
                        "cheaper": "TPU" if t["usd_per_window"] < a["usd_per_window"] else "A100",
                        "cost_ratio": g(
                            max(t["usd_per_window"], a["usd_per_window"])
                            / min(t["usd_per_window"], a["usd_per_window"]),
                            4,
                        ),
                        "breakeven_tpu_over_a100_price": g(
                            C.breakeven_price_ratio(t["median_ms"], a["median_ms"]), 4
                        ),
                        "tpu_usd_per_1000_windows_spot": t["usd_per_1000_windows_spot"],
                        "a100_usd_per_1000_windows_spot": a["usd_per_1000_windows_spot"],
                        "tpu_usd_per_1000_windows_tokyo": t[
                            "usd_per_1000_windows_experiment_region"
                        ],
                    }
                )
            by_thr.append(row)
    return rows, by_thr


# --------------------------------------------------------------------------- CARC and spending


def carc(P: Prices, jobs: dict):
    rates = P.data["carc"]["su_per_resource_minute"]
    out = []
    for j in jobs["jobs"]:
        per_min = C.carc_su_per_minute(j["reserved"], rates)
        out.append(
            {
                "job": j["job"],
                "label": j["label"],
                "results": j["results"],
                "reserved": f"{j['reserved']['gpus']} A100, {j['reserved']['cpus']} CPUs, "
                f"{j['reserved']['memory_gb']} GB",
                "su_per_minute": per_min,
                "elapsed_min": j["elapsed_min"],
                "su_estimate": g(C.carc_su(j["elapsed_min"], per_min)),
                "su_upper_bound_time_limit": g(C.carc_su(j["time_limit_min"], per_min)),
                "elapsed_basis": j["elapsed_basis"],
                "kind": "estimate: reserved SU/min x recorded elapsed time; "
                "not a charged-SU record",
            }
        )
    check("CARC SU per minute for 1 A100 + 4 CPUs + 24 GB", out[0]["su_per_minute"], 18.0)
    return out


# --------------------------------------------------------------------------- SVG charts

TPU_C, A100_C, GRID, TXT, SUB = "#1a73e8", "#76b900", "#d0d7de", "#1f2328", "#59636e"


def _svg(w, h, title, body):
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


def chart_workload(amc: list[dict]) -> str:
    W, H, L, R, T, B = 760, 420, 90, 230, 66, 60
    lo, hi = 0.005, 1.0

    def X(n):
        return L + math.log10(n) / 3 * (W - L - R)

    def Y(v):
        span = math.log10(hi) - math.log10(lo)
        return T + (math.log10(hi) - math.log10(v)) / span * (H - T - B)

    thr = "<=0.003% voxels"
    body = [
        _t(
            20,
            28,
            "Projected cost per scan vs workload size, UNesT at <=0.003% voxels",
            16,
            weight="600",
        ),
        _t(
            20,
            46,
            "Cheapest eligible six-scan configuration per chip, us-east1 list prices. "
            "Solid: compile once. Dashed: cold first call every scan.",
            11,
            SUB,
        ),
        _t(
            20,
            60,
            "Derived estimates: CARC A100 times priced as a2-highgpu-1g; TPU v6e-1 at $2.70/h.",
            11,
            SUB,
        ),
    ]
    for v in (0.01, 0.1, 1.0):
        body.append(
            f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}"/>'
        )
        body.append(_t(L - 8, Y(v) + 4, f"${v:g}", 11, SUB, "end"))
    for n in N_SCANS:
        body.append(_t(X(n), H - B + 20, f"{n:,}", 11, SUB, "middle"))
    body.append(
        _t((L + W - R) / 2, H - 14, "Scans processed in one VM session (N)", 11, SUB, "middle")
    )
    li = 0
    for chip, color in (("TPU", TPU_C), ("A100", A100_C)):
        k = chip.lower()
        for scen, dash in ((tp.COMPILE_ONCE, ""), (tp.COLD_EVERY_RUN, "6 4")):
            pts = [
                (r["n_scans"], min(max(r[f"{k}_usd_per_scan"], lo), hi))
                for r in amc
                if r["threshold"] == thr and r["scenario"] == scen and f"{k}_usd_per_scan" in r
            ]
            d = " ".join(f"{X(n):.1f},{Y(v):.1f}" for n, v in pts)
            body.append(
                f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="2.5" '
                f'stroke-dasharray="{dash}"/>'
            )
            for n, v in pts:
                body.append(f'<circle cx="{X(n):.1f}" cy="{Y(v):.1f}" r="3" fill="{color}"/>')
            y = T + 10 + li * 22
            body.append(
                f'<line x1="{W - R + 15}" x2="{W - R + 45}" y1="{y}" y2="{y}" '
                f'stroke="{color}" stroke-width="2.5" stroke-dasharray="{dash}"/>'
            )
            body.append(
                _t(
                    W - R + 50,
                    y + 4,
                    f"{chip} ({'compile once' if scen == tp.COMPILE_ONCE else 'cold every scan'})",
                    10,
                )
            )
            li += 1
    return _svg(W, H, "Projected cost per scan vs workload size", body)


def _bars(title, subtitle, groups, note, W=780):
    row_h, gap = 22, 16
    H = 84 + sum(len(b) * row_h + gap + 20 for _, b in groups) + 30
    vmax = max(v for _, b in groups for _, v, _, _ in b if v is not None)
    L, R = 250, 190
    body = [_t(20, 28, title, 16, weight="600"), _t(20, 46, subtitle, 11, SUB)]
    y = 70
    for label, bars in groups:
        body.append(_t(20, y + 15, label, 12, weight="600"))
        y += 20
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
    body.append(_t(20, H - 14, note, 10, SUB))
    return _svg(W, H, title, body)


def chart_agreement(by_thr: list[dict], cfgs: list[dict]) -> str:
    groups = []
    for comp, desc in (("A", "A (6 scans)"), ("B", "B (pilot, 1 window/batch)")):
        for thr in THRESHOLDS:
            r = next(x for x in by_thr if x["comparison"] == comp and x["threshold"] == thr)
            bars = []
            for chip, color in (("TPU", TPU_C), ("A100", A100_C)):
                v = r.get(f"{chip.lower()}_usd_per_1000_scans")
                cfg = r[f"{chip.lower()}_config"]
                c = next((x for x in cfgs if x["comparison"] == comp and x["config"] == cfg), None)
                txt = (
                    f"${v:,.2f} ({c['dtype']} {c['precision']}, sw{c['sw_batch_size']})"
                    if v is not None
                    else "none eligible"
                )
                bars.append((chip, v, color, txt))
            groups.append((f"{desc} {thr}", bars))
    return _bars(
        "Projected warm cost per 1,000 UNesT scans, by numerical agreement",
        "Cheapest eligible configuration per chip; us-east1 list prices (TPU v6e-1 "
        "$2.70/h, a2-highgpu-1g $3.673385/h). Excludes first-call overhead.",
        groups,
        "Agreement = worst-scan voxels differing from the CPU fp32 output; not clinical "
        "accuracy. Source: exp2_cost_by_threshold.csv",
    )


def chart_exp3(by_thr: list[dict]) -> str:
    names = {
        "segresnet": "SegResNet",
        "swinunetr12": "SwinUNETR-12",
        "swinunetr24": "SwinUNETR-24",
        "swinunetr48": "SwinUNETR-48",
        "unetr": "UNETR",
        "unest": "UNesT",
    }
    groups = []
    for m in names:
        bars = []
        for thr, tag in zip(EXP3_THRESHOLDS, ("<1e-3", "<1e-4"), strict=True):
            r = next(x for x in by_thr if x["model"] == m and x["threshold"] == thr)
            for chip, color in (("tpu", TPU_C), ("a100", A100_C)):
                v = r.get(f"{chip}_usd_per_1000_windows")
                txt = f"${v:.3f} ({r[f'{chip}_setting']})" if v is not None else "none eligible"
                bars.append((f"{chip.upper()} {tag}", v, color, txt))
        groups.append((names[m], bars))
    return _bars(
        "Projected cost per 1,000 windows by relative L2 error threshold",
        "Network only, batch 1, one 96^3 window; random weights except UNesT. "
        "us-east1 list prices.",
        groups,
        "TPU timed in asia-northeast1 ($3.24/h there); priced at us-east1 for a common "
        "region. Source: exp3_cost_by_threshold.csv",
    )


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


def md_table(rows, cols):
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

    t2 = read_json(TASK2)
    P = Prices(read_json(INPUTS_DIR / "prices.json"))
    jobs = read_json(INPUTS_DIR / "carc_jobs.json")
    spend = read_json(INPUTS_DIR / "expenditure.json")
    su_min = C.carc_su_per_minute(
        jobs["jobs"][0]["reserved"], P.data["carc"]["su_per_resource_minute"]
    )

    # Price provenance cross-checks: component SKUs add up to the published machine price.
    for p in P.data["prices"]:
        if "components" in p:
            check(
                f"{p['id']}: SKU components sum to the machine price",
                sum(c["quantity"] * c["usd_per_unit_hour"] for c in p["components"]),
                p["usd_per_hour"],
                rel_tol=0,
                abs_tol=5e-6,
            )
    check("hour/second conversion: $3.60/h for 1 s", C.prorated_cost(3.6, 1), 0.001)
    try:
        P.get("TPU", "us-central1")
        missing = 0.0
    except C.MissingPrice:
        missing = 1.0
    check("an unverified price raises instead of being filled in", missing, 1.0)

    e1, e1c = exp1(t2, P, su_min)
    cfgs, e2t = exp2(t2, P, su_min)
    am = amortized(cfgs, P)
    amc = amortized_cheapest(am)
    be = breakevens(cfgs)
    ps = price_sensitivity(cfgs, P)
    ov = overhead_sensitivity(cfgs)
    e3, e3t = exp3(t2, P, su_min)
    su = carc(P, jobs)
    prices_used = [
        {
            k: p[k]
            for k in (
                "id",
                "chip",
                "machine",
                "region",
                "pricing_model",
                "usd_per_hour",
                "unit",
                "includes",
            )
        }
        | {"source": p["sources"][0]["url"]}
        for p in P.data["prices"]
    ]
    exp_rows = []
    for rec in spend["records"]:
        ests = rec.get("list_price_estimates") or [{}]
        for e in ests:
            exp_rows.append(
                {
                    "platform": rec["platform"],
                    "billing_record_in_repo": rec["billing_record_in_repo"],
                    "status": rec["status"],
                    **e,
                }
            )

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "prices_used": prices_used,
        "exp1_cost": e1,
        "exp1_cost_comparison": e1c,
        "exp2_cost_configs": cfgs,
        "exp2_cost_by_threshold": e2t,
        "amortized_cost": am,
        "amortized_cheapest": amc,
        "breakeven_workload": be,
        "price_sensitivity": ps,
        "overhead_sensitivity": ov,
        "exp3_cost": e3,
        "exp3_cost_by_threshold": e3t,
        "carc_su": su,
        "expenditure": exp_rows,
        "validation": VALIDATION,
    }
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", rows)
    meta = {
        "generator": "scripts/cost_analysis.py",
        "prices_version": P.data["prices_version"],
        "primary_region": P.data["primary_region"],
        "currency": P.data["currency"],
        "task2_input": rel(TASK2),
        "categories": {
            "A": "projected commercial deployment cost (list price x recorded benchmark time)",
            "B": "CARC System Units for reserved resources (not money)",
            "C": "actual expenditure: only with billing records (none in the repository)",
        },
        "validation_summary": {
            s: sum(v["status"] == s for v in VALIDATION)
            for s in sorted({v["status"] for v in VALIDATION})
        },
    }
    (out / "cost.json").write_text(
        json.dumps({"meta": meta, **tables}, indent=1, sort_keys=True) + "\n"
    )
    (out / "cost_vs_workload.svg").write_text(chart_workload(amc))
    (out / "cost_vs_agreement.svg").write_text(chart_agreement(e2t, cfgs))
    (out / "exp3_cost.svg").write_text(chart_exp3(e3t))
    lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel(p)}" for p in sorted(INPUTS, key=rel)
    ]
    (out / "inputs.sha256").write_text("\n".join(lines) + "\n")
    write_tables_md(out, meta, e1c, cfgs, e2t, amc, be, e3t, su, ov)
    return out


def write_tables_md(out, meta, e1c, cfgs, e2t, amc, be, e3t, su, ov):
    prim = [r for r in e1c if r["evidence"].startswith("primary")]
    sel = [r for r in amc if r["n_scans"] in (1, 10, 100, 1000)]
    parts = [
        "# Cost tables (generated)",
        "",
        "Generated by `scripts/cost_analysis.py`; do not edit by hand. Methods, prices and "
        "limitations are in `README.md`. All dollar figures are **projected** costs at "
        f"{meta['primary_region']} list prices ({meta['prices_version']}), not measured spending.",
        "",
        f"Validation: {meta['validation_summary']} (`validation.csv`).",
        "",
        "## Experiment 1: cost per 10,000 patches, same software (primary)",
        "",
        md_table(
            prim,
            [
                "framework",
                "mode",
                "width",
                "dtype",
                "matmul_precision",
                "tpu_session",
                "a100_session",
                "tpu_usd_per_10k",
                "a100_usd_per_10k",
                "cheaper",
                "cost_ratio",
                "breakeven_tpu_over_a100_price",
                "list_price_ratio",
                "numerics_validated_both",
            ],
        ),
        "",
        "## Experiment 2: warm cost per scan by agreement threshold",
        "",
        md_table(
            e2t,
            [
                "comparison",
                "threshold",
                "tpu_config",
                "a100_config",
                "tpu_usd_per_scan",
                "a100_usd_per_scan",
                "tpu_usd_per_1000_scans",
                "a100_usd_per_1000_scans",
                "cheaper",
                "cost_ratio",
                "breakeven_tpu_over_a100_price",
                "list_price_ratio",
                "tpu_usd_per_scan_spot",
                "a100_usd_per_scan_spot",
                "cheaper_spot",
            ],
        ),
        "",
        "## Experiment 2: every configuration",
        "",
        md_table(
            cfgs,
            [
                "comparison",
                "config",
                "complete",
                "warm_s_per_scan",
                "usd_per_scan_warm",
                "usd_per_1000_scans_warm",
                "first_call_s_max",
                "usd_first_call",
                "carc_su_per_scan",
                "worst_voxels_vs_cpu",
                "<=0.03% voxels",
                "<=0.003% voxels",
                "<=20 voxels",
            ],
        ),
        "",
        "## Compile-amortized cost, comparison A: cheapest eligible configuration (derived)",
        "",
        md_table(
            sel,
            [
                "threshold",
                "scenario",
                "n_scans",
                "tpu_config",
                "tpu_usd_total",
                "tpu_usd_per_scan",
                "tpu_cheapest_is_fastest_warm",
                "a100_config",
                "a100_usd_total",
                "a100_usd_per_scan",
                "a100_cheapest_is_fastest_warm",
                "cheaper",
                "cost_ratio",
            ],
        ),
        "",
        "## Workload break-even (compile once), every eligible pair",
        "",
        md_table(
            be,
            [
                "threshold",
                "tpu_config",
                "a100_config",
                "cheaper_at_1_scan",
                "cheaper_at_large_n",
                "breakeven_scans",
                "note",
                "breakeven_tpu_over_a100_price_warm",
            ],
        ),
        "",
        "## Setup / idle overhead sensitivity at <=0.003% voxels (hypothetical overhead)",
        "",
        md_table(
            [r for r in ov if r["threshold"] == "<=0.003% voxels"],
            [
                "overhead_hours",
                "n_scans",
                "tpu_config",
                "tpu_usd_per_scan",
                "tpu_overhead_share",
                "a100_config",
                "a100_usd_per_scan",
                "a100_overhead_share",
                "cheaper",
            ],
        ),
        "",
        "## Experiment 3: cost per 1,000 windows by relative L2 threshold",
        "",
        md_table(
            e3t,
            [
                "model",
                "threshold",
                "tpu_setting",
                "tpu_usd_per_1000_windows",
                "a100_setting",
                "a100_usd_per_1000_windows",
                "cheaper",
                "cost_ratio",
                "breakeven_tpu_over_a100_price",
                "tpu_usd_per_1000_windows_tokyo",
                "tpu_usd_per_1000_windows_spot",
                "a100_usd_per_1000_windows_spot",
            ],
        ),
        "",
        "## CARC System Units (category B, not money)",
        "",
        md_table(
            su,
            [
                "job",
                "label",
                "reserved",
                "su_per_minute",
                "elapsed_min",
                "su_estimate",
                "su_upper_bound_time_limit",
                "elapsed_basis",
            ],
        ),
        "",
    ]
    (out / "TABLES.md").write_text("\n".join(parts))


if __name__ == "__main__":
    print(main())
