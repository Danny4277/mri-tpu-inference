# ruff: noqa: E501  (long labels and descriptive strings)
"""Projected-cost analysis with the final A100-PCIe results (2026-12-08).

    python scripts/throughput_analysis_20261208.py   # first: this script reads its outputs
    python scripts/cost_analysis_20261208.py         # writes results/cost-analysis-20261208/

Reads committed files only. The 2026-12-06 cost analysis is not changed; its price snapshot
(``results/cost-analysis-20261206/inputs/prices.json``, version 2026-12-06) is reused unchanged, so
old and new projections use the same prices.

* Cost ($) = hourly price ($/h) × execution time (s) / 3,600 (``cost.prorated_cost``).
* Compile-once cost of n scans = price × (first call + (n − 1) × warm) / 3,600
  (``cost.breakeven_items`` for the crossing point).
* A100 times were measured on an A100-PCIE-40GB and are priced as a Google Cloud a2-highgpu-1g,
  which has an A100-SXM4-40GB. These are projections, not measured A2 costs.

Deterministic: sorted inputs, fixed number formatting, no timestamps.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mri_tpu_bench import cost as C  # noqa: E402
from mri_tpu_bench import throughput as tp  # noqa: E402

RES = ROOT / "results"
OUT = RES / "cost-analysis-20261208"
T8 = RES / "throughput-analysis-20261208"
DEC6_T = RES / "throughput-analysis-20261206"
DEC6_C = RES / "cost-analysis-20261206"
PRICES = DEC6_C / "inputs" / "prices.json"
REGION = "us-east1"
N_SCANS = (1, 6, 10, 100, 1000)
THRESHOLDS = ("<=0.03% voxels", "<=0.003% voxels", "<=20 voxels")
BASIS = {
    "TPU": "projected: measured on Cloud TPU v6e-1, priced at the v6e-1 list price",
    "A100": "projected: measured on A100-PCIE-40GB, priced as a2-highgpu-1g (A100-SXM4-40GB); not measured on an A2 VM",
}
INPUTS: list[Path] = []


def read(p: Path) -> str:
    INPUTS.append(p)
    return p.read_text()


def rows(p: Path) -> list[dict]:
    return list(csv.DictReader(read(p).splitlines()))


def g(x, sig=6):
    if isinstance(x, bool) or isinstance(x, int) or x is None or x == "":
        return "" if x is None else x
    return float(f"{x:.{sig}g}")


def write_csv(name: str, data: list[dict]) -> None:
    keys: list[str] = []
    for r in data:
        keys += [k for k in r if k not in keys]
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        for r in data:
            w.writerow({k: g(v) if isinstance(v, float) else v for k, v in r.items()})


def prices() -> dict:
    p = json.loads(read(PRICES))
    want = {
        ("TPU", "on_demand"): f"tpu_v6e1_{REGION}_on_demand",
        ("TPU", "spot"): f"tpu_v6e1_{REGION}_spot",
        ("A100", "on_demand"): f"a2_highgpu_1g_{REGION}_on_demand",
        ("A100", "spot"): f"a2_highgpu_1g_{REGION}_spot",
    }
    by_id = {e["id"]: e for e in p["prices"]}
    return {k: float(by_id[v]["usd_per_hour"]) for k, v in want.items()} | {
        "version": p["prices_version"]
    }


def breakeven_row(label, t_first, t_warm, a_first, a_warm, P, extra) -> dict:
    b = C.breakeven_items(
        t_first, t_warm, P[("TPU", "on_demand")], a_first, a_warm, P[("A100", "on_demand")]
    )
    name = {"a": "TPU", "b": "A100", "equal": "equal"}
    row = {
        "comparison": label,
        **extra,
        "tpu_first_call_s": t_first,
        "tpu_warm_s_per_scan": t_warm,
        "a100_first_call_s": a_first,
        "a100_warm_s_per_scan": a_warm,
        "cheaper_at_1_scan": name[b.cheaper_small],
        "cheaper_at_large_n": name[b.cheaper_large],
        "breakeven_scans": b.n,
        "breakeven_scans_ceil": math.ceil(b.n) if b.n is not None else "",
        "note": b.note,
    }
    if b.n is not None:
        ct = C.prorated_cost(P[("TPU", "on_demand")], t_first + (b.n - 1) * t_warm)
        ca = C.prorated_cost(P[("A100", "on_demand")], a_first + (b.n - 1) * a_warm)
        assert math.isclose(ct, ca, rel_tol=1e-9), (ct, ca)
        row["cost_at_breakeven_usd"] = ct
    return row


def main(out: Path | None = None) -> Path:
    global OUT
    if out is not None:
        OUT = Path(out)
    INPUTS.clear()
    OUT.mkdir(parents=True, exist_ok=True)
    P = prices()
    write_csv(
        "prices_used.csv",
        [
            {
                "chip": c,
                "model": m,
                "region": REGION,
                "usd_per_hour": P[(c, m)],
                "prices_version": P["version"],
                "source": "results/cost-analysis-20261206/inputs/prices.json (unchanged)",
            }
            for c in ("TPU", "A100")
            for m in ("on_demand", "spot")
        ],
    )

    # ---- six-scan whole-brain, matched execution
    cfgs = rows(T8 / "wholebrain_matched_configs.csv")
    mc = []
    for c in cfgs:
        ch, warm, first = c["chip"], float(c["mean_s_per_scan"]), float(c["first_call_cold_max_s"])
        h, hs = P[(ch, "on_demand")], P[(ch, "spot")]
        mc.append(
            {
                "chip": ch,
                "precision": c["precision"],
                "arithmetic": c["arithmetic"],
                "warm_s_per_scan": warm,
                "usd_per_hour": h,
                "usd_per_scan_warm": C.prorated_cost(h, warm),
                "usd_per_1000_scans_warm": 1000 * C.prorated_cost(h, warm),
                "usd_per_scan_warm_spot": C.prorated_cost(hs, warm),
                "first_call_cold_max_s": first,
                "usd_first_call": C.prorated_cost(h, first),
                "worst_voxels_vs_cpu": int(c["worst_voxels_vs_cpu"]),
                **{t: c[t] for t in THRESHOLDS},
                "basis": BASIS[ch],
            }
        )
    write_csv("wholebrain_matched_cost_configs.csv", mc)
    by_thr = []
    for t in THRESHOLDS:
        tb = tp.fastest(
            [c for c in mc if c["chip"] == "TPU" and c[t] == "True"],
            lambda c: c["usd_per_scan_warm"],
        )
        ab = tp.fastest(
            [c for c in mc if c["chip"] == "A100" and c[t] == "True"],
            lambda c: c["usd_per_scan_warm"],
        )
        cheaper = "TPU" if tb["usd_per_scan_warm"] < ab["usd_per_scan_warm"] else "A100"
        by_thr.append(
            {
                "comparison": "matched: 1 window/batch, buffered stitching, six scans",
                "threshold": t,
                "tpu_precision": tb["precision"],
                "a100_precision": ab["precision"],
                "tpu_usd_per_1000_scans": tb["usd_per_1000_scans_warm"],
                "a100_usd_per_1000_scans": ab["usd_per_1000_scans_warm"],
                "cheaper": cheaper,
                "cost_ratio": max(tb["usd_per_scan_warm"], ab["usd_per_scan_warm"])
                / min(tb["usd_per_scan_warm"], ab["usd_per_scan_warm"]),
                "breakeven_tpu_over_a100_price_warm": C.breakeven_price_ratio(
                    tb["warm_s_per_scan"], ab["warm_s_per_scan"]
                ),
                "list_price_ratio": P[("TPU", "on_demand")] / P[("A100", "on_demand")],
                "tpu_usd_per_1000_scans_spot": 1000 * tb["usd_per_scan_warm_spot"],
                "a100_usd_per_1000_scans_spot": 1000 * ab["usd_per_scan_warm_spot"],
                "cheaper_spot": "TPU"
                if tb["usd_per_scan_warm_spot"] < ab["usd_per_scan_warm_spot"]
                else "A100",
            }
        )
    write_csv("wholebrain_matched_cost_by_threshold.csv", by_thr)

    # ---- best-available six-scan (2026-12-06, unchanged) and its break-even, recomputed
    ba = [
        {"source": "cost-analysis-20261206/exp2_cost_by_threshold.csv (unchanged)", **r}
        for r in rows(DEC6_C / "exp2_cost_by_threshold.csv")
        if r["comparison"] == "A"
    ]
    write_csv("wholebrain_best_available_cost_dec6.csv", ba)
    d6 = {r["config"]: r for r in rows(DEC6_T / "exp2_configs.csv") if r["comparison"] == "A"}
    be = []
    t, a = d6["TPU buf1 fp32 high sw1"], d6["A100 monai fp32 highest sw4"]
    be.append(
        breakeven_row(
            "best-available (2026-12-06 inputs), recomputed",
            float(t["first_call_s_max"]),
            float(t["mean_s_per_scan"]),
            float(a["first_call_s_max"]),
            float(a["mean_s_per_scan"]),
            P,
            {
                "threshold": "<=0.003% voxels",
                "tpu_config": "TPU high, 1 window/batch, buffered",
                "a100_config": "A100 highest, 4 windows/batch, default stitching",
            },
        )
    )
    # ---- matched execution break-evens: every eligible TPU x A100 pair at each threshold
    for thr in THRESHOLDS:
        for tc in [c for c in mc if c["chip"] == "TPU" and c[thr] == "True"]:
            for ac in [c for c in mc if c["chip"] == "A100" and c[thr] == "True"]:
                be.append(
                    breakeven_row(
                        "matched execution (2026-12-08)",
                        tc["first_call_cold_max_s"],
                        tc["warm_s_per_scan"],
                        ac["first_call_cold_max_s"],
                        ac["warm_s_per_scan"],
                        P,
                        {
                            "threshold": thr,
                            "tpu_config": f"TPU {tc['precision']}, 1 window/batch, buffered",
                            "a100_config": f"A100 {ac['precision']}, 1 window/batch, buffered",
                        },
                    )
                )
    write_csv("breakeven_workload.csv", be)

    # ---- amortized cost, matched execution
    am = []
    for r in rows(T8 / "amortized_matched.csv"):
        h = P[(r["chip"], "on_demand")]
        tot = float(r["total_s"])
        am.append(
            {
                "chip": r["chip"],
                "precision": r["precision"],
                "scenario": r["scenario"],
                "n_scans": int(r["n_scans"]),
                "total_s": tot,
                "usd_total": C.prorated_cost(h, tot),
                "usd_per_scan": C.prorated_cost(h, tot) / int(r["n_scans"]),
                "first_call_s_used": float(r["first_call_s_used"]),
                "basis": BASIS[r["chip"]],
            }
        )
    write_csv("amortized_matched_cost.csv", am)

    # ---- CNN (shared weights), per million patches
    cnn = []
    for r in rows(T8 / "cnn_best_tested.csv"):
        a_s, t_s = float(r["a100_best_ms"]) / 1000, float(r["tpu_best_ms"]) / 1000
        ua = C.cost_per_items(P[("A100", "on_demand")], a_s, 10000, per=1e6)
        ut = C.cost_per_items(P[("TPU", "on_demand")], t_s, 10000, per=1e6)
        cnn.append(
            {
                "selection": "best among tested batch sizes",
                "framework": r["framework"],
                "width": int(r["width"]),
                "precision": r["precision"],
                "a100_batch": int(r["a100_best_batch"]),
                "tpu_batch": int(r["tpu_best_batch"]),
                "a100_usd_per_million_patches": ua,
                "tpu_usd_per_million_patches": ut,
                "cheaper": "TPU" if ut < ua else "A100",
                "cost_ratio": max(ua, ut) / min(ua, ut),
                "breakeven_tpu_over_a100_price": C.breakeven_price_ratio(t_s, a_s),
                "note": r["note"],
            }
        )
    for r in rows(T8 / "cnn_matched_batch.csv"):
        if r.get("a100_median_ms") and r.get("tpu_median_ms"):
            a_s, t_s = float(r["a100_median_ms"]) / 1000, float(r["tpu_median_ms"]) / 1000
            ua = C.cost_per_items(P[("A100", "on_demand")], a_s, 10000, per=1e6)
            ut = C.cost_per_items(P[("TPU", "on_demand")], t_s, 10000, per=1e6)
            cnn.append(
                {
                    "selection": "matched batch",
                    "framework": r["framework"],
                    "width": int(r["width"]),
                    "precision": r["precision"],
                    "a100_batch": int(r["batch"]),
                    "tpu_batch": int(r["batch"]),
                    "a100_usd_per_million_patches": ua,
                    "tpu_usd_per_million_patches": ut,
                    "cheaper": "TPU" if ut < ua else "A100",
                    "cost_ratio": max(ua, ut) / min(ua, ut),
                    "breakeven_tpu_over_a100_price": C.breakeven_price_ratio(t_s, a_s),
                    "note": "",
                }
            )
    write_csv("cnn_cost.csv", cnn)

    # ---- pilot-only A100 batch scaling (one scan; not comparable with six-scan aggregates)
    ps = []
    for r in rows(T8 / "pilot_batch_scaling_a100.csv"):
        s = float(r["median_s_per_scan"])
        ps.append(
            {
                "scope": "pilot scan only (A100); not a six-scan result",
                "precision": r["precision"],
                "windows_per_batch": int(r["windows_per_batch"]),
                "median_s_per_scan": s,
                "usd_per_1000_scans_warm": 1000 * C.prorated_cost(P[("A100", "on_demand")], s),
                "voxels_vs_cpu": int(r["voxels_vs_cpu"]),
                "basis": BASIS["A100"],
            }
        )
    write_csv("pilot_batch_scaling_cost_a100.csv", ps)

    # ---- tables
    def md(rs, cols):
        out = "| " + " | ".join(h for h, _ in cols) + " |\n|" + "---|" * len(cols) + "\n"
        for r in rs:
            out += (
                "| "
                + " | ".join(
                    (
                        f"{r[k]:.4g}"
                        if isinstance(r[k], float)
                        else "no crossing"
                        if r[k] is None
                        else str(r[k])
                    )
                    for _, k in cols
                )
                + " |\n"
            )
        return out

    tbl = "# Tables (generated by `scripts/cost_analysis_20261208.py`)\n\n"
    tbl += f"Prices: version {P['version']}, {REGION}, on demand: TPU v6e-1 ${P[('TPU', 'on_demand')]}/h, a2-highgpu-1g ${P[('A100', 'on_demand')]}/h.\n\n"
    tbl += "## Six-scan whole-brain, matched execution: cheapest eligible configuration (warm)\n\n"
    tbl += md(
        by_thr,
        [
            ("Threshold", "threshold"),
            ("TPU", "tpu_precision"),
            ("TPU $/1,000 scans", "tpu_usd_per_1000_scans"),
            ("A100", "a100_precision"),
            ("A100 $/1,000 scans", "a100_usd_per_1000_scans"),
            ("Cheaper", "cheaper"),
            ("Cost ratio", "cost_ratio"),
            ("Cheaper at spot", "cheaper_spot"),
        ],
    )
    tbl += "\n## Compile-once break-even (scans)\n\n"
    tbl += md(
        be,
        [
            ("Comparison", "comparison"),
            ("Threshold", "threshold"),
            ("TPU", "tpu_config"),
            ("A100", "a100_config"),
            ("Cheaper at 1 scan", "cheaper_at_1_scan"),
            ("Cheaper at large n", "cheaper_at_large_n"),
            ("Break-even (scans)", "breakeven_scans"),
        ],
    )
    tbl += "\n## CNN, best among tested batch sizes ($ per million patches)\n\n"
    tbl += md(
        [r for r in cnn if r["selection"].startswith("best")],
        [
            ("Framework", "framework"),
            ("Width", "width"),
            ("Precision", "precision"),
            ("A100", "a100_usd_per_million_patches"),
            ("TPU", "tpu_usd_per_million_patches"),
            ("Cheaper", "cheaper"),
            ("Ratio", "cost_ratio"),
        ],
    )
    (OUT / "TABLES.md").write_text(tbl)
    lines = sorted(
        {f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}" for p in INPUTS}
    )
    (OUT / "inputs.sha256").write_text("\n".join(lines) + "\n")
    return OUT


if __name__ == "__main__":
    print(main().relative_to(ROOT))
