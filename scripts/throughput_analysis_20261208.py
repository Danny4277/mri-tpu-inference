# ruff: noqa: E501  (long labels and descriptive strings)
"""Throughput analysis with the final A100-PCIe results (2026-12-08).

    python scripts/throughput_analysis_20261208.py      # writes results/throughput-analysis-20261208/

Reads committed result files only and measures nothing. The 2026-12-06 analysis
(``results/throughput-analysis-20261206/``) is not changed; its best-available six-scan comparison
is carried over here unchanged and kept separate from the new matched-execution comparison.

Rules (as in the 2026-12-06 analysis, ``src/mri_tpu_bench/throughput.py``):

* times come from the source records unrounded (``timings.json`` medians, ``summary.jsonl``
  medians), never from rounded report values;
* six-scan throughput = total scans / sum of the per-scan warm medians;
* threshold eligibility is decided by the worst scan; the per-scan table also says whether the
  same chip is faster on every individual scan;
* first-call amortization uses the largest *cold* first call of a configuration. TPU first calls
  that reused a program compiled earlier in the same session are listed but never used as a
  compile cost.

Deterministic: sorted inputs, fixed number formatting, no timestamps.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mri_tpu_bench import throughput as tp  # noqa: E402

RES = ROOT / "results"
OUT = RES / "throughput-analysis-20261208"
FINAL = RES / "carc-a100-final-20261208-e14acb6"
TPU_PREC = RES / "exp2-stitch-precision-20261126-459e320"
TPU_SCANS = RES / "exp2-stitch-scans-20261125-899564e"
TPU_CNN = RES / "cloud-v6e-20261207-width-validation-f3c3994"
DEC6 = RES / "throughput-analysis-20261206"
A100_DEC3 = RES / "carc-a100-20261203-459e320"

SCANS = ("pilot", "sub-01", "sub-02", "sub-03", "sub-04", "sub-05")
PRECISIONS = ("default", "high", "highest")
VOXELS = 10_223_616
WINDOWS = 196
THRESHOLDS = (
    ("<=0.03% voxels", "pct", 0.03),
    ("<=0.003% voxels", "pct", 0.003),
    ("<=20 voxels", "vox", 20),
)
N_SCANS = (1, 6, 10, 100, 1000)
ARITH = {
    ("A100", "default"): "convolutions TF32 (cuDNN default), matmuls FP32",
    ("A100", "high"): "convolutions and matmuls TF32",
    ("A100", "highest"): "FP32",
    ("TPU", "default"): "1 bf16 pass",
    ("TPU", "high"): "3 bf16 passes",
    ("TPU", "highest"): "6 bf16 passes",
}
# TPU whole-brain first calls that reused a compiled program from an earlier run of the same session
# (exp2-stitch-scans-20261125-899564e ran the buffered fp32 default program first on sub-01, 83.3 s;
# sub-02..05 then started in 13.6-14.4 s). They are not compile costs.
TPU_CACHE_HIT = {
    ("sub-02", "default"),
    ("sub-03", "default"),
    ("sub-04", "default"),
    ("sub-05", "default"),
}

INPUTS: list[Path] = []


def read(p: Path) -> str:
    INPUTS.append(p)
    return p.read_text()


def rows(p: Path) -> list[dict]:
    return list(csv.DictReader(read(p).splitlines()))


def g(x, sig=6):
    if x is None or x == "":
        return ""
    if isinstance(x, bool):
        return x
    if isinstance(x, int):
        return x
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


def rel(p: Path) -> str:
    return str(p.relative_to(ROOT))


# ------------------------------------------------------------------ whole-brain, matched execution
def wholebrain_matched() -> tuple[list[dict], list[dict], list[dict]]:
    a100 = {
        (r["scan"], r["precision"]): r
        for r in rows(FINAL / "wholebrain_agreement.csv")
        if r["sw_batch_size"] == "1"
    }
    tpu_agree = {
        (r["scan"], r["precision"]): r
        for r in rows(TPU_PREC / "agreement.csv")
        if not r["precision"].startswith("probe")
    }
    for r in rows(TPU_SCANS / "agreement.csv"):
        if r["variant"] == "monai_buf1" and r["dtype"] == "fp32":
            tpu_agree.setdefault((r["scan"], "default"), r)
    per_scan = []
    for p in PRECISIONS:
        for s in SCANS:
            a = a100[(s, p)]
            if p == "default" and s != "pilot":
                tsrc = TPU_SCANS / s / "monai_buf1-fp32" / "timings.json"
            else:
                tsrc = TPU_PREC / s / f"fix-{p}" / "timings.json"
            t = json.loads(read(tsrc))
            ta = tpu_agree[(s, p)]
            tv = int(ta["voxels_vs_cpu"])
            av = int(a["voxels_vs_cpu"])
            am, tm = float(a["median_s"]), float(t["median_s"])
            per_scan.append(
                {
                    "precision": p,
                    "scan": s,
                    "a100_median_s": am,
                    "a100_first_call_s": float(a["first_call_s"]),
                    "a100_voxels_vs_cpu": av,
                    "a100_pct_vs_cpu": 100 * av / VOXELS,
                    "a100_dice_min": float(a["dice_min"]),
                    "tpu_median_s": tm,
                    "tpu_first_call_s": float(t["warmup_s"]),
                    "tpu_first_call_kind": "cache hit (program compiled earlier in the session)"
                    if (s, p) in TPU_CACHE_HIT
                    else "cold compile",
                    "tpu_voxels_vs_cpu": tv,
                    "tpu_pct_vs_cpu": 100 * tv / VOXELS,
                    "tpu_dice_min": float(ta["dice_min"]),
                    "faster": "A100" if am < tm else "TPU",
                    "ratio_slower_over_faster": max(am, tm) / min(am, tm),
                    "a100_source": f"{rel(FINAL)}/wholebrain/S1-{s}-sw1-{p}.json",
                    "tpu_source": rel(tsrc),
                }
            )
    configs = []
    for chip in ("A100", "TPU"):
        for p in PRECISIONS:
            rs = [r for r in per_scan if r["precision"] == p]
            k = chip.lower()
            med = [r[f"{k}_median_s"] for r in rs]
            cold = [
                r[f"{k}_first_call_s"]
                for r in rs
                if chip == "A100" or (r["scan"], p) not in TPU_CACHE_HIT
            ]
            c = {
                "chip": chip,
                "precision": p,
                "arithmetic": ARITH[(chip, p)],
                "windows_per_batch": 1,
                "stitching": "MONAI buffered (buffer_steps=1)",
                "scans": len(rs),
                "sum_median_s": sum(med),
                "mean_s_per_scan": sum(med) / len(med),
                "per_scan_median_min_s": min(med),
                "per_scan_median_max_s": max(med),
                "aggregate_scans_per_s": tp.aggregate_per_second([1] * len(med), med),
                "aggregate_scans_per_hour_equiv": 3600
                * tp.aggregate_per_second([1] * len(med), med),
                "aggregate_windows_per_s": tp.aggregate_per_second([WINDOWS] * len(med), med),
                "first_call_cold_max_s": max(cold),
                "first_call_cold_min_s": min(cold),
                "cold_first_calls": len(cold),
                "worst_voxels_vs_cpu": max(r[f"{k}_voxels_vs_cpu"] for r in rs),
                "worst_pct_vs_cpu": max(r[f"{k}_pct_vs_cpu"] for r in rs),
                "min_dice": min(r[f"{k}_dice_min"] for r in rs),
            }
            for name, kind, lim in THRESHOLDS:
                c[name] = tp.eligible(
                    [c["worst_pct_vs_cpu"] if kind == "pct" else c["worst_voxels_vs_cpu"]], lim
                )
            configs.append(c)
    by_thr = []
    for name, kind, lim in THRESHOLDS:
        best = {}
        for chip in ("A100", "TPU"):
            best[chip] = tp.fastest(
                [c for c in configs if c["chip"] == chip and c[name]],
                lambda c: c["mean_s_per_scan"],
            )
        a, t = best["A100"], best["TPU"]
        faster = "A100" if a["mean_s_per_scan"] < t["mean_s_per_scan"] else "TPU"
        ratio = max(a["mean_s_per_scan"], t["mean_s_per_scan"]) / min(
            a["mean_s_per_scan"], t["mean_s_per_scan"]
        )
        scan_rows = [
            (
                next(r for r in per_scan if r["precision"] == a["precision"] and r["scan"] == s),
                next(r for r in per_scan if r["precision"] == t["precision"] and r["scan"] == s),
            )
            for s in SCANS
        ]
        per = []
        for ra, rt in scan_rows:
            f = "A100" if ra["a100_median_s"] < rt["tpu_median_s"] else "TPU"
            per.append(
                (
                    f,
                    max(ra["a100_median_s"], rt["tpu_median_s"])
                    / min(ra["a100_median_s"], rt["tpu_median_s"]),
                )
            )
        every_eligible_a = all(
            (ra["a100_pct_vs_cpu"] if kind == "pct" else ra["a100_voxels_vs_cpu"]) <= lim
            for ra, _ in scan_rows
        )
        every_eligible_t = all(
            (rt["tpu_pct_vs_cpu"] if kind == "pct" else rt["tpu_voxels_vs_cpu"]) <= lim
            for _, rt in scan_rows
        )
        by_thr.append(
            {
                "comparison": "matched: 1 window/batch, buffered stitching, same six scans and weights",
                "threshold": name,
                "a100_precision": a["precision"],
                "a100_mean_s_per_scan": a["mean_s_per_scan"],
                "a100_scans_per_hour_equiv": a["aggregate_scans_per_hour_equiv"],
                "a100_worst_voxels": a["worst_voxels_vs_cpu"],
                "tpu_precision": t["precision"],
                "tpu_mean_s_per_scan": t["mean_s_per_scan"],
                "tpu_scans_per_hour_equiv": t["aggregate_scans_per_hour_equiv"],
                "tpu_worst_voxels": t["worst_voxels_vs_cpu"],
                "faster_aggregate": faster,
                "ratio_aggregate": ratio,
                "every_scan_eligible_a100": every_eligible_a,
                "every_scan_eligible_tpu": every_eligible_t,
                "scans_where_aggregate_winner_is_faster": sum(1 for f, _ in per if f == faster),
                "faster_on_every_scan": all(f == faster for f, _ in per),
                "per_scan_ratio_min": min(r for f, r in per if f == faster),
                "per_scan_ratio_max": max(r for f, r in per if f == faster),
            }
        )
    return per_scan, configs, by_thr


def best_available_dec6() -> list[dict]:
    out = []
    for r in rows(DEC6 / "exp2_comparison.csv"):
        if r["comparison"] == "A" and r["selection"] == "threshold":
            out.append(
                {"source": "throughput-analysis-20261206/exp2_comparison.csv (unchanged)", **r}
            )
    return out


# ------------------------------------------------------------------ stitching on the A100
def stitching_a100() -> list[dict]:
    out = []
    for d in sorted((A100_DEC3 / "stitch" / "pilot").iterdir()):
        t = json.loads(read(d / "timings.json"))
        out.append(
            {
                "session": "2026-12-03 (one session, same process settings)",
                "scan": "pilot",
                "variant": t["variant"],
                "dtype": t["dtype"],
                "precision": t.get("precision", "default"),
                "windows_per_batch": t["sw_batch_size"],
                "median_s": t["median_s"],
                "min_s": min(t["times_s"]),
                "max_s": max(t["times_s"]),
                "source": rel(d / "timings.json"),
            }
        )
    for r in rows(FINAL / "wholebrain_agreement.csv"):
        if (
            r["scan"] == "pilot"
            and r["sw_batch_size"] in ("1", "4")
            and r["precision"] in ("default", "highest")
        ):
            ts = [float(v) for v in r["times_s"].split()]
            out.append(
                {
                    "session": "2026-12-08",
                    "scan": "pilot",
                    "variant": r["variant"],
                    "dtype": "fp32",
                    "precision": r["precision"],
                    "windows_per_batch": int(r["sw_batch_size"]),
                    "median_s": float(r["median_s"]),
                    "min_s": min(ts),
                    "max_s": max(ts),
                    "source": f"{rel(FINAL)}/wholebrain/{r['step']}.json",
                }
            )
    pairs = []
    dec3 = [r for r in out if r["session"].startswith("2026-12-03")]
    for r in dec3:
        if r["variant"] == "monai_buf1":
            base = next(
                (
                    b
                    for b in dec3
                    if b["variant"] == "monai"
                    and b["dtype"] == r["dtype"]
                    and b["precision"] == r["precision"]
                    and b["windows_per_batch"] == r["windows_per_batch"]
                ),
                None,
            )
            if base:
                pairs.append(
                    {
                        "comparison": "within session 2026-12-03",
                        "dtype": r["dtype"],
                        "precision": r["precision"],
                        "windows_per_batch": r["windows_per_batch"],
                        "default_stitching_s": base["median_s"],
                        "buffered_s": r["median_s"],
                        "buffered_minus_default_pct": 100 * (r["median_s"] / base["median_s"] - 1),
                    }
                )
    for r in out:
        if r["session"] == "2026-12-08":
            prev = next(
                (
                    b
                    for b in dec3
                    if b["variant"] == "monai_buf1"
                    and b["dtype"] == "fp32"
                    and b["precision"] == r["precision"]
                    and b["windows_per_batch"] == r["windows_per_batch"]
                ),
                None,
            )
            if prev:
                pairs.append(
                    {
                        "comparison": "buffered, 2026-12-08 vs 2026-12-03 (session variability)",
                        "dtype": "fp32",
                        "precision": r["precision"],
                        "windows_per_batch": r["windows_per_batch"],
                        "default_stitching_s": "",
                        "buffered_s": r["median_s"],
                        "buffered_minus_default_pct": "",
                        "session_difference_pct": 100 * (r["median_s"] / prev["median_s"] - 1),
                    }
                )
    return out, pairs


# ------------------------------------------------------------------ batch scaling (A100, pilot)
def pilot_scaling() -> list[dict]:
    out = []
    for r in rows(FINAL / "wholebrain_agreement.csv"):
        if r["scan"] != "pilot":
            continue
        sw, m = int(r["sw_batch_size"]), float(r["median_s"])
        out.append(
            {
                "scope": "pilot scan only (not a six-scan result)",
                "precision": r["precision"],
                "windows_per_batch": sw,
                "network_calls_per_scan": -(-WINDOWS // sw),
                "median_s_per_scan": m,
                "ms_per_window": 1000 * m / WINDOWS,
                "windows_per_s": WINDOWS / m,
                "scans_per_hour_equiv": 3600 / m,
                "first_call_s": float(r["first_call_s"]),
                "voxels_vs_cpu": int(r["voxels_vs_cpu"]),
                "first_call_peak_allocated_GiB": int(r["first_call_peak_allocated_bytes"]) / 2**30,
                "first_call_peak_reserved_GiB": int(r["first_call_peak_reserved_bytes"]) / 2**30,
                "timed_peak_allocated_GiB": int(r["timed_peak_allocated_bytes"]) / 2**30,
                "timed_peak_reserved_GiB": int(r["timed_peak_reserved_bytes"]) / 2**30,
                "host_peak_rss_GiB": int(r["host_peak_rss_bytes"]) / 2**30,
                "largest_tested": sw == 8,
                "source": f"{rel(FINAL)}/wholebrain/{r['step']}.json",
            }
        )
    out.sort(key=lambda r: (PRECISIONS.index(r["precision"]), r["windows_per_batch"]))
    return out


def network_scaling() -> list[dict]:
    out = []
    for r in rows(FINAL / "network_scaling.csv"):
        b, mb = int(r["batch"]), float(r["median_ms_per_batch"])
        out.append(
            {
                "model": r["model"],
                "precision": r["precision"],
                "batch_windows": b,
                "median_ms_per_batch": mb,
                "median_ms_per_window": mb / b,
                "windows_per_s": 1000 * b / mb,
                "first_call_s": float(r["first_call_s"]),
                "rel_l2_vs_cpu_fp32": float(r["rel_l2_vs_cpu_fp32"]),
                "first_call_peak_allocated_GiB": int(r["first_call_peak_allocated_bytes"]) / 2**30,
                "timed_peak_allocated_GiB": int(r["timed_peak_allocated_bytes"]) / 2**30,
                "timed_peak_reserved_GiB": int(r["timed_peak_reserved_bytes"]) / 2**30,
                "host_peak_rss_GiB": int(r["host_peak_rss_bytes"]) / 2**30,
                "largest_tested": b == 8,
                "source": f"{rel(FINAL)}/network/{r['step']}.json",
            }
        )
    out.sort(key=lambda r: (r["model"], PRECISIONS.index(r["precision"]), r["batch_windows"]))
    return out


# ------------------------------------------------------------------ CNN
def cnn() -> tuple[list[dict], list[dict], list[dict]]:
    a100 = [r for r in rows(FINAL / "cnn_numerics.csv")]
    tpu = rows(TPU_CNN / "by_config.csv")

    def tget(fw, w, p, b):
        return next(
            (
                t
                for t in tpu
                if t["framework"] == fw
                and int(t["width"]) == w
                and t["precision"] == p
                and int(t["batch"]) == b
            ),
            None,
        )

    matched = []
    for r in a100:
        fw, w, p, b = r["framework"], int(r["width"]), r["precision"], int(r["batch"])
        t = tget(fw, w, p, b)
        row = {
            "framework": fw,
            "width": w,
            "precision": p,
            "batch": b,
            "a100_status": r["status"],
            "tpu_status": t["status"] if t else "not run",
        }
        if r["status"] == "ok":
            am = float(r["median_ms"])
            row.update(
                a100_median_ms=am,
                a100_patches_per_s=10000 / (am / 1000),
                a100_max_abs=float(r["max_abs_diff"]),
                a100_rel_l2=float(r["rel_l2"]),
                a100_patches_over_1e3=int(r["patches_over_1e3"]),
            )
        if t and t["status"] == "ok":
            tm = float(t["median_ms"])
            row.update(
                tpu_median_ms=tm,
                tpu_patches_per_s=10000 / (tm / 1000),
                tpu_max_abs=float(t["max_abs_diff"]),
                tpu_rel_l2=float(t["rel_l2"]),
                tpu_patches_over_1e3=int(t["patches_over_threshold"]),
            )
        if "a100_median_ms" in row and "tpu_median_ms" in row:
            am, tm = row["a100_median_ms"], row["tpu_median_ms"]
            row["faster"] = "A100" if am < tm else "TPU"
            row["ratio_slower_over_faster"] = max(am, tm) / min(am, tm)
        row["a100_error"] = r["error"]
        matched.append(row)
    matched.sort(
        key=lambda r: (r["framework"], r["width"], PRECISIONS.index(r["precision"]), r["batch"])
    )
    best = []
    for key in sorted(
        {(r["framework"], r["width"], r["precision"]) for r in matched},
        key=lambda k: (k[0], k[1], PRECISIONS.index(k[2])),
    ):
        fw, w, p = key
        a = [
            r
            for r in matched
            if (r["framework"], r["width"], r["precision"]) == key and "a100_median_ms" in r
        ]
        t = [
            x
            for x in tpu
            if x["framework"] == fw
            and int(x["width"]) == w
            and x["precision"] == p
            and x["status"] == "ok"
        ]
        ab = min(a, key=lambda r: r["a100_median_ms"])
        tb = min(t, key=lambda x: float(x["median_ms"]))
        am, tm = ab["a100_median_ms"], float(tb["median_ms"])
        best.append(
            {
                "framework": fw,
                "width": w,
                "precision": p,
                "a100_batches_tested_ok": " ".join(str(r["batch"]) for r in a),
                "a100_batches_failed": " ".join(
                    str(r["batch"])
                    for r in matched
                    if (r["framework"], r["width"], r["precision"]) == key
                    and r["a100_status"] != "ok"
                ),
                "a100_best_batch": ab["batch"],
                "a100_best_ms": am,
                "a100_best_patches_per_s": 10000 / (am / 1000),
                "tpu_batches_tested_ok": " ".join(x["batch"] for x in t),
                "tpu_best_batch": int(tb["batch"]),
                "tpu_best_ms": tm,
                "tpu_best_patches_per_s": 10000 / (tm / 1000),
                "faster": "A100" if am < tm else "TPU",
                "ratio_slower_over_faster": max(am, tm) / min(am, tm),
                "note": "single A100 batch size tested: best batch not established"
                if len(a) == 1
                else "",
            }
        )
    hist = []
    for r in rows(DEC6 / "exp1_best.csv"):
        if r["width"] == "8" and r["framework"] == "jax" and r["tier"].startswith("primary"):
            hist.append(
                {
                    "source": "throughput-analysis-20261206/exp1_best.csv (historical; weights not the shared files)",
                    **{
                        k: r[k]
                        for k in (
                            "session",
                            "platform",
                            "framework",
                            "width",
                            "matmul_precision",
                            "batch_sizes_measured",
                            "batch_sizes_failed",
                            "batch_size",
                            "median_ms",
                            "patches_per_s",
                        )
                    },
                }
            )
    return matched, best, hist


# ------------------------------------------------------------------ amortization
def amortized(configs: list[dict]) -> list[dict]:
    out = []
    for c in configs:
        for scen in (tp.COMPILE_ONCE, tp.COLD_EVERY_RUN):
            for n in N_SCANS:
                total = tp.amortized_total_s(
                    n, c["first_call_cold_max_s"], c["mean_s_per_scan"], scen
                )
                out.append(
                    {
                        "chip": c["chip"],
                        "precision": c["precision"],
                        "scenario": scen,
                        "n_scans": n,
                        "first_call_s_used": c["first_call_cold_max_s"],
                        "warm_s_per_scan": c["mean_s_per_scan"],
                        "total_s": total,
                        "mean_s_per_scan": total / n,
                        "aggregate_scans_per_hour_equiv": 3600 * n / total,
                        "share_of_time_in_first_call": c["first_call_cold_max_s"] / total
                        if scen == tp.COMPILE_ONCE
                        else 1.0,
                        "kind": "derived estimate (not a measured sustained rate)",
                    }
                )
    return out


def md(rows_, cols):
    head = "| " + " | ".join(h for h, _ in cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = ""
    for r in rows_:
        cells = []
        for _, f in cols:
            v = f(r) if callable(f) else r[f]
            cells.append(f"{v:.4g}" if isinstance(v, float) else str(v))
        body += "| " + " | ".join(cells) + " |\n"
    return head + body


def main(out: Path | None = None) -> Path:
    global OUT
    if out is not None:
        OUT = Path(out)
    INPUTS.clear()
    OUT.mkdir(parents=True, exist_ok=True)
    per_scan, configs, by_thr = wholebrain_matched()
    ba = best_available_dec6()
    st, st_pairs = stitching_a100()
    ps = pilot_scaling()
    ns = network_scaling()
    m, b, h = cnn()
    am = amortized(configs)
    write_csv("wholebrain_matched_per_scan.csv", per_scan)
    write_csv("wholebrain_matched_configs.csv", configs)
    write_csv("wholebrain_matched_by_threshold.csv", by_thr)
    write_csv("wholebrain_best_available_dec6.csv", ba)
    write_csv("a100_stitching_runs.csv", st)
    write_csv("a100_stitching_comparison.csv", st_pairs)
    write_csv("pilot_batch_scaling_a100.csv", ps)
    write_csv("network_batch_scaling_a100.csv", ns)
    write_csv("cnn_matched_batch.csv", m)
    write_csv("cnn_best_tested.csv", b)
    write_csv("cnn_width8_historical.csv", h)
    write_csv("amortized_matched.csv", am)
    tables = "# Tables (generated by `scripts/throughput_analysis_20261208.py`)\n\n"
    tables += "## Six-scan whole-brain, matched execution (1 window/batch, buffered stitching)\n\n"
    tables += md(
        by_thr,
        [
            ("Threshold", "threshold"),
            ("A100", "a100_precision"),
            ("A100 s/scan", "a100_mean_s_per_scan"),
            ("TPU", "tpu_precision"),
            ("TPU s/scan", "tpu_mean_s_per_scan"),
            ("Faster (aggregate)", "faster_aggregate"),
            ("Ratio", "ratio_aggregate"),
            ("Faster on every scan", "faster_on_every_scan"),
            ("Per-scan ratio min", "per_scan_ratio_min"),
            ("max", "per_scan_ratio_max"),
        ],
    )
    tables += "\n## Six-scan configurations\n\n" + md(
        configs,
        [
            ("Chip", "chip"),
            ("Precision", "precision"),
            ("Sum of medians (s)", "sum_median_s"),
            ("s/scan", "mean_s_per_scan"),
            ("Scans/h equiv.", "aggregate_scans_per_hour_equiv"),
            ("Cold first call max (s)", "first_call_cold_max_s"),
            ("Worst voxels", "worst_voxels_vs_cpu"),
            ("Min Dice", "min_dice"),
        ],
    )
    tables += "\n## CNN, best among tested batch sizes\n\n" + md(
        b,
        [
            ("Framework", "framework"),
            ("Width", "width"),
            ("Precision", "precision"),
            ("A100 batch", "a100_best_batch"),
            ("A100 ms", "a100_best_ms"),
            ("TPU batch", "tpu_best_batch"),
            ("TPU ms", "tpu_best_ms"),
            ("Faster", "faster"),
            ("Ratio", "ratio_slower_over_faster"),
            ("Note", "note"),
        ],
    )
    tables += "\n## A100 stitching: buffered vs default\n\n" + md(
        st_pairs,
        [
            ("Comparison", "comparison"),
            ("dtype", "dtype"),
            ("Precision", "precision"),
            ("Windows/batch", "windows_per_batch"),
            ("Default stitching (s)", "default_stitching_s"),
            ("Buffered (s)", "buffered_s"),
            ("Buffered − default (%)", "buffered_minus_default_pct"),
            ("Session difference (%)", lambda r: r.get("session_difference_pct", "")),
        ],
    )
    (OUT / "TABLES.md").write_text(tables)
    lines = sorted({f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel(p)}" for p in INPUTS})
    (OUT / "inputs.sha256").write_text("\n".join(lines) + "\n")
    return OUT


if __name__ == "__main__":
    print(main().relative_to(ROOT))
