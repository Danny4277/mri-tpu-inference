# ruff: noqa: E501  (long figure captions and SVG text)
"""Quantitative README/blog figures from committed results (standard library only, deterministic).

    python scripts/figures/make_figures.py        # writes assets/figures/*.svg

Every number drawn is read from a committed file under results/ (paths in SOURCES below and in
assets/figures/SOURCES.md), except the historical Colab width sweep and the XProf breakdown, which
exist only as README / report tables; those values are copied here verbatim with their source.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from svg import (
    A100,
    A100_SHADES,
    MUTED,
    PRECISION,
    SVG,
    TPU,
    TPU_SHADES,
    LinAxis,
    LogAxis,
    legend,
    sci,
)

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = ROOT / "assets/figures"
T2 = RES / "throughput-analysis-20261206"
T3 = RES / "cost-analysis-20261206"
VAL = RES / "cloud-v6e-20261207-width-validation-f3c3994"
REVAL = RES / "carc-a100-width-revalidation-20261206"
PRECS = ("default", "high", "highest")


def rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(name: str, svg: SVG) -> None:
    (OUT / name).write_text(svg.render())


# --------------------------------------------------------------------------- Figure 2 methodology
def methodology() -> None:
    s = SVG(
        900,
        470,
        "Experimental methodology",
        "Brain MRI from OpenNeuro ds000114 is preprocessed and fed to three workloads. Experiment 1, "
        "a controlled 3D CNN on 10,000 patches, runs JAX and PyTorch on TPU v6e-1, A100-PCIe (university cluster), "
        "A100-SXM4 (Colab, early runs) and the M4 Pro CPU. Experiment 2, MONAI UNesT whole-brain segmentation on six "
        "scans, runs PyTorch on TPU v6e-1 and A100-PCIe, with CPU FP32 references. Experiment 3, "
        "six segmentation networks on one 96-cubed window, runs PyTorch on TPU v6e-1 and A100-PCIe. "
        "Outputs are scored for latency, agreement with references, profiles, throughput and cost.",
    )

    def box(x, y, w, h, title, lines, accent=None):
        s.rect(x, y, w, h, cls="box", rx=8)
        if accent:
            s.rect(x, y, 5, h, fill=accent, rx=2)
        s.text(x + w / 2, y + 22, title, size=14, anchor="middle", weight="600")
        for i, ln in enumerate(lines):
            s.text(x + w / 2, y + 42 + i * 17, ln, size=12, anchor="middle", cls="muted")

    def arrow(x1, y1, x2, y2):
        s.line(x1, y1, x2, y2, cls="axis", width=1.5)
        s.add(f'<polygon points="{x2},{y2} {x2 - 5},{y2 - 8} {x2 + 5},{y2 - 8}" class="inkfill"/>')

    box(
        250,
        10,
        400,
        62,
        "Brain MRI: OpenNeuro ds000114 (T1)",
        ["pilot scan (SHA-256 pinned) + sub-01 … sub-05"],
    )
    arrow(450, 72, 450, 94)
    box(
        250,
        96,
        400,
        62,
        "Preprocessing",
        [
            "Exp 1: min–max scaling, 10,000 random 32³ patches (seed 42)",
            "Exp 2–3: z-score (nonzero); 96³ windows",
        ],
    )
    for x in (150, 450, 750):
        arrow(450 if x == 450 else x, 158 if x == 450 else 178, x, 196)
    s.line(150, 178, 750, 178, cls="axis", width=1.5)
    s.line(450, 158, 450, 178, cls="axis", width=1.5)
    W = 280
    exps = [
        (
            "Exp 1 · Controlled 3D CNN",
            ["74k–4.5M parameters, widths 1×–8×", "batch 250–10,000; 3 precisions"],
        ),
        ("Exp 2 · MONAI UNesT", ["87M parameters, 133 structures", "196 sliding windows per scan"]),
        ("Exp 3 · Architecture pilot", ["6 networks, one 96³ window", "batch 1, network only"]),
    ]
    for i, (t, ln) in enumerate(exps):
        box(10 + i * 300, 198, W, 80, t, ln)
    cover = [
        [
            ("JAX + PyTorch", ""),
            ("TPU v6e-1", TPU),
            ("A100-PCIe + Colab SXM4", A100),
            ("M4 Pro CPU", MUTED),
        ],
        [
            ("PyTorch (MONAI)", ""),
            ("TPU v6e-1", TPU),
            ("A100-PCIe", A100),
            ("CPU FP32 reference", MUTED),
        ],
        [
            ("PyTorch (MONAI)", ""),
            ("TPU v6e-1", TPU),
            ("A100-PCIe", A100),
            ("CPU FP32 reference", MUTED),
        ],
    ]
    for i, items in enumerate(cover):
        x0 = 10 + i * 300
        arrow(x0 + W / 2, 278, x0 + W / 2, 298)
        s.rect(x0, 300, W, 88, cls="box", rx=8)
        s.text(x0 + W / 2, 320, items[0][0], size=13, anchor="middle", weight="600")
        for j, (lab, col) in enumerate(items[1:]):
            yy = 340 + j * 16
            s.rect(x0 + 60, yy - 9, 10, 10, fill=col, rx=2)
            s.text(x0 + 78, yy, lab, size=12)
    for i in range(3):
        x0 = 10 + i * 300 + W / 2
        s.line(x0, 388, x0, 404, cls="axis", width=1.5)
    s.line(150, 404, 750, 404, cls="axis", width=1.5)
    arrow(450, 404, 450, 414)
    s.rect(130, 416, 640, 48, cls="box", rx=8)
    s.text(
        450,
        436,
        "Measured: warm latency, first-call latency, agreement with float64 / FP32 CPU, XProf",
        size=12,
        anchor="middle",
    )
    s.text(
        450,
        454,
        "Derived: throughput, compile-amortized throughput  ·  Projected: cloud cost per scan",
        size=12,
        anchor="middle",
        cls="muted",
    )
    write("methodology.svg", s)


# --------------------------------------------------------------------------- Figure 3 crossover
# Historical Nov 19 sweeps, best batch size, ms per 10,000 patches, copied from
# results/colab-a100-20261119-width/README.md (TPU / A100 columns; TPU values are the
# results/cloud-v6e-20261119-width-e90a44e sweep). Colab ran different software from the TPU.
COLAB = {
    "default": {"tpu": [46.4, 52.8, 61.7, 90.6], "a100": [39.6, 63.5, 120.4, 273.2]},
    "highest": {"tpu": [60.7, 89.3, 135.4, 244.0], "a100": [56.7, 155.7, 527.5, 1958.3]},
}


def crossover() -> None:
    prim = [r for r in rows(T2 / "exp1_comparison.csv") if r["evidence"].startswith("primary")]
    prim = [r for r in prim if r["framework"] == "jax" and r["dtype"] == "fp32"]
    carc: dict = {}
    for r in prim:
        k = (int(r["width"]), r["matmul_precision"])
        d = carc.setdefault(k, {"tpu": set(), "a100": set()})
        d["tpu"].add(1e7 / float(r["tpu_patches_per_s"]))  # ms per 10,000 patches
        d["a100"].add(1e7 / float(r["a100_patches_per_s"]))
    s = SVG(
        920,
        420,
        "CNN width scaling: TPU v6e-1 versus A100",
        "Left: historical Nov 19 sweep, TPU v6e-1 against Colab A100 (different software), JAX, "
        "widths 1, 2, 4 and 8. Default: TPU 46.4, 52.8, 61.7, 90.6 ms; A100 39.6, 63.5, 120.4, "
        "273.2 ms. Highest: TPU 60.7, 89.3, 135.4, 244.0 ms; A100 56.7, 155.7, 527.5, 1958.3 ms. "
        "Right: matched JAX version (0.12.1), not identical backend compilers or batch sizes, TPU v6e-1 against A100-PCIe, widths 1 and 8 only; "
        "at width 8 the TPU is 3.4 times faster at default and 7.5 times at highest; widths 2 and 4 "
        "were not measured on the A100-PCIe (a limitation of this comparison).",
    )
    y = LogAxis(30, 3000, 350, 60)
    panels = [
        (70, 420, "Historical sweep (Nov 19): TPU v6e-1 vs Colab A100-SXM4", True),
        (520, 870, "Matched JAX 0.12.1: TPU v6e-1 vs A100-PCIe", False),
    ]
    xs = [1, 2, 4, 8]
    for p0, p1, title, hist in panels:
        x = LinAxis(0, 3, p0 + 20, p1 - (20 if hist else 160))
        s.text((p0 + p1) / 2, 30, title, size=14, anchor="middle", weight="600")
        for v in (30, 100, 300, 1000, 3000):
            s.line(p0, y(v), p1, y(v), cls="grid")
            s.text(p0 - 6, y(v) + 4, f"{v:,}", size=11, anchor="end", cls="muted")
        s.line(p0, 350, p1, 350, cls="axis")
        for i, w in enumerate(xs):
            s.text(x(i), 368, f"{w}×", size=12, anchor="middle")
        s.text(
            (p0 + p1) / 2,
            388,
            "CNN width (channels × 1, 2, 4, 8)",
            size=12,
            anchor="middle",
            cls="muted",
        )
        if hist:
            s.text(
                p0 - 46,
                205,
                "ms per 10,000 patches (log)",
                size=12,
                anchor="middle",
                rotate=-90,
                cls="muted",
            )
            for prec, dash in (("default", None), ("highest", "6 4")):
                for chip, col in (("tpu", TPU), ("a100", A100)):
                    pts = [(x(i), y(v)) for i, v in enumerate(COLAB[prec][chip])]
                    s.path(pts, col, 2.2, dash)
                    for px, py in pts:
                        s.marker("circle", px, py, 3.5, col, hollow=dash is not None)
            s.text(x(3) - 8, y(1958.3) - 8, "Colab: TPU 8.0×", size=11, anchor="end", weight="600")
            s.text(x(3) - 8, y(90.6) + 18, "TPU 3.0×", size=11, anchor="end", weight="600")
        else:
            for i in (1, 2):
                s.rect(x(i) - 20, 70, 40, 270, cls="box", rx=4, opacity=0.6)
                s.text(x(i), 200, "A100", size=11, anchor="middle", cls="muted")
                s.text(x(i), 214, "not", size=11, anchor="middle", cls="muted")
                s.text(x(i), 228, "measured", size=11, anchor="middle", cls="muted")
            offs = {"default": -12, "high": 0, "highest": 12}
            for (w, prec), d in sorted(carc.items()):
                i = xs.index(w)
                for chip, shades, kind in (
                    ("tpu", TPU_SHADES, "circle"),
                    ("a100", A100_SHADES, "square"),
                ):
                    lo, hi = min(d[chip]), max(d[chip])
                    cx = x(i) + offs[prec] + (-3 if chip == "tpu" else 3)
                    if hi / lo > 1.002:
                        s.line(cx, y(lo), cx, y(hi), stroke=shades[prec], width=2)
                    s.marker(kind, cx, y(math.sqrt(lo * hi)), 4.5, shades[prec])

            def ratio(w, p):
                d = carc[(w, p)]
                rs = [a / t for a in d["a100"] for t in d["tpu"]]
                return min(rs), max(rs)

            for p, yv in (("highest", 1840), ("high", 420), ("default", 230)):
                lo, hi = ratio(8, p)
                s.text(x(3) + 22, y(yv) + 4, f"TPU {lo:.3f}–{hi:.3f}× ({p})", size=11, weight="600")
            lo, hi = ratio(1, "default")
            s.text(x(0) - 10, y(110), f"A100 {1 / hi:.3f}–{1 / lo:.3f}×", size=11, weight="600")
            s.text(x(0) - 10, y(110) + 14, "faster (default)", size=11, weight="600")
    legend(
        s,
        80,
        70,
        [
            ("line", TPU, "TPU default"),
            ("dash", TPU, "TPU highest"),
            ("line", A100, "Colab A100-SXM4 default"),
            ("dash", A100, "Colab A100-SXM4 highest"),
        ],
        11,
        15,
    )
    legend(
        s,
        770,
        262,
        [
            ("circle", TPU_SHADES["default"], "TPU default"),
            ("circle", TPU_SHADES["high"], "TPU high"),
            ("circle", TPU_SHADES["highest"], "TPU highest"),
            ("square", A100_SHADES["default"], "A100 default"),
            ("square", A100_SHADES["high"], "A100 high"),
            ("square", A100_SHADES["highest"], "A100 highest"),
        ],
        11,
        15,
    )
    s.text(
        460,
        412,
        "Measured median latency at each configuration's fastest batch size. Bars span two TPU sessions × two A100 jobs.",
        size=11,
        anchor="middle",
        cls="muted",
    )
    write("cnn-width-scaling.svg", s)


# --------------------------------------------------------------------------- Figure 4 numerics
def numerics() -> None:
    tpu = rows(VAL / "by_config.csv")
    a100 = []
    for w in (1, 8):
        for r in rows(REVAL / f"numerics_w{w}.csv"):
            a100.append((w, r))
    import json

    cfg = json.loads((REVAL / "inputs.json").read_text())
    s = SVG(
        940,
        492,
        "Numerical error against float64 by CNN width and precision",
        "Log-scale maximum absolute error and relative L2 error of TPU v6e-1 outputs (Dec 7, shared "
        "weights) against float64 CPU references, at widths 1, 2, 4 and 8. Default: max abs 7.0e-3 to "
        "8.7e-3; high: 3.4e-5 to 5.0e-5; highest: 3.5e-7 to 5.6e-7. JAX covers widths 1 to 8, compiled "
        "PyTorch widths 2 to 8; all nine compiled PyTorch runs at batch 10,000 failed. Historical A100 "
        "run 2 values (JAX) at widths 1 and 8 are shown as hollow squares.",
    )
    metrics = [
        ("max_abs_diff", "Maximum absolute error", 1e-7, 1e-1),
        ("rel_l2", "Relative L2 error", 1e-8, 1e-1),
    ]
    fw_off = {"jax": -9, "torch": 9}
    xs = [1, 2, 4, 8]
    run_cfg = cfg["run2_outputs"]  # run directory -> framework, width, matmul_precision
    for m, (metric, title, lo, hi) in enumerate(metrics):
        p0, p1 = 80 + m * 460, 420 + m * 460
        x = LinAxis(-0.4, 3.4, p0, p1)
        y = LogAxis(lo, hi, 380, 60)
        s.text((p0 + p1) / 2, 34, title, size=14, anchor="middle", weight="600")
        for v in y.decades():
            s.line(p0, y(v), p1, y(v), cls="grid")
            s.text(p0 - 6, y(v) + 4, sci(v), size=11, anchor="end", cls="muted")
        s.line(p0, 380, p1, 380, cls="axis")
        for i, w in enumerate(xs):
            s.text(x(i), 398, f"{w}×", size=12, anchor="middle")
        s.text((p0 + p1) / 2, 418, "CNN width", size=12, anchor="middle", cls="muted")
        if metric == "max_abs_diff":
            s.line(p0, y(1e-3), p1, y(1e-3), stroke="#d1495b", width=1, dash="4 3")
            s.text(
                p1 - 4, y(1e-3) - 5, "1e-3 patch threshold", size=11, anchor="end", fill="#d1495b"
            )
        for fw, kind in (("jax", "circle"), ("torch", "triangle")):
            for prec in PRECS:
                for i, w in enumerate(xs):
                    sel = [
                        r
                        for r in tpu
                        if r["framework"] == fw and int(r["width"]) == w and r["precision"] == prec
                    ]
                    ok = [float(r[metric]) for r in sel if r["status"] == "ok"]
                    cx = x(i) + fw_off[fw] + {"default": -3, "high": 0, "highest": 3}[prec]
                    if not sel:
                        if prec == "high":
                            s.text(
                                x(i) + fw_off[fw],
                                372,
                                "not run",
                                size=10,
                                anchor="middle",
                                cls="muted",
                            )
                        continue
                    if ok:
                        s.line(cx, y(min(ok)), cx, y(max(ok)), stroke=PRECISION[prec], width=2)
                        s.marker(kind, cx, y(math.sqrt(min(ok) * max(ok))), 4, PRECISION[prec])
        # historical A100 run 2 (hollow markers, offset right of the TPU columns)
        for prec in PRECS:
            vals = {}
            for w, r in a100:
                info = run_cfg.get(r["run"], {})
                if info.get("framework") != "jax" or info.get("matmul_precision") != prec:
                    continue
                vals.setdefault(w, []).append(float(r[metric]))
            for w, v in vals.items():
                cx = x(xs.index(w)) + 24
                s.line(cx, y(min(v)), cx, y(max(v)), stroke=PRECISION[prec], width=1.5)
                s.marker(
                    "square", cx, y(math.sqrt(min(v) * max(v))), 4, PRECISION[prec], hollow=True
                )
    items = [
        ("bar", PRECISION["default"], "default (TPU: 1 bf16 pass)"),
        ("bar", PRECISION["high"], "high (3 passes)"),
        ("bar", PRECISION["highest"], "highest (6 passes)"),
    ]
    for i, it in enumerate(items):
        legend(s, 80 + i * 200, 448, [it], 11)
    legend(s, 640, 448, [("circle", MUTED, "TPU JAX")], 11)
    legend(s, 730, 448, [("triangle", MUTED, "TPU PyTorch")], 11)
    legend(s, 840, 448, [("square", MUTED, "A100 JAX", True)], 11)
    s.text(
        470,
        466,
        "TPU: Dec 7, shared SHA-256-verified weights. Bars span batch sizes 250–10,000 (PyTorch 250–2,000: "
        "all 9 batch-10,000 compiled-PyTorch runs failed).",
        size=11,
        anchor="middle",
        cls="muted",
    )
    s.text(
        470,
        482,
        "A100 JAX: historical run 2 (Dec 3), re-validated offline; default and high overlap (byte-identical "
        "in 6 of 7 configurations); width-8 weight file not kept.",
        size=11,
        anchor="middle",
        cls="muted",
    )
    write("numerics-by-width.svg", s)


# --------------------------------------------------------------------------- Figure 5 whole brain
def wholebrain() -> None:
    comp = [r for r in rows(T2 / "exp2_comparison.csv") if r["selection"] == "threshold"]
    s = SVG(
        940,
        600,
        "Whole-brain UNesT latency at three agreement thresholds",
        "Seconds per scan for the fastest eligible configuration on each chip. Six scans, best "
        "available (TPU 1 window per batch, A100 4): at most 0.03% voxel disagreement TPU 12.26 s vs "
        "A100 3.09 s; at most 0.003% 12.26 vs 10.94 s; at most 20 voxels 18.03 vs 10.94 s. Pilot scan, "
        "both at 1 window per batch: 12.34 vs 3.42 s; 12.34 vs 15.63 s (TPU 1.27 times faster); 18.13 vs "
        "15.63 s. Agreement is measured against the CPU FP32 output, not ground truth.",
    )
    crit = {
        "<=0.03% voxels": "≤ 0.03% voxels",
        "<=0.003% voxels": "≤ 0.003% voxels",
        "<=20 voxels": "≤ 20 voxels",
    }
    panels = [
        (
            "A",
            20,
            "A · Six scans, best available configurations",
            "TPU 1 window/batch (compiler limit) · A100 4 windows/batch",
        ),
        (
            "B",
            300,
            "B · Pilot scan only, matched sliding-window batch",
            "both 1 window/batch · stitching, arithmetic and compiler still differ",
        ),
    ]
    x = LinAxis(0, 20, 160, 540)
    for cmp_, top, title, sub in panels:
        s.text(20, top + 14, title, size=14, weight="600")
        s.text(20, top + 32, sub, size=11, cls="muted")
        for v in range(0, 21, 5):
            s.line(x(v), top + 44, x(v), top + 254, cls="grid")
            s.text(x(v), top + 270, f"{v} s", size=11, anchor="middle", cls="muted")
        for k, c in enumerate(crit):
            r = next(r for r in comp if r["comparison"] == cmp_ and r["criterion"] == c)
            y0 = top + 50 + k * 68
            s.text(150, y0 + 22, crit[c], size=12, anchor="end", weight="600")
            faster = r["faster"]
            ts, as_ = float(r["tpu_s_per_scan"]), float(r["a100_s_per_scan"])
            s.text(
                150,
                y0 + 38,
                f"{faster} {max(ts, as_) / min(ts, as_):.2f}× faster",
                size=11,
                anchor="end",
                fill=TPU if faster == "TPU" else A100,
                weight="600",
            )
            for j, (cfg, sec, vox, col) in enumerate(
                (
                    (r["tpu_config"], float(r["tpu_s_per_scan"]), r["tpu_worst_voxels"], TPU),
                    (r["a100_config"], float(r["a100_s_per_scan"]), r["a100_worst_voxels"], A100),
                )
            ):
                prec = "highest" if "highest" in cfg else ("high" if "high" in cfg else "default")
                yy = y0 + j * 26
                s.rect(x(0), yy, x(sec) - x(0), 22, fill=col)
                stitch = "buffered stitching" if "buf1" in cfg else "MONAI default stitching"
                win = "1 window/batch" if "sw1" in cfg else "4 windows/batch"
                s.text(
                    x(sec) + 6,
                    yy + 15,
                    f"{sec:.2f} s · FP32 {prec} · {win} · {stitch} · worst {int(vox):,} voxels",
                    size=11,
                )
    legend(s, 20, 588, [("bar", TPU, "TPU v6e-1")], 11)
    legend(s, 120, 588, [("bar", A100, "A100-PCIe")], 11)
    s.text(
        920,
        588,
        "Warm median. Agreement = worst-scan label voxels differing from the CPU FP32 output, not accuracy.",
        size=11,
        anchor="end",
        cls="muted",
    )
    write("wholebrain-thresholds.svg", s)


# --------------------------------------------------------------------------- Figure 6 architectures
def architectures() -> None:
    lab = {
        r["model"]: r for r in rows(T2 / "exp3_by_label.csv") if r["criterion"] == "fp32 default"
    }
    thr = {
        r["model"]: r
        for r in rows(T2 / "exp3_by_threshold.csv")
        if "1e-4" in r["criterion"] or "0.0001" in r["criterion"]
    }
    order = [
        ("segresnet", "SegResNet", 126),
        ("swinunetr12", "SwinUNETR-12", 47),
        ("swinunetr24", "SwinUNETR-24", 171),
        ("swinunetr48", "SwinUNETR-48", 647),
        ("unetr", "UNETR", 150),
        ("unest", "UNesT", 465),
    ]
    s = SVG(
        900,
        430,
        "Architecture-dependent speed ratio, TPU v6e-1 versus A100",
        "Speed ratio per network, network only, batch 1, one 96-cubed window. At FP32 default the "
        "A100 is faster on all six (SegResNet 4.73, SwinUNETR-12 1.36, SwinUNETR-24 1.12, SwinUNETR-48 "
        "1.04 near tie, UNETR 1.41, UNesT 1.24). Below relative L2 error 1e-4 (TPU high vs A100 "
        "highest): SegResNet A100 1.93, SwinUNETR-12 A100 1.48, SwinUNETR-24 TPU 1.06 near tie, "
        "SwinUNETR-48 TPU 2.17, UNETR A100 1.24, UNesT TPU 1.74.",
    )
    x = LogAxis(1 / 8, 4, 330, 820)
    s.text(
        575,
        28,
        "Who is faster, and by how much (log scale)",
        size=14,
        anchor="middle",
        weight="600",
    )
    for v, lab_ in (
        (1 / 8, "A100 8×"),
        (1 / 4, "A100 4×"),
        (1 / 2, "A100 2×"),
        (1, "equal"),
        (2, "TPU 2×"),
        (4, "TPU 4×"),
    ):
        s.line(x(v), 50, x(v), 360, cls="grid" if v != 1 else "axis", width=1 if v != 1 else 1.5)
        s.text(x(v), 376, lab_, size=11, anchor="middle", cls="muted")
    s.rect(x(1 / 1.1), 50, x(1.1) - x(1 / 1.1), 310, cls="box", opacity=0.7)
    s.text(
        575,
        392,
        "shaded: within 10%, a small difference or near tie (the analysis convention; one session per chip)",
        size=11,
        anchor="middle",
        cls="muted",
    )
    for k, (key, name, gf) in enumerate(order):
        y0 = 58 + k * 50
        s.text(150, y0 + 16, name, size=13, anchor="end", weight="600")
        s.text(150, y0 + 32, f"{gf} GFLOPs/window", size=11, anchor="end", cls="muted")
        for j, (src, label_, shade) in enumerate(((lab, "default", 0), (thr, "< 1e-4", 1))):
            r = src[key]
            t, a = float(r["tpu_median_ms"]), float(r["a100_median_ms"])
            v = a / t  # >1: TPU faster
            yy = y0 + j * 20
            col = (TPU_SHADES if v > 1 else A100_SHADES)["default" if shade == 0 else "highest"]
            s.rect(min(x(1), x(v)), yy, abs(x(v) - x(1)), 16, fill=col)
            who = "TPU" if v > 1 else "A100"
            ratio = v if v > 1 else 1 / v
            if v > 1:
                s.text(x(v) + 6, yy + 12, f"{who} {ratio:.2f}× · {label_}", size=11)
            else:
                s.text(x(1) + 6, yy + 12, f"{who} {ratio:.2f}× · {label_}", size=11)
    legend(s, 260, 414, [("bar", A100_SHADES["default"], "A100 faster, FP32 default")], 11)
    legend(s, 470, 414, [("bar", A100_SHADES["highest"], "A100 faster, < 1e-4 rel. L2")], 11)
    legend(s, 680, 414, [("bar", TPU_SHADES["highest"], "TPU faster, < 1e-4")], 11)
    s.text(20, 414, "5 of 6 random weights", size=11, cls="muted")
    write("architecture-ratios.svg", s)


# --------------------------------------------------------------------------- Figure 7 throughput & cost
def throughput_cost() -> None:
    thr = rows(T2 / "exp2_by_threshold.csv")
    a = [r for r in thr if r["comparison"] == "A"]
    cfgs = {}
    for r in a:
        cfgs[(r["chip"], r["config"])] = r
    order = sorted(cfgs.values(), key=lambda r: (r["chip"] != "TPU", r["config"]))
    cost = {
        r["threshold"]: r for r in rows(T3 / "exp2_cost_by_threshold.csv") if r["comparison"] == "A"
    }
    am = rows(T3 / "amortized_cost.csv")
    s = SVG(
        960,
        440,
        "Whole-brain throughput and projected cost",
        "Left: first-call latency and warm latency per scan for the comparison-A configurations, and "
        "the derived equivalent sequential scans per hour. Middle: projected warm cost per 1,000 scans "
        "at us-east1 list prices (2026-12-06): TPU 9.19, 9.19 and 13.52 dollars; A100 3.15, 11.16 and "
        "11.16 dollars at the three thresholds. Right: projected compile-once cost per scan against "
        "workload size at the at-most-0.003% threshold; the TPU becomes cheaper from 137 scans.",
    )
    # (a) first call vs warm, log scale
    x = LogAxis(1, 1000, 150, 300)
    s.text(160, 26, "a · Measured latency (s)", size=13, anchor="middle", weight="600")
    for v in (1, 10, 100, 1000):
        s.line(x(v), 40, x(v), 330, cls="grid")
        s.text(x(v), 346, f"{v:,}", size=11, anchor="middle", cls="muted")
    s.text(225, 362, "seconds (log)", size=11, anchor="middle", cls="muted")
    for k, r in enumerate(order):
        y0 = 48 + k * 72
        col = TPU if r["chip"] == "TPU" else A100
        prec = "highest" if "highest" in r["config"] else "high"
        name = f"{r['chip']} {prec}, {'1' if 'sw1' in r['config'] else '4'}/batch"
        s.text(140, y0 + 14, name, size=12, anchor="end", weight="600")
        fc, warm = float(r["first_call_s_max"]), float(r["mean_s_per_scan"])
        sph = float(r["aggregate_scans_per_hour_equiv"])
        s.rect(x(1), y0 + 2, x(fc) - x(1), 14, fill=col, opacity=0.45)
        s.rect(x(1), y0 + 20, x(warm) - x(1), 14, fill=col)
        s.text(x(fc) + 4, y0 + 13, f"first call {fc:.0f}", size=10)
        s.text(x(warm) + 4, y0 + 31, f"warm {warm:.2f}", size=10)
        s.text(140, y0 + 32, f"≈ {sph:,.0f} scans/h*", size=11, anchor="end", cls="muted")
    s.text(
        20,
        380,
        "* derived: 3,600 / warm median, not a measured sustained hour",
        size=10,
        cls="muted",
    )
    # (b) warm cost per 1,000 scans
    xb = LinAxis(0, 15, 420, 600)
    s.text(500, 26, "b · Projected warm cost / 1,000 scans", size=13, anchor="middle", weight="600")
    for v in (0, 5, 10, 15):
        s.line(xb(v), 40, xb(v), 330, cls="grid")
        s.text(xb(v), 346, f"${v}", size=11, anchor="middle", cls="muted")
    labels = {"<=0.03% voxels": "≤ 0.03%", "<=0.003% voxels": "≤ 0.003%", "<=20 voxels": "≤ 20 vox"}
    for k, (th, nm) in enumerate(labels.items()):
        r = cost[th]
        y0 = 56 + k * 96
        s.text(412, y0 + 26, nm, size=12, anchor="end", weight="600")
        for j, (col, v) in enumerate(
            ((TPU, float(r["tpu_usd_per_1000_scans"])), (A100, float(r["a100_usd_per_1000_scans"])))
        ):
            s.rect(xb(0), y0 + j * 22, xb(v) - xb(0), 18, fill=col)
            s.text(xb(v) + 4, y0 + j * 22 + 13, f"${v:.2f}", size=11)
        ratio = float(r["cost_ratio"])
        who = r["cheaper"]
        pct = (1 - 1 / ratio) * 100
        s.text(
            xb(0),
            y0 + 62,
            f"{who} {pct:.1f}% lower",
            size=11,
            weight="600",
            fill=TPU if who == "TPU" else A100,
        )
    # (c) compile-once cost per scan vs N at <=0.003%
    pick = {"TPU": "TPU buf1 fp32 high sw1", "A100": "A100 monai fp32 highest sw4"}
    params = {}
    for r in am:
        if r["scenario"] == "compile_once" and r["config"] in pick.values() and r["n_scans"] == "1":
            price = float(r["usd_total_prorated"]) * 3600 / float(r["total_s"])
            params[r["chip"]] = (float(r["first_call_s_used"]), float(r["warm_s_per_scan"]), price)
    xc = LogAxis(1, 1000, 690, 930)
    yc = LogAxis(0.005, 0.5, 330, 50)
    s.text(810, 26, "c · Projected cost per scan, ≤ 0.003%", size=13, anchor="middle", weight="600")
    for v in (1, 10, 100, 1000):
        s.line(xc(v), 50, xc(v), 330, cls="grid")
        s.text(xc(v), 346, f"{v:,}", size=11, anchor="middle", cls="muted")
    for v, t in ((0.01, "$0.01"), (0.1, "$0.10")):
        s.line(690, yc(v), 930, yc(v), cls="grid")
        s.text(684, yc(v) + 4, t, size=11, anchor="end", cls="muted")
    s.text(810, 362, "scans per compiled session (log)", size=11, anchor="middle", cls="muted")

    def per_scan(chip, n, cold=False):
        fc, warm, price = params[chip]
        total = n * fc if cold else fc + (n - 1) * warm
        return price * total / 3600 / n

    ns = [10 ** (i / 20) for i in range(61)]
    for chip, col in (("TPU", TPU), ("A100", A100)):
        s.path([(xc(n), yc(per_scan(chip, n))) for n in ns], col, 2.4)
        for r in am:
            if r["config"] == pick[chip] and r["scenario"] == "compile_once":
                n = int(r["n_scans"])
                s.marker("circle", xc(n), yc(float(r["usd_per_scan_prorated"])), 3.5, col)
    be = next(
        r
        for r in rows(T3 / "breakeven_workload.csv")
        if r["tpu_config"] == pick["TPU"] and r["a100_config"] == pick["A100"]
    )
    n_be = float(be["breakeven_scans"])
    s.line(xc(n_be), 50, xc(n_be), 330, stroke=MUTED, dash="4 3")
    s.text(xc(n_be) - 4, 306, f"equal at {n_be:.2f} scans;", size=10, anchor="end")
    s.text(
        xc(n_be) - 4,
        319,
        f"TPU cheaper from {be['breakeven_scans_ceil']}",
        size=10,
        anchor="end",
        weight="600",
    )
    s.text(xc(1) + 6, yc(per_scan("TPU", 1)) - 6, "TPU high (first call 406 s)", size=10, fill=TPU)
    s.text(
        xc(1000) - 4,
        yc(per_scan("A100", 1000)) - 8,
        "A100 highest",
        size=10,
        anchor="end",
        fill=A100,
    )
    s.text(690, 380, "compile once: (first + (N−1)·warm) · price / N", size=10, cls="muted")
    s.text(690, 393, "dots: cost-table values (N = 1, 6, 10, 100, 1,000)", size=10, cls="muted")
    s.text(690, 406, "cold every scan (not drawn): TPU 7.8–12.9× costlier", size=10, cls="muted")
    s.text(
        480,
        425,
        "Projected: A100-PCIe timings priced as GCP a2-highgpu-1g (A100-SXM4) ($3.673/h); TPU v6e-1 $2.70/h; "
        "us-east1 on-demand list, 2026-12-06. Not expenditure.",
        size=10,
        anchor="middle",
        cls="muted",
    )
    write("throughput-cost.svg", s)


# --------------------------------------------------------------------------- Figure 8 profile
# Per-volume device time, ms, from results/exp2-profile-20261125-d1ac7e0/report.md ("Where device
# time goes, per volume"): XProf get_hlo_stats grouped by HLO module, TPU v6e-1, Nov 25, compiled
# UNesT, FP32 default, 1 window per batch, MONAI default stitching (before buffer_steps=1).
PROFILE = [
    ("Compiled UNesT network", 4077.1, TPU),
    ("Stitching: full-accumulator copies (copy__as_strided)", 3464.2, "#c0392b"),
    ("Stitching: window adds into accumulator", 2133.6, "#e57373"),
    ("Constant weighting multiply (weight 1)", 173.4, "#f0b27a"),
    ("Final divide, argmax, casts", 36.0, MUTED),
]
NETWORK_CATEGORIES = [
    ("convolution fusion", 45.7),
    ("data formatting (layout copies)", 26.8),
    ("loop fusion (norm, activation)", 25.0),
]


def profile() -> None:
    total = sum(v for _, v, _ in PROFILE)
    s = SVG(
        920,
        330,
        "Device time of the original TPU UNesT pipeline (XProf, before the stitching fix)",
        "Share of TPU device time per volume: compiled network 41.2 percent; stitching 56.6 percent "
        "(full-accumulator copies 35.0, window adds 21.6); the constant weighting multiply (MONAI default, weight 1) 1.75 percent; final "
        "divide, argmax and casts 0.36 percent. Stitching and weighting together are 58.4 percent. "
        "The profile predates the buffered-stitching fix, which cut the pilot scan from 9.94 to 8.11 s.",
    )
    s.text(
        460,
        28,
        "Where TPU device time went per volume (9,884 ms; UNesT, FP32 default, before the fix)",
        size=14,
        anchor="middle",
        weight="600",
    )
    x = LinAxis(0, total, 40, 880)
    acc = 0.0
    for _name, v, col in PROFILE:
        s.rect(x(acc), 50, x(acc + v) - x(acc), 44, fill=col)
        pct = 100 * v / total
        if pct > 10:
            s.text(
                (x(acc) + x(acc + v)) / 2,
                77,
                f"{pct:.1f}%",
                size=14,
                anchor="middle",
                weight="600",
                fill="#ffffff",
            )
        acc += v
    st = PROFILE[1][1] + PROFILE[2][1]
    s.line(x(PROFILE[0][1]), 102, x(PROFILE[0][1] + st), 102, cls="ink", width=1.5)
    s.text(
        x(PROFILE[0][1] + st / 2),
        118,
        f"stitching {100 * st / total:.1f}%  ·  with weighting "
        f"{100 * (st + PROFILE[3][1]) / total:.1f}%",
        size=12,
        anchor="middle",
        weight="600",
    )
    for k, (name, v, col) in enumerate(PROFILE):
        yy = 150 + k * 20
        s.rect(40, yy - 10, 12, 12, fill=col)
        s.text(60, yy, f"{name}: {v:,.0f} ms ({100 * v / total:.2f}%)", size=12)
    s.text(500, 150, "Inside the network (41.2%), by XProf category:", size=12, weight="600")
    for k, (name, v) in enumerate(NETWORK_CATEGORIES):
        yy = 170 + k * 20
        s.rect(500, yy - 10, v * 3, 12, fill=TPU, opacity=0.4 + 0.2 * (2 - k))
        s.text(510 + v * 3, yy, f"{name} {v}%", size=11)
    s.text(
        500,
        236,
        "89.2% of network time is in ops XProf classifies as HBM-bound;",
        size=11,
        cls="muted",
    )
    s.text(
        500,
        251,
        "≈ 545 GB/s: XLA cost-model estimate, ≈ 33% of XProf's HBM peak.",
        size=11,
        cls="muted",
    )
    s.text(
        40,
        270,
        "Idle ≈ 90 ms per volume (0.9% of the trace): a 99.1% duty cycle measures activity, not MXU utilization (not measured).",
        size=11,
        cls="muted",
    )
    s.text(
        40,
        290,
        "Each window's add copied or rewrote the 5.44 GB FP32 logits accumulator: ≈ 28.5 ms per window vs ≈ 0.6 ms to move one window's bytes (arithmetic).",
        size=11,
        cls="muted",
    )
    s.text(
        40,
        314,
        "This profile predates buffer_steps=1, which cut the pilot scan from 9.94 to 8.11 s; the optimized pipeline was not re-profiled.",
        size=11,
        weight="600",
    )
    write("unest-profile-breakdown.svg", s)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    methodology()
    crossover()
    numerics()
    wholebrain()
    architectures()
    throughput_cost()
    profile()


if __name__ == "__main__":
    main()
