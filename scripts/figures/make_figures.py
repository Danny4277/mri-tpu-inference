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
T8 = RES / "throughput-analysis-20261208"
C8 = RES / "cost-analysis-20261208"
FINAL = RES / "carc-a100-final-20261208-e14acb6"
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
    tpu_best: dict = {}
    for r in rows(VAL / "by_config.csv"):
        if r["framework"] == "jax" and r["status"] == "ok":
            k = (int(r["width"]), r["precision"])
            tpu_best[k] = min(tpu_best.get(k, math.inf), float(r["median_ms"]))
    best = {
        (int(r["width"]), r["precision"]): r
        for r in rows(T8 / "cnn_best_tested.csv")
        if r["framework"] == "jax"
    }
    a100_best = {k: float(r["a100_best_ms"]) for k, r in best.items()}

    def ratio(w, p):
        return f"{float(best[(w, p)]['ratio_slower_over_faster']):.2f}"

    s = SVG(
        920,
        440,
        "CNN width scaling: TPU v6e-1 versus A100",
        "Left: historical Nov 19 sweep, TPU v6e-1 against Colab A100 (different software), JAX, "
        "widths 1, 2, 4 and 8. Default: TPU 46.4, 52.8, 61.7, 90.6 ms; A100 39.6, 63.5, 120.4, "
        "273.2 ms. Highest: TPU 60.7, 89.3, 135.4, 244.0 ms; A100 56.7, 155.7, 527.5, 1958.3 ms. "
        "Right: shared SHA-256-verified weights and JAX 0.12.1 on both chips, TPU v6e-1 against A100-PCIe, "
        "fastest tested batch. A100 faster at width 1 default (1.09 times) and width 2 high (1.09 times); "
        "TPU faster at width 2 default (1.29) and highest (1.89), width 4 default (2.22), high (1.45) and "
        "highest (4.26), and width 8 highest (7.67, A100 batch 2,000 only). Not measured on the A100: "
        "width 1 high and highest, width 8 default and high.",
    )
    y = LogAxis(30, 3000, 350, 60)
    panels = [
        (70, 420, "Historical sweep (Nov 19): TPU v6e-1 vs Colab A100-SXM4", True),
        (520, 870, "Shared weights, JAX 0.12.1: TPU v6e-1 vs A100-PCIe", False),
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
            offs = {"default": -10, "high": 0, "highest": 10}
            for prec in PRECS:
                for chip, shades, kind, pts_src in (
                    ("tpu", TPU_SHADES, "circle", tpu_best),
                    ("a100", A100_SHADES, "square", a100_best),
                ):
                    pts = [
                        (x(i) + offs[prec] + (-3 if chip == "tpu" else 3), y(pts_src[(w, prec)]))
                        for i, w in enumerate(xs)
                        if (w, prec) in pts_src
                    ]
                    if len(pts) > 1:
                        s.path(pts, shades[prec], 1.4, None if chip == "tpu" else "4 3")
                    for px, py in pts:
                        s.marker(kind, px, py, 4.5, shades[prec])
            for k, line in enumerate(
                [
                    f"w8 highest: TPU {ratio(8, 'highest')}×*",
                    f"w4 highest: TPU {ratio(4, 'highest')}×",
                    f"w4 high: TPU {ratio(4, 'high')}×",
                    f"w4 default: TPU {ratio(4, 'default')}×",
                    f"w2 highest: TPU {ratio(2, 'highest')}×",
                    f"w2 high: A100 {ratio(2, 'high')}×",
                    f"w2 default: TPU {ratio(2, 'default')}×",
                    f"w1 default: A100 {ratio(1, 'default')}×",
                ]
            ):
                s.text(x(0) - 14, 72 + k * 12, line, size=10, weight="600")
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
        "Measured median latency at each chip's fastest tested batch size. Right: A100 dashed squares, TPU solid circles.",
        size=11,
        anchor="middle",
        cls="muted",
    )
    s.text(
        460,
        428,
        "Right, not measured on the A100: width 1 high and highest; width 8 default and high. * A100 width 8: batch 2,000 only.",
        size=11,
        anchor="middle",
        cls="muted",
    )
    write("cnn-width-scaling.svg", s)


# --------------------------------------------------------------------------- Figure 4 numerics
def numerics() -> None:
    tpu = rows(VAL / "by_config.csv")
    a100 = rows(FINAL / "cnn_numerics.csv")
    s = SVG(
        940,
        492,
        "Numerical error against float64 by CNN width and precision",
        "Log-scale maximum absolute error and relative L2 error of TPU v6e-1 outputs (Dec 7, shared "
        "weights) against float64 CPU references, at widths 1, 2, 4 and 8. Default: max abs 7.0e-3 to "
        "8.7e-3; high: 3.4e-5 to 5.0e-5; highest: 3.5e-7 to 5.6e-7. JAX covers widths 1 to 8, compiled "
        "PyTorch widths 2 to 8; all nine compiled PyTorch runs at batch 10,000 failed. A100-PCIe values "
        "with the same weights and references are hollow: JAX squares (width 1 default; widths 2 and 4 all "
        "precisions; width 8 highest), compiled PyTorch triangles (width 8). A100 default and high sit near "
        "9e-4 to 1.1e-3, highest 8e-7 to 2.2e-6.",
    )
    metrics = [
        ("max_abs_diff", "Maximum absolute error", 1e-7, 1e-1),
        ("rel_l2", "Relative L2 error", 1e-8, 1e-1),
    ]
    fw_off = {"jax": -9, "torch": 9}
    xs = [1, 2, 4, 8]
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
        # A100-PCIe, shared weights (hollow markers, offset right of the TPU columns)
        for fw, kind, dx in (("jax", "square", 22), ("torch", "triangle", 32)):
            for prec in PRECS:
                for i, w in enumerate(xs):
                    v = [
                        float(r[metric])
                        for r in a100
                        if r["framework"] == fw
                        and int(r["width"]) == w
                        and r["precision"] == prec
                        and r["status"] == "ok"
                    ]
                    if not v:
                        continue
                    cx = x(i) + dx + {"default": -3, "high": 0, "highest": 3}[prec]
                    if max(v) / min(v) > 1.002:
                        s.line(cx, y(min(v)), cx, y(max(v)), stroke=PRECISION[prec], width=1.5)
                    s.marker(
                        kind, cx, y(math.sqrt(min(v) * max(v))), 4, PRECISION[prec], hollow=True
                    )
    items = [
        ("bar", PRECISION["default"], "default (TPU: 1 bf16 pass)"),
        ("bar", PRECISION["high"], "high (3 passes)"),
        ("bar", PRECISION["highest"], "highest (6 passes)"),
    ]
    for i, it in enumerate(items):
        legend(s, 40 + i * 175, 448, [it], 11)
    legend(s, 560, 448, [("circle", MUTED, "TPU JAX")], 11)
    legend(s, 642, 448, [("triangle", MUTED, "TPU PyTorch")], 11)
    legend(s, 748, 448, [("square", MUTED, "A100 JAX", True)], 11)
    legend(s, 834, 448, [("triangle", MUTED, "A100 PyTorch", True)], 11)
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
        "A100-PCIe (Dec 8): same weights and float64 references; JAX default and high overlap (byte-identical "
        "in 6 of 8 width-2/4 configurations); 3 PyTorch batch-10,000 runs failed (out of memory).",
        size=11,
        anchor="middle",
        cls="muted",
    )
    write("numerics-by-width.svg", s)


# --------------------------------------------------------------------------- Figure 5 whole brain
def wholebrain() -> None:
    crit = {
        "<=0.03% voxels": "≤ 0.03% voxels",
        "<=0.003% voxels": "≤ 0.003% voxels",
        "<=20 voxels": "≤ 20 voxels",
    }

    def prec_of(cfg):
        return "highest" if "highest" in cfg else ("high" if "high" in cfg else "default")

    best = {}
    for r in rows(T2 / "exp2_comparison.csv"):
        if r["selection"] == "threshold" and r["comparison"] == "A":
            best[r["criterion"]] = (
                (
                    float(r["tpu_s_per_scan"]),
                    prec_of(r["tpu_config"]),
                    "1 window/batch · buffered stitching",
                    int(r["tpu_worst_voxels"]),
                ),
                (
                    float(r["a100_s_per_scan"]),
                    prec_of(r["a100_config"]),
                    ("1 window/batch" if "sw1" in r["a100_config"] else "4 windows/batch")
                    + (
                        " · buffered stitching"
                        if "buf1" in r["a100_config"]
                        else " · MONAI default stitching"
                    ),
                    int(r["a100_worst_voxels"]),
                ),
                "",
            )
    matched = {}
    for r in rows(T8 / "wholebrain_matched_by_threshold.csv"):
        every = "faster on all 6 scans" if r["faster_on_every_scan"] == "True" else ""
        matched[r["threshold"]] = (
            (
                float(r["tpu_mean_s_per_scan"]),
                r["tpu_precision"],
                "1 window/batch · buffered stitching",
                int(r["tpu_worst_voxels"]),
            ),
            (
                float(r["a100_mean_s_per_scan"]),
                r["a100_precision"],
                "1 window/batch · buffered stitching",
                int(r["a100_worst_voxels"]),
            ),
            every,
        )
    s = SVG(
        940,
        600,
        "Whole-brain UNesT latency at three agreement thresholds",
        "Seconds per scan, mean over six scans, for the fastest eligible configuration on each chip. "
        "A, best available (TPU 1 window per batch, A100 4, default stitching): at most 0.03% voxel "
        "disagreement TPU 12.26 s vs A100 3.09 s; at most 0.003% 12.26 vs 10.94 s; at most 20 voxels "
        "18.03 vs 10.94 s. B, matched execution (both 1 window per batch, buffered stitching, same six "
        "scans): 12.26 vs 3.44 s (A100 3.56 times faster); 12.26 vs 15.74 s (TPU 1.28 times faster); "
        "18.03 vs 15.74 s (A100 1.15 times faster); in each case the faster chip is faster on all six "
        "scans. Agreement is measured against the CPU FP32 output, not ground truth.",
    )
    panels = [
        (
            best,
            20,
            "A · Six scans, best available configurations",
            "TPU 1 window/batch (compiler limit) · A100 4 windows/batch, default stitching",
        ),
        (
            matched,
            300,
            "B · Six scans, matched execution",
            "both 1 window/batch, buffered stitching, same scans and weights · arithmetic and compilers still differ",
        ),
    ]
    x = LinAxis(0, 20, 160, 540)
    for data, top, title, sub in panels:
        s.text(20, top + 14, title, size=14, weight="600")
        s.text(20, top + 32, sub, size=11, cls="muted")
        for v in range(0, 21, 5):
            s.line(x(v), top + 44, x(v), top + 254, cls="grid")
            s.text(x(v), top + 270, f"{v} s", size=11, anchor="middle", cls="muted")
        for k, c in enumerate(crit):
            tpu, a100, every = data[c]
            y0 = top + 50 + k * 68
            s.text(150, y0 + 22, crit[c], size=12, anchor="end", weight="600")
            faster = "TPU" if tpu[0] < a100[0] else "A100"
            s.text(
                150,
                y0 + 38,
                f"{faster} {max(tpu[0], a100[0]) / min(tpu[0], a100[0]):.2f}× faster",
                size=11,
                anchor="end",
                fill=TPU if faster == "TPU" else A100,
                weight="600",
            )
            if every:
                s.text(150, y0 + 52, every, size=10, anchor="end", cls="muted")
            for j, ((sec, prec, how, vox), col) in enumerate(((tpu, TPU), (a100, A100))):
                yy = y0 + j * 26
                s.rect(x(0), yy, x(sec) - x(0), 22, fill=col)
                s.text(
                    x(sec) + 6,
                    yy + 15,
                    f"{sec:.2f} s · FP32 {prec} · {how} · worst {vox:,} voxels",
                    size=11,
                )
    legend(s, 20, 588, [("bar", TPU, "TPU v6e-1")], 11)
    legend(s, 120, 588, [("bar", A100, "A100-PCIe")], 11)
    s.text(
        920,
        588,
        "Mean of per-scan warm medians. Agreement = worst-scan voxels differing from the CPU FP32 output, not accuracy.",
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
    a = [r for r in rows(T2 / "exp2_by_threshold.csv") if r["comparison"] == "A"]
    cfgs = {}
    for r in a:
        prec = "highest" if "highest" in r["config"] else "high"
        sw = "1" if "sw1" in r["config"] else "4"
        cfgs[(r["chip"], prec, sw)] = (
            float(r["first_call_s_max"]),
            float(r["mean_s_per_scan"]),
            float(r["aggregate_scans_per_hour_equiv"]),
        )
    for r in rows(T8 / "wholebrain_matched_configs.csv"):
        if r["chip"] == "A100" and r["precision"] in ("high", "highest"):
            cfgs[("A100", r["precision"], "1")] = (
                float(r["first_call_cold_max_s"]),
                float(r["mean_s_per_scan"]),
                float(r["aggregate_scans_per_hour_equiv"]),
            )
    order = sorted(cfgs, key=lambda k: (k[0] != "TPU", k[1], k[2]))
    cost = {
        r["threshold"]: r for r in rows(T3 / "exp2_cost_by_threshold.csv") if r["comparison"] == "A"
    }
    mcost = {r["threshold"]: r for r in rows(C8 / "wholebrain_matched_cost_by_threshold.csv")}
    s = SVG(
        960,
        460,
        "Whole-brain throughput and projected cost",
        "Left: first-call and warm latency per scan, with derived equivalent sequential scans per hour, "
        "for the TPU configurations and the A100 at 4 windows per batch (best available) and 1 window per "
        "batch (matched execution). Middle: projected warm cost per 1,000 scans at us-east1 list prices "
        "(2026-12-06): TPU 9.19, 9.19 and 13.52 dollars; A100 best available 3.15, 11.16 and 11.16; A100 "
        "matched 3.51, 16.06 and 16.06 at the three thresholds. Right: projected compile-once cost per "
        "scan against workload size at the at-most-0.003% threshold; a cost model projects the TPU "
        "becoming cheaper than the best-available A100 from about 137 scans and than the matched A100 "
        "from about 38 scans (approximate projections under stated assumptions).",
    )
    # (a) first call vs warm, log scale
    x = LogAxis(1, 1000, 150, 300)
    s.text(160, 26, "a · Measured latency (s)", size=13, anchor="middle", weight="600")
    for v in (1, 10, 100, 1000):
        s.line(x(v), 40, x(v), 330, cls="grid")
        s.text(x(v), 346, f"{v:,}", size=11, anchor="middle", cls="muted")
    s.text(225, 362, "seconds (log)", size=11, anchor="middle", cls="muted")
    for k, key in enumerate(order):
        chip, prec, sw = key
        fc, warm, sph = cfgs[key]
        y0 = 42 + k * 48
        col = TPU if chip == "TPU" else A100
        s.text(140, y0 + 12, f"{chip} {prec}, {sw}/batch", size=11, anchor="end", weight="600")
        s.rect(x(1), y0 + 2, x(fc) - x(1), 12, fill=col, opacity=0.45)
        s.rect(x(1), y0 + 17, x(warm) - x(1), 12, fill=col)
        s.text(x(fc) + 4, y0 + 12, f"first call {fc:.0f}", size=10)
        s.text(x(warm) + 4, y0 + 27, f"warm {warm:.2f}", size=10)
        s.text(140, y0 + 27, f"≈ {sph:,.0f} scans/h*", size=10, anchor="end", cls="muted")
    s.text(
        20,
        380,
        "* derived: 3,600 / warm median, not a measured sustained hour",
        size=10,
        cls="muted",
    )
    # (b) warm cost per 1,000 scans
    xb = LinAxis(0, 18, 420, 570)
    s.text(500, 26, "b · Projected warm cost / 1,000 scans", size=13, anchor="middle", weight="600")
    for v in (0, 5, 10, 15):
        s.line(xb(v), 40, xb(v), 330, cls="grid")
        s.text(xb(v), 346, f"${v}", size=11, anchor="middle", cls="muted")
    labels = {"<=0.03% voxels": "≤ 0.03%", "<=0.003% voxels": "≤ 0.003%", "<=20 voxels": "≤ 20 vox"}
    for k, (th, nm) in enumerate(labels.items()):
        r, m = cost[th], mcost[th]
        y0 = 48 + k * 96
        s.text(412, y0 + 30, nm, size=12, anchor="end", weight="600")
        for j, (col, op, v, tag) in enumerate(
            (
                (TPU, None, float(r["tpu_usd_per_1000_scans"]), ""),
                (A100, None, float(r["a100_usd_per_1000_scans"]), " (4/batch)"),
                (A100, 0.5, float(m["a100_usd_per_1000_scans"]), " (1/batch)"),
            )
        ):
            s.rect(xb(0), y0 + j * 20, xb(v) - xb(0), 16, fill=col, opacity=op)
            s.text(xb(v) + 4, y0 + j * 20 + 12, f"${v:.2f}{tag}", size=10)
        s.text(
            xb(0),
            y0 + 76,
            f"best avail.: {r['cheaper']} {float(r['cost_ratio']):.2f}× cheaper",
            size=10,
            weight="600",
            fill=TPU if r["cheaper"] == "TPU" else A100,
        )
        s.text(
            xb(0),
            y0 + 89,
            f"matched: {m['cheaper']} {float(m['cost_ratio']):.2f}× cheaper",
            size=10,
            weight="600",
            fill=TPU if m["cheaper"] == "TPU" else A100,
        )
    # (c) compile-once cost per scan vs N at <=0.003%
    prices = {
        r["chip"]: float(r["usd_per_hour"])
        for r in rows(C8 / "prices_used.csv")
        if r["model"] == "on_demand"
    }
    curves = {
        "TPU high, 1/batch": (*cfgs[("TPU", "high", "1")][:2], prices["TPU"], TPU, None),
        "A100 highest, 4/batch": (*cfgs[("A100", "highest", "4")][:2], prices["A100"], A100, None),
        "A100 highest, 1/batch": (*cfgs[("A100", "highest", "1")][:2], prices["A100"], A100, "5 3"),
    }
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

    def per_scan(name, n):
        fc, warm, price = curves[name][:3]
        return price * (fc + (n - 1) * warm) / 3600 / n

    ns = [10 ** (i / 20) for i in range(61)]
    for name, (_, _, _, col, dash) in curves.items():
        s.path([(xc(n), yc(per_scan(name, n))) for n in ns], col, 2.2, dash)
        for n in (1, 6, 10, 100, 1000):
            s.marker("circle", xc(n), yc(per_scan(name, n)), 3, col, hollow=dash is not None)
    be = rows(C8 / "breakeven_workload.csv")
    b_old = next(r for r in be if r["comparison"].startswith("best-available"))
    b_new = next(
        r
        for r in be
        if r["comparison"].startswith("matched")
        and r["threshold"] == "<=0.003% voxels"
        and r["tpu_config"].startswith("TPU high,")
    )
    for r in (b_old, b_new):
        n_be = float(r["breakeven_scans"])
        s.line(xc(n_be), 50, xc(n_be), 330, stroke=MUTED, dash="4 3")
        s.text(xc(n_be) + 3, 62, f"{r['breakeven_scans_ceil']}", size=10, weight="600")
    s.text(
        xc(1) + 6,
        yc(per_scan("TPU high, 1/batch", 1)) - 6,
        "TPU high (first call 406 s)",
        size=10,
        fill=TPU,
    )
    s.text(
        xc(1000),
        yc(per_scan("A100 highest, 1/batch", 1000)) - 8,
        "A100 highest 1/batch (dashed)",
        size=10,
        anchor="end",
        fill=A100,
    )
    s.text(xc(1) + 6, yc(0.0065), "A100 highest 4/batch (solid)", size=10, fill=A100)
    s.text(690, 380, "compile once: (first + (N−1)·warm) · price / N", size=10, cls="muted")
    s.text(
        690,
        393,
        "projected crossover ≈ 38 scans (matched), ≈ 137 (A100 batched)",
        size=10,
        cls="muted",
    )
    s.text(690, 406, "dots at N = 1, 6, 10, 100, 1,000", size=10, cls="muted")
    s.text(
        480,
        445,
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
