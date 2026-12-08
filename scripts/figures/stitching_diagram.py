# ruff: noqa: E501  (long figure captions and SVG text)
"""Diagram: MONAI's default stitching vs ``buffer_steps=1, buffer_dim=-1`` on the pilot grid.

    python scripts/figures/stitching_diagram.py --out DIR     # writes DIR/stitching-original-vs-buffered.svg

Everything drawn is read from code or committed records, not from a new run:

* loop structure: MONAI 1.6.1 ``monai/inferers/utils.py`` (``sliding_window_inference``): default path
  ``sw_device_buffer[ss] *= w_t`` then ``_compute_coords`` -> ``out[idx] += p`` once per window;
  buffered path ``sw_device_buffer[0][s] += p * w_t`` into a slab, then
  ``output_image_list[0][o_slice] += sw_device_buffer[0]`` once per slab;
* slab layout: MONAI's own ``_create_buffered_slices`` on the 256 x 156 x 256 grid (computed here);
* buffer sizes: shapes x 4 bytes (FP32);
* observed HLO for the default path: the pre-fix XProf profile (results/exp2-profile-20261125-d1ac7e0);
* result: results/exp2-stitch-20261125-8f459e9 (medians of 2 timed volumes, real pilot scan).

The buffered path was not profiled, so its memory traffic is drawn as a proposed mechanism.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from svg import MUTED, SVG, TPU  # noqa: E402

BASE = "#59636e"  # neutral slate for the default path (orange is reserved for the A100)

ROOT = Path(__file__).resolve().parents[2]
STITCH = ROOT / "results/exp2-stitch-20261125-8f459e9"
SHAPE, ROI, OVERLAP, CH = (256, 156, 256), (96, 96, 96), 0.7, 133


def slabs() -> list[tuple[int, int, int]]:
    from monai.data.utils import dense_patch_slices
    from monai.inferers.utils import _create_buffered_slices, _get_scan_interval

    iv = _get_scan_interval(SHAPE, ROI, 3, (OVERLAP,) * 3)
    sl = dense_patch_slices(SHAPE, ROI, iv, return_slice=False)
    _, _, b, _ = _create_buffered_slices(sl, 1, 1, 2, 1)
    return [(int(e), int(s0), int(s1)) for e, s0, s1 in b]


def gb(*shape: int) -> float:
    n = 4
    for s in shape:
        n *= s
    return n / 1e9


def median(variant: str) -> float:
    return json.loads((STITCH / variant / "timings.json").read_text())["median_s"]


def box(s: SVG, x, y, w, h, title, lines, color, dash=False):
    s.rect(x, y, w, h, cls="box", rx=6)
    if dash:
        s.add(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="none" stroke="{color}" stroke-width="1.6" stroke-dasharray="5 3"/>'
        )
    else:
        s.add(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="none" stroke="{color}" stroke-width="1.6"/>'
        )
    s.text(x + 10, y + 18, title, size=13, weight="600")
    for i, ln in enumerate(lines):
        s.text(x + 10, y + 36 + i * 16, ln, size=11.5, cls="muted" if ln.startswith("(") else "")


def arrow(s: SVG, x1, y1, x2, y2):
    s.line(x1, y1, x2, y2, cls="ink", width=1.4)
    s.add(f'<polygon points="{x2},{y2} {x2 - 4},{y2 - 7} {x2 + 4},{y2 - 7}" class="inkfill"/>')


def zbar(s: SVG, x, y, w, ranges, color, label, sub):
    """The z axis (0-256) with the given [start, stop) ranges stacked as thin bars."""
    sc = w / SHAPE[2]
    s.text(x, y - 6, label, size=11.5, weight="600")
    s.rect(x, y, w, 10, fill=MUTED, opacity=0.25)
    for i, (a, b) in enumerate(ranges):
        s.rect(x + a * sc, y + 14 + i * 6, (b - a) * sc, 4, fill=color, opacity=0.85)
    yb = y + 14 + len(ranges) * 6 + 4
    for t in (0, 128, 256):
        s.text(x + t * sc, yb + 10, str(t), size=10, anchor="middle", cls="muted")
    s.text(x + w, yb + 24, sub, size=10.5, anchor="end", cls="muted")


def build() -> SVG:
    sl = slabs()
    assert len(sl) == 7 and all(
        e - (sl[i - 1][0] if i else 0) == 28 for i, (e, _, _) in enumerate(sl)
    )
    full, slab = gb(CH, *SHAPE), gb(CH, SHAPE[0], SHAPE[1], ROI[2])
    t0, t1 = median("monai"), median("monai_buf1")
    red = (t0 - t1) / t0 * 100
    W, Hh = 900, 640
    s = SVG(
        W,
        Hh,
        "Default vs buffered stitching in MONAI sliding_window_inference",
        f"Default: each of 196 windows is added into a {full:.2f} GB FP32 accumulator; the pre-fix profile shows a full-accumulator copy and a full-buffer dynamic-update-slice per window. "
        f"Buffered (buffer_steps=1, buffer_dim=-1): windows are grouped into 7 slabs along z; each window is added into a {slab:.2f} GB slab, and each slab is added into the accumulator once. "
        f"Measured on the pilot scan: {t0:.4f} s to {t1:.4f} s per volume ({red:.2f}% less), 0 voxels differ. The reduced memory movement is a proposed mechanism; the buffered path was not profiled.",
    )
    s.text(
        20, 28, "Where window outputs go: MONAI default vs buffer_steps=1", size=16, weight="600"
    )
    s.text(
        20,
        47,
        "MONAI 1.6.1 sliding_window_inference · pilot grid 256 × 156 × 256 · roi 96³, overlap 0.7, 196 windows · compiled UNesT, FP32, 1 window per batch · TPU v6e-1",
        size=11.5,
        cls="muted",
    )

    cx = (20, 465)
    cw = 415
    heads = (("Default (the benchmark)", BASE), ("buffer_steps=1, buffer_dim=-1", TPU))
    for (h, col), x in zip(heads, cx, strict=True):
        s.rect(x, 62, cw, 26, fill=col, rx=5, opacity=0.18)
        s.text(x + 10, 80, h, size=13.5, weight="600")

    # left column: default path
    x = cx[0]
    box(
        s,
        x,
        100,
        cw,
        56,
        "per window (× 196): network → p",
        [
            "p: 1 × 133 × 96³ FP32 logits (≈ 0.47 GB)",
            "p *= w   (w = 1: MONAI default mode='constant')",
        ],
        BASE,
    )
    arrow(s, x + cw / 2, 158, x + cw / 2, 172)
    box(
        s,
        x,
        174,
        cw,
        74,
        "out[window] += p   (× 196)",
        [
            f"out: 1 × 133 × 256 × 156 × 256 FP32 = {full:.2f} GB",
            "count map: 1 × 1 × 256 × 156 × 256 (filled once)",
            "(MONAI utils.py:396, _compute_coords)",
        ],
        BASE,
    )
    box(
        s,
        x,
        260,
        cw,
        92,
        "Seen in the pre-fix XProf profile (per window)",
        [
            "tt_jit_copy__as_strided: copy.4 copies the full buffer",
            "  (7.53 ms), then a full-buffer dynamic-update-slice (8.84 ms)",
            "tt_jit_add_as_strided_inverse: relayout of the window",
            "  (1.77 ms), then a full-buffer dynamic-update-slice (≈ 9.0 ms)",
        ],
        BASE,
    )
    zbar(
        s,
        x + 10,
        384,
        cw - 20,
        [(0, 256)],
        BASE,
        "Target of each per-window update: the whole accumulator",
        "as compiled in the profile: full-buffer copy and DUS, 196×",
    )

    # right column: buffered path
    x = cx[1]
    box(
        s,
        x,
        100,
        cw,
        56,
        "windows sorted by z start → 7 slabs × 28 windows",
        [
            "MONAI _create_buffered_slices (buffer_dim=-1 is z)",
            "slab z ranges overlap: 0–96, 28–124, … 160–256",
        ],
        TPU,
    )
    arrow(s, x + cw / 2, 158, x + cw / 2, 172)
    box(
        s,
        x,
        174,
        cw,
        74,
        "slab[window] += p · w   (× 196)",
        [
            f"slab: 1 × 133 × 256 × 156 × 96 FP32 = {slab:.2f} GB",
            "(utils.py: sw_device_buffer[0][s] += p * w_t)",
            "then, once per slab (× 7): out[:, :, :, :, z0:z0+96] += slab",
        ],
        TPU,
    )
    box(
        s,
        x,
        260,
        cw,
        92,
        "Not profiled",
        [
            "No XProf trace or HLO of this path was captured.",
            "Whether XLA still copies the slab, or the accumulator,",
            "per window is unknown. The drop in memory movement",
            "is a proposed mechanism, not a measurement.",
        ],
        TPU,
        dash=True,
    )
    zbar(
        s,
        x + 10,
        384,
        cw - 20,
        [(a, b) for _, a, b in sl],
        TPU,
        "Accumulator ranges added once per slab: 7 overlapping z ranges",
        "per-window updates go to the 2.04 GB slab instead",
    )

    # result strip
    y = 490
    s.rect(20, y, W - 40, 128, cls="box", rx=6)
    s.text(
        32,
        y + 22,
        "Measured (results/exp2-stitch-20261125-8f459e9, real pilot scan, medians of 2 timed volumes)",
        size=12.5,
        weight="600",
    )
    xs, ws = 32, 520
    for i, (lab, t, col) in enumerate((("default", t0, BASE), ("buffer_steps=1", t1, TPU))):
        yy = y + 38 + i * 26
        s.rect(xs + 110, yy, ws * t / t0, 18, fill=col, opacity=0.85)
        s.text(xs, yy + 13, lab, size=12)
        s.text(xs + 116 + ws * t / t0, yy + 13, f"{t:.4f} s per volume", size=12)
    s.text(
        xs,
        y + 104,
        f"−{red:.2f}% wall time; 0 voxels differ from the default label map. Not tested: bf16, other buffer_dim values, other scans.",
        size=12,
    )
    s.text(
        xs,
        y + 120,
        "Proposed, not measured: smaller per-window update target (2.04 vs 5.44 GB) and 7 instead of 196 accumulator updates.",
        size=11.5,
        cls="muted",
    )
    return s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    p = a.out / "stitching-original-vs-buffered.svg"
    p.write_text(build().render())
    print("wrote", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
