# ruff: noqa: E501  (long figure captions)
"""Sliding-window illustration: how MONAI's ``sliding_window_inference`` covers the pilot scan.

    python scripts/figures/sliding_window_gif.py --out DIR   # writes DIR/sliding-window.{gif,png}

An illustration, not an accelerator recording. What is real and what is drawn:

* scan: the pilot T1 (``data/ds114_sub009_highres.nii``, SHA-256 checked as in ``hero_gif.py``);
* window positions: computed by MONAI 1.6.1 itself (``_get_scan_interval`` + ``dense_patch_slices``)
  for the 256 x 156 x 256 grid, roi 96^3, overlap 0.7: 7 x 4 x 7 = 196 windows, in MONAI's order;
* weighting: the benchmark calls ``sliding_window_inference`` without ``mode``, so MONAI uses its
  default ``mode="constant"`` and the importance map is all ones (``compute_importance_map``);
* count map: what MONAI accumulates for constant weights, i.e. the number of windows covering each
  voxel, computed here from the window positions (no accelerator data);
* final panel: the saved TPU label map (``hero_gif.LABEL``, SHA-256 checked), from the FP32 "high",
  buffered-stitching run. No per-window prediction or logit is drawn: none was saved.

Simplifications, also stated in the figure: one coronal plane is shown (the 4 window positions along
the anterior-posterior axis all contain it); windows are drawn as squares in that plane; the 133
logit channels are not drawn.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hero_gif as H  # noqa: E402  (shared inputs, hashes, palette and fonts)

SHAPE = (256, 156, 256)
ROI = (96, 96, 96)
OVERLAP = 0.7
SCALE = 1.25  # display pixels per voxel in the plane
W, HGT = 820, 470
PL = (16, 74)  # top-left of the plane panel
RX = 372  # left edge of the explanation column
TEAL = H.ACCENT
ORANGE = (224, 123, 0)
DIM = (70, 78, 88)
UNIFONT = Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf")  # has × ³ → ≈ ÷


def font(size: int) -> ImageFont.ImageFont:
    """Arial Unicode where available (macOS); Pillow's default font otherwise (lacks some symbols)."""
    return ImageFont.truetype(str(UNIFONT), size) if UNIFONT.exists() else H.font(size)


STAGES = ("Volume", "Windows", "Network", "Weighting", "Accumulate", "Segmentation")
FOOT = (
    "Illustration, not an accelerator recording. Scan, window positions (MONAI 1.6.1) and the final label map are real; "
    "one coronal plane shown, windows drawn as squares, logits not drawn."
)


def windows() -> list[tuple[int, int, int]]:
    from monai.data.utils import dense_patch_slices
    from monai.inferers.utils import _get_scan_interval

    iv = _get_scan_interval(SHAPE, ROI, 3, (OVERLAP,) * 3)
    sl = dense_patch_slices(SHAPE, ROI, iv, return_slice=False)
    return [tuple(int(a[0]) for a in s) for s in sl]


def plane_xy(i: int, k: int) -> tuple[float, float]:
    """Scan (i = right, k = superior) -> canvas pixel (patient right on the right, superior up)."""
    return PL[0] + i * SCALE, PL[1] + (SHAPE[2] - k) * SCALE


def square(d: ImageDraw.ImageDraw, s, color, width) -> None:
    x0, y1 = plane_xy(s[0], s[2])
    x1, y0 = plane_xy(s[0] + ROI[0], s[2] + ROI[2])
    d.rectangle([x0, y0, x1 - 1, y1 - 1], outline=color, width=width)


def base(
    stage: int, plane: Image.Image, title: str, lines: list[str]
) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, HGT), H.BG)
    d = ImageDraw.Draw(img)
    cw = (W - 32) / len(STAGES)
    for n, name in enumerate(STAGES):
        x = 16 + n * cw
        on = n == stage
        d.rounded_rectangle([x + 2, 12, x + cw - 4, 40], 6, fill=TEAL if on else (30, 36, 44))
        d.text(
            (x + cw / 2, 26),
            f"{n + 1}  {name}",
            fill=H.FG if on else H.MUTED,
            font=font(13),
            anchor="mm",
        )
    img.paste(plane, PL)
    pw = int(SHAPE[0] * SCALE)
    d.text((PL[0], PL[1] - 8), "L", fill=H.MUTED, font=font(11), anchor="lb")
    d.text((PL[0] + pw, PL[1] - 8), "R", fill=H.MUTED, font=font(11), anchor="rb")
    d.text((RX, 70), title, fill=H.FG, font=font(17), anchor="lt")
    y = 100
    for ln in lines:
        d.text(
            (RX, y),
            ln,
            fill=H.FG if not ln.startswith("·") else H.MUTED,
            font=font(13),
            anchor="lt",
        )
        y += 20
    foot = font(11)
    d.text((16, HGT - 30), FOOT[:118], fill=H.MUTED, font=foot, anchor="lt")
    d.text((16, HGT - 16), FOOT[118:].strip(), fill=H.MUTED, font=foot, anchor="lt")
    return img, d


def gray_plane(gray: np.ndarray) -> Image.Image:
    g = Image.fromarray(H.to_view(gray)).convert("RGB")
    return g.resize((int(SHAPE[0] * SCALE), int(SHAPE[2] * SCALE)), Image.Resampling.BILINEAR)


def count_plane(gray: np.ndarray, cnt: np.ndarray, vmax: float) -> Image.Image:
    g = H.to_view(gray).astype(np.float32)[..., None] * 0.35
    c = np.clip(H.to_view(cnt) / vmax, 0, 1)[..., None]
    rgb = (1 - c) * g + c * np.array(TEAL, np.float32)
    rgb = np.where(H.to_view(cnt)[..., None] > 0, 0.25 * g + 0.75 * rgb, g)
    im = Image.fromarray(rgb.astype(np.uint8))
    return im.resize((int(SHAPE[0] * SCALE), int(SHAPE[2] * SCALE)), Image.Resampling.NEAREST)


def frames(gray, lab, j, wins) -> tuple[list[Image.Image], list[int], list[Image.Image]]:
    out, dur, keys = [], [], []
    plane = gray_plane(gray)
    starts1 = sorted({w[1] for w in wins})
    here = [s for s in starts1 if s <= j < s + ROI[1]]

    def add(img, ms, n=1):
        out.extend([img] * n)
        dur.extend([ms] * n)

    # 1 volume
    img, _ = base(
        0,
        plane,
        "The input volume",
        [
            "Pilot T1 scan: 256 × 156 × 256 voxels",
            "(1.0 × 1.3 × 1.0 mm), FP32 after z-scoring.",
            f"Shown: coronal plane {j + 1} of 156.",
            "",
            "UNesT takes 96³ inputs, so MONAI cuts the",
            "volume into overlapping windows.",
        ],
    )
    add(img, 2600)
    keys.append(img)

    # 2 windows: all 196 in MONAI's order, 4 per frame
    txt0 = [
        "roi 96³, overlap 0.7 → step 28 voxels",
        "7 × 4 × 7 = 196 window positions",
        f"· all {len(here)} anterior-posterior positions",
        "  contain this plane, so each square here",
        "  is visited 4 times",
    ]
    for n in range(4, len(wins) + 1, 4):
        img, d = base(1, plane, "Overlapping 96³ windows", txt0)
        seen = {(w[0], w[2]) for w in wins[:n]}
        for s in seen:
            square(d, (s[0], 0, s[1]), DIM, 1)
        square(d, wins[n - 1], TEAL, 3)
        s = wins[n - 1]
        d.text((RX, 220), f"window {n} / 196", fill=H.FG, font=font(15), anchor="lt")
        d.text((RX, 242), f"start (x, y, z) = {s}", fill=H.MUTED, font=font(13), anchor="lt")
        # anterior-posterior position indicator
        for q, st in enumerate(starts1):
            x = RX + q * 46
            d.rounded_rectangle([x, 268, x + 38, 284], 4, fill=TEAL if st == s[1] else (30, 36, 44))
            d.text((x + 19, 276), str(st), fill=H.FG, font=font(11), anchor="mm")
        d.text((RX + 4 * 46 + 4, 276), "y start", fill=H.MUTED, font=font(11), anchor="lm")
        add(img, 90)
    keys.append(out[-1])
    add(out[-1], 1400)

    # 3 network: the window HLO verified in S2 (start 28, 28, 56) = MONAI index 37
    wi = wins.index((28, 28, 56))
    s = wins[wi]
    img, d = base(
        2,
        plane,
        "One window through the network",
        [
            f"window {wi + 1} / 196, start {s}",
            "input 1 × 1 × 96³  →  UNesT  →  133 × 96³ logits",
            "compiled network: 20.8 ms per window on",
            "TPU v6e-1 (XProf, pre-fix profile)",
            "· logits not drawn: no per-window output was saved",
        ],
    )
    square(d, s, TEAL, 3)
    crop = H.to_view(gray[s[0] : s[0] + 96, s[2] : s[2] + 96])
    ci = Image.fromarray(crop).convert("RGB").resize((96, 96))
    img.paste(ci, (RX, 220))
    d.rectangle([RX, 220, RX + 95, 315], outline=TEAL, width=2)
    d.line([(RX + 104, 268), (RX + 150, 268)], fill=H.FG, width=2)
    d.polygon([(RX + 150, 262), (RX + 160, 268), (RX + 150, 274)], fill=H.FG)
    d.rounded_rectangle([RX + 166, 244, RX + 256, 292], 8, outline=TEAL, width=2)
    d.text((RX + 211, 268), "UNesT", fill=H.FG, font=font(14), anchor="mm")
    d.line([(RX + 262, 268), (RX + 300, 268)], fill=H.FG, width=2)
    d.polygon([(RX + 300, 262), (RX + 310, 268), (RX + 300, 274)], fill=H.FG)
    for q in range(5):
        o = 4 * (4 - q)
        d.rectangle([RX + 316 + o, 236 + o, RX + 376 + o, 296 + o], outline=H.MUTED, fill=H.BG)
    d.text((RX + 362, 314), "133 ch", fill=H.MUTED, font=font(11), anchor="mt")
    add(img, 3200)
    keys.append(img)

    # 4 weighting: constant importance map
    img, d = base(
        3,
        plane,
        "Weighting (MONAI default: constant)",
        [
            "The benchmark does not pass mode=, so MONAI",
            "uses mode='constant': the importance map is 1",
            "at every voxel of the window (no Gaussian).",
            "The multiply still runs: tt_jit_mul,",
            "≈ 0.88 ms per window on the TPU.",
        ],
    )
    square(d, s, TEAL, 3)
    x0, x1, yb = RX + 10, RX + 300, 330
    d.line([(x0, yb), (x1, yb)], fill=H.MUTED, width=1)
    d.line([(x0, yb), (x0, yb - 90)], fill=H.MUTED, width=1)
    d.line([(x0, yb - 70), (x1, yb - 70)], fill=TEAL, width=3)
    d.text((x0 - 4, yb - 70), "1", fill=H.FG, font=font(11), anchor="rm")
    d.text((x0 - 4, yb), "0", fill=H.FG, font=font(11), anchor="rm")
    d.text(
        ((x0 + x1) / 2, yb + 8),
        "position across the 96-voxel window",
        fill=H.MUTED,
        font=font(11),
        anchor="mt",
    )
    d.text(((x0 + x1) / 2, yb - 84), "weight w", fill=H.MUTED, font=font(11), anchor="mb")
    add(img, 3200)
    keys.append(img)

    # 5 accumulate: count map builds up in MONAI order
    cnt = np.zeros((SHAPE[0], SHAPE[2]), np.float32)
    full = np.zeros_like(cnt)
    for w in wins:
        if w[1] <= j < w[1] + ROI[1]:
            full[w[0] : w[0] + 96, w[2] : w[2] + 96] += 1
    vmax = float(full.max())
    acc_txt = [
        "out[window] += w · p   (133 × 96³ per window)",
        "logits buffer 1 × 133 × 256 × 156 × 256 FP32",
        "= 5.44 GB, updated once per window (196×)",
        "count map 1 × 1 × 256 × 156 × 256 sums w",
        "· shown: windows covering each voxel here",
    ]
    for n in range(7, len(wins) + 1, 7):
        for w in wins[n - 7 : n]:
            if w[1] <= j < w[1] + ROI[1]:
                cnt[w[0] : w[0] + 96, w[2] : w[2] + 96] += 1
        img, d = base(4, count_plane(gray, cnt, vmax), "Accumulation", acc_txt)
        square(d, wins[n - 1], TEAL, 2)
        d.text((RX, 222), f"after window {n} / 196", fill=H.FG, font=font(15), anchor="lt")
        for q in range(9):
            x = RX + q * 30
            v = q * vmax / 8
            c = tuple(int(0.35 * 90 * (1 - v / vmax) + v / vmax * t) for t in TEAL)
            d.rectangle([x, 252, x + 28, 266], fill=c)
        d.text((RX, 272), "0", fill=H.MUTED, font=font(11), anchor="lt")
        d.text((RX + 268, 272), f"{int(vmax)} windows", fill=H.MUTED, font=font(11), anchor="rt")
        add(img, 110)
    keys.append(out[-1])
    add(out[-1], 1600)

    # 6 final segmentation: the saved label map
    pal = H.palette()
    g3 = np.repeat(gray[..., None], 3, -1)
    ov = np.where((lab > 0)[..., None], (0.45 * g3 + 0.55 * pal[lab]).astype(np.uint8), g3)
    op = Image.fromarray(H.to_view(ov)).resize(plane.size, Image.Resampling.NEAREST)
    img, d = base(
        5,
        op,
        "Divide (MONAI), argmax (our code)",
        [
            "MONAI: logits ÷ count map. Our seg.py:",
            "argmax over 133 channels → one label/voxel.",
            "Shown: the saved TPU label map (FP32 'high',",
            "buffered stitching), hash-checked.",
            "· model output, not ground truth",
        ],
    )
    add(img, 3600)
    keys.append(img)
    return out, dur, keys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--plane", type=int, default=78, help="coronal plane index (axis 1)")
    a = ap.parse_args()
    if H.sha256(H.SCAN) != H.SCAN_SHA256 or H.sha256(H.LABEL) != H.LABEL_SHA256:
        sys.exit("scan or label map does not match the pinned SHA-256")
    img = nib.load(H.SCAN)
    raw = np.asarray(img.get_fdata(), dtype=np.float32)
    lab = np.load(H.LABEL)
    if raw.shape != SHAPE or lab.shape != SHAPE:
        sys.exit("unexpected grid")
    wins = windows()
    if len(wins) != 196:
        sys.exit(f"expected 196 windows, got {len(wins)}")
    gray = H.window(raw)
    j = a.plane
    fr, dur, keys = frames(gray[:, j, :], lab[:, j, :], j, wins)
    a.out.mkdir(parents=True, exist_ok=True)
    pf = [f.quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=0) for f in fr]
    pf[0].save(
        a.out / "sliding-window.gif",
        save_all=True,
        append_images=pf[1:],
        duration=dur,
        loop=0,
        optimize=True,
        disposal=1,
    )
    sheet = Image.new("RGB", (2 * W, 3 * HGT), H.BG)
    for n, k in enumerate(keys):
        sheet.paste(k, ((n % 2) * W, (n // 2) * HGT))
    sheet.save(a.out / "sliding-window.png", optimize=True)
    print(f"{len(fr)} frames, {sum(dur) / 1000:.1f} s; plane {j}; windows {len(wins)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
