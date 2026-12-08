# ruff: noqa: E501  (long figure captions and SVG text)
"""Hero animation: coronal slices of the pilot scan and its saved TPU UNesT label map.

    python scripts/figures/hero_gif.py            # writes assets/figures/hero-segmentation.{gif,png}

Inputs (locally preserved, git-ignored; both are checked against the pinned SHA-256 hashes below,
also listed in assets/figures/SOURCES.md):
  data/ds114_sub009_highres.nii                                   pilot T1 scan
  results/exp2-stitch-precision-20261126-459e320/pilot/fix-high/label.npy
      TPU v6e-1, compiled UNesT, FP32 "high", buffered stitching; 201 voxels differ from CPU FP32.

Spatial correspondence. The benchmark reads the scan with nibabel ``get_fdata()`` (voxel order,
no reorientation or resampling), normalizes intensity only (``seg.preprocess``), runs MONAI's
sliding window on that grid and takes ``argmax`` over classes, so ``label[i, j, k]`` is the
prediction for scan voxel ``[i, j, k]``. ``check_alignment`` confirms this numerically: mutual
information between label and intensity is highest with no offset and falls for every axis flip and
for 2-voxel shifts. The scan is RAS (axis 0 → patient right, 1 → anterior, 2 → superior), voxel
size 1.0 × 1.3 × 1.0 mm; coronal slices are taken along axis 1 and drawn with superior up and
patient right on the viewer's right (neurological convention), with 1.3 mm slice spacing.

Display choices, not data changes: a fixed crop to the bounding box of the brain-sized labelled region inside the head (see
``brain_box``, plus 12 voxels), percentile intensity
windowing, and a fixed per-label color (golden-angle hue; index 0 transparent). Labels the model
predicts outside the brain (the scan is not skull-stripped) are shown as predicted.
Standard library + numpy, nibabel and Pillow only; deterministic.
"""

from __future__ import annotations

import colorsys
import hashlib
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
SCAN = ROOT / "data/ds114_sub009_highres.nii"
LABEL = ROOT / "results/exp2-stitch-precision-20261126-459e320/pilot/fix-high/label.npy"
OUT = ROOT / "assets/figures"
SCAN_SHA256 = "e09e091882d64bbfb220ee74d2c83c9260470aa24e869d48158de6f573fb9b06"
LABEL_SHA256 = "885b7a5ce69d3cee4136db69647ab3054638e20a81bf8b90b0979ab368d411bb"

PANEL = 184  # pixels per panel side
STEP = 3  # coronal slices per frame
BG = (13, 17, 23)  # GitHub dark canvas; reads on light pages too
FG = (230, 237, 243)
MUTED = (139, 148, 158)
ACCENT = (45, 164, 155)  # TPU teal from the shared palette


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def palette(n: int = 133) -> np.ndarray:
    """Fixed RGB per label index: golden-angle hues, alternating lightness; 0 is unused."""
    out = np.zeros((256, 3), np.uint8)
    for i in range(1, n):
        h = (i * 0.618033988749895) % 1.0
        r, g, b = colorsys.hls_to_rgb(h, 0.55 if i % 2 else 0.68, 0.75)
        out[i] = (round(r * 255), round(g * 255), round(b * 255))
    return out


def check_alignment(raw: np.ndarray, lab: np.ndarray) -> dict[str, float]:
    """Mutual information of label and quantized intensity, for the identity and perturbations."""
    q = np.digitize(raw, np.percentile(raw, np.linspace(0, 100, 33)[1:-1]))

    def mi(lv: np.ndarray) -> float:
        j = np.zeros((256, 33))
        np.add.at(j, (lv.ravel().astype(int), q.ravel()), 1)
        p = j / j.sum()
        px, py = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
        nz = p > 0
        return float((p[nz] * np.log(p[nz] / (px @ py)[nz])).sum())

    res = {"identity": mi(lab)}
    for ax in range(3):
        res[f"flip_axis{ax}"] = mi(np.flip(lab, ax))
        shift = [0, 0, 0]
        shift[ax] = 2
        res[f"shift2_axis{ax}"] = mi(np.roll(lab, shift, (0, 1, 2)))
    return res


def font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def window(raw: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(raw, [1, 99.5])
    return (np.clip((raw - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def largest(mask: np.ndarray) -> np.ndarray:
    from scipy import ndimage

    comp, _ = ndimage.label(mask)
    return comp == np.argmax(np.bincount(comp.ravel())[1:]) + 1


def brain_box(raw: np.ndarray, lab: np.ndarray, margin: int = 12) -> tuple[slice, slice, slice]:
    """Bounding box of the brain-sized labelled region inside the head, plus a margin.

    The head is the largest bright region (> 60th percentile), closed and hole-filled per coronal
    slice; the brain region is the largest connected part of the labels inside it after a 3-voxel
    opening. Used only to choose the displayed field of view and slice range; nothing is masked.
    """
    from scipy import ndimage

    head = ndimage.binary_closing(largest(raw > np.percentile(raw, 60)), iterations=3)
    head = np.stack([ndimage.binary_fill_holes(head[:, j, :]) for j in range(head.shape[1])], 1)
    brain = largest(ndimage.binary_opening((lab > 0) & head, iterations=3))
    sl = ndimage.find_objects(brain.astype(np.int32))[0]
    return tuple(
        slice(max(s.start - margin, 0), min(s.stop + margin, dim))
        for s, dim in zip(sl, lab.shape, strict=True)
    )


def to_view(a: np.ndarray) -> np.ndarray:
    """(R, S[, C]) → image rows = superior at top, columns = patient right on the right."""
    return np.flip(np.swapaxes(a, 0, 1), 0)


def frame(gray, lab, pal, j, n_a, scale) -> Image.Image:
    g = np.repeat(gray[..., None], 3, -1)
    seg = np.where((lab > 0)[..., None], pal[lab], np.uint8(0))
    ov = np.where((lab > 0)[..., None], (0.45 * g + 0.55 * pal[lab]).astype(np.uint8), g)
    tiles = [
        Image.fromarray(to_view(x)).resize(scale, Image.Resampling.NEAREST) for x in (g, seg, ov)
    ]
    w, h = scale
    pad, top, bottom = 10, 34, 58
    img = Image.new("RGB", (3 * w + 4 * pad, h + top + bottom), BG)
    d = ImageDraw.Draw(img)
    titles = ("MRI input (T1)", "UNesT prediction", "Prediction over MRI")
    for k, (t, title) in enumerate(zip(tiles, titles, strict=True)):
        x = pad + k * (w + pad)
        img.paste(t, (x, top))
        d.text((x + w / 2, 10), title, fill=FG, font=font(15), anchor="mt")
        d.text((x + 4, top + h / 2), "L", fill=MUTED, font=font(11), anchor="lm")
        d.text((x + w - 4, top + h / 2), "R", fill=MUTED, font=font(11), anchor="rm")
    # slice-position indicator along the anterior-posterior axis
    y = top + h + 16
    x0, x1 = pad, 3 * w + 3 * pad
    d.line([(x0, y), (x1, y)], fill=MUTED, width=2)
    xp = x1 - (x1 - x0) * j / (n_a - 1)  # anterior (high j) on the left
    d.ellipse([xp - 5, y - 5, xp + 5, y + 5], fill=ACCENT)
    d.text((x0, y + 9), "anterior", fill=MUTED, font=font(11), anchor="lt")
    d.text((x1, y + 9), "posterior", fill=MUTED, font=font(11), anchor="rt")
    d.text(
        ((x0 + x1) / 2, y + 9),
        f"coronal slice {j + 1} / {n_a}  ·  model output, not ground truth",
        fill=FG,
        font=font(12),
        anchor="mt",
    )
    return img


def main() -> int:
    if sha256(SCAN) != SCAN_SHA256:
        sys.exit(f"{SCAN}: SHA-256 does not match the pinned pilot scan")
    if sha256(LABEL) != LABEL_SHA256:
        sys.exit(f"{LABEL}: SHA-256 does not match the pinned label map")
    img = nib.load(SCAN)
    if nib.aff2axcodes(img.affine) != ("R", "A", "S"):
        sys.exit("unexpected scan orientation")
    raw = np.asarray(img.get_fdata(), dtype=np.float32)
    lab = np.load(LABEL)
    if lab.shape != raw.shape or lab.dtype != np.uint8:
        sys.exit("label map does not match the scan grid")
    mi = check_alignment(raw, lab)
    if max(v for k, v in mi.items() if k != "identity") >= mi["identity"]:
        sys.exit(f"alignment check failed: {mi}")
    print("alignment (mutual information):", {k: round(v, 4) for k, v in mi.items()})

    gray = window(raw)
    pal = palette()
    rs, a_s, ss = brain_box(raw, lab)
    brain = np.arange(a_s.start + 12, a_s.stop - 12)  # slices that contain the brain
    zoom = img.header.get_zooms()
    w = PANEL
    h = round(PANEL * (ss.stop - ss.start) * zoom[2] / ((rs.stop - rs.start) * zoom[0]))
    n_a = raw.shape[1]
    js = list(range(brain[-1], brain[0] - 1, -STEP))  # anterior → posterior
    seq = js + js[-2:0:-1]  # ping-pong loop with no repeated end frames
    frames = [frame(gray[rs, j, ss], lab[rs, j, ss], pal, j, n_a, (w, h)) for j in seq]
    OUT.mkdir(parents=True, exist_ok=True)
    pframes = [f.quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=0) for f in frames]
    pframes[0].save(
        OUT / "hero-segmentation.gif",
        save_all=True,
        append_images=pframes[1:],
        duration=70,
        loop=0,
        optimize=True,
        disposal=1,
    )
    mid = int(np.median(brain))
    still = frame(gray[rs, mid, ss], lab[rs, mid, ss], pal, mid, n_a, (2 * w, 2 * h))
    still.save(OUT / "hero-segmentation.png", optimize=True)
    print(f"{len(seq)} frames, slices {brain[0] + 1}-{brain[-1] + 1} of {n_a}, still at {mid + 1}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
