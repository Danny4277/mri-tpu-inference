"""Experiment 2: a pretrained MONAI whole-brain segmentation model (UNesT) on one T1 volume.

The bundle ``wholeBrainSeg_Large_UNEST_segmentation`` (MONAI model zoo, Apache-2.0) labels 133
brain structures. We run it as the bundle does: z-score intensity normalisation over non-zero
voxels, then MONAI ``sliding_window_inference`` with 96^3 windows, overlap 0.7 and 4 windows
per batch. The timed end point is the (D, H, W) uint8 label map on the host.

Two changes keep a compiled model to one graph, both outside the network:

* every window batch is padded to ``sw_batch_size``, so a short last batch does not trigger a
  recompile (static shapes);
* each window batch is copied to its own tensor before the network sees it (TorchTPU's Dynamo
  guards on storage offset; see Experiment 1).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

BUNDLE_NAME = "wholeBrainSeg_Large_UNEST_segmentation"
# The copy MONAI downloads from Hugging Face (the model zoo's GitHub lists 0.2.8, but neither
# download source accepts a version pin), checked by version and weights checksum instead.
BUNDLE_VERSION = "0.2.7"
MODEL_SHA256 = "79a52ccd77bc35d05410f39788a1b063af3eb3b809b42241335c18aed27ec422"
NUM_CLASSES = 133
ROI = (96, 96, 96)
SW_BATCH_SIZE = 4
OVERLAP = 0.7
UNEST_ARGS = dict(
    in_channels=1,
    out_channels=NUM_CLASSES,
    patch_size=4,
    depths=[2, 2, 8],
    embed_dim=[128, 256, 512],
    num_heads=[4, 8, 16],
)


def fetch_bundle(bundle_root: Path = Path("data/bundles")) -> Path:
    """Download the bundle once and check it is the pinned version; returns its directory."""
    import hashlib
    import json

    path = Path(bundle_root) / BUNDLE_NAME
    weights = path / "models" / "model.pt"
    if not weights.exists():
        from monai.bundle import download

        download(name=BUNDLE_NAME, bundle_dir=str(bundle_root))
    version = json.loads((path / "configs" / "metadata.json").read_text())["version"]
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    if version != BUNDLE_VERSION or digest != MODEL_SHA256:
        raise RuntimeError(
            f"{BUNDLE_NAME}: got version {version}, weights sha256 {digest[:12]}...; expected "
            f"{BUNDLE_VERSION}, {MODEL_SHA256[:12]}.... Delete {path} to re-download, or update "
            "the pin in seg.py if the new release should be used."
        )
    return path


def load_unest(bundle_dir: Path) -> nn.Module:
    """Build UNesT from the bundle's own network code and load its weights (eval mode)."""
    bundle_dir = str(Path(bundle_dir).resolve())
    if bundle_dir not in sys.path:
        sys.path.insert(0, bundle_dir)
    from scripts.networks.unest_base_patch_4 import UNesT

    net = UNesT(**UNEST_ARGS)
    state = torch.load(
        Path(bundle_dir) / "models" / "model.pt", map_location="cpu", weights_only=True
    )
    net.load_state_dict(state.get("model", state), strict=True)
    return net.eval()


def load_raw_scan(path: str | Path | None = None) -> np.ndarray:
    """The pilot T1 scan as float32, without the min-max scaling Experiment 1 uses."""
    import nibabel as nib

    from .data import fetch_default_scan

    return np.asarray(nib.load(path or fetch_default_scan()).get_fdata(), dtype=np.float32)


def preprocess(raw: np.ndarray) -> np.ndarray:
    """The bundle's NormalizeIntensityd(nonzero=True, channel_wise=True); returns (1, D, H, W)."""
    from monai.transforms import NormalizeIntensity

    out = NormalizeIntensity(nonzero=True, channel_wise=True)(raw[None])
    return np.asarray(out, dtype=np.float32)


def compile_regions(
    net: nn.Module,
    compile_fn,
    only: list[str] | tuple[str, ...] = (),
    skip: list[str] | tuple[str, ...] = (),
) -> list[str]:
    """Compile parts of ``net`` in place instead of the whole network; returns the compiled paths.

    ``only``: compile exactly these submodules (dotted paths such as ``"decoder5"`` or
    ``"decoder5.conv_block"``); everything else runs eagerly. ``skip``: compile every top-level
    child except these; a dotted path descends into its parent, so ``skip=["decoder5.transp_conv"]``
    compiles decoder5's other children and every other block. Used to find and route around a
    layer that crashes the TPU compiler. Glue code in each parent's ``forward`` stays eager.
    """
    if bool(only) == bool(skip):
        raise ValueError("give exactly one of only= or skip=")
    names = dict(net.named_modules())
    for path in (*only, *skip):
        if path not in names or path == "":
            raise ValueError(
                f"no submodule {path!r}; top-level: {[n for n, _ in net.named_children()]}"
            )

    compiled: list[str] = []

    def replace(path: str) -> None:
        module = names[path]
        if isinstance(module, (nn.ModuleList, nn.ModuleDict)):
            # A container is iterated or indexed by its parent, never called: compile its items.
            for name, _ in list(module.named_children()):
                replace(f"{path}.{name}")
            return
        parent, _, leaf = path.rpartition(".")
        setattr(names[parent] if parent else net, leaf, compile_fn(module))
        compiled.append(path)

    if only:
        for path in only:
            replace(path)
        return compiled

    def walk(module: nn.Module, prefix: str) -> None:
        for name, _child in list(module.named_children()):
            path = f"{prefix}{name}"
            if path in skip:
                continue
            if any(s.startswith(path + ".") for s in skip):
                walk(names[path], path + ".")
            else:
                replace(path)

    walk(net, "")
    return compiled


class PaddedPredictor(nn.Module):
    """Runs ``net`` on window batches always shaped (sw_batch_size, 1, *ROI)."""

    def __init__(self, net: nn.Module, sw_batch_size: int, dtype: torch.dtype):
        super().__init__()
        self.net = net
        self.sw_batch_size = sw_batch_size
        self.dtype = dtype

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        n = windows.shape[0]
        if n < self.sw_batch_size:
            pad = windows.new_zeros((self.sw_batch_size - n, *windows.shape[1:]))
            windows = torch.cat([windows, pad])
        out = self.net(windows.to(self.dtype).contiguous().clone())
        return out[:n].float()


class SegPipeline:
    """Sliding-window segmentation of one preprocessed volume on one device."""

    def __init__(
        self,
        image: np.ndarray,
        net: nn.Module,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        compile_backend: str | None = None,
        compile_dynamic: bool | None = False,
        sw_batch_size: int = SW_BATCH_SIZE,
        overlap: float = OVERLAP,
        roi: tuple[int, int, int] = ROI,
        compile_only: list[str] | tuple[str, ...] = (),
        compile_skip: list[str] | tuple[str, ...] = (),
    ):
        self.device = torch.device(device)
        self.image = torch.from_numpy(image[None]).to(self.device)  # (1, 1, D, H, W)
        net = net.to(self.device, dtype).eval()
        self.compiled_regions: list[str] | None = None  # None: whole network or eager
        if compile_backend and (compile_only or compile_skip):
            self.compiled_regions = compile_regions(
                net,
                lambda m: torch.compile(m, backend=compile_backend, dynamic=compile_dynamic),
                only=compile_only,
                skip=compile_skip,
            )
        elif compile_backend:
            # Only the network is compiled; padding and the copy happen before Dynamo sees it.
            net = torch.compile(net, backend=compile_backend, dynamic=compile_dynamic)
        self.model = PaddedPredictor(net, sw_batch_size, dtype)
        self.sw_batch_size = sw_batch_size
        self.overlap = overlap
        self.roi = roi
        self.last_output: np.ndarray | None = None  # saved without another full run

    @torch.inference_mode()
    def __call__(self) -> np.ndarray:
        from monai.inferers import sliding_window_inference

        logits = sliding_window_inference(
            self.image,
            roi_size=self.roi,
            sw_batch_size=self.sw_batch_size,
            predictor=self.model,
            overlap=self.overlap,
        )
        self.last_output = logits.argmax(dim=1)[0].to(torch.uint8).cpu().numpy()
        return self.last_output


def num_windows(shape: tuple[int, ...], roi=ROI, overlap: float = OVERLAP) -> int:
    """Number of sliding windows MONAI uses for ``shape`` (for throughput reporting)."""
    from monai.data.utils import dense_patch_slices, get_valid_patch_size
    from monai.inferers.utils import _get_scan_interval

    roi = get_valid_patch_size(shape, roi)
    interval = _get_scan_interval(shape, roi, len(shape), (overlap,) * len(shape))
    return len(dense_patch_slices(shape, roi, interval))


def compare_labels(pred: np.ndarray, ref: np.ndarray, num_classes: int = NUM_CLASSES) -> dict:
    """Agreement of a label map with the reference: voxels, per-structure Dice and volume."""
    if pred.shape != ref.shape:
        raise ValueError(f"shape mismatch {pred.shape} vs {ref.shape}")
    p = pred.ravel().astype(np.int64)
    r = ref.ravel().astype(np.int64)
    joint = np.bincount(r * num_classes + p, minlength=num_classes**2).reshape(num_classes, -1)
    inter = np.diag(joint).astype(np.float64)
    ref_vol = joint.sum(1).astype(np.float64)
    pred_vol = joint.sum(0).astype(np.float64)
    present = (ref_vol + pred_vol) > 0
    present[0] = False  # background
    dice = 2 * inter[present] / (ref_vol[present] + pred_vol[present])
    with np.errstate(divide="ignore", invalid="ignore"):
        vol_diff_pct = np.abs(pred_vol - ref_vol)[present] / ref_vol[present] * 100
    worst = int(np.flatnonzero(present)[np.argmin(dice)]) if dice.size else -1
    return {
        "voxels_differing": int((p != r).sum()),
        "pct_voxels_differing": float((p != r).mean() * 100),
        "structures": int(present.sum()),
        "dice_mean": float(dice.mean()) if dice.size else 1.0,
        "dice_min": float(dice.min()) if dice.size else 1.0,
        "dice_min_label": worst,
        "max_volume_diff_pct": float(np.nanmax(vol_diff_pct)) if dice.size else 0.0,
    }
