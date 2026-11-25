# Experiment 2: the stock MONAI bundle on TPU v6e-1 (2026-11-25)

`scripts/cloud/tpu_stock_bundle.sh` at 5828737 on a v6e-1 in us-east5-b (torch 2.13.0, torch_tpu
0.3.0, monai 1.6.1, pytorch-ignite 0.5.5). `scripts/stock_bundle.py` runs the bundle's own
`configs/inference.json` (MONAI evaluator, 4 windows per batch, overlap 0.7) with only the
device switched to `torch.device('tpu')`, on 4 copies of the pilot scan. Each scan is timed end
to end, including post-processing and writing the label map.

| Mode | Result |
|---|---|
| Eager | works: first scan 23.32 s (includes compilation), then 14.83 / 14.80 / 14.79 s (median 14.80 s) |
| `torch.compile(backend="tpu")` | crashes the XLA TPU compiler (exit 134; `compile_crash.txt`) |

* **Agreement:** the eager label map (`eager/*.nii.gz`, git-ignored) differs from the CPU fp32
  reference (`results/exp2-unest-20261117/.../fp32.npy`) in 23,049 voxels (0.225%), mean Dice
  0.994, min 0.983, the same as this repo's own eager default run (0.18-0.27% over six scans).
  Same shape (256, 156, 256), no reorientation.
* **Compile crash:** `fusion_emitter.cc:3281 Check failed: CollapsedBoundIsAdmissible ... Scaled
  window bound is not full coverage nor a power of 2 with rectangular placements`, in
  `SpatialMajorConvolution::Emit`, at 4 windows per batch. This is why the benchmark's compiled
  runs use 1 window per batch (9.95 s per volume).

So the published bundle runs on TPU with a one-line device change, eager only.
