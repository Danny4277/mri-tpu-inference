# Experiment 2: MONAI UNesT whole-brain segmentation on CPU, A100 and TPU v6e, 2026-11-16 to 18

Model: `wholeBrainSeg_Large_UNEST_segmentation` bundle v0.2.7 (MONAI model zoo, Apache-2.0;
weights sha256 `79a52ccd...`), 87.2M parameters, 133 labels (132 structures plus background),
run unchanged. Input: the pilot T1 scan (256x156x256), z-scored over non-zero voxels as the
bundle does. MONAI `sliding_window_inference`, 96^3 windows, overlap 0.7, 4 windows per
batch: 196 windows. Timed end point: the uint8 label map on the host.

The scan is not registered to MNI305 space as the model expects, so the labels are not
anatomically validated; every platform segments the identical input, which is what is compared.

| Run | Hardware | What |
|---|---|---|
| `seg-cpu-eager-20261116T235626Z` | Apple M4 Pro CPU (14 cores), PyTorch 2.15, full fp32 | **Reference**, single run |
| `seg-cuda-compile-20261116T235943Z` | A100-SXM4-40GB (Colab), default precision (TF32 convs) | fp32 and bf16, 3 rounds |
| `seg-cuda-compile-highest-20261117T000141Z` | same, `highest` (TF32 off) | fp32, 3 rounds |
| `seg-cuda-eager-20261117T000237Z` | same, eager, default precision | fp32, 3 rounds |
| `seg-tpu-defer_fuse-20261118T011818Z` | TPU v6e-1 (us-east5-b), TorchTPU 0.3.0 DeferAndFuse, default precision | fp32, 1 round |
| `seg-tpu-eager-20261118T011909Z` | TPU v6e-1, TorchTPU eager, default precision | fp32, 1 round |
| `seg-tpu-eager-highest-20261118T014337Z` | TPU v6e-1, eager, `highest` | fp32, 1 round |
| `seg-tpu-eager-20261118T014420Z` | TPU v6e-1, eager | bf16, 1 round |

The CPU run's summary was written as bundle "0.2.8" by the code at 38bd556; it is the same
0.2.7 download (corrected in `summary.jsonl`, with a note).

## Time per volume and agreement with the full-fp32 CPU reference

| | Seconds per volume | First call (s) | Voxels differing | Dice mean / worst structure | Largest structure volume change |
|---|---|---|---|---|---|
| CPU M4 Pro, full fp32 (reference) | 3,709 | | | | |
| A100, `highest` (true fp32), compile | 10.09 | 49.2 | 0.0001% (7 voxels) | 1.0000 / 1.0000 | 0.01% |
| A100, default (TF32), compile | **3.20** | 50.7 | 0.019% | 0.9995 / 0.9983 | 0.22% |
| A100, default (TF32), eager | 4.11 | 7.6 | 0.020% | 0.9995 / 0.9983 | 0.25% |
| A100, bf16, compile | 2.11 | 39.3 | 0.348% | 0.9915 / 0.967 | 2.11% |
| TPU v6e, `highest` (true fp32), eager | 20.92 | 39.5 | 0.000% | 1.0000 / 0.9999 | 0.03% |
| **TPU v6e, default fp32, DeferAndFuse** | **10.66** | 407.0 | **0.223%** | 0.9945 / **0.983** | **1.86%** |
| TPU v6e, default fp32, eager | 14.02 | 22.2 | 0.225% | 0.9945 / 0.983 | 2.09% |
| TPU v6e, bf16, eager | 11.35 | 19.4 | 0.513% | 0.9882 / 0.963 | 2.17% |
| TPU v6e, `torch.compile` (default or `highest`) | crashed (below) | | | | |

A100 medians are over 3 rounds (95% CIs within +/-0.002 s); TPU runs are single timed rounds.
Worst structure: on the A100 at TF32 and bf16, label 4 Left-Accumbens-Area (1,466 voxels in
the reference); on the TPU at default precision and bf16, label 6 Left-Amygdala.
The largest volume change is not always in the lowest-Dice structure: on the TPU default it
is label 78, left medial postcentral gyrus (431 voxels).
`seg_agreement.csv` has the full rows.

## TorchTPU `torch.compile` crash

Both compile runs (default and `highest`) aborted about 20 s into compilation, inside the XLA
TPU compiler while emitting a convolution (`SpatialMajorConvolution`), with libtpu 0.0.53.1:

```
F fusion_emitter.cc:3281] Check failed: CollapsedBoundIsAdmissible(current_scaled_dim_window_bound,
scaled_base_bound, operand_chunk_counts, bitcast_input_info.collapsed_dims) Scaled window bound is
not full coverage nor a power of 2 with rectangular placements.
```

The network was unmodified and window batches had a fixed shape (4, 1, 96, 96, 96). Eager
and DeferAndFuse ran the same model correctly. Not isolated to a single layer (time on the VM).

## Findings

* **True fp32 reproduces the CPU reference on both accelerators** (A100: 7 of 10.2M voxels
  differ; TPU: worst Dice 0.9999).
* **Default "fp32" differs by platform, and it matters for segmentation.** The A100's default
  (TF32 convolutions) changes 0.02% of voxels; the TPU's default (one bf16 pass) changes 0.22%,
  about 12x more. Its lowest-Dice structure is the left amygdala (0.983; volume 0.8-1.3% off),
  and the largest volume change, 1.9-2.1%, is in a small structure (left medial postcentral
  gyrus, 431 voxels). The TPU default sits between the A100's TF32 and bf16; bf16 on either
  platform changes 0.35-0.51% (A100 bf16: left accumbens, Dice 0.967, volume 2.1% off).
* **Mean Dice hides this**: 0.9945 on the TPU default, while the worst structure is 0.983.
* **TorchTPU 0.3.0 could not compile the unmodified MONAI UNesT model**, so the TPU ran in
  eager modes: 10.7 s (DeferAndFuse, after a 407 s first call) or 14.0 s per volume, against
  3.2 s compiled on the A100. True fp32 costs the TPU 1.5x (eager) and the A100 3.2x.
* On the A100, compile pays off only across scans: 40-50 s first call versus 7.6 s eager.

Label maps (`outputs/*.npy`) are git-ignored and kept locally.
