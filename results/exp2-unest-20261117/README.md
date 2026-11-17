# Experiment 2: MONAI UNesT whole-brain segmentation, CPU and A100, 2026-11-16/17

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

The CPU run's summary was written as bundle "0.2.8" by the code at 38bd556; it is the same
0.2.7 download (corrected in `summary.jsonl`, with a note).

## Time per volume and agreement with the full-fp32 CPU reference

| | Seconds per volume | First call (s) | Voxels differing | Dice mean / worst structure | Largest structure volume change |
|---|---|---|---|---|---|
| CPU, full fp32 (reference) | 3,709 | | | | |
| A100, `highest` (true fp32), compile | 10.09 | 49.2 | 0.0001% (7 voxels) | 1.0000 / 1.0000 | 0.01% |
| A100, default (TF32), compile | **3.20** | 50.7 | 0.019% | 0.9995 / 0.9983 | 0.22% |
| A100, default (TF32), eager | 4.11 | 7.6 | 0.020% | 0.9995 / 0.9983 | 0.25% |
| A100, bf16, compile | **2.11** | 39.3 | 0.348% | 0.9915 / **0.967** | **2.11%** |

95% CIs of the medians are within +/-0.002 s. The worst structure at default precision and
bf16 is label 4, Left-Accumbens-Area (1,466 voxels in the reference). `seg_agreement.csv` has
the full rows.

## Findings

* **True fp32 on the GPU reproduces the CPU reference** (7 of 10.2M voxels differ).
* **TF32 is nearly free in accuracy** (0.02% of voxels, worst Dice 0.998) and 3.2x faster than
  true fp32.
* **bf16 changes the segmentation measurably**: 0.35% of voxels, worst-structure Dice 0.967 and
  a 2.1% volume change in a small subcortical structure, for another 1.5x speed-up. Mean Dice
  (0.9915) hides this.
* **Compile pays off only across scans**: 40-50 s first call versus 7.6 s eager; per volume,
  compile saves 0.9 s.

Pending: the TPU v6e-1 runs (`scripts/cloud/tpu_seg.sh`), where default fp32 is a single bf16
pass. Label maps (`outputs/*.npy`) are git-ignored and kept locally for comparison.
