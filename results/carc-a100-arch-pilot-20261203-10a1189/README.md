# Architecture pilot on the A100 (USC CARC, 2026-12-03)

`scripts/carc/arch_pilot_job.sbatch` ran `scripts/arch_pilot.py --device cuda` at commit 10a1189, as
Slurm job 15146006, on an **NVIDIA A100-PCIE-40GB** (driver 580.159.04). Versions: torch 2.13.0
(cu130), monai 1.6.1, einops 0.8.2, numpy 2.5.5. All 24 steps exited 0; the job took 18.5 minutes.

This is the GPU side of `results/arch-pilot-20261127-10c2263/` (TPU v6e-1). The test is the same:
* the same six networks and weights (UNesT from its trained bundle, the others with fixed-seed random
  weights);
* the same 2 real 96^3 windows of the pilot scan, batch 1, network only, no stitching;
* `torch.compile` whole, first call recorded separately, 2 warm-up calls per window, 20 timed calls;
* each step in its own process with an empty Inductor cache and the FX graph and AOTAutograd caches
  off;
* error against a CPU fp32 run of the same weights on the job's host.

What each precision means on the A100 (PyTorch): default = convolutions in TF32, matmuls in fp32;
"high" = both in TF32; "highest" = no TF32. On the TPU: 1, 3 and 6 bf16 passes per matmul.

## Time per window (ms, median of 20): TPU / A100

| Model | GFLOPs | fp32 "highest" | fp32 "high" | fp32 default | bf16 |
|---|---|---|---|---|---|
| SegResNet | 126 | 93.8 / **31.7** | 61.2 / **7.1** | 33.5 / **7.1** | 26.4 / **5.7** |
| SwinUNETR-12 | 47 | 75.2 / **33.2** | 49.0 / **14.9** | 24.8 / **18.3** | 20.0 / **13.3** |
| SwinUNETR-24 | 171 | 76.3 / **53.6** | 50.7 / **19.2** | 26.2 / **23.6** | 21.7 / **15.1** |
| SwinUNETR-48 | 647 | **86.7** / 130.5 | 60.2 / **29.8** | 35.3 / **33.8** | 26.9 / **20.5** |
| UNETR | 150 | 67.9 / **32.9** | 40.7 / **9.0** | 16.7 / **11.9** | 14.5 / **5.9** |
| UNesT | 465 | **69.0** / 77.0 | 44.3 / **15.5** | 22.1 / **17.9** | 17.0 / **10.3** |

Bold is the faster chip. The 20 timed calls of each A100 run are within 1-2% of each other
(`summary.csv` has min and max).

* **At default precision and in bf16, the A100 is faster on all six networks**: 1.04-4.7x at
  default, 1.3-4.6x in bf16.
* **The gap shrinks as the network gets bigger.** At default the A100 leads by 4.7x on SegResNet
  (convolution only), 1.4x on SwinUNETR-12 and 1.04x on SwinUNETR-48, the network with the most
  FLOPs.
* **At "highest" (full fp32 on both) the TPU is faster on the two heaviest networks**: 1.5x on
  SwinUNETR-48 and 1.12x on UNesT. The A100 leads on the other four, by 1.4-3.0x.
* **The pattern matches Experiment 1's width sweep:** the TPU gains as the work per call grows, and
  most under full fp32.

## Error against CPU fp32 (relative L2 of the logits): TPU / A100

| Model | fp32 "highest" | fp32 "high" | fp32 default | bf16 |
|---|---|---|---|---|
| SegResNet | 7.2e-7 / 6.5e-7 | 2.4e-5 / 6.2e-4 | 5.2e-3 / 6.2e-4 | 8.7e-3 / 6.7e-3 |
| SwinUNETR-12 | 1.7e-6 / 7.0e-7 | 2.8e-5 / 7.1e-4 | 6.1e-3 / 7.1e-4 | 8.3e-3 / 7.7e-3 |
| SwinUNETR-24 | 1.9e-6 / 1.0e-6 | 3.2e-5 / 8.3e-4 | 6.8e-3 / 8.1e-4 | 9.1e-3 / 8.4e-3 |
| SwinUNETR-48 | 1.9e-6 / 1.3e-6 | 3.3e-5 / 9.2e-4 | 7.2e-3 / 9.1e-4 | 9.3e-3 / 8.7e-3 |
| UNETR | 2.1e-6 / 1.3e-6 | 3.7e-5 / 9.2e-4 | 8.1e-3 / 8.4e-4 | 1.1e-2 / 9.7e-3 |
| UNesT | 2.3e-6 / 2.8e-6 | 3.9e-5 / 5.9e-4 | 5.2e-3 / 4.6e-4 | 1.2e-2 / 9.1e-3 |

* **At default, the A100 is about 10x closer to CPU fp32** (5-9e-4 vs 5-8e-3).
* **At "high", the TPU is about 20x closer** (2-4e-5 vs 6-9e-4). The TPU's "high" adds bf16 passes;
  the A100's "high" adds TF32 to the matmuls, which leaves the error where it was.
* **At "highest" both are at about 1e-6.**

## Comparison at matched error

The A100 has no setting between TF32 (about 6-9e-4) and full fp32 (about 1e-6). So if an error
below 1e-4 is required, the A100 has to run "highest" and the TPU can run "high":

| Model | TPU "high", ms | A100 "highest", ms | Faster |
|---|---|---|---|
| SegResNet | 61.2 | **31.7** | A100 1.9x |
| SwinUNETR-12 | 49.0 | **33.2** | A100 1.5x |
| SwinUNETR-24 | 50.7 | 53.6 | about even (TPU 1.06x) |
| SwinUNETR-48 | **60.2** | 130.5 | TPU 2.2x |
| UNETR | 40.7 | **32.9** | A100 1.2x |
| UNesT | **44.3** | 77.0 | TPU 1.7x |

The A100's "highest" is also about 20x more accurate than the TPU's "high" here (about 1e-6 vs
3e-5), so this compares the cheapest setting on each chip that meets the 1e-4 bar, not equal error.
For whole-brain UNesT (`results/carc-a100-20261203-459e320/`), the stitching and host work added to
these windows leave the A100 1.1x faster at matched voxel agreement.

## Throughput and compile time

* **Time follows FLOPs only loosely on the A100 too.** SwinUNETR-48 has 14x the FLOPs of
  SwinUNETR-12 and takes 1.8x the time at default (33.8 vs 18.3 ms). On the TPU it was 1.4x.
* **Achieved rate:** 2.6-26 TFLOP/s at fp32 default and 3.6-45 TFLOP/s in bf16 on the A100, against
  1.9-21 and 2.4-27 on the TPU. The highest is UNesT in bf16 on both chips.
* **Compile time:** the first call took 11-50 s on the A100, against 33-522 s on the TPU.

## What this does not show

* Batch 1, network only: no stitching, no host work, no multi-window batches.
* Five of the six networks have random weights, so their label-flip percentages (in `summary.csv`)
  are near ties and overstate what trained networks would show. Relative L2 is the main measure.
* One A100 (PCIe 40 GB) and one TPU v6e-1. No profile, so why the TPU trails at default precision is
  not established.

## Files

* `<model>/<dtype>-<precision>/result.json`: times, compile time, FLOPs, error, window positions,
  CUDA precision flags.
* `summary.csv`: one row per run, the same columns as the TPU pilot's.
* `step_log.tsv`, `versions.txt`, `gpu.txt`, `commit.txt`.
