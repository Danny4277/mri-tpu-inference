# Architecture pilot: five 3D segmentation networks on a TPU v6e-1 (2026-11-27)

`scripts/cloud/tpu_arch_pilot.sh` at commit 10c2263 ran on a v6e-1 in asia-northeast1-b. The us-east5 zones had no capacity. Versions: torch 2.13.0, torch_tpu 0.3.0, monai 1.6.1, libtpu 0.0.53.2 (the precision run of 2026-11-26 used 0.0.53.1).

**What was measured**
* One network per process, compiled whole (`backend="tpu"`), on real 96^3 windows from the pilot scan.
* Batch 1 and network only: no sliding-window stitching.
* For each run: the first call (compile), 2 warm-up calls per window, then 20 timed calls.
* Each call ends with a 1-element copy to the host as the sync point.

**Clean caches.** Each step had its own empty `TORCHINDUCTOR_CACHE_DIR`, with the FX graph and AOTAutograd caches off. That avoids the reuse found in `results/exp2-stitch-precision-20261126-459e320/`. All 24 steps exited 0.

**The networks.** All have 1 input and 133 output channels.
* SegResNet: the brats bundle layout.
* SwinUNETR: feature size 12, 24 and 48.
* UNETR: ViT-B/16.
* UNesT: trained bundle weights. Every other network has fixed-seed random weights.

**How error is measured.** It is against a CPU fp32 run of the same weights on the VM host, on 2 windows. Its main measure is the relative L2 error of the logits. With random weights the argmax labels are near ties, so the label-flip percentage overstates what a trained network would show.

FLOPs are counted per window by `FlopCounterMode` (matmul and convolution ops only).

## Time per window (ms, median of 20)

| Model | Params | GFLOPs | Matmul share | fp32 "highest" | fp32 "high" | fp32 default | bf16 |
|---|---|---|---|---|---|---|---|
| SegResNet | 4.7M | 126 | 0% | 93.8 | 61.2 | 33.5 | 26.4 |
| SwinUNETR-12 | 4.1M | 47 | 16% | 75.2 | 49.0 | 24.8 | 20.0 |
| SwinUNETR-24 | 15.7M | 171 | 11% | 76.3 | 50.7 | 26.2 | 21.7 |
| SwinUNETR-48 | 62.2M | 647 | 8% | 86.7 | 60.2 | 35.3 | 26.9 |
| UNETR | 92.8M | 150 | 26% | 67.9 | 40.7 | 16.7 | 14.5 |
| UNesT | 87.2M | 465 | 7% | 69.0 | 44.3 | 22.1 | 17.0 |

The 20 timed calls of each run are within 1-2% of each other (`summary.csv` has min and max).

* **Time barely follows FLOPs.**
  * SwinUNETR-48 has 14x the FLOPs of SwinUNETR-12 and takes 1.4x the time (35.3 vs 24.8 ms at default).
  * UNETR is the fastest network, although it has 3x the FLOPs of SwinUNETR-12.
  * Every network sits at 15-35 ms at default, whatever its size. This is the same sublinear growth as the Experiment 1 width sweep.
* **Utilization is low.** The achieved rate is 1.9-21 TFLOP/s in fp32 default and 2.4-27 TFLOP/s in bf16. The v6e's peak is 918 bf16 TFLOP/s [1], so even the best case (UNesT bf16) reaches about 3% of it.
  * What sets the time is not established here. The candidates are the full-resolution, few-channel layers at 96^3 (norms, activations, the 133-channel output) and layout padding. A profile is needed to say which.
* **UNesT in context.** Its 22.1 ms window x 196 windows is 4.3 s of the 8.1 s per volume measured with the stitching fix. The rest is stitching and host work.

## What precision costs (time relative to fp32 default)

| Model | "high" | "highest" | bf16 |
|---|---|---|---|
| SegResNet | 1.83x | 2.80x | 0.79x |
| SwinUNETR-12 | 1.97x | 3.03x | 0.80x |
| SwinUNETR-24 | 1.93x | 2.91x | 0.83x |
| SwinUNETR-48 | 1.71x | 2.46x | 0.76x |
| UNETR | 2.43x | 4.06x | 0.86x |
| UNesT | 2.00x | 3.12x | 0.77x |

* **Network-only, precision costs more than the whole-volume runs showed.**
  * UNesT is 2.0x at "high" and 3.1x at "highest" here.
  * The whole-volume runs showed 1.5x and 2.25x, because the stitching does not repeat.
* **UNETR, the most matmul-heavy network, pays the most** (2.4x and 4.1x).
* **bf16 saves only 14-24%.** fp32 default already does one bf16 pass on the matrix units, so bf16 mostly saves memory traffic.

## Error against CPU fp32 (relative L2 of the logits)

| Model | fp32 "highest" | fp32 "high" | fp32 default | bf16 |
|---|---|---|---|---|
| SegResNet | 7.2e-7 | 2.4e-5 | 5.2e-3 | 8.7e-3 |
| SwinUNETR-12 | 1.7e-6 | 2.8e-5 | 6.1e-3 | 8.3e-3 |
| SwinUNETR-24 | 1.9e-6 | 3.2e-5 | 6.8e-3 | 9.1e-3 |
| SwinUNETR-48 | 1.9e-6 | 3.3e-5 | 7.2e-3 | 9.3e-3 |
| UNETR | 2.1e-6 | 3.7e-5 | 8.1e-3 | 1.1e-2 |
| UNesT | 2.3e-6 | 3.9e-5 | 5.2e-3 | 1.2e-2 |

* **The precision levels separate cleanly on every network.** Default is about 0.5-0.8% error, "high" about 3e-5 and "highest" about 2e-6. The default-precision error is a property of the TPU's fp32 setting, not of one model.
* **The error varies little between networks.** The highest at default is UNETR's (8.1e-3), the network with the largest matmul share.
* **UNesT's trained weights** give the lowest default error of the group, and 0.6% label flips on 2 windows. The random-weight networks flip 1.0-1.6%, but those are near ties.

## Compile time

The first call took 33-108 s at default and 98-522 s at "highest". UNesT (522 s) and SwinUNETR-48 (435 s) were the longest.

## What this pilot does not show

* No A100 numbers yet, so nothing here says where the TPU is ahead or behind. That is the next step: `arch_pilot.py --device cuda` runs the same test.
* Batch 1 only.
* No profile, so the cause of the time floor is not established.

[1] https://docs.cloud.google.com/tpu/docs/v6e

## Files

* `<model>/<dtype>-<precision>/result.json`: times, compile time, FLOPs, error, window positions.
* `summary.csv`: one row per run.
* `step_log.tsv`: the exit code and seconds of each step.
* `versions.txt` and `commit.txt`.
