# A100 on USC CARC, first job (2026-11-30)

`scripts/carc/a100_job.sbatch` ran `scripts/cloud/gpu_a100_run.sh` at commit 459e320, as Slurm job
14864370 on an **NVIDIA A100-PCIE-40GB** (driver 580.159.04). Earlier A100 runs used Colab's
A100-SXM4-40GB. For the first time the A100 ran **the same versions as the TPU runs**: jax/jaxlib
0.12.1, torch 2.13.0, flax 0.12.12, monai 1.6.1, numpy 2.5.5 (`versions.txt`). The job ran about
25 minutes.

**What ran and what failed** (`step_log.tsv`):
* Exit 0:
  * Experiment 1 in JAX at default, "high" and "highest", widths 1 and 8.
  * The float64 reference and the width-1 numerics comparison.
  * UNesT in eager mode, fp32, on the pilot scan.
* Exit 1: every `torch.compile` step, which covers Experiment 1 in PyTorch, every compiled UNesT
  run and every stitching run. Triton builds a small C launcher against `Python.h`, and the venv's
  base Python (the cluster's system python3.12) has no headers. `scripts/carc/setup.sh` now uses
  conda's Python 3.12 in that case. The full job was resubmitted on the fixed venv.

Paths to the cluster home directory are written as `~`, and the username as `<carc-user>`. Raw
`.npy` outputs are not committed.

## Experiment 1: TPU v6e-1 vs A100, same software

Median ms per 10,000 patches at each platform's best batch size. The TPU numbers are JAX from
`results/cloud-v6e-20261123-high-5ecfed0/` (default and "highest" match the width sweep within
0.1 ms). Max error is against the float64 CPU reference, at width 1 only.

| Precision | Max error, width 1: TPU / A100 | Width 1, ms: TPU / A100 | Width 8, ms: TPU / A100 |
|---|---|---|---|
| default | 7.7e-3 / 1.1e-3 | 46.5 / **40.3** (A100 1.15x) | **90.6** / 309.5 (TPU 3.4x) |
| "high" | **4.1e-5** / 1.1e-3 | 51.1 / **41.1** (A100 1.24x) | **164.3** / 309.6 (TPU 1.9x) |
| "highest" | 4.7e-7 / 7.5e-7 | 60.7 / **59.3** (A100 1.02x) | **243.9** / 1,829.0 (TPU 7.5x) |

* **The width crossover holds with pinned software.** The A100 is faster at width 1, and the TPU at
  width 8: 3.4x at default and 7.5x at "highest". Colab's SXM4 card gave 3.0x and 8.0x
  (`results/colab-a100-20261119-width/`).
* **On the A100, "high" is the same as default.** Both use TF32: the outputs are identical and so
  are the times. Only "highest" turns TF32 off.
* **The TPU's "high" (3 bf16 passes) is 27x more accurate than the A100's default** (4.1e-5 vs
  1.1e-3). At width 8 it is also 1.9x faster (164.3 vs 309.5 ms). At width 1 the A100's default is
  faster (40.3 vs 51.1 ms).
* **Numerics were compared at width 1 only, on both platforms.** The width-8 errors are not measured.
* **Batch sizes.** The A100 was fastest at batch 10,000 at width 1, and at 1,000-2,000 at width 8,
  where the 10,000-patch batch ran out of memory (JAX asked for 43.3 GiB), as on Colab.

## Experiment 2: UNesT, eager, A100 (not a matched comparison)

The pilot scan (196 windows of 96^3, 4 per batch, overlap 0.7), fp32 in PyTorch eager mode. Matmul
TF32 was off and cuDNN TF32 on (PyTorch's defaults), so the convolutions ran in TF32. MONAI's
default stitching was used.

| Run | Median s per scan (3 timed, 1 warm-up) |
|---|---|
| A100, eager, fp32 | **4.28** (4.28-4.29) |
| TPU v6e-1, compiled, default, stitching fix (`exp2-stitch-precision-20261126-459e320/`) | 8.1 |
| A100, Colab, compiled (`exp2-unest-20261117/`) | 3.20 |

* **Even uncompiled, the A100 is about 1.9x faster than the TPU's best compiled run.** The
  comparison is not matched: eager vs compiled, TF32 convolutions vs one bf16 pass, and stitching
  with vs without the fix. The compiled and matched-precision A100 runs are in the resubmitted job:
  `results/carc-a100-20261203-459e320/`.
