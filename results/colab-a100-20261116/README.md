# Experiment 1 on a Colab A100, 2026-11-16/17

The notebook's GPU section (`notebooks/colab_pilot.ipynb`, section 3) on Google Colab. Colab
assigned two different cards in two sessions, so runs are grouped by card:

* `a100-40gb/`: NVIDIA A100-SXM4-40GB. **Use these.** All configurations, including full fp32.
* `a100-80gb/`: NVIDIA A100-SXM4-80GB, the earlier session (default precision, plus one JAX
  `highest` run). Kept for reference; same chip, about 5-10% faster at default precision.

Experiment 1 code is identical from 7151d24 (cuDNN TF32 fix) onward; the 40GB runs ran at
e677635 or later, the 80GB default runs at 5e107a7. Colab controls the driver, CUDA, JAX and
PyTorch versions (recorded in each `run.json`). 10,000 patches, repeats 10, warm-up 2;
cuDNN autotuning on; PyTorch compile uses static shapes.

**Excluded:** `torch-cuda-compile-20261116T232902Z` (80GB, `highest`) ran on a stale Colab
checkout without the cuDNN TF32 fix, so its convolutions were still TF32 (max error 5.7e-4).
It is not in this folder.

## Median ms per 10,000 patches, A100 40GB (output on host)

| | fp32 | bf16 | Max error vs float64 (fp32) |
|---|---|---|---|
| JAX, default (TF32) | 39.2-47.2 | 23.8-31.3 | 1.1e-3 |
| JAX, `highest` (3 runs) | 56.4-69.1 | | 8.3e-7 |
| PyTorch compile, default (TF32) | 44.0-52.8 | 29.2-55.1 | 5.7e-4 |
| PyTorch compile, `highest` (3 runs) | 61.2-74.1 | | 4.0-7.1e-7 |
| PyTorch eager, default (TF32) | 179.1-191.4 | 123.8-133.2 | 5.7e-4 |

Ranges are over batch sizes 100-10,000; the A100 is fastest at the largest batch.

## Findings

* **Default "fp32" on the A100 is TF32 for convolutions** (`cudnn.allow_tf32` defaults to
  True; matmul TF32 is off). Error 5.7e-4 to 1.1e-3, versus 7.7e-3 for the TPU's default
  single bf16 pass. `--matmul-precision highest` (cuDNN TF32 off for PyTorch; JAX applies it
  to convolutions) gives true fp32, 4-8e-7, the same as the TPU at `highest` (3.5-4.7e-7).
* **Full fp32 costs about 45-50%** on the A100 (JAX 39-47 to 56-69 ms).
* **Matched precision against the TPU v6e-1** (`../cloud-v6e-20261116-78ea3d2/`):
  JAX full fp32 56-69 ms vs 71-92 ms on TPU, about 1.3x faster on the A100; bf16 24-31 vs
  46-58 ms, about 2x.
* **Run-to-run stability:** three separate processes per framework at `highest` agree within
  0.2 ms (JAX) and 0.6 ms (PyTorch).
* PyTorch bf16 at batch size 100 (55 ms) is slower than at 250+ (29-32 ms), as on the 80GB
  card; not investigated.

Raw `.npy` outputs are not committed (`.gitignore`).
