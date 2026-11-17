# Experiment 1 CPU baselines, 2026-11-17

Same benchmark as the TPU and GPU runs (10,000 patches, output on host), fp32 only, batch
sizes 1,000 and 10,000, warm-up 1, repeats 5. PyTorch runs eagerly; JAX uses `jax.jit`.
CPU arithmetic is true IEEE fp32 (no TF32 or bf16 shortcut).

| Folder | Hardware | Software |
|---|---|---|
| `m4-pro/` | Apple M4 Pro, 14 cores (the author's laptop, macOS 15.6, arm64) | JAX 0.12.0.1, PyTorch 2.15.0, Python 3.12 |
| `colab-xeon-2vcpu/` | Google Colab CPU runtime: Intel Xeon @ 2.20 GHz, 2 vCPUs | Colab's versions (in `run.json`) |

## Median per 10,000 patches

| | JAX | PyTorch eager | Max error vs float64 |
|---|---|---|---|
| M4 Pro | 2.56 s (bs 1,000), 3.10 s (bs 10,000) | 2.68 s, 4.82 s | 7.2e-7 (JAX), 8.5e-7 (PyTorch) |
| Colab Xeon, 2 vCPUs | 81.6 s, 81.8 s | 35.5 s, 38.9 s | not computed (`compare` was not rerun after these runs) |

## Findings

* **CPU is three orders of magnitude slower than the accelerators.** The M4 Pro's best
  (2.56 s) is about 50x the TPU v6e-1 (JAX, 47-61 ms) and 60x the A100 40GB (JAX, 39-47 ms);
  the 2-vCPU Colab runtime is another 13-32x slower.
* **Which framework wins on CPU depends on the CPU**: JAX on the M4 Pro (1.0-1.6x), PyTorch
  on the Colab Xeon (2.1-2.3x). Likely the CPU convolution libraries differ (oneDNN for
  PyTorch on x86, XLA's own CPU kernels for JAX); not investigated.
* The Colab runtime's 2 vCPUs make it a weak baseline; the M4 Pro is the CPU number to compare.
