# Cloud TPU v6e-1, 2026-11-16, commit 78ea3d2

`scripts/cloud/tpu_sweep.sh` on the same v6e-1 VM as the 95e74d8 run (us-east5-b,
runtime `v2-alpha-tpuv6e`). Python 3.12.16, torch 2.13.0, torch_tpu 0.3.0,
jax/jaxlib 0.12.0.1, libtpu 0.0.53, flax 0.12.12. 10,000 patches, repeats 10, warm-up 2.
The sweep took 41 minutes, almost all of it in the two `dynamic` auto compile runs.

First run where compiled PyTorch is really compiled: each chunk of coordinates is its own
tensor, and Dynamo compiled exactly one graph per configuration (`unique_graphs: 12`, no
recompile-limit warnings). **Use this run for all PyTorch TPU numbers.**

At this commit `--compile-dynamic` defaulted to `auto`, so the `torch-tpu-compile-*`
folders here are shape-generic graphs and `torch-tpu-compile_dynamic-false-*` is static.
From the next commit on, `false` is the default.

## Median ms per 10,000 patches (output on host)

| | fp32 | bf16 |
|---|---|---|
| JAX | 46.8-60.5 | 46.0-58.1 |
| JAX, `highest` | 71.0-91.7 | 46.2-58.2 |
| **PyTorch compile, `dynamic=False`** | **62.8-80.7** | **63.8-80.6** |
| PyTorch DeferAndFuse | 71.0-88.5 | 72.0-81.2 |
| PyTorch eager | 120.7-142.5 | 98.5-123.8 |
| PyTorch compile, `dynamic` auto | 141.0-23,766.7 | 141.7-9,222.9 |
| PyTorch compile, `dynamic` auto, `highest` | 153.5-24,887.2 | 139.8-9,220.6 |

Per batch size, PyTorch compile `dynamic=False`, fp32 (ms): 62.8 (bs100), 65.9 (250),
68.6 (500), 76.7 (1,000), 78.4 (2,000), 80.7 (10,000).

## Findings

* **Static compile is the fastest PyTorch mode on TPU**: 1.6-2.3x faster than eager and
  ahead of DeferAndFuse at every batch size. JAX is still 1.2-1.4x faster.
* **Dynamic shapes are very slow on TorchTPU 0.3.0.** With `dynamic` auto, Dynamo turns
  the batch dimension symbolic after the second batch size. Those graphs took 9-25 s per
  pass at batch size 100 and still 140 ms at 10,000, 1.7 to 380 times slower than static.
* **`highest` matmul precision is honored at every batch size** once compiled code
  actually runs: max error 3.5e-7 (fp32). The earlier "ignored at small batch sizes"
  result came from the eager fallback, not from TorchTPU.
* Precision otherwise as before: default fp32 7.7e-3 everywhere (same as bf16 error),
  JAX `highest` 3.7-4.7e-7, JAX bf16 7.6-7.9e-3, PyTorch bf16 9.8e-3.
* JAX matches the 95e74d8 and 83e026b runs within 0.2 ms.

## Caveats

* First-call times are cold compiles: each `bench` is a new process, with no on-disk
  compile cache.
* Shapes are fixed within a configuration here. Static compile recompiles for each new
  batch size, so a server with variable batch sizes would need bucketing or padding.

Raw `.npy` outputs and the float64 reference are not committed (`.gitignore`).
