# Cloud TPU v6e-1, 2026-11-18, commit 8194d4e (final Experiment 1 TPU sweep)

`scripts/cloud/tpu_sweep.sh` on a fresh v6e-1 VM (us-east5-b, runtime `v2-alpha-tpuv6e`).
Python 3.12.16, torch 2.13.0, torch_tpu 0.3.0, jax/jaxlib 0.12.0.1, **libtpu 0.0.53.1**
(0.0.53 in earlier runs), flax 0.12.12. 10,000 patches, repeats 10, warm-up 2. PyTorch compile
uses static shapes (`dynamic=False`, the default since 5e107a7). The sweep took 7 minutes.

## Median ms per 10,000 patches (output on host)

| | fp32 | bf16 | Max error vs float64 (fp32) |
|---|---|---|---|
| JAX | 46.8-60.4 | 46.0-58.0 | 7.7e-3 |
| JAX, `highest` | 71.0-91.7 | 46.0-58.2 | 4.7e-7 |
| PyTorch compile (static) | 62.7-80.1 | 63.8-79.9 | 7.7e-3 |
| **PyTorch compile, `highest`, run alone** (`precision-test/`) | **83.4-93.2** | | **3.5-4.4e-7** |
| PyTorch DeferAndFuse | 71.4-88.1 | 72.5-81.5 | 7.7e-3 |
| PyTorch eager | 111.6-135.8 | 90.9-117.1 | 7.7e-3 |

Every row except PyTorch `highest` reproduces the 78ea3d2 run (2026-11-16, another VM,
libtpu 0.0.53) within about 1 ms.

## `highest` was silently ignored after a default-precision run

In the sweep, `torch-tpu-compile-20261118T012609Z` (PyTorch compile at `highest`) ran
right after the default-precision compile run, in a new process with identical static shapes.
It returned the **default-precision** result: max error 7.7e-3 and the same timings
(63.0-80.3 ms). It is kept here as evidence and must not be used as a `highest` number.

Run first and alone in a fresh job after the VM rebooted (`precision-test/`), the same command
gave true fp32: 3.5-4.4e-7, and slower (83-93 ms). The most likely explanation is that
TorchTPU reused a compiled program from the earlier default-precision process, consistent
with the open torch_tpu issue #6393 (compiled programs reused across precision settings).
`tpu_sweep.sh` now runs the `highest` compile before the default one. The precision-test's
numerics were computed on the host (M4 Pro) against the same seeded float64 reference.

## Findings

* **Matched full precision, JAX vs PyTorch on TPU:** 71-92 ms vs 83-93 ms; full fp32 costs
  JAX 25-50% and PyTorch compile 15-35% over default precision.
* Static compile remains the fastest PyTorch mode; JAX is 1.3x faster at default precision.
* The VM rebooted once during the session (cause unknown; logs in `/tmp` were lost). Only the
  precision test and two Experiment 2 runs were affected and were rerun.

Raw `.npy` outputs are not committed (`.gitignore`).
