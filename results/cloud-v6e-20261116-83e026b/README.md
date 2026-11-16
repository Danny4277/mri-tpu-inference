# Cloud TPU v6e-1, 2026-11-16, commit 83e026b

`scripts/cloud/tpu_sweep.sh` on a fresh v6e-1 VM (us-east5-b, runtime `v2-alpha-tpuv6e`).
Python 3.12.16, torch 2.13.0, torch_tpu 0.3.0, jax/jaxlib 0.12.0.1, libtpu 0.0.53,
flax 0.12.12. 10,000 patches, repeats 10, warm-up 2. The sweep took 7 minutes.

This is the first run with PyTorch patch extraction inside the model (`PatchModel`,
float32 volume, each patch cast after extraction). It supersedes the PyTorch numbers in
`../cloud-v6e-20261116-ed9f795/`.

**Its compiled PyTorch numbers are superseded by `../cloud-v6e-20261116-78ea3d2/`**: here Dynamo recompiled for every chunk and fell back to eager (see `../cloud-v6e-20261116-95e74d8/`).

## Median ms per 10,000 patches (output on host)

| | fp32 | bf16 |
|---|---|---|
| JAX | 46.8-60.5 | 46.0-58.1 |
| JAX, `highest` | 71.0-91.7 | 46.0-58.1 |
| PyTorch eager | 115.8-138.3 | 93.9-119.7 |
| PyTorch DeferAndFuse | 75.6-97.6 | 72.4-95.9 |
| PyTorch compile | 117.9-134.6 | 95.8-121.8 |
| PyTorch compile, `highest` | 129.0-152.8 | 96.7-122.4 |

## Findings

* **The bf16 slowdown is gone.** PyTorch bf16 at batch size 1,000+ took 3.1-5.5 s at
  ed9f795 and now takes 73-101 ms in every mode.
* **JAX reproduced across VMs.** Every JAX median matches the ed9f795 run, on a different
  VM, within 0.05 ms; 95% CIs are about +/-0.02 ms.
* **Compiled PyTorch is no faster than eager in fp32**, and slower than at ed9f795 at
  batch size 250-1,000 (about 76 to 118 ms). Compile first calls also fell to 0.7-1.7 s
  except at batch 100 (16.9 s). Untested explanation: every pipeline shares
  `PatchModel.forward`, so Dynamo reuses one dynamic-shape graph across batch sizes.
  Next test: `torch.compile(..., dynamic=False)`.
* **Precision.** Default fp32 gives the same error as bf16 (max 7.68e-3 vs float64).
  JAX `highest`: 3.7-4.7e-7 at every batch size. PyTorch compile with
  `set_float32_matmul_precision("highest")`: 3.4e-7 at batch 250-10,000, but 7.3e-3 at
  batch 100 (at ed9f795 it was ignored at 100-1,000).
* PyTorch bf16 differs from float64 by up to 9.77e-3, JAX bf16 by up to 7.9e-3.

## Caveats

* First-call times are cold compiles: each `bench` is a new process, and no on-disk
  compile cache was used (torch_tpu logged an empty tier-3 cache directory).
* Within one PyTorch process, compiled code is reused across configurations, so PyTorch
  compile first-call times are not per-configuration compile costs.

Raw `.npy` outputs and the float64 reference are not committed (`.gitignore`).
