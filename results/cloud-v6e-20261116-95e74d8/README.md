# Cloud TPU v6e-1, 2026-11-16, commit 95e74d8

`scripts/cloud/tpu_sweep.sh` on a fresh v6e-1 VM (us-east5-b, runtime `v2-alpha-tpuv6e`).
Python 3.12.16, torch 2.13.0, torch_tpu 0.3.0, jax/jaxlib 0.12.0.1, libtpu 0.0.53,
flax 0.12.12. 10,000 patches, repeats 10, warm-up 2. The sweep took 9 minutes.

**Superseded for compiled PyTorch by `../cloud-v6e-20261116-78ea3d2/`.** This run is kept
because it pins down why compiled PyTorch matched eager in every earlier run.

## What went wrong

At 95e74d8 the Dynamo recompile limit was raised from 8 to 64. All three compiled PyTorch
runs still hit it, with `unique_graphs: 64` in `run.json` and this warning:

```
torch._dynamo hit config.recompile_limit (64)
   last reason: 0/63: coords.storage_offset() == 18900
```

Every chunk was a slice of one coordinates tensor, at a different storage offset, and on
TorchTPU Dynamo guards on that offset. It recompiled for each chunk until it reached the
limit, then ran the remaining calls eagerly. CPU Dynamo does not add this guard. Fixed in
78ea3d2: each chunk is its own tensor.

So the "compile" rows below, including `compile_dynamic-false`, are mostly eager.

## Median ms per 10,000 patches (output on host)

| | fp32 | bf16 |
|---|---|---|
| JAX | 46.9-60.6 | 46.2-58.1 |
| JAX, `highest` | 71.0-91.7 | 46.0-58.1 |
| PyTorch eager | 114.2-136.6 | 92.1-118.0 |
| PyTorch DeferAndFuse | 75.4-98.8 | 73.0-97.3 |
| PyTorch "compile" (mostly eager) | 91.5-121.9 | 93.9-119.6 |
| PyTorch "compile", `dynamic=False` (mostly eager) | 90.4-121.1 | 92.6-118.4 |
| PyTorch "compile", `highest` (mostly eager) | 96.9-132.5 | 92.5-118.2 |

JAX matches the 83e026b run, on another VM, within 0.2 ms.

## Precision (max abs difference from float64)

Default fp32 7.7e-3 everywhere; JAX `highest` 3.7-4.7e-7; JAX bf16 7.6-7.9e-3; PyTorch
bf16 9.8e-3. PyTorch compile `highest` ranged from 3.4e-7 to 7.7e-3, because some batch
sizes ran compiled and others fell back to eager.

Raw `.npy` outputs and the float64 reference are not committed (`.gitignore`).
