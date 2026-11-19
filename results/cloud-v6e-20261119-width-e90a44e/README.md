# Experiment 1b: model-width sweep, Cloud TPU v6e-1 (2026-11-19)

`scripts/cloud/tpu_width_sweep.sh` at commit `e90a44e`, job `job-20261119022414-5b239e`, us-east5-b.
Same software as the 2026-11-18 run: torch 2.13.0, torch_tpu 0.3.0, jax/jaxlib 0.12.1, libtpu 0.0.53.1.
The patch CNN at 1x, 2x, 4x, 8x the conv channels (16/32/64 up to 128/256/512; 74k to 4.5M
parameters), 10,000 patches of 32^3, static shapes, 2 warm-up calls, 10 timed rounds.

Median ms per 10,000 patches (best batch size of 250 / 1,000 / 2,000 / 10,000 in brackets):

| Width | Params | JAX fp32 default | JAX bf16 | JAX fp32 `highest` | PyTorch compile fp32 | PyTorch compile bf16 |
|---|---|---|---|---|---|---|
| 1x | 74k | 46.4 (250) | 45.6 (250) | 60.7 (250) | 65.9 (250) | 66.2 (250) |
| 2x | 286k | 52.8 (250) | 51.3 (250) | 89.3 (250) | 72.3 (250) | 72.7 (250) |
| 4x | 1.1M | 61.7 (250) | 59.4 (250) | 135.4 (250) | 88.6 (250) | 87.5 (250) |
| 8x | 4.5M | 90.6 (250) | 82.6 (250) | 244.0 (2,000) | 134.9 (250) | 118.5 (250) |

* About 60x the parameters and FLOPs cost about 2x the time at default precision: at width 1
  the TPU is far from compute-bound. bf16 starts to help only at width 8 (9-17%).
* True fp32 (`highest`, six bf16 passes) scales much more steeply: 2.7x the default at width 8.
* The TPU is again fastest at batch size 250 at every width.
* XProf traces of JAX at widths 1 and 8 (batch 250 and 10,000, fp32 and bf16) are kept with the
  job artifacts, not in git (about 7 MB each).
* Width 1 reproduces the 2026-11-18 run within 1 ms at batch 250 (46.4 vs 46.8 ms); at batch
  10,000 JAX fp32 was faster this time (50.6 vs 60.4 ms), not investigated.
* No numerics comparison was run for the wider models.
