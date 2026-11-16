# Cloud TPU v6e-1, 2026-11-16, commit ed9f795

`scripts/cloud/tpu_sweep.sh` on one v6e chip (us-east5-b, runtime `v2-alpha-tpuv6e`).
Python 3.12.16, torch 2.13.0, torch_tpu 0.3.0, jax/jaxlib 0.12.0.1, libtpu 0.0.53,
flax 0.12.12. 10,000 patches, repeats 10, warm-up 2.

**Superseded for PyTorch** (see `../cloud-v6e-20261116-83e026b/`). At this commit PyTorch extracted patches with one
advanced-indexing gather *outside* the model, from a volume stored in the compute
dtype. On torch_tpu 0.3.0 a bf16 gather of 1,000+ patches took about 0.55 ms per
patch, so every PyTorch bf16 run at batch size 1,000 and above (3.1-5.5 s) measures
that gather, not the model. Extraction now happens inside the compiled model
(`PatchModel`), so the PyTorch TPU runs need repeating. The JAX runs are unaffected.

Findings that stand:

* TPU default fp32 matmul precision gives the same output error as bf16 (max 7.68e-3
  against float64). JAX with `jax_default_matmul_precision=highest` reaches 4.7e-7 at
  every batch size, at a 25-60% time cost.
* `torch.set_float32_matmul_precision("highest")` was honoured in eager mode, but under
  `torch.compile(backend="tpu")` only at batch sizes 2,000 and 10,000; at 100-1,000 the
  error stayed at 7.68e-3. Confirmed by `scripts/cloud/diagnose_layers.py`.

Raw `.npy` outputs and the float64 reference are not committed (`.gitignore`).
