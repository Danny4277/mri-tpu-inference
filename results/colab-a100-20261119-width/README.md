# Experiment 1b: model-width sweep, A100 40GB on Colab (2026-11-19)

Notebook section 8 at `main` e90a44e (NVIDIA A100-SXM4-40GB, Colab, Python 3.13; package versions
in each `run.json`: jax 0.11.1, torch 2.14.1+cu130; the TPU used jax 0.12.1, torch 2.13.0). Same sweep as `results/cloud-v6e-20261119-width-e90a44e/`: widths 1/2/4/8,
batch sizes 250-10,000, static shapes, 2 warm-up calls, 10 timed rounds.

## TPU v6e-1 vs A100, best batch size per platform (median ms per 10,000 patches)

| Width | Params | Default fp32: TPU / A100 | bf16: TPU / A100 | True fp32: TPU / A100 | PyTorch compile fp32: TPU / A100 |
|---|---|---|---|---|---|
| 1x | 74k | 46.4 / **39.6** (A100 1.17x) | 45.6 / **24.1** (A100 1.89x) | 60.7 / **56.7** (A100 1.07x) | 65.9 / **44.3** (A100 1.49x) |
| 2x | 286k | **52.8** / 63.5 (TPU 1.20x) | 51.3 / **46.0** (A100 1.12x) | **89.3** / 155.7 (TPU 1.74x) | 72.3 / **68.2** (A100 1.06x) |
| 4x | 1.1M | **61.7** / 120.4 (TPU 1.95x) | **59.4** / 84.0 (TPU 1.41x) | **135.4** / 527.5 (TPU 3.90x) | **88.6** / 137.0 (TPU 1.55x) |
| 8x | 4.5M | **90.6** / 273.2 (TPU 3.02x) | **82.6** / 174.6 (TPU 2.11x) | **244.0** / 1958.3 (TPU 8.03x) | **134.9** / 298.9 (TPU 2.22x) |

"Default fp32" is one bf16 pass on the TPU and TF32 on the A100; "true fp32" is `highest`
(six bf16 passes on the TPU; TF32 off, plain FP32 on the A100).

* The A100 wins only at width 1. From width 2 (default and true fp32) or width 4 (bf16) the
  TPU is faster, and its lead grows with width: 3x at default precision and 8x at true fp32 at 8x.
* A100 time grows roughly in proportion to the model's work; TPU time grows about 2x over 60x the
  parameters, because at small widths a fixed ~31-34 ms per 10,000 patches goes to patch
  extraction (XProf: `jax.vmap` over `lax.dynamic_slice` becomes a serial 10,000-step loop on the
  TPU). See the TPU README.
* The A100 is fastest at the largest batch that fits; at width 8 the 10,000-patch batch ran out
  of its 40 GB (JAX fp32 asked for 43.3 GiB; PyTorch fp32 and bf16 also failed). The TPU is
  fastest at batch 250 at every width.
* The A100 and TPU were not run with pinned identical software (Colab vs the TPU VM's venv), and
  no numerics comparison was run for widths above 1.
