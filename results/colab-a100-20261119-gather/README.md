# Experiment 1c: batched patch extraction, A100 40GB on Colab (2026-11-19)

Notebook section 9 at `main` a4ffc40 (NVIDIA A100-SXM4-40GB, Colab; jax 0.11.1). JAX only,
compiled, static shapes. Five ways to cut the 10,000 patches of 32³ out of the volume
(`mri-bench bench --gather`), at widths 1/2/4/8, batch sizes 250-10,000, fp32 (default
precision, i.e. TF32) and bf16, plus true fp32 (`highest`) at widths 1 and 8.
2 warm-up calls, 10 timed rounds; 30 runs, 200 configurations (190 ok, 10 out of memory).

| Method | How the patches are cut |
|---|---|
| `slice` | `vmap(lax.dynamic_slice)` (the original; a serial 10,000-step loop on the TPU) |
| `index` | advanced indexing |
| `rows` | one `lax.gather` of (1,1,32) slices |
| `planes` | one `lax.gather` of (1,32,32) slices |
| `block` | one `lax.gather` of (32,32,32) slices |

## Result: on the A100 the method makes no difference

Median ms per 10,000 patches, best batch size for each row.

| Width | Precision | slice | index | rows | planes | block | Spread |
|---|---|---|---|---|---|---|---|
| 1x | default fp32 | 39.7 | 39.8 | 38.8 | 38.8 | 38.8 | 2.6% |
| 1x | bf16 | 24.2 | 24.2 | 23.9 | 23.9 | 23.9 | 1.3% |
| 1x | true fp32 | 57.0 | 56.8 | 55.9 | 56.0 | 55.8 | 2.2% |
| 2x | default fp32 | 63.5 | 63.6 | 62.6 | 62.7 | 62.6 | 1.6% |
| 2x | bf16 | 46.0 | 46.1 | 45.8 | 45.8 | 45.8 | 0.7% |
| 4x | default fp32 | 120.9 | 121.1 | 119.8 | 119.9 | 120.0 | 1.1% |
| 4x | bf16 | 84.2 | 84.2 | 84.3 | 84.3 | 84.3 | 0.1% |
| 8x | default fp32 | 275.9 | 276.1 | 275.9 | 276.0 | 275.9 | 0.1% |
| 8x | bf16 | 176.0 | 176.1 | 176.1 | 175.9 | 176.2 | 0.2% |
| 8x | true fp32 | 1960.4 | 1959.8 | 1960.7 | 1960.3 | 1959.6 | 0.1% |

* Every method is within 4% of every other at every width, precision and batch size (the largest gap, 3.9%, is `block` at width 1, batch 250, bf16). In the
  table above, the best method is at most 1 ms faster than `slice`.
* So on the A100, patch extraction was not a bottleneck: the GPU backend handles
  `vmap(dynamic_slice)` as well as an explicit gather (the A100 was not profiled, so how it
  compiles it is not shown here). The serial loop is a TPU-specific finding.
* `slice` times match the width sweep (`results/colab-a100-20261119-width/`) to within 1%
  (largest gap: width 8 default fp32, 273.2 then, 275.9 now), so the A100 baseline is stable across the two Colab sessions.
* Width 8 at batch 10,000 in fp32 ran out of the 40 GB again (JAX asked for 43.3 GiB) with every
  method; bf16 fits.
* Outputs (width 1, checked): compared with `slice`, 29 of 32 output files are bit-identical. The other
  three differ by at most 3.2e-4 (fp32) and 7.8e-3 (bf16, one rounding step) on values up to
  1.59, consistent with a different kernel choice rather than different patches. The `.npy`
  arrays are on Google Drive, not in git.

## What this means for the comparison

The A100 numbers in the deck stay as they are. Whether the TPU's width-1 gap closes depends
only on the TPU rerun (`scripts/cloud/tpu_gather_sweep.sh`), which still needs a TPU VM.
