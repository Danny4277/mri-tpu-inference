# A100 width-1 and width-8 outputs re-validated against fp64 CPU references (2026-12-06)

This folder covers Stage 2 of the final CARC plan: validating the historical A100 outputs
offline, with no GPU time.
- It re-checks run 2's saved A100 Experiment 1 outputs (CARC job 15139880, `results/carc-a100-20261203-459e320/`) against float64 CPU references built locally.
- It adds relative L2 error, which the earlier `numerics.csv` did not have.
- No earlier result file is changed.

## How it was made

**Weights**
- Width 1 is the committed `weights/brain_cnn_seed0.npz`.
- Widths 2, 4 and 8 were regenerated on the Mac CPU with `JAX_PLATFORMS=cpu python -m mri_tpu_bench export-weights --width N` (seed 0).
- Two exports gave identical files. The hashes are in `inputs.json` and `scripts/carc/final_expected.json`.
- These are the **shared weights** that the final CARC job and the separate TPU validation will both use.

**References**
- Built with `python -m mri_tpu_bench reference --weights <file>`: float64 PyTorch on the M4 Pro CPU, pilot scan, 10,000 patches, seed 42.
- Each width takes 1–2 minutes.

**Comparison**
- `python -m mri_tpu_bench compare --reference <ref> --results <run 2 exp1/wN> --out numerics_wN.csv`.
- The output arrays are run 2's, kept locally and not in git (`results/**/*.npy` is gitignored). Their SHA-256 hashes are in `inputs.json`.

**Run directories and their configuration** (from each run's `run.json`):

| Run directory | Framework | Width | Precision |
|---|---|---|---|
| `jax-cuda-compile-20261203T125926Z` | JAX | 1 | default |
| `jax-cuda-compile-20261203T130302Z` | JAX | 1 | high |
| `jax-cuda-compile-20261203T130615Z` | JAX | 1 | highest |
| `torch-cuda-compile-20261203T130000Z` | PyTorch | 1 | default |
| `torch-cuda-compile-20261203T130331Z` | PyTorch | 1 | high |
| `torch-cuda-compile-20261203T130640Z` | PyTorch | 1 | highest |
| `jax-cuda-compile-w8-20261203T130150Z` | JAX | 8 | default |
| `jax-cuda-compile-w8-20261203T130519Z` | JAX | 8 | high |
| `jax-cuda-compile-w8-20261203T130943Z` | JAX | 8 | highest |

## Metric definitions

All metrics are computed in float64 over the (10,000 × 64) outputs (`mri_tpu_bench.numerics.compare_outputs`).

| Metric | Definition |
|---|---|
| `max_abs_diff` | Largest `abs(candidate − reference)` over all elements |
| `rel_l2` | `‖candidate − reference‖₂ / ‖reference‖₂` over all elements (new) |
| `max_rel_diff` | Largest `abs(candidate − reference) / max(abs(reference), 1e-6)` |
| `pct_within_tol`, `num_outside_tol` | Elements failing `abs(candidate − reference) ≤ atol + rtol × abs(reference)`, with `rtol = 1e-4` and `atol = 1e-5` (`numpy.isclose`) |
| `patches_over_threshold` | Patches (rows) whose largest absolute element difference exceeds `patch_threshold = 1e-3` |

## Results

| Width | Framework | Precision | Max abs error | Relative L2 | Patches over 1e-3 |
|---|---|---|---|---|---|
| 1 | JAX | default / high | 1.12e-3 | 3.5e-4 | 16–17 |
| 1 | JAX | highest | 7.5e-7 | 1.6e-7 | 0 |
| 1 | PyTorch | default | 5.7e-4 | 2.3e-4 | 0 |
| 1 | PyTorch | high | 5.7e-4 to 1.13e-3 | 2.3e-4 to 3.5e-4 | 0–18 |
| 1 | PyTorch | highest | 3.7e-7 to 8.3e-7 | 1.2e-7 to 1.6e-7 | 0 |
| 8 | JAX | default / high | 9.3e-4 | 3.8e-4 | 0 |
| 8 | JAX | highest | 1.3e-6 to 2.5e-6 | 4.9e-7 to 6.1e-7 | 0 |

- Ranges cover batch sizes 250, 1,000, 2,000 and 10,000. At width 8, batch 10,000 ran out of GPU memory in run 2, so it has no output.
- **The width-1 figures reproduce run 2's committed `numerics.csv`.** The local fp64 reference and run 2's CARC-built reference differ by at most 1.1e-15 (relative L2 2.4e-16).
- **At width 8, A100 "highest" agrees with fp64 to about 2.5e-6.** "default" and "high" give identical outputs to each other (TF32 in both), as at width 1.

## About the weights

- **Run 2's width-8 weight file is not available.** It was exported on the GPU backend inside the job and was not kept.
- **The regenerated file is therefore not claimed to be bit-identical to it.** Mismatched weights would give errors of order 1. The 1e-6-level agreement at "highest" shows the regenerated weights match the ones run 2 used, at least to within float rounding.
- **The final CARC job settles bit-identity.** Its step `S0-weights-gpu` re-exports the weights on the A100 with run 2's exact command, and `S0-weights-compare-gpu` records the hashes and the largest difference.
- **Widths 2 and 4 have no historical A100 outputs.** The final job's Stage 3 produces them with the shared weights.

## Files

- `numerics_w1.csv`, `numerics_w8.csv`: one row per output array.
- `inputs.json`: hashes of the shared weights, the fp64 references, run 2's reference and every compared output array, with each run's configuration.
