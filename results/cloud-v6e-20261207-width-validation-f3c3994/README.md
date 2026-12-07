# Task 4B, TPU side: patch-CNN width validation with the shared weights (2026-12-07)

This folder holds the TPU half of Task 4B.
- **Hardware and software:** Cloud TPU v6e-1, us-east5-b; torch 2.13.0, torch_tpu 0.3.0, jax/jaxlib 0.12.1, libtpu 0.0.54.
- **Weights:** the same shared weight files that the final CARC A100 job uses.
- **What was measured:** numerical agreement with float64 CPU references, plus timings.
- **Not measured:** clinical or segmentation accuracy.

| Item | Value |
|---|---|
| Recipe | `scripts/cloud/tpu_width_validation.sh` |
| Commit | `f3c3994` (`f3c3994377218627e82da6bf272820ed6ecdf4ca`) |
| Job | `job-20261207221947-4b32e0`, 22:19:47–22:35:53 UTC, submitted through the TPU agent suite's `compute` (`gce_tpu_vm`) |
| VM | `mri-bench-v6e`, v6e-1, runtime `v2-alpha-tpuv6e`, created and deleted by hand |
| Results archive | `width_validation_results.tar.gz`, 186,601,140 bytes; SHA-256 `2d20c3cb9366c13c4dfc0fac9893540335cf8c5d3a0039761ef2420ece118a09` |

## What ran

The job ran 24 processes, each with clean compile caches and a 10-minute limit:

| Steps | Processes | Batch configurations | Configurations that succeeded |
|---|---|---|---|
| Weight export on the TPU, widths 2/4/8 | 3 | — | — |
| JAX, widths **1, 2, 4, 8** × highest/high/default | 12 | 48 (4 batch sizes each) | **48** |
| Compiled PyTorch, widths **2, 4, 8** × highest/high/default | 9 | 36 | **27** |

- **Every process exited 0** (`runs/step_log.tsv`). Each benchmark process records its batch configurations separately, so exit 0 does not mean every batch size ran.
- **All nine compiled-PyTorch batch-10,000 configurations failed**, at every width and precision, at the first call: `BackendCompilerFailed: backend='tpu' raised:`. Only that first line is recorded in `summary.jsonl`.
  - The full console log stayed on the VM and was lost when the VM was deleted, so the cause is not known.
  - Earlier sessions compiled PyTorch at batch 10,000 successfully: 2026-11-19 (widths 1–8, default) and 2026-11-23 (widths 1 and 8, all three precisions), both with libtpu 0.0.53.1.
  - This session differs in its libtpu version (0.0.54) and in running each step with empty compile caches. Neither has been tested as the cause.
- **Coverage.** JAX covers widths 1, 2, 4 and 8. Compiled PyTorch covers widths 2, 4 and 8 only. Width-1 compiled PyTorch was not rerun; the 2026-11-18 and 2026-11-23 TPU runs already have it.
- **A correction to the first summary of this run.** It reported "15 of 15 JAX runs". The JAX bench processes numbered 12; the other 3 of those 15 were the weight-export steps.
- All configurations are fp32 (the `--dtypes fp32` setting) with 2 warm-up calls and 10 timed rounds, on 10,000 patches of 32³ from the pilot scan (seed 42).

## Weights

| File | SHA-256 (pinned in `scripts/carc/final_expected.json`) | Check on the VM |
|---|---|---|
| `brain_cnn_seed0.npz` (width 1) | `fc55bcb4…09fd9` | ok |
| `width2.npz` | `d1ec6510…efa81c` | ok |
| `width4.npz` | `8c9a6502…39498` | ok |
| `width8.npz` | `9b0f1756…c766` | ok |

- **These are the shared weights the pending final CARC job also uses.**
  - The uploaded `final-weights.tar.gz` is byte-identical to the CARC upload: SHA-256 `c59a89c9…8b13` (`inputs.json`).
  - The job checked every file against the pinned hashes before any benchmark and would have stopped on a mismatch (`runs/weights_check.txt`).
  - The CARC run has **not** yet confirmed these hashes on its side. That waits until its results are retrieved.
- **Weights exported on the TPU are not bit-identical to the shared CPU export** (`runs/weights_tpu/weights_compare.json`):

  | File | Largest difference |
  |---|---|
  | `width2.npz` | 2.7e-7 |
  | `width4.npz` | 3.6e-7 |
  | `width8.npz` | 3.6e-7 |

  The same `export-weights` command gives slightly different weights on the TPU backend than on the CPU.
- **Historical runs.** The 2026-11-19 TPU width sweep exported its weights on the TPU, so its width 2–8 weights probably differed from the shared files by about this much. Its weight files were not kept, so this cannot be checked. The same holds for run 2 on the A100: its weight file was not kept either. **No historical TPU or A100 measurement can be claimed to have used byte-identical weights.**

## Float64 references

- Built on the Mac CPU on 2026-12-06 from the shared weights: `python -m mri_tpu_bench reference --weights <file>`, float64 PyTorch, pilot scan, 10,000 patches, seed 42 (see `results/carc-a100-width-revalidation-20261206/`).
- Hashes:

  | Reference | SHA-256 |
  |---|---|
  | w1 | `c48ef721…a582` |
  | w2 | `049e83ef…fd0e` |
  | w4 | `a76d9062…c41b` |
  | w8 | `beeda6d6…070` |

- The full hashes are in `inputs.json`. The arrays are kept locally (gitignored).

## Input scan

- Every benchmark here used the pilot scan `ds114_sub009_highres.nii` (`"scan": null` in each `run.json`). Its pinned SHA-256 is `e09e091882d64bbfb220ee74d2c83c9260470aa24e869d48158de6f573fb9b06`, recorded in `inputs.json` and `scripts/carc/final_expected.json`.
- The loader checks that hash. `mri_tpu_bench.data.load_mri()` with no path calls `fetch_default_scan()`, which hashes the file on every load and raises `RuntimeError` on a mismatch. So a benchmark process that produced outputs read a scan with the pinned hash.
- The float64 references were built from the same default scan.

## Results

Metric definitions:
- **Max abs error:** largest `|output − reference|` over all 10,000 × 64 values.
- **Rel L2:** `‖output − reference‖₂ / ‖reference‖₂`.
- **Patches > 1e-3:** patches whose largest element difference exceeds 1e-3.

Per-configuration values are in `by_config.csv`; the ranges below span the batch sizes. At default precision, **8,681–8,831 of the 10,000 patches** exceed 1e-3 across all frameworks, widths and batch sizes; at high and highest, none do.

| Framework | Width | Precision | Max abs error | Rel L2 | Patches > 1e-3 (of 10,000) |
|---|---|---|---|---|---|
| JAX | 1 | default | 7.68e-3 | 2.60e-3 | 8,681 |
| JAX | 1 | high | 4.11e-5 to 4.12e-5 | 1.57e-5 | 0 |
| JAX | 1 | highest | 3.7e-7 to 4.7e-7 | 0.83e-7 to 1.23e-7 | 0 |
| JAX | 2 | default | 8.60e-3 | 4.27e-3 | 8,829–8,831 |
| JAX | 2 | high | 3.60e-5 to 3.69e-5 | 1.59e-5 | 0 |
| JAX | 2 | highest | 3.5e-7 to 4.5e-7 | 1.12e-7 to 1.63e-7 | 0 |
| JAX | 4 | default | 8.74e-3 | 3.37e-3 | 8,785–8,786 |
| JAX | 4 | high | 4.95e-5 to 4.96e-5 | 1.72e-5 | 0 |
| JAX | 4 | highest | 5.45e-7 to 5.49e-7 | 1.14e-7 to 1.22e-7 | 0 |
| JAX | 8 | default | 6.96e-3 to 6.98e-3 | 2.96e-3 | 8,759–8,760 |
| JAX | 8 | high | 3.39e-5 to 3.61e-5 | 1.53e-5 | 0 |
| JAX | 8 | highest | 4.4e-7 to 4.7e-7 | 1.20e-7 to 1.37e-7 | 0 |
| PyTorch compile | 2 | default | 8.63e-3 | 4.27e-3 | 8,829–8,831 |
| PyTorch compile | 2 | high | 3.68e-5 to 3.72e-5 | 1.59e-5 | 0 |
| PyTorch compile | 2 | highest | 3.8e-7 to 4.5e-7 | 1.11e-7 to 1.61e-7 | 0 |
| PyTorch compile | 4 | default | 8.70e-3 | 3.37e-3 | 8,786 |
| PyTorch compile | 4 | high | 4.86e-5 to 4.91e-5 | 1.72e-5 | 0 |
| PyTorch compile | 4 | highest | 5.5e-7 to 5.6e-7 | 1.15e-7 to 1.29e-7 | 0 |
| PyTorch compile | 8 | default | 7.01e-3 | 2.96e-3 | 8,766 |
| PyTorch compile | 8 | high | 3.74e-5 to 3.79e-5 | 1.53e-5 | 0 |
| PyTorch compile | 8 | highest | 4.7e-7 to 4.9e-7 | 1.18e-7 to 1.35e-7 | 0 |

PyTorch ranges cover batch sizes 250, 1,000 and 2,000; batch 10,000 failed (see above).

**Error reduction from default precision** (`precision_ratios.csv`). Each ratio divides the default-precision error by the high or highest error for the same framework, width and batch size. Each range spans all successful configurations.

| Ratio | Max abs error | Relative L2 |
|---|---|---|
| default / high | 176–239× | 165–268× |
| default / highest | 14,298–24,284× | 21,093–38,510× |

**Findings**
- **"highest" agrees with the float64 references to below 6e-7** (max abs) at every width, in both frameworks.
- **"high" agrees to about 5e-5 or better.** No patch exceeds 1e-3 at "high" or "highest".
- **No systematic error growth with width** was observed between 1× and 8× channels at any precision. At default precision, width 8 has the smallest **max abs** error (6.96e-3 to 7.01e-3); by relative L2, width 1 is smallest (2.60e-3). At highest, width 4 has the largest max abs error. No metric rises steadily with width.
- **JAX and compiled PyTorch agree closely** at matching width, precision and batch size:

  | Precision | Max abs error differs by | Relative L2 differs by |
  |---|---|---|
  | default | ≤ 0.7% | < 0.05% |
  | high | ≤ 10% | ≤ 0.1% |
  | highest | ≤ 9% | ≤ 13% |

  At "highest" the errors themselves are around 1e-7, so these percentages are differences of order 1e-8.
- **The default results reproduce the earlier TPU runs.** Width-1 JAX at default has max abs error 7.684661e-3, the same value as the 2026-11-16 TPU `numerics.csv` files.
- **The TPU differs from the A100 at "high".** On the TPU, "high" is about 200 times more accurate than default. On the A100 (run 2, `results/carc-a100-width-revalidation-20261206/`), the historical **JAX** outputs at "high" and default are byte-identical in 6 of 7 batch configurations (widths 1 and 8). The exception, width 1 at batch 250, differs by at most 3.5e-4 but has the same error against fp64. This is not generalized to compiled PyTorch: on the A100 its width-1 "high" and default outputs differ at every batch size. The CARC job's Stage 3 will add A100 widths 2 and 4 with the shared weights.

## Timings

- Median ms per 10,000 patches, for every configuration, is in `by_config.csv`. The raw per-round times are in each run's `summary.jsonl`.
- **JAX reproduces the 2026-11-19 width sweep closely:**

  | Configuration | 2026-11-19 | Now |
  |---|---|---|
  | Width 1, default, batch 250 | 46.4 ms | 46.0 ms |
  | Width 8, default, batch 250 | 90.6 ms | 90.4 ms |
  | Width 8, highest, batch 2,000 | 244.0 ms | 244.1 ms |

- **Compiled-PyTorch times vary widely between TPU sessions:**

  | Session | Width 8, default, batch 250 |
  |---|---|
  | 2026-11-19 | 134.9 ms |
  | 2026-11-23 | 280.1 ms |
  | Now | 216.9 ms |

  Compiled-PyTorch TPU timings from this run should not be compared with other sessions without investigating that spread.

## Software versions

- **Current session** (`runs/environment.txt` has the full `pip freeze`): torch 2.13.0, torch_tpu 0.3.0, jax 0.12.1, jaxlib 0.12.1, flax 0.12.12, numpy 2.5.5, **libtpu 0.0.54**.
- **Earlier TPU sessions**, as recorded in their `run.json` files and READMEs:
  - 2026-11-16 used **libtpu 0.0.53**.
  - 2026-11-17 to 2026-11-26 used **libtpu 0.0.53.1**, with the same torch, torch_tpu and JAX versions as now.
- This session's libtpu differs from all of them; its effect has not been isolated.

## Files

| Path | Contents |
|---|---|
| `inputs.json` | Job, commit, archive hash, uploaded-input hashes, shared-weight and reference hashes |
| `runs/` | The archive's `results/` without arrays: every `run.json` (configuration and environment) and `summary.jsonl` (per-round timings and per-configuration status), `step_log.tsv`, `environment.txt`, `weights_check.txt`, `weights_tpu/weights_compare.json`, `commit.txt` |
| `numerics/numerics_<framework>_w<width>.csv` | `mri_tpu_bench compare` output, one row per output array |
| `by_config.csv`, `precision_ratios.csv` | Tables built by `make_tables.py`, failed configurations included |
| `large_files_sha256.txt` | SHA-256 of the 75 output arrays and 3 TPU-exported weight files, which are not committed |

## Large files and how to reproduce

- **Where the large files are.** The output arrays (`*.npy`, 75) and the TPU-exported weights (`*.npz`, 3) are gitignored. They are inside the results archive, which is kept outside the repository: in the research workspace at `tpu_results/width-validation-20261207/`, and in the TPU agent suite's run directory for this job. To retrieve them, extract the archive. Check any copy against the archive SHA-256 above, and the extracted files against `large_files_sha256.txt`.
- **Reproducing the comparison.** Run from the repository root, with the environment that has `mri_tpu_bench` installed. Set `X` to the folder where the archive was extracted (it contains `results/`) and `REF` to the folder of float64 references.
  - It rewrites `numerics/` and the two tables in place.
  - `git status` then shows no changes when the results reproduce.
  - `make_tables.py` reads only `numerics/` and `runs/` next to itself, so it can be run from any directory.

```bash
D=results/cloud-v6e-20261207-width-validation-f3c3994
for fw in jax torch; do for w in 1 2 4 8; do [ -d "$X/results/$fw/w$w" ] || continue
  python -m mri_tpu_bench compare --reference "$REF/reference_w${w}_fp64.npy" \
    --results "$X/results/$fw/w$w" --out "$D/numerics/numerics_${fw}_w$w.csv"
done; done
python "$D/make_tables.py"
git status --short "$D"
```

## Limitations

- **Numerical agreement only.** These are comparisons with a CPU float64 reference on one scan's 10,000 patches; they say nothing about clinical or segmentation accuracy.
- **Missing PyTorch coverage.** Compiled PyTorch at batch 10,000 has no TPU result in this session (9 configurations).
- **Missing compiler log.** The job's full console log, which would hold the complete `BackendCompilerFailed` message, was on the VM and was lost when the VM was deleted; only the error's first line survives in `summary.jsonl`. No cause is inferred for the failures.
- **No A100 counterpart yet.** The A100 results for widths 2 and 4 with the shared weights come from the pending final CARC job, which has not been retrieved.
