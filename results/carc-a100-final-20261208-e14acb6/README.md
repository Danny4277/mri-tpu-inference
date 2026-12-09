# Final A100-PCIe job (2026-12-08): evidence

The last GPU job of the study ran on one NVIDIA A100-PCIE-40GB on USC's high-performance computing
cluster. It ran 70 steps in 1 h 10 min (68 completed, 2 skipped), from repository commit `e14acb6`.
This folder holds the small, reproducible evidence. The raw archives stay off the repository (see
**Not committed**).

Analyses built on this folder:
- `results/throughput-analysis-20261208/`
- `results/cost-analysis-20261208/`

Earlier result folders are unchanged.

## How this folder was made

    python scripts/carc/ingest_final_20261208.py \
        --extracted <archives extracted in order> \
        --archive-sums <SHA256SUMS of the 69 archives> \
        --fp64-refs <directory with reference_w{1,2,4,8}_fp64.npy>

The script:
- checks all 183 result files against the job's own `results/FINAL/SHA256SUMS` and stops on any
  mismatch;
- checks the float64 references against the hashes the December 7 TPU run recorded;
- compares every label map and output array with its reference;
- writes only small, sanitized files. Cluster paths, host names, user and account names are
  removed.

| Check | Result |
|---|---|
| Transferred archives | 69 of 69 match their SHA256SUMS (`hashes/archive_sha256sums.txt`); 979,783,680 bytes |
| Result files | 183 of 183 match `results/FINAL/SHA256SUMS` (`hashes/final_result_sha256sums.txt`; host name in two trace file names replaced by `<host>`) |
| Unexpected files | none (the 70 step logs and the FINAL folder are not in that list by design) |
| Repeated `state.json` / `step_log.tsv` | one snapshot per archive; the FINAL one is authoritative and is `step_log.tsv` here |

## Environment (`environment.json`, `pip-freeze.txt`, `verification.csv`)

| Item | Value |
|---|---|
| GPU | NVIDIA A100-PCIE-40GB, 40,960 MiB; driver 580.159.04 (CUDA 13.0) |
| Reservation | 1 GPU, 4 CPUs, 64 GB host memory |
| Commit | `e14acb622b50b20ebb5f3623286e0742099b6286` |
| Software | Python 3.12.16; torch 2.13.0+cu130, JAX/jaxlib 0.12.1 (`jax-cuda12-plugin`), flax 0.12.12, MONAI 1.6.1, numpy 2.5.5 |
| Compile caches | fresh TorchInductor cache directory per step; FX-graph and autograd caches off. Triton's kernel cache was not isolated. |

JAX 0.12.1 matches the December 7 TPU CNN run. torch 2.13.0 and MONAI 1.6.1 match the TPU
whole-brain runs. The compiler backends differ (CUDA/cuDNN/Triton against libtpu).

Final Slurm accounting is in `slurm_accounting.md`:
- COMPLETED, exit 0:0, elapsed 01:09:47;
- batch MaxRSS 43.06 GiB of the 64 GB reserved.

The job's own end-of-job snapshot was taken while it was still running, and is kept apart from that
record.

## Inputs verified (`verification.csv`, `weights_export_compare.csv`)

- **Scans:** the pilot (`ds114_sub009_highres.nii`) and sub-01 … sub-05 T1w all match their pinned
  SHA-256.
- **UNesT:** bundle version 0.2.7; `model.pt` SHA-256 `79a52ccd…c422` matches.
- **CNN weights:** `brain_cnn_seed0.npz` (width 1) and `width{2,4,8}.npz` match the shared files
  used by the December 7 TPU run.
  - Every CNN run records the file it loaded (`cnn/*/run.json`, `config.weights`).
  - The width-1 anchor used the command-line default, `weights/brain_cnn_seed0.npz`. That
    resolved path is recorded, and its hash was checked in the same job.
- **Re-exported weights:** exporting the weights again on the A100 (JAX on GPU) and on the
  cluster CPU did not reproduce the shared files byte for byte.
  - Largest difference: 3.3e-7 (GPU) and 8.9e-8 (CPU).
  - No benchmark used these exports.

## What ran (`success_matrix.csv`, `step_log.tsv`)

| Stage | Configurations | Succeeded | Failed or skipped |
|---|---|---|---|
| Whole-brain UNesT, 6 scans × 3 precisions, 1 window/batch, buffered stitching | 18 | 18 | 0 |
| Whole-brain UNesT, pilot, 2/4/8 windows/batch × 3 precisions | 9 | 9 | 0 |
| JAX CNN widths 2 and 4 × 3 precisions × batch 250/1,000/2,000/10,000 | 24 | 24 | 0 |
| JAX CNN width-1 default anchor (4 batch sizes) | 4 | 4 | 0 |
| JAX CNN width-8 "highest" anchor, batch 2,000 only | 1 | 1 | 0 |
| Compiled PyTorch CNN width 8 × 3 precisions × 4 batch sizes | 12 | 9 | 3: batch 10,000, CUDA out of memory |
| Network-only UNesT and SwinUNETR-48 × 2 precisions × batch 2/4/8 | 12 | 12 | 0 |
| Profiling (torch.profiler 6, Nsight Systems 3, JAX profiler 2) | 11 | 11 | 0 |
| Nsight Compute | 2 | 0 | 2 skipped: GPU performance counters not permitted |

Every step's process exited 0. The three batch-10,000 failures are recorded inside their steps.

## Precision settings on the A100

From each run's recorded flags:

| Label | Matmuls | Convolutions |
|---|---|---|
| default | FP32 | TF32 (cuDNN default) |
| "high" | TF32 | TF32 |
| "highest" | FP32 | FP32 |

The same labels mean 1, 3 and 6 bf16 passes on the TPU.

## Whole-brain UNesT (`wholebrain/`, `wholebrain_agreement.csv`)

- **Setup:** compiled UNesT, fp32, overlap 0.7, 196 windows per scan; one warm-up volume (compile
  included), then 3 timed volumes; the median is used.
- **Agreement:** each label map is compared with the same CPU fp32 label maps the TPU results used
  (`wholebrain_references.json`), and with the TPU's label map for the same scan and precision.
- **Memory:** recorded during the timed runs (`record_memory: true`).

Results and comparisons are in `results/throughput-analysis-20261208/` and
`results/cost-analysis-20261208/`.

## Patch CNN (`cnn/`, `cnn_numerics.csv`, `cnn_default_vs_high_identity.csv`)

- **Inputs:** 10,000 patches of 32³ from the pilot, seed 42; 2 warm-up calls, 10 timed rounds.
- **References:** every output is compared with the float64 CPU reference built from the same
  shared weights.
- **Metrics:** max abs error, relative L2, and patches whose largest difference exceeds 1e-3.
- **Coverage:** JAX at widths 2 and 4 (all precisions and batch sizes), width 1 at default only,
  width 8 at "highest" batch 2,000 only, and compiled PyTorch at width 8. **This is not a complete
  four-width factorial on the A100.**
- **Default vs "high":** in the 8 width-2/4 batch configurations, A100 JAX default and "high"
  outputs are byte-identical in 6; the other 2 differ by at most 3.5e-4.

## Network only (`network/`, `network_scaling.csv`)

- **Setup:** one call of 2, 4 or 8 windows at the pilot's window positions; 20 timed rounds.
- **Agreement:** compared with a CPU fp32 run of the same windows.
- **Memory:** allocated and reserved GPU memory at the first call and in the timed rounds, plus
  host RSS.
- **Largest tested size:** 8 windows per batch, not a capacity limit.

## Profiling (`profiling/`, `profiling_summary.csv`, `profiling_inventory.csv`)

**Committed:** the operator tables (`*.kernels.txt`), the run records, and the summary below. The
traces themselves are not committed.

Summary columns:
- `cudnn_convolution_pct_of_self_cuda_total`: self CUDA time of `aten::cudnn_convolution` ÷ the
  profiler's "Self CUDA time total", for that profiled run.
- `add_plus_mul_pct_of_self_cuda_total`: the same for `aten::add_` + `aten::mul`, the
  accumulation ops outside the compiled network. Attributing them to stitching is an inference.
- `dtoh_pageable_ms`: the device-to-host copy events in the trace.

| Profiled run | Timed wall (s) | Self CUDA total (ms) | Convolution | add_ + mul | Device-to-host copy |
|---|---|---|---|---|---|
| Whole-brain, 1 window/batch, "highest" | 15.67 | 15,692 | 86.3% | 2.4% | 1.84 ms (1 copy) |
| Whole-brain, 4 windows/batch, default | 3.52 | 3,509 | 45.7% | 10.9% | 3.40 ms (1 copy) |
| Network only, UNesT, 2 windows, "highest" / default | — | 382.6 / 84.7 | 88.6% / 49.8% | — | — |
| Network only, SwinUNETR-48, 2 windows, "highest" / default | — | 765.6 / 164.3 | 87.0% / 36.7% | — | — |

- **What dominates:** convolution dominates GPU time at "highest", where the kernel names show
  FP32 implicit-GEMM kernels; at default it uses TF32 kernels. This describes where GPU time goes,
  not whether the hardware is compute-bound: no hardware counters were collected.
- **Host dispatch:** CPU-side "Command Buffer Full" waits show the host running ahead of the GPU.
- **Nsight Systems:** three reports are preserved but not analyzed (listed with sizes and hashes in
  `profiling_inventory.csv`; kept off the repository).
- **Nsight Compute:** did not run (no counter permission). No bandwidth, Tensor Core or occupancy
  figures exist for these runs.
- **JAX CNN profiles (width 1 and 8, default, batch 2,000):** trace kernel time is close to the
  timed sweep (39.3 against 41.2 ms; 307.7 against 310.0 ms). This assumes the capture covers one
  sweep, which was not verified.
- **Comparison with the TPU XProf profile:** not matched. That profile used a synthetic input,
  MONAI's original stitching, default precision and 1 window/batch. These A100 profiles use the real
  pilot scan and buffered stitching, at either 1/batch "highest" or 4/batch default.

## Not committed (kept locally, checksum-verified)

These stay off the repository:
- the 69 archives and their SHA256SUMS;
- the extracted results, including label maps (`label.npy`), CNN output arrays, torch.profiler
  traces (up to 167 MB), Nsight Systems reports (63–85 MB) and JAX XProf files;
- raw environment files containing cluster paths and names.

Their hashes are in `hashes/` and `profiling_inventory.csv`. The CPU fp32 label maps and float64
references are git-ignored arrays, also kept locally.

## Limitations

- One A100 session for these configurations; the TPU results come from earlier sessions.
- CNN: width 1 and width 8 are anchors only. The width-8 JAX anchor tested one batch size, so it
  does not establish the A100's best batch at width 8.
- Batch scaling of the whole-brain pipeline is pilot-only, and the TPU has no counterpart above
  1 window/batch.
- Memory recording was on during the whole-brain timed runs. Profiled and unprofiled times agree
  within about 1%.
- Triton's kernel cache was not isolated between steps. The first step's first call (49.6 s)
  is longer than later ones at the same precision (42.5–42.6 s).
- Agreement is with a CPU fp32 output, not clinical accuracy. Scans were not registered to MNI305.
