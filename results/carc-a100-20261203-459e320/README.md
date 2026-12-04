# A100 on USC CARC, second job: matched UNesT and an Experiment 1 rerun (2026-12-03)

`scripts/carc/a100_job.sbatch` ran `scripts/cloud/gpu_a100_run.sh` at commit 459e320 again, as Slurm
job 15139880, on the rebuilt venv (conda Python 3.12 with headers, so `torch.compile` works). Same
**NVIDIA A100-PCIE-40GB** and driver (580.159.04), and the same versions as the TPU runs: jax/jaxlib
0.12.1, torch 2.13.0, flax 0.12.12, monai 1.6.1, numpy 2.5.5 (`versions.txt`). The first job's
results are in `results/carc-a100-20261130-459e320/`.

**What ran and what failed** (`step_log.tsv`):
* 49 of 52 steps exited 0. This covers Experiment 1 in JAX at widths 1 and 8, compiled PyTorch at
  width 1, the numerics, and every Experiment 2 and stitching step.
* 3 steps exited 137: compiled PyTorch at width 8, at each precision. The process was killed for
  using more host memory than the job's 24 GB, and Slurm then marked the whole job `OUT_OF_MEMORY`.
  So there is no compiled-PyTorch width-8 number on the A100. A rerun needs a larger `--mem`.

Paths to the cluster home directory are written as `~`. Raw `.npy` outputs are not committed:
`agreement.csv` holds their comparison with the CPU fp32 label maps.

## Experiment 2: UNesT, matched settings, six scans

Compiled (`torch.compile`), fp32, 196 windows of 96^3, overlap 0.7, 4 windows per batch, the same
six ds000114 scans as the TPU. Median of 3 timed volumes after 1 warm-up. Each precision ran in its
own process with its own compiled program. The TPU numbers are compiled TorchTPU with the stitching
fix, from `results/exp2-stitch-scans-20261125-899564e/` (default) and
`results/exp2-stitch-precision-20261126-459e320/` ("high", "highest").

What each precision means differs between the chips:
* **TPU:** default = 1 bf16 pass per matmul, "high" = 3 passes, "highest" = 6 passes.
* **A100 (PyTorch):** default = convolutions in TF32 (cuDNN's default), matmuls in fp32;
  "high" = convolutions and matmuls in TF32; "highest" = no TF32 anywhere (full fp32).

| Precision | A100 s/scan | TPU s/scan | Faster | A100 voxels differing from CPU fp32 | TPU voxels differing |
|---|---|---|---|---|---|
| default | **3.49** (3.48-3.50) | 8.1 | A100 2.3x | 0.015-0.023% | 0.18-0.28% |
| "high" | **3.09** | 12.2 | A100 3.9x | 0.019-0.029% | 0.0014-0.0023% |
| "highest" | **10.9** (10.8-11.0) | 17.0-18.3 | A100 1.6x | 3-8 voxels | 8-19 voxels |

* **The A100 is faster at every precision setting**, on every scan. The six scans agree within
  0.1 s on the A100.
* **At matched agreement it is still faster.** For at most 0.003% of voxels differing from CPU fp32,
  the A100 needs "highest" (10.9 s, 3-8 voxels) and the TPU "high" (12.2 s, 142-240 voxels). The
  A100 is 1.1x faster and agrees more closely.
* **At default precision the A100 agrees about 10x more closely** than the TPU (0.015-0.023% vs
  0.18-0.28% of voxels).
* **On the A100, "high" is faster than default** (3.09 vs 3.49 s), because it moves the matmuls to
  TF32 too. It changes slightly more voxels.
* **bf16 on the A100:** 2.23 s per scan at 4 windows per batch, with 0.35% of voxels differing.
* **Eager mode** (pilot scan, default): 4.38 s. Run 1 measured 4.28 s.
* **Windows per batch:** 1 window per batch is slower on the A100 (3.90 s default, 3.42 s "high",
  15.6 s "highest").
* **Compile time.** The first call took 22-41 s on the A100, against 80-530 s on the TPU.

### Stitching

`stitch/` reruns MONAI's stitching and the TPU's stitching fix (`monai_buf1`) on the A100. The fix
makes no difference there: 3.49 vs 3.49 s on the pilot, and within 0.03 s on the five other scans,
with similar agreement. On the TPU it mattered; on the A100 it does not.

## Experiment 1: rerun

The JAX results reproduce run 1 within 1-2%.

| Width | Precision | Run 1, ms | Run 2, ms |
|---|---|---|---|
| 1 | default / "high" / "highest" | 40.3 / 41.1 / 59.3 | 40.5 / 40.7 / 59.2 |
| 8 | default / "high" / "highest" | 309.5 / 309.6 / 1,829.0 | 312.4 / 313.6 / 1,856.0 |

Best batch size per row. At width 8, batch 10,000 ran out of GPU memory in both runs, as on Colab.

**Compiled PyTorch, width 1** (new in this run): 48.7 ms at default and "high", and 67.7 ms at
"highest". JAX is faster on the A100 too (40.5 and 59.2 ms). The TPU's best compiled PyTorch numbers
are in `results/cloud-v6e-20261118-8194d4e/` and `results/cloud-v6e-20261123-high-5ecfed0/`.

Max error at width 1, against the float64 reference (`exp1/numerics.csv`):
* JAX: 1.1e-3 at default and "high" (TF32), 7.5e-7 at "highest". These match run 1.
* PyTorch: 5.7e-4 at default (TF32 convolutions only), 1.1e-3 at "high", and 3.7-8.3e-7 at "highest".

## Files

* `exp1/w1/`, `exp1/w8/`: one folder per `bench` call (`summary.jsonl`, `run.json`).
  `exp1/numerics.csv`: errors against the float64 reference.
* `exp2/<scan>/seg-cuda-*/`: one folder per `seg` call.
* `stitch/<scan>/<variant>-<dtype>-sw<batch>-<precision>/timings.json`.
* `agreement.csv`: voxels differing from the CPU fp32 label map and the lowest per-structure Dice,
  for every A100 label map in this run. The CPU maps are the ones the TPU runs were compared with:
  `results/exp2-unest-20261117/` (pilot) and `results/exp2-scans-20261123-1f991e0/` (five scans).
* `step_log.tsv`, `versions.txt`, `gpu.txt`, `commit.txt`.
