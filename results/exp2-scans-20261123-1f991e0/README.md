# Experiment 2: five more scans, TPU v6e-1 (2026-11-23)

`scripts/cloud/tpu_seg_scans.sh` at 1f991e0 on a v6e-1 in us-east5-b (torch 2.13.0, torch_tpu
0.3.0, libtpu 0.0.53.1, monai 1.6.1). Five T1 scans from OpenNeuro ds000114 (sub-01 to sub-05,
ses-test; 196 windows of 96³ each, overlap 0.7), checked against `scripts/cloud/ds000114_scans.sha256`
on the VM. Each run has 1 warm-up and 3 timed rounds; the median is shown. The pilot scan's
numbers are from `results/exp2-unest-20261123-compile-5ecfed0/`.

This repeats the pilot's TPU settings on more inputs on the same single chip. It checks that the
results are not specific to one scan. It is not a scaling study.

## Speed is the same on every scan (seconds per volume)

| TPU v6e-1 mode | Pilot | sub-01 | sub-02 | sub-03 | sub-04 | sub-05 |
|---|---|---|---|---|---|---|
| Compiled, whole network, 1 window/batch, fp32 | 9.95 | 10.00 | 9.94 | 9.98 | 9.96 | 9.98 |
| Compiled, same, bf16 | 8.92 | 8.97 | 8.91 | 8.94 | 8.91 | 8.94 |
| Eager, default | 14.45 | 14.41 | 14.39 | 14.42 | 14.37 | 14.38 |
| Eager, "high" | 17.15 | 17.17 | 17.02 | 17.40 | 17.07 | 17.40 |
| Eager, "highest" | 21.10 | 21.12 | 21.03 | 21.32 | 21.21 | 21.28 |

Every scan has the same window count, so the work per volume is fixed. All times are within 0.3 s
of the pilot. "high" costs 1.18-1.21x eager default and "highest" 1.46-1.48x.

## Agreement with each scan's own CPU fp32 reference

Each scan was segmented on the Mac's CPU in fp32 (`cpu_reference/`, 1 window per batch, 292-343 s
per scan). `seg_agreement.csv` has every row.

| Run | Voxels differing (range over 5 scans) | Min Dice (worst scan) |
|---|---|---|
| Eager "highest" | 4-15 voxels (0.00004-0.00015%) | 0.99984 |
| **Eager "high"** | **132-234 voxels (0.0013-0.0023%)** | **0.9991** |
| Eager default | 0.18-0.27% | 0.971 |
| Compiled whole network, default fp32 | 0.18-0.28% | 0.973 |
| Compiled whole network, bf16 | 0.39-0.58% | 0.947 |

* **The pilot's precision result holds on every scan.** "high" changes 117-139x fewer voxels than
  default precision, for about 1.2x the eager time. "highest" is at the noise floor.
* The ranking (highest < high < default ≈ compiled < bf16) is the same on all five scans.
* Compiled fp32 matches eager default to within 0.004 percentage points: only default precision
  was compiled here, so the precision reuse seen on 2026-11-23 does not apply.

## Batch-size noise floor

The CPU references here use 1 window per batch to fit in the Mac's 24 GB; the pilot's original
reference used 4. Re-running the pilot at 1 window per batch changed 5 voxels (0.00005%, min
Dice 0.99985; `batch_size_noise_floor.csv`). Differences above about 5 voxels are therefore real
precision effects, not batch-size effects. "highest" (4-15 voxels) is at that floor.

The label maps (`outputs/*.npy`) are git-ignored; they are kept locally.
