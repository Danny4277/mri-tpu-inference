# Experiment 2: the stitching fix with bf16 and on five more scans, TPU v6e-1 (2026-11-25)

`scripts/cloud/tpu_stitch_scans.sh` at 899564e on a v6e-1 in us-east5-b (torch 2.13.0, torch_tpu
0.3.0, monai 1.6.1). Compiled UNesT (whole network, 1 window per batch, 196 windows of 96^3,
overlap 0.7) via `scripts/stitch_test.py`; each run is its own process with 1 warm-up and 3 timed
volumes, median shown. "Fix" is MONAI `sliding_window_inference(..., buffer_steps=1,
buffer_dim=-1)`; "default" is the plain call. Scans: the pilot and OpenNeuro ds000114 sub-01..05
(ses-test), checked against `scripts/cloud/ds000114_scans.sha256` on the VM. Pilot fp32 times are
from `results/exp2-stitch-20261125-8f459e9/` (same software, same day).

## Seconds per volume

| Scan | Default fp32 | Fix fp32 | Fix bf16 |
|---|---|---|---|
| pilot | 9.94 | 8.11 | 7.04 (default bf16: 8.91) |
| sub-01 | 9.99 | 8.13 | 6.97 |
| sub-02 | 9.96 | 8.09 | 6.97 |
| sub-03 | 9.97 | 8.13 | 7.04 |
| sub-04 | 9.96 | 8.12 | 7.01 |
| sub-05 | 9.97 | 8.12 | 7.02 |

* **The fix holds on every scan:** 18.4-18.8% faster in fp32 (1.83-1.88 s per volume). The three
  timed volumes of each run are within 0.015 s of each other.
* **The fix and bf16 stack:** fix + bf16 is 6.97-7.04 s, 29-30% faster than default fp32. On the
  pilot the fix saves 1.87 s in bf16 and 1.83 s in fp32: the stitching saving does not depend on
  the network's precision, as expected (the accumulator is fp32 either way).

## Agreement (`agreement.csv`)

| Run | Voxels differing from CPU fp32 (6 scans) | Min Dice (worst scan) | Voxels differing from TPU default, same dtype |
|---|---|---|---|
| Fix fp32 | 0.18-0.28% | 0.973 | **0 on every scan** |
| Fix bf16 | 0.39-0.58% | 0.947 | **0 on the pilot** (only scan with a default-bf16 run) |

* **The fix never changes the answer.** In fp32 its label map is identical to the default's on all
  six scans; in bf16 it is identical on the pilot. The agreement with the CPU is set by the
  network's precision alone, the same as in `results/exp2-scans-20261123-1f991e0/`.
* CPU references: each scan's `cpu_reference/` from `results/exp2-scans-20261123-1f991e0/`
  (1 window per batch); the pilot's original reference (4 windows per batch) from
  `results/exp2-unest-20261117/`. The two differ by 5 voxels (the noise floor).
* Not run here: default bf16 on sub-01..05 (8.91-8.97 s in `exp2-scans-20261123-1f991e0`, same
  software).

The label maps (`*/label.npy`) are git-ignored.
