# Experiment 2: compiled UNesT at "high" and "highest" precision with the stitching fix, TPU v6e-1 (2026-11-26)

`scripts/cloud/tpu_stitch_precision.sh` at 459e320 ran on a v6e-1 in us-east5-b, with torch 2.13.0, torch_tpu 0.3.0, monai 1.6.1 and libtpu 0.0.53.1.

The setup is the same as `results/exp2-stitch-scans-20261125-899564e/`:
* compiled UNesT (the whole network), 1 window per batch, 196 windows of 96^3, overlap 0.7;
* the stitching fix (MONAI `buffer_steps=1, buffer_dim=-1`), fp32 weights and activations;
* each run is its own process, with 1 warm-up volume (this includes compilation) and 3 timed volumes; the median is shown.

The only change from that folder is `torch.set_float32_matmul_precision`. On TPU the default ("medium") is 1 bf16 pass, "high" is 3 passes and "highest" is 6 passes.

This run fills the gap left by `results/exp2-unest-20261123-compile-5ecfed0/` and the earlier cloud sessions. There, compiling at a second precision in the same VM session silently reused the program from the first.

**What "clean" means here.** Every run had:
* its own empty `TORCHINDUCTOR_CACHE_DIR`;
* `TORCHINDUCTOR_FX_GRAPH_CACHE=0` and `TORCHINDUCTOR_AUTOGRAD_CACHE=0`;
* `TORCH_TPU_TIER2_COMPILATION_CACHE=disabled`, with `/dev/shm/torch_tpu_cache` removed.

**Run order.** For each scan the order was highest, then high. On the pilot, default followed as a control. If a later run had reused an earlier program, it would show up as the later run reproducing the earlier run's labels. None did.

## Seconds per volume

| Scan | Default (1 pass) | "high" (3 passes) | "highest" (6 passes) |
|---|---|---|---|
| pilot | 8.12 | 12.34 | 18.13 |
| sub-01 | 8.13* | 12.21 | 18.32 |
| sub-02 | 8.09* | 12.21 | 16.95 |
| sub-03 | 8.13* | 12.25 | 18.27 |
| sub-04 | 8.12* | 12.31 | 18.23 |
| sub-05 | 8.12* | 12.22 | 18.27 |
| Warm-up (compile + 1 volume) | ~80 s | ~400 s | ~525-530 s |

\* Fix fp32 at the default precision, from `exp2-stitch-scans-20261125-899564e` (same software, previous day). The pilot default here matches it exactly: 8.12 s per volume, with identical labels.

* **Relative cost.** "high" costs 1.50× the default time and "highest" costs 2.25×. Six passes cost less than six times one pass, because only the matmuls repeat. The stitching, the convolutions' memory traffic and the host work do not.
* **Spread.** The timed volumes within a run differ by up to 0.9 s at "highest", for example 19.17 s against 18.27 s on sub-05. At "high" and default they differ by less than 0.25 s.
* **sub-02 at "highest" is about 1.3 s faster than the other scans** (16.95 s), and its three volumes agree with each other. The window count is the same on every scan, so the cause is unknown. It is not seen at the other precisions.

## Agreement (`agreement.csv`)

Each volume has 10,223,616 voxels.

| Precision | Voxels differing from CPU fp32 | Min Dice vs CPU | Voxels differing from TPU eager at the same precision |
|---|---|---|---|
| Default | 18k-28k (0.18-0.28%) | 0.973 (worst scan) | (identical to the previous fix default) |
| "high" | 142-240 (0.0014-0.0023%) | 0.9991 | 26-48 (5 scans; the pilot has no eager "high") |
| "highest" | 8-19 | 0.9998 | 5-12 |

* **Each compiled map matches its own precision.** "high" and "highest" each land within a few dozen voxels of the eager map at that precision from `results/exp2-scans-20261123-1f991e0/`. Each is 18k-28k voxels away from the default labels. So every run compiled its own program.
* **"high" removes about 99% of the differing voxels for 1.5× the time.** "highest" goes down to the noise floor: the pilot's two CPU references differ by 5 voxels.
* **CPU references:**
  * sub-01..05: each scan's `cpu_reference/` from `results/exp2-scans-20261123-1f991e0/`;
  * pilot: `results/exp2-unest-20261117/seg-cpu-eager-20261116T235626Z/`;
  * eager maps: `results/exp2-scans-20261123-1f991e0/scans/<scan>/seg-tpu-eager-{high,highest}-*/`, and for the pilot `results/exp2-unest-20261117/seg-tpu-eager-highest-*/`.

## Probe: why later precisions were reused

The probe used the pilot with 1 timed volume, default and then "highest" in one process each, sharing one `TORCHINDUCTOR_CACHE_DIR`. torch_tpu's shared-memory tier was on, as in the earlier sessions; the setup log shows it disabled for world size 1 anyway.

| PyTorch FX graph / AOTAutograd caches | "highest" warm-up | "highest" s/volume | "highest" labels |
|---|---|---|---|
| on (as in the earlier sessions) | 14.3 s | 8.11 | **identical to default** (23,051 voxels off CPU) |
| off | 526.4 s | 17.98 | identical to the clean "highest" run (15 off CPU) |

**The reuse comes from PyTorch's on-disk compile cache.** With that cache on, the second process hit the cached graph from the default run. It recompiled nothing heavy (437 of 438 compilations counted; 14 s warm-up), ran at the default speed and gave the default labels, even though `set_float32_matmul_precision("highest")` had been called. With the cache off, it compiled from scratch and gave the "highest" answer.

It follows that the cache key does not include the fp32 matmul precision for the "tpu" backend.

**Practical rule.** When comparing precisions with torch_tpu, use a fresh `TORCHINDUCTOR_CACHE_DIR` per precision, or turn the FX graph and AOTAutograd caches off.

`cache_probe.txt` lists the environment and cache directories after every step. Its `du` did not cover the per-run temporary cache directory, so the evidence above is behavioural (timing and labels), not a file listing.

## Files

* `<scan>/fix-<precision>/timings.json`: times, warm-up, flags.
* `<scan>/fix-<precision>/label.npy`: uint8 label map, git-ignored.
* `probe/caches-{on,off}-{1-default,2-highest}/`: the probe runs.
* `step_log.tsv`: exit code of every step (all 0).
* `versions.txt`, `commit.txt`, `cache_probe.txt`.

The run cost about 2 h of VM time, including setup (about $5.40 at $2.70/h).
