# Experiment 1c: batched patch extraction, TPU v6e-1 (2026-11-20)

`scripts/cloud/tpu_gather_sweep.sh` at a47ffa8 on a v6e-1 in us-east5-b (jax 0.12.1, libtpu
0.0.53.1). JAX, compiled, static shapes, widths 1/2/4/8, batch sizes 250-10,000, fp32 (default
precision) and bf16, plus true fp32 (`highest`) at widths 1 and 8; 2 warm-up calls, 10 timed
rounds. Methods are described in `results/colab-a100-20261119-gather/README.md`. XProf traces of
width 1, batch 250, for slice, planes and block are in the run's artifacts
(`job-20261120004120-60b6f8`), not in git.

## Result: no batched method beats the original slice on the TPU

Median ms per 10,000 patches, best batch size for each row.

| Width | Precision | slice | planes | block |
|---|---|---|---|---|
| 1x | default fp32 | **46.4** | 1960.4 | 46.3 |
| 1x | bf16 | **45.5** | 2105.3 | 45.5 |
| 1x | true fp32 | **60.7** | 2173.5 | 60.7 |
| 2x | default fp32 | **52.8** | 1960.4 | 52.8 |
| 2x | bf16 | **51.3** | 2100.1 | 51.3 |
| 4x | default fp32 | **61.6** | 2117.6 | 61.6 |
| 4x | bf16 | **59.4** | 2110.9 | 59.4 |
| 8x | default fp32 | **90.6** | 1945.7 | 91.1 |
| 8x | bf16 | **82.4** | 2145.4 | 82.4 |
| 8x | true fp32 | **244.0** | 2297.9 | 244.0 |

* **block** (one `lax.gather` of whole 32³ windows) is within 0.6% of slice at batch
  250-2,000, and 2-15% slower at batch 10,000. Its width-1 outputs are bit-identical to slice.
  The matching times suggest XLA compiles both to the same per-patch loop; the block trace has
  not been read yet to confirm this.
* **planes** (32×32 slices) takes about 2 s at every width and precision: 9-46× slower than slice.
* **index** and **rows** were run first and were worse (job `job-20261119232010-db0789`,
  cancelled; no files kept, numbers from its log). index at width 1 took 3.1-8.7 s per call at
  batch 1,000, 2,000 and 10,000 bf16, and 91-97 ms at batch 250 bf16 and 10,000 fp32. rows had
  not finished its first configuration after 51 minutes. The script now skips both by default.
* slice reproduces the width sweep (`results/cloud-v6e-20261119-width-e90a44e/`) to within 0.2 ms
  at the best batch size, at every width and precision.

## What this means

On the TPU, the ~31-34 ms fixed patch-extraction cost at width 1 is not removed by any of the
four batched `lax.gather` forms; every form that works on smaller pieces is far slower. On the
A100 every method is equally fast (`results/colab-a100-20261119-gather/`). So at width 1 the
A100 still wins (39.6 vs 46.4 ms default fp32; 24.1 vs 45.5 ms bf16), and the TPU leads from
width 2 as before. Removing the loop would need a different approach: extracting patches on the
host, a Pallas kernel, or a layout where patches are contiguous.

Planes and index outputs were not compared with slice.
