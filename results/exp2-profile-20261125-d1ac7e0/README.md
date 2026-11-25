# Experiment 2: XProf profile of compiled UNesT on TPU v6e-1 (2026-11-25)

Captured by the tpu-diagnostics agent (xprof 2.24.2) from `scripts/profile_seg_workload.py` at
d1ac7e0: whole network compiled with backend "tpu", fp32, 1 window per batch, 196 windows of
96^3, overlap 0.7, synthetic input the size of the pilot scan. Two timed volumes after a warm-up
are in the trace (9.98 / 10.00 s each with the profiler, 9.98 s without). `report.md` is the full
report; `result_compact.json` and `hot_ops.json` its typed result; `timings.json` the wall times.

## Where the time goes (per volume)

| Part | ms | Share of device time |
|---|---|---|
| MONAI stitching, `out[idx] += p` (two eager programs per window) | 5,598 | 56.6% |
| Importance-map weighting (eager) | 173 | 1.75% |
| Compiled UNesT forward | 4,077 | 41.2% |
| Device idle | ~90 | 0.9% |

* **The TPU is busy 99.1% of the time, but most of it is stitching.** Each window's add copies
  or rewrites the whole 5.44 GB fp32 accumulator (133 x 256 x 156 x 256): about 28.5 ms per
  window against about 0.6 ms to touch one 96^3 slice (arithmetic, not measured). The source
  line is inferred from module names and shapes; the trace has no metadata for these programs.
* **The host is not on the critical path:** 0.42 ms of host time per window call.
* **The network is memory-bound:** 89% of its time is HBM-bound ops; 25.1 TFLOP/s, 2.65% of
  peak. Decoder1 (39%) and encoder1 (29%), the 96^3 conv blocks, dominate; the output head is
  14% and the transformer 8%.
* **Not measured:** MXU utilization (no usable hardware counters; XProf's 0.0% is missing data),
  compile time, and batch sizes above 1 (compiler crash).

Follow-up: `results/exp2-stitch-20261125-8f459e9/` tests stitching alternatives.
