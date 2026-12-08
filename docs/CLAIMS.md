# Claim-to-source verification table

This table is the single source of truth for the quantitative claims in the README and the technical blog. Each row gives the value, its conditions, the committed file it comes from, the evidence type and the status.

**Evidence types**
- **M** — measured.
- **D** — derived from measurements by arithmetic.
- **P** — projected (prices × measured time).
- **H** — hypothesis or proposed explanation.

**Status**
- **✔** — re-checked against the source file on 2026-12-07.
- **Q** — qualified wording required (see Limitations).
- **Pending** — awaits CARC job 15855821.

Paths are relative to `results/` unless they start with `docs/` or `scripts/`.

## Hardware and CNN scaling (Experiment 1)

| # | Claim | Value | Conditions | Source | Type | Limitations | Status |
|---|---|---|---|---|---|---|---|
| 1 | CPU best | 2.56 s / 10,000 patches | M4 Pro, batch 1,000, full FP32 | `cpu-20261117/README.md` | M | — | ✔ |
| 2 | TPU best (CPU comparison) | 46.8 ms | JAX default, Nov 18 | `cloud-v6e-20261118-8194d4e/README.md` (46.8–60.4) | M | default precision = 1 bf16 pass | ✔ |
| 3 | A100 best (CPU comparison) | 39.2 ms | Colab A100, JAX default (TF32) | `colab-a100-20261116/README.md` (39.2–47.2) | M | Colab software differs | ✔ |
| 4 | Speedup over CPU | 54.7× TPU, 65.3× A100 ("55–65×") | rows 1–3 | computed 2560/46.8, 2560/39.2 | D | best observed, not matched precision; replaces the old "54–66×" rounding | ✔ Q |
| 5 | 1× width, matched JAX version | A100 1.145–1.154× (default), 1.24–1.26× (high), 1.02–1.03× (highest) | JAX 0.12.1 (matched framework version; backend compilers differ: XLA:TPU/libtpu vs XLA:GPU/CUDA), TPU v6e-1 vs CARC A100, each chip at its own fastest batch | `throughput-analysis-20261206/exp1_comparison.csv` | M | throughput at best batch | ✔ |
| 6 | 8× width, matched JAX version | TPU 3.42–3.45× (default), 1.88–1.91× (high), 7.50–7.61× (highest) | as row 5 | same | M | historical weight files not kept, so not a shared-weight comparison; batch not matched (8× high: TPU 250, A100 1,000–2,000); recomputed from the raw `summary.jsonl` medians: TPU 164.273 ms, A100 309.636 / 313.557 ms → 1.8849 / 1.9088, rounded once to 1.88–1.91; Task 2 README prints 1.89–1.91× (double rounding of 1.885); the CSV ratios are 1.885–1.909 | ✔ Q |
| 7 | 8× highest latency | 243.9–244.0 ms TPU vs 1,829.0–1,856.0 ms A100 | as row 6 | `carc-a100-20261203-459e320/README.md`; Task 2 | M | — | ✔ |
| 8 | Width cost scaling | TPU ≈ 1.95× time (46.5 → 90.6 ms); A100 ≈ 7.7× | 1× → 8×, JAX default, same software | Task 2 `exp1_comparison.csv` (derived) | D | — | ✔ |
| 9 | Colab crossover from 2× | TPU 52.8 vs A100 64 ms at 2× | Nov 19 sweeps | `cloud-v6e-20261119-width-e90a44e/`, `colab-a100-20261119-width/` | M | different software stacks; CARC 2×/4× pending | ✔ Q |
| 10 | Patch-extraction cost | ~31–34 ms of ~46 ms at 1× | TPU, JAX | `cloud-v6e-20261120-gather-a47ffa8/README.md` | M | — | ✔ |
| 11 | JAX vs compiled PyTorch on TPU | ≈ 1.3× at default (46.8 vs 62.7 ms) | Nov 18 | `cloud-v6e-20261118-8194d4e/README.md` | M | close at highest (71–92 vs 83–93 ms) | ✔ |
| 12 | PyTorch 1× same software | A100 1.29–1.35× (default), 1.23× (highest) | — | Task 2 | M | — | ✔ |
| 13 | CARC A100 repeat | 2 jobs within 1.5% | primary rows | Task 2 README | M | within-platform repeat only | ✔ |

## Numerical precision and reproducibility

| # | Claim | Value | Conditions | Source | Type | Limitations | Status |
|---|---|---|---|---|---|---|---|
| 14 | Configurations | 48/48 JAX ok; 27/36 compiled PyTorch ok; 9 failures, all batch 10,000 | TPU, Dec 7, job-20261207221947-4b32e0, commit f3c3994 | `cloud-v6e-20261207-width-validation-f3c3994/by_config.csv` | M | failure cause not determined; console log lost | ✔ |
| 15 | Highest error | max abs 3.5e-7 – 5.6e-7; rel L2 8.33e-8 – 1.63e-7 | widths 1–8, vs float64 | same, `numerics/` | M | — | ✔ |
| 16 | High error | max abs 3.4e-5 – 5.0e-5; rel L2 1.53e-5 – 1.72e-5 | as above | same | M | — | ✔ |
| 17 | Default error | 7.0e-3 – 8.7e-3; rel L2 2.6e-3 – 4.3e-3 | as above | same | M | — | ✔ |
| 18 | Patches > 1e-3 | 0 (high, highest); 8,681–8,831 (default) | of 10,000 | same | M | — | ✔ |
| 19 | Precision ratios | default/high 176–239×; default/highest 14,298–24,284× (max abs) | same framework, width, batch | `precision_ratios.csv` | D | — | ✔ |
| 20 | No systematic width trend | width 8 smallest max abs at default | — | `by_config.csv` | M | — | ✔ |
| 21 | Framework agreement | JAX vs PyTorch max abs within 0.7% (default) | — | `numerics/` | D | — | ✔ |
| 22 | Shared weights verified | SHA-256 match before benchmarks | w1/w2/w4/w8 | `inputs.json`, `scripts/cloud/tpu_width_validation.sh` | M | — | ✔ |
| 23 | TPU-exported weights | differ by ≤ 3.6e-7 | — | width-validation README | M | — | ✔ |
| 24 | Timing reproduced | within 1% of Nov 19 (46.4→46.0; 244.0→244.1 ms) | JAX | width-validation README | M | libtpu 0.0.54 vs 0.0.53.1 not isolated | ✔ Q |
| 25 | Compiled PyTorch variability | 134.9 / 280.1 / 216.9 ms | w8 default b250, Nov 19 / Nov 23 / Dec 7 | width-validation README | M | cause unknown | ✔ |
| 26 | A100 width 8 highest | 1.3e-6 – 2.5e-6 | run 2, offline | `carc-a100-width-revalidation-20261206/` | M | run 2 weight file missing | ✔ Q |
| 27 | A100 JAX default = high | byte-identical in 6/7 configurations; exception w1 b250 (≤ 3.5e-4) | — | same | M | does not hold for compiled PyTorch | ✔ |
| 28 | Default error gap | TPU 7.7e-3 vs A100 1.1e-3 (Exp 1) | default | `carc-a100-20261130-459e320/`, Nov 18 | M | — | ✔ |

## Whole-brain segmentation (Experiment 2)

| # | Claim | Value | Conditions | Source | Type | Limitations | Status |
|---|---|---|---|---|---|---|---|
| 29 | ≤ 0.03% | TPU 12.26 s (240 vox) vs A100 3.09 s (3,002 vox), A100 3.97× | 6 scans; TPU 1/batch, A100 4/batch | `throughput-analysis-20261206/exp2_comparison.csv` | M | best available, not matched | ✔ Q |
| 30 | ≤ 0.003% | 12.26 vs 10.94 s, A100 1.12× | as above | same | M | different arithmetic | ✔ Q |
| 31 | ≤ 20 voxels | 18.03 vs 10.94 s, A100 1.65× | as above | same | M | — | ✔ Q |
| 32 | Matched batch, pilot | TPU 12.34 vs A100 15.63 s, TPU 1.27× at ≤ 0.003% | pilot, both 1/batch | same | M | stitching, arithmetic and compiler differ; single session | ✔ Q |
| 33 | By label | A100 2.3× (default, 3.49 vs 8.12 s), 3.9× (high), 1.6× (highest) | 6 scans | `exp2_by_label.csv`, `carc-a100-20261203-459e320/` | M | different windows per batch | ✔ |
| 34 | Agreement by label | TPU default 0.18–0.28%, high 0.0014–0.0023%, highest 8–19 voxels; A100 0.015–0.023%, 0.019–0.029%, 3–8 voxels | vs CPU FP32 | same | M | not segmentation accuracy | ✔ |
| 35 | TPU compile crash | at 4 and 8 windows/batch | TorchTPU whole-network compile | `exp2-unest-20261123-compile-5ecfed0/` | M | — | ✔ |
| 36 | Windows per scan | 196 (96³, overlap 0.7) | all six scans | Task 2 README | D | — | ✔ |

## Architecture pilot (Experiment 3)

| # | Claim | Value | Conditions | Source | Type | Limitations | Status |
|---|---|---|---|---|---|---|---|
| 37 | Default precision | A100 faster on all 6 (1.04–4.7×); SwinUNETR-48 1.04× ≈ tie | batch 1, network only | `exp3_by_label.csv` | M | 5/6 random weights; one session per chip | ✔ Q |
| 38 | Below 1e-4 | SwinUNETR-48 TPU 2.17×; UNesT TPU 1.74×; SwinUNETR-24 TPU 1.06× (near tie); others A100 1.24–1.93× | TPU high vs A100 highest | `exp3_by_threshold.csv` | M | as above | ✔ Q |
| 39 | Below 1e-3 | A100 faster on all 6, 2.0–8.6× | — | Task 2 README | M | — | ✔ |
| 40 | FLOP range | 14× (47 → 647 GFLOPs) | matmul + conv only | `arch-pilot-20261127-10c2263/README.md` | M | FlopCounterMode | ✔ |
| 41 | Latency vs FLOPs | TPU 15–35 ms at default | — | same | M | — | ✔ |
| 42 | Peak fraction | ≈ 3% of 918 bf16 TFLOP/s (published v6e spec, cloud.google.com TPU v6e docs) | best case, UNesT bf16 | same | D | FlopCounterMode counts / measured time; estimate, not hardware counters | ✔ |
| 43 | Default error gap | A100 ≈ 10× closer (5–9e-4 vs 5–8e-3) | rel L2 | `carc-a100-arch-pilot-20261203-10a1189/` | M | — | ✔ |

## Throughput and cost

| # | Claim | Value | Conditions | Source | Type | Limitations | Status |
|---|---|---|---|---|---|---|---|
| 44 | First call | TPU high 399.5–406.3 s, highest 523.4–532.3 s; A100 22.5–23.1 s, 37.7–38.4 s | 6 scans | Task 2 README, `amortized.csv` | M | not compile-only; caches uncontrolled | ✔ Q |
| 45 | Scans per hour | 294 / 200 / 1,166 / 329 | 3,600 / warm median | `exp2_by_threshold.csv` | D | not sustained throughput | ✔ Q |
| 46 | Warm cost per 1,000 scans | $9.19 / $3.15; $9.19 / $11.16; $13.52 / $11.16 | us-east1 list, 2026-12-06 | `cost-analysis-20261206/` README | P | A100 PCIe priced as A2 SXM4 | ✔ Q |
| 47 | TPU cheaper at ≤ 0.003% | 17.6% lower (ratio 0.824) | warm | same | P | — | ✔ Q |
| 48 | Crossover | 136.04 → 137 scans | compile once, ≤ 0.003% | `breakeven_workload.csv` | P | modelled; no 137-scan run | ✔ Q |
| 49 | Cold every scan | TPU 7.8–12.9× more expensive | all N | Task 3 README | P | — | ✔ |
| 50 | Exp 1 cost | TPU cheaper in every same-software row; 78–90% lower at 8× | — | `exp1_cost_comparison.csv` | P | agreement not measured at 8× historically | ✔ |
| 51 | Price ratio | 0.735 ($2.70 / $3.673385) | — | `inputs/prices.json` | P | dated snapshot | ✔ |
| 52 | Expenditure | none recorded | — | `expenditure.csv` | — | — | ✔ |

## Profiling

| # | Claim | Value | Conditions | Source | Type | Limitations | Status |
|---|---|---|---|---|---|---|---|
| 53 | Stitching share | 58.4% (56.6% adds and copies + 1.75% weighting) | TPU, Nov 25, before fix | `exp2-profile-20261125-d1ac7e0/report.md` | M | pre-fix pipeline only | ✔ Q |
| 54 | Network share | 41.2% (4,077 ms per volume) | same | same | M | — | ✔ |
| 55 | Accumulator | 5.44 GB FP32 (133 × 256 × 156 × 256) | — | same | D | — | ✔ |
| 56 | Per-window cost | ≈ 28.5 ms measured vs ≈ 0.6 ms floor | — | same | M / D | floor is arithmetic | ✔ Q |
| 57 | HBM-bound share | 89.2% of network time | XProf `bound_by` | same | M | classification, not measured bandwidth | ✔ Q |
| 58 | Bandwidth | ≈ 545 GB/s (544.8), ≈ 33% of the XProf roofline HBM peak (1,525.5 GiB/s) | XLA cost-model bytes / time | same | D | estimate; not saturation | ✔ Q |
| 59 | Duty cycle | 99.1% | — | same | M | activity, not MXU utilization (not measured) | ✔ Q |
| 60 | Network FLOP rate | 25.1 TFLOP/s, 2.65% of 946.7 TFLOP/s (XProf roofline peak; not the published 918 bf16 spec) | — | same | D | cost-model FLOPs / measured time: estimate | ✔ |
| 61 | Buffered stitching | 9.94 → 8.11 s (−18.4%; medians 9.9396 / 8.1137 s of 2 timed volumes), 0 differing voxels (re-checked from local label.npy) | pilot, TPU | `exp2-stitch-20261125-8f459e9/` | M | not re-profiled; "about a third of the stitching cost" is an inference (H), not measured | ✔ |
| 62 | Dynamic shapes | 1.7–380× slower | TorchTPU 0.3.0 | `cloud-v6e-20261116-78ea3d2/` | M | — | ✔ |
| 63 | Precision-cache reuse | observed | — | `exp2-stitch-precision-20261126-459e320/`, `cloud-v6e-20261118-8194d4e/` | M | — | ✔ |

## Software versions

| # | Claim | Value | Source | Status |
|---|---|---|---|---|
| 64 | libtpu by session | 0.0.53 (Nov 16), 0.0.53.1 (Nov 17–26), 0.0.53.2 (Nov 27 architecture pilot), 0.0.54 (Dec 7) | session READMEs, `run.json` | ✔ |

## Methods (added in the Task 7C correction round)

| # | Claim | Value | Conditions | Source | Type | Limitations | Status |
|---|---|---|---|---|---|---|---|
| 65 | Timing end point, Exp 1 | Each timed call returns all CNN outputs to the host | JAX and PyTorch | `src/mri_tpu_bench/torch_model.py` (`__call__`: `.cpu().numpy()`), `src/mri_tpu_bench/cli.py:104` (`np.asarray(fn(dev_coords))`) | M | — | ✔ |
| 66 | Timing end point, Exp 2 | Each timed call returns the whole-volume label map to the host | — | `src/mri_tpu_bench/seg.py` (`argmax(...).cpu().numpy()`) | M | label map, not logits | ✔ |
| 67 | Timing end point, Exp 3 | One-element host copy as the sync point | network only | `scripts/arch_pilot.py` (`y[0, 0, 0, 0, :1].cpu()`) | M | — | ✔ |
| 68 | Hero inputs | Scan and label map are locally preserved, git-ignored arrays; `hero_gif.py` checks both pinned SHA-256 hashes before drawing | — | `scripts/figures/hero_gif.py`, `assets/figures/SOURCES.md` | M | quantitative figures use committed records only | ✔ |
| 69 | Sliding-window weighting | Importance map is MONAI's default `mode="constant"` (all ones), not Gaussian; the multiply still runs (`tt_jit_mul`, 0.88 ms per window) | all Exp 2 runs | MONAI 1.6.1 `sliding_window_inference` (`mode: BlendMode = BlendMode.CONSTANT`), `compute_importance_map` (`torch.ones`); no call in `seg.py`, `stitch_test.py` or `profile_seg_workload.py` passes `mode` | C | Task 7D correction: README §05 said "Gaussian". `results/cost-analysis-20261206/README.md` (scope table) still says "Gaussian-weighted"; left unedited as a historical record, superseded by this row | ✔ |
| 70 | Exp 1 trace provenance | 8 JAX traces (widths 1, 8 × batch 250, 10,000 × fp32, bf16), hashes and capture metadata | TPU v6e-1, 2026-11-19 | `results/cloud-v6e-20261119-width-e90a44e/PROFILES.md` | C | traces local only; documentation, no new analysis | ✔ |

## Pending (CARC job 15855821; not used in any claim)

- A100 widths 2 and 4 (Stage 3).
- The A100 shared-weight hash check.
- The A100 matched-batch, matched-stitching UNesT run (Task 4A).
- Batch scaling (Task 5).
- A100 profiling (Task 6).

## Figures (Task 7B)

Each figure draws only values listed in the rows above or in its committed input file. See `assets/figures/SOURCES.md`.

| Figure | Claims it shows | Check |
|---|---|---|
| `hero-segmentation.gif` | Model output on the pilot scan (TPU "high", 201 voxels off CPU, per `exp2_comparison.csv` B) | Scan and label SHA-256 pinned and checked by the script (row 68); alignment verified by code path and a mutual-information test; ✔ |
| `cnn-width-scaling.svg` | rows 5–9 | Right panel recomputed from `exp1_comparison.csv`: 1.145–1.154, 3.415–3.449, 1.885–1.909, 7.497–7.610 ✔ |
| `numerics-by-width.svg` | rows 14–21, 26–27 | Read from `by_config.csv` and the A100 numerics CSVs ✔ |
| `wholebrain-thresholds.svg` | rows 29–32 | Read from `exp2_comparison.csv`; ratios from seconds ✔ |
| `architecture-ratios.svg` | rows 37–38, 40 | Read from `exp3_by_label.csv` and `exp3_by_threshold.csv` ✔ |
| `throughput-cost.svg` | rows 44–49, 51 | The curve uses Task 3's compile-once formula with Task 3's own inputs. Its dots are the Task 3 table values and lie on the curve ✔ |
| `unest-profile-breakdown.svg` | rows 53–60 | Shares computed from the `report.md` ms table. The five rows sum to 9,884.3 ms, matching the report's 9,884 ms per volume ✔ |
