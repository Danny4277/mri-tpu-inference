# Claim-to-source verification table

This table is the single source of truth for the quantitative claims in the README and the technical blog. Each row gives the value, its conditions, the committed file it comes from, the evidence type and the status.

**Evidence types**
- **M** — measured.
- **D** — derived from measurements by arithmetic.
- **P** — projected (prices × measured time).
- **H** — hypothesis or proposed explanation.

**Status**
- **✔** — re-checked against the source file on 2026-12-07 (rows 1–84) or 2026-12-08 (rows 85–112).
- **Q** — qualified wording required (see Limitations).
- **Pending** — no longer used: the final A100 job's results are rows 85–112.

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
| 21 | Framework agreement | At default, JAX's and compiled PyTorch's max abs errors vs the common float64 reference differ by ≤ 0.7% (≤ 10% high, ≤ 9% highest; rel. L2 < 0.05%, ≤ 0.1%, ≤ 13%) | matching width, precision, batch | `numerics/` | D | compares error metrics; the two frameworks' outputs were not compared directly (Task 7E wording) | ✔ Q |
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
| 45 | Scans per hour | 294 / 200 / 1,166 / 329 | 3,600 / mean of the six per-scan warm medians (= total scans / total median time; `scripts/throughput_analysis.py` `mean_t`, `aggregate_per_second`) | `exp2_by_threshold.csv` | D | not sustained throughput; Task 7E corrected the definition, which earlier read "3,600 / warm median" | ✔ Q |
| 46 | Warm cost per 1,000 scans | $9.19 / $3.15; $9.19 / $11.16; $13.52 / $11.16 | us-east1 list, 2026-12-06 | `cost-analysis-20261206/` README | P | A100 PCIe priced as A2 SXM4 | ✔ Q |
| 47 | TPU cheaper at ≤ 0.003% | 17.6% lower (ratio 0.824) | warm | same | P | — | ✔ Q |
| 48 | Crossover | 136.04 → 137 scans | compile once and reuse for every scan, uninterrupted process, 2026-12-06 list prices, ≤ 0.003% agreement-eligible configurations (TPU high 1/batch vs A100 highest 4/batch) | `breakeven_workload.csv` | P | modelled; no 137-scan run | ✔ Q |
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
| 71 | Historical numerics coverage | Nov 19 width sweeps (TPU and Colab) ran no numerics comparison above width 1; shared hash-verified weights only from Dec 7 | — | `cloud-v6e-20261119-width-e90a44e/README.md` ("No numerics comparison was run for the wider models"), `colab-a100-20261119-width/README.md` ("no numerics comparison was run for widths above 1") | C | Task 7E: qualifies the README contribution 1 and blog Part 1 statements | ✔ |
| 72 | MONAI vs our argmax | MONAI returns count-normalized weighted logits; the argmax over 133 channels is ours | all Exp 2 runs | MONAI 1.6.1 `sliding_window_inference`; `src/mri_tpu_bench/seg.py` (`logits.argmax(dim=1)`) | C | Task 7E wording | ✔ |
| 73 | Copy event vs timed interval | Profiled `CopyTpuToCpu` event 9,815.6 ms; `timings.json` argmax-plus-copy interval 9.816 s profiled, 9.833–9.839 s unprofiled | profile session 2026_11_25_03_50_13 | `exp2-profile-20261125-d1ac7e0/` (`timings.json`, trace) | M | two measurements of different things; reported separately | ✔ |
| 74 | HBM saturation | Not established: 89.2% of network time in ops XProf classifies as HBM-bound; estimated traffic ≈ 1/3 of peak; program roofline point 30% | pre-fix profile | rows 57–58 | C | Task 7E: replaces categorical "HBM-bound" conclusions | ✔ |
| 75 | Full-shape DUS vs traffic | HLO shows full copies and full-shape dynamic-update-slices; durations measured; bytes moved inferred (in-place DUS possible) | pre-fix profile | local `hlo-excerpts.md` (hash-listed dumps), `exp2-profile-20261125-d1ac7e0/report.md` | C | Task 7E | ✔ |
| 76 | A100 intermediate precision | Among the A100 settings evaluated, none lies between TF32 and full FP32 | PyTorch default/high/highest; JAX default/high | `src/mri_tpu_bench/torch_model.py` `configure_cuda` | C | scoped to evaluated settings, not hardware capability | ✔ |
| 77 | Historical batch-10,000 compiles | Compiled for widths 1, 2, 4, 8 at default (fp32, bf16; Nov 19); widths 1, 8 at high/highest (Nov 23); width 1 default/highest (Nov 18). Widths 2, 4 at high/highest first tried at batch 10,000 on Dec 7 | TPU, compiled PyTorch | `cloud-v6e-20261119-width-e90a44e/`, `cloud-v6e-20261123-high-5ecfed0/`, `cloud-v6e-20261118-8194d4e/` | C | qualifies "earlier sessions succeeded" | ✔ |
| 78 | Profile input | Synthetic `torch.randn((1,1,256,156,256))`, seed 0, not the MRI | profile only; stitching study used the real pilot scan | `scripts/profile_seg_workload.py`; `exp2-profile-20261125-d1ac7e0/` | C | — | ✔ |
| 79 | UNesT input expectations | Bundle 0.2.7 docs: "The data should be in the MNI305 space before inference". This study applies the bundle's `NormalizeIntensityd(nonzero=True, channel_wise=True)` but does not register the scans | Exp 2 | bundle `docs/README.md` and `configs/inference.json`; `src/mri_tpu_bench/seg.py` (`preprocess`) | C | label maps are not accuracy claims | ✔ |
| 80 | Exp 3 weights | 5 of 6 networks fixed-seed random weights; UNesT pretrained | Exp 3 | `scripts/arch_pilot.py` | C | — | ✔ |
| 81 | Validation coverage | float64 comparison covers every successful configuration: 48/48 JAX, 27/36 compiled PyTorch; 9 failed configurations have no outputs | Dec 7 TPU | `cloud-v6e-20261207-width-validation-f3c3994/by_config.csv` | M | Task 7F wording | ✔ |
| 82 | JAX timing reproduction | within 1% for the three configurations compared: w1 default b250 46.4 → 46.0 ms; w8 default b250 90.6 → 90.4 ms; w8 highest b2,000 244.0 → 244.1 ms | Nov 19 vs Dec 7 | `cloud-v6e-20261207-width-validation-f3c3994/README.md` | M | other configurations not compared (Task 7F scope) | ✔ Q |
| 83 | Cost formula | cost ($) = hourly price ($/h) × time (s) / 3,600; compile-once cost of n = price × (first + (n − 1) × warm) / 3,600 | all projections | `src/mri_tpu_bench/cost.py` (`prorated_cost`, `breakeven_items`) | C | no rounding or minimum billing | ✔ |
| 84 | Bundle version reference | 0.2.7 = Hugging Face tag `0.2.7` (commit eff70676) and Model Zoo commit 55fc1da849a7; weights SHA-256 79a52ccd…c422 | Exp 2 | `src/mri_tpu_bench/seg.py` (`BUNDLE_VERSION`, `MODEL_SHA256`); HF refs API; model-zoo `configs/metadata.json` at 55fc1da | C | — | ✔ |

## Final A100-PCIe job (Dec 8)

Paths in rows 85–112 are relative to `results/`. Rows 5–8, 26–28, 32, 44–49 remain correct for their stated conditions; the README and blog now lead with rows 85–112 where they overlap.

| # | Claim | Value | Conditions | Source | Type | Limitations | Status |
|---|---|---|---|---|---|---|---|
| 85 | Final A100 job | COMPLETED, exit 0:0, 1 h 09 min 47 s; 68 steps completed, 2 skipped; 69/69 archives and 183/183 result files hash-verified | A100-PCIE-40GB, 1 GPU, 4 CPUs, 64 GB; commit e14acb6 | `carc-a100-final-20261208-e14acb6/`README.md, `slurm_accounting.md`, `hashes/` | M | end-of-job sacct snapshot was taken while running; final accounting supplied by the job owner | ✔ |
| 86 | Inputs verified (A100) | 6 scans, UNesT 0.2.7 `model.pt` and CNN weights w1/w2/w4/w8 match pinned SHA-256; every CNN run records its weight file (w1 via the CLI default path) | Dec 8 | `carc-a100-final-20261208-e14acb6/``verification.csv`, `cnn/*/run.json` | M | GPU/CPU re-exports differ ≤ 3.3e-7 / 8.9e-8; not used | ✔ |
| 87 | Matched whole brain, ≤ 0.03% | A100 "high" 3.443 s (2,956 vox) vs TPU "high" 12.256 s (240 vox): A100 3.559×; faster on all 6 scans (3.54–3.58×) | 6 scans, both 1/batch, buffered stitching | `throughput-analysis-20261208/``wholebrain_matched_by_threshold.csv`, `_per_scan.csv` | M | one session per chip; arithmetic differs | ✔ Q |
| 88 | Matched whole brain, ≤ 0.003% | TPU "high" 12.256 s vs A100 "highest" 15.739 s (9 vox): TPU 1.284×; faster on all 6 scans (1.27–1.29×) | as row 87 | same | M | 3 bf16 passes vs full FP32; no evaluated A100 setting between TF32 and FP32 | ✔ Q |
| 89 | Matched whole brain, ≤ 20 voxels | A100 "highest" 15.739 s vs TPU "highest" 18.028 s (19 vox): A100 1.145×; faster on all 6 scans (1.08–1.16×) | as row 87 | same | M | — | ✔ Q |
| 90 | A100 by label, matched (first call = first-call overhead, not isolated compilation) | default 3.917 s (worst 2,319 vox), high 3.443 s (2,956), highest 15.739 s (9); first calls 28.3–32.1 s (default/high), 42.4–49.6 s (highest) | 6 scans, 1/batch, buffered | `throughput-analysis-20261208/``wholebrain_matched_configs.csv` | M | Triton cache not isolated | ✔ |
| 91 | A100 stitching A/B | no measurable latency improvement in the tested A100 configurations: buffered 0.07–0.36% slower than default in 5/5 within-session pairs; same config across sessions +0.45%, +0.01%, −4.2% | pilot, Dec 3 and Dec 8 | `throughput-analysis-20261208/``a100_stitching_comparison.csv` | M / D | pilot only | ✔ |
| 92 | A100 pilot batch scaling | highest 15.67 / 14.03 / 10.54 / 8.84 s at 1/2/4/8 windows (5–12 vox); default 3.92 / 3.66 / 3.49 / 3.82; high 3.45 / 3.25 / 3.11 / 3.40 | pilot only, buffered | `throughput-analysis-20261208/``pilot_batch_scaling_a100.csv` | M | one scan; not merged with six-scan results; 8 = largest tested | ✔ Q |
| 93 | A100 whole-brain memory | first call 18.7–19.8 GiB allocated; timed 8.4 → 15.3 GiB allocated, 8.9 → 20.5 GiB reserved (1 → 8 windows); host RSS 1.8–2.2 GiB | pilot and six scans | `throughput-analysis-20261208/``pilot_batch_scaling_a100.csv`; `carc-a100-final-20261208-e14acb6/``wholebrain_agreement.csv` | M | memory recording on during timed runs | ✔ |
| 94 | A100 network-only scaling | UNesT default 16.6 → 15.2 ms/window, highest 68.9 → 37.4; SwinUNETR-48 default 33.1 → 31.9, highest 123.0 → 59.3 (batch 2 → 8) | network only | `throughput-analysis-20261208/``network_batch_scaling_a100.csv` | M | no TPU counterpart above batch 1 | ✔ |
| 95 | CNN best tested, default | w1 A100 1.09× (42.26 vs 46.03 ms); w2 TPU 1.29×; w4 TPU 2.22× | JAX 0.12.1, shared weights, each chip's fastest tested batch | `throughput-analysis-20261208/``cnn_best_tested.csv` | M | A100 w8 default not run with shared weights | ✔ Q |
| 96 | CNN best tested, high | w2 A100 1.09×; w4 TPU 1.45× | as row 95 | same | M | A100 w1, w8 high not run with shared weights | ✔ Q |
| 97 | CNN best tested, highest | w2 TPU 1.89×; w4 TPU 4.26×; w8 TPU 7.67× (244.06 vs 1,871.78 ms) | as row 95 | same | M | A100 w8: batch 2,000 only; best batch not established | ✔ Q |
| 98 | Precision-dependent crossover | default between w1 and w2; high between w2 and w4; highest: TPU leads at every jointly tested width (2, 4, 8), crossover location not established | rows 95–97 | same | D | partial A100 coverage at w1, w8 | ✔ Q |
| 99 | CNN matched batch | same direction as best tested in every row; near ties w1 default b250 (A100 1.001×), w2 high b250 (A100 1.005×) | JAX | `throughput-analysis-20261208/``cnn_matched_batch.csv` | M | — | ✔ |
| 100 | Compiled PyTorch w8 (A100) | 9/12 ok; 3 batch-10,000 runs CUDA OOM (23.43 GiB requested, ~19.1 GiB free); TPU faster: default 1.38–1.54×, high 1.24–1.31×, highest 3.82–3.91× | matched batch | `carc-a100-final-20261208-e14acb6/``cnn_numerics.csv`; `throughput-analysis-20261208/``cnn_matched_batch.csv` | M | — | ✔ |
| 101 | PyTorch vs JAX on the A100 | highest, w8, batch 2,000: compiled PyTorch 1,316.3 ms vs JAX 1,871.8 ms (PyTorch 1.42×) | same job | `carc-a100-final-20261208-e14acb6/``cnn_numerics.csv` | M | single batch size | ✔ |
| 102 | A100 CNN numerics | w1 default 1.12e-3 (16–17 patches > 1e-3); w2/w4 default and high 9.1e-4 – 9.2e-4 (0 patches); highest 8.2e-7 – 2.19e-6 (0); PyTorch w8 4.0e-4 / 9.3e-4 – 9.5e-4 / 7.9e-7 – 9.5e-7 | vs common float64 references | `carc-a100-final-20261208-e14acb6/``cnn_numerics.csv` | M | zero-patch statements cover these configurations only | ✔ |
| 103 | A100 JAX default = high | byte-identical in 6/8 w2/w4 configurations; w2 b250 ≤ 2.19e-4, w4 b2000 ≤ 3.49e-4 | Dec 8 | `carc-a100-final-20261208-e14acb6/``cnn_default_vs_high_identity.csv` | M | observed configurations only | ✔ |
| 104 | Default error gap (shared weights) | TPU 7.0e-3 – 8.7e-3 vs A100 9.1e-4 – 1.12e-3: 6–10× | JAX, max abs | rows 17, 102 | D | — | ✔ |
| 105 | Matched warm cost per 1,000 scans | TPU $9.19 / $9.19 / $13.52 vs A100 $3.51 / $16.06 / $16.06; cheaper: A100 2.62×, TPU 1.75×, TPU 1.19× | us-east1 list, 2026-12-06 snapshot | `cost-analysis-20261208/``wholebrain_matched_cost_by_threshold.csv` | P | PCIe timings priced as A2 (SXM4) | ✔ Q |
| 106 | Original crossover recomputed | 136.04 → ≈ 137 scans (unchanged; approximate model projection) | TPU high 1/batch vs A100 highest 4/batch, Dec 6 inputs | `cost-analysis-20261208/``breakeven_workload.csv` | P | as row 48 | ✔ Q |
| 107 | Matched crossover | TPU "high" (1/batch) vs A100 "highest" (1/batch): 37.99 → ≈ 38 scans; TPU "highest" vs A100 "highest": 138.3 → ≈ 139; TPU "high" or "highest" vs A100 default or "high": no crossing, A100 cheaper at every n | compile once, uninterrupted, cold first calls only; both 1/batch, buffered | same | P | approximate model projections, not experimentally established; TPU cache-hit first calls excluded; dated prices | ✔ Q |
| 108 | Matched cold every scan | TPU high 6.0× more expensive than A100 highest | ≤ 0.003% | `cost-analysis-20261208/``amortized_matched_cost.csv` | P | — | ✔ |
| 109 | CNN cost | TPU cheaper per patch in every shared-weight row, 1.25× (w1 default, w2 high) to 10.4× (w8 highest) | best tested batch | `cost-analysis-20261208/``cnn_cost.csv` | P | — | ✔ Q |
| 110 | A100 profile, whole brain | cudnn_convolution 86.3% of self-CUDA total (13,548 / 15,692 ms) at 1/batch highest; 45.7% (1,603 / 3,509 ms) at 4/batch default; add_ + mul 2.4% / 10.9% | pilot, buffered, torch.profiler | `carc-a100-final-20261208-e14acb6/``profiling_summary.csv`, `profiling/*.kernels.txt` | M | share of GPU time, not compute-boundness; attribution of add_/mul to stitching inferred | ✔ Q |
| 111 | A100 device-to-host copy | 1 copy per scan: 1.84 ms at 1 window/batch, highest; 3.40 ms at 4 windows/batch, default | trace events | `carc-a100-final-20261208-e14acb6/``profiling_summary.csv` | M | — | ✔ |
| 112 | A100 profiling coverage | Nsight Compute skipped (counters not permitted); 3 Nsight Systems reports preserved, not analyzed; network-only convolution shares 88.6/87.0% (highest), 49.8/36.7% (default) for UNesT/SwinUNETR-48 | Dec 8 | `carc-a100-final-20261208-e14acb6/``profiling_inventory.csv`, `probe.json` | M | not comparable with the TPU XProf profile (synthetic input, original stitching, default precision) | ✔ Q |

## Research context: TorchTPU and portability (2026-12-09)

Documentation claims, not measurements. Sources read 2026-12-09.

| # | Claim | Value | Conditions | Source | Type | Limitations | Status |
|---|---|---|---|---|---|---|---|
| 113 | TorchTPU is a native PyTorch backend for Cloud TPUs; existing workloads move with minimal code changes (e.g. device `cuda` → `tpu`) | — | TorchTPU docs, "latest" | [Introducing TorchTPU](https://pytorch.org/blog/introducing-torchtpu/) (page last updated 2026-10-21); [TorchTPU introduction](https://torchtpu.readthedocs.io/en/latest/intro_to_torchtpu/) | C | vendor documentation | ✔ |
| 114 | That change alone does not achieve peak TPU performance; shapes, sharding and ops may be skewed toward a GPU architecture | — | announcement wording | [Introducing TorchTPU](https://pytorch.org/blog/introducing-torchtpu/) | C | the announcement's performance demonstrations use other workloads and hardware; not tested here | ✔ Q |
| 115 | PyTorch ran on TPUs before TorchTPU, through PyTorch/XLA (introduced 2020); earlier PyTorch/XLA workflows could require more extensive source-code changes | — | announcement wording | [Introducing TorchTPU](https://pytorch.org/blog/introducing-torchtpu/) | C | — | ✔ |
| 116 | Experiments 2 and 3 ran MONAI's PyTorch networks on the TPU through TorchTPU 0.3.0, without a JAX reimplementation | — | software table, §03 | README §03; `src/mri_tpu_bench/seg.py`, `scripts/arch_pilot.py` | C | pipeline adds compilation, 1 window/batch, explicit precision, buffered stitching (rows 29–36, 61); compile failures at 4 and 8 windows/batch constrained the primary TPU whole-brain benchmark to 1 window/batch; other batch sizes not shown impossible | ✔ |
| 117 | UNesT bundle documents training and inference on at least one 24 GB GPU | — | bundle docs, `main` | [bundle README](https://huggingface.co/MONAI/wholeBrainSeg_Large_UNEST_segmentation/blob/main/docs/README.md) | C | no GPU model named; the bundle does not say it was designed or optimized for GPUs | ✔ Q |
| 118 | TorchTPU docs call PyTorch's default channel-first layout very inefficient for CNNs on TPU and recommend channel-last | — | docs, "latest" | [TorchTPU introduction](https://torchtpu.readthedocs.io/en/latest/intro_to_torchtpu/) | C | not measured on these models | ✔ |
| 119 | TorchTPU can call Pallas kernels written in JAX from PyTorch (`torch.tpu.pallas.jax_op`) | — | docs, "latest" | [TorchTPU: custom kernels](https://torchtpu.readthedocs.io/en/latest/custom_kernels/) | C | — | ✔ |
| 120 | Layout, compiler-aware batching, fused accumulation, targeted convolution work, precision-aware inference and custom kernels may improve TPU performance | — | future work | — | H | hypotheses; no gains measured or guaranteed | Q |

## Figures (Task 7B)

Each figure draws only values listed in the rows above or in its committed input file. See `assets/figures/SOURCES.md`.

| Figure | Claims it shows | Check |
|---|---|---|
| `hero-segmentation.gif` | Model output on the pilot scan (TPU "high", 201 voxels off CPU, per `exp2_comparison.csv` B) | Scan and label SHA-256 pinned and checked by the script (row 68); alignment verified by code path and a mutual-information test; ✔ |
| `cnn-width-scaling.svg` | rows 9, 95–98 | Right panel read from `throughput-analysis-20261208/cnn_best_tested.csv` (A100) and `by_config.csv` (TPU, best batch); ratios printed from the CSV ✔ |
| `numerics-by-width.svg` | rows 14–21, 102–103 | Read from `by_config.csv` (TPU) and `carc-a100-final-20261208-e14acb6/cnn_numerics.csv` (A100) ✔ |
| `wholebrain-thresholds.svg` | rows 29–31, 87–89 | Panel A from `exp2_comparison.csv`; panel B from `wholebrain_matched_by_threshold.csv`; ratios from seconds ✔ |
| `architecture-ratios.svg` | rows 37–38, 40 | Read from `exp3_by_label.csv` and `exp3_by_threshold.csv` ✔ |
| `throughput-cost.svg` | rows 44–49, 51, 90, 105–107 | Panel a adds the matched A100 rows; panel b the matched A100 cost; panel c the compile-once curves for both A100 configurations with crossovers from `cost-analysis-20261208/breakeven_workload.csv` ✔ |
| `unest-profile-breakdown.svg` | rows 53–60 | Shares computed from the `report.md` ms table. The five rows sum to 9,884.3 ms, matching the report's 9,884 ms per volume ✔ |
