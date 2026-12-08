<h1 align="center">Accelerator-Aware Deep Learning for 3D Brain MRI Inference</h1>

<p align="center"><em>How hardware architecture, numerical precision, compilers and execution strategy shape the latency, throughput, cost and reproducibility of volumetric medical-imaging inference on Cloud TPU v6e, NVIDIA A100 and CPU</em></p>

<p align="center">
<b>Daniel Hernandez</b><br>
University of Southern California<br>
CSCI 596 — Scientific Computing and Visualization
</p>

<p align="center"><code>JAX</code> &nbsp; <code>PyTorch</code> &nbsp; <code>TorchTPU</code> &nbsp; <code>MONAI</code> &nbsp; <code>CUDA</code> &nbsp; <code>OpenXLA</code> &nbsp; <code>XProf</code></p>

<p align="center">
<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/figures/hero-segmentation.png">
  <img src="assets/figures/hero-segmentation.gif" width="880" alt="Animated coronal slices through the pilot T1 brain MRI, moving from anterior to posterior and back. Left: the MRI. Middle: the 133-structure UNesT label map predicted on the TPU v6e. Right: the prediction overlaid on the MRI. A slider marks the slice position; the caption reads model output, not ground truth.">
</picture>
</p>

<p align="center"><sub>Real data from this project: the pilot scan (OpenNeuro ds000114) and the label map the pretrained MONAI UNesT predicted for it on the TPU v6e (FP32 "high"; 201 voxels differ from the CPU output), on the same voxel grid. Colors identify label indices. This is model output, not ground truth: the scan is not skull-stripped, and the model also assigns labels to some tissue and noise outside the brain. The study measures agreement between computations, not anatomical or clinical accuracy. The hero is drawn from locally preserved arrays (git-ignored) that the script verifies against pinned SHA-256 hashes; every quantitative figure is generated from committed result files. <a href="assets/figures/hero-segmentation.png">Static image</a> · <a href="scripts/figures/hero_gif.py">how it was made</a>.</sub></p>

<p align="center"><sub>The pilot scan (OpenNeuro ds000114) and the UNesT label map predicted on the TPU v6e (FP32 "high"; 201 voxels differ from the CPU output). Model output, not ground truth: the scan is not skull-stripped, and the study measures agreement between computations, not clinical accuracy. <a href="assets/figures/hero-segmentation.png">Static image</a> · <a href="scripts/figures/hero_gif.py">how it was made</a>.</sub></p>

> **Research question.** How do hardware architecture and software execution strategies affect the latency, throughput, computational cost and numerical reproducibility of 3D brain MRI inference?
>
> **Short answer.** No accelerator wins everywhere. The faster or cheaper chip depends on the model's arithmetic per byte moved, the numerical agreement required, whether the compiler can batch the work, and how many scans share one compilation. Hardware specifications alone predicted none of the three regimes found here.

---

## 01 — Summary of findings

<table>
<tr>
<td width="33%" valign="top"><h3>Regime I</h3><b>Controlled CNN scaling</b><br>The A100 is 1.15× faster at the base CNN width; at 8× width the TPU is <b>3.4× faster</b> at default precision and <b>7.5× faster</b> at "highest" (6-pass bf16 on the TPU, full FP32 on the A100). <sub>Measured, JAX; matched framework versions, each chip at its fastest batch size; width-8 weights were exported per job, not the shared files (§04).</sub></td>
<td width="33%" valign="top"><h3>Regime II</h3><b>Whole-brain segmentation</b><br>On six scans, the A100's best configurations are <b>1.1–4.0× faster</b> per brain at every agreement threshold. At a matched sliding-window batch on the pilot scan, the TPU is <b>1.27× faster</b> at ≤ 0.003% voxel disagreement. <sub>Measured; batch, stitching and arithmetic differ (§05).</sub></td>
<td width="33%" valign="top"><h3>Regime III</h3><b>Agreement-constrained architectures</b><br>At relative logit error below 1e-4 the TPU is faster on <b>SwinUNETR-48 (2.17×)</b> and <b>UNesT (1.74×)</b>, near-tied on SwinUNETR-24, and slower on three networks. At default precision the A100 is faster on all six. <sub>Measured, network only, batch 1.</sub></td>
</tr>
</table>

| | Key result | Evidence |
|---|---|---|
| Precision is a dial on agreement | On the TPU CNN, "high" cuts maximum error against float64 **176–239×** and "highest" **14,298–24,284×** vs default; no growth with width. | Measured |
| Stitching dominated the TPU pipeline | **58.4%** of profiled device time was stitching and weighting, **41.2%** the network; one MONAI argument cut latency **18.4%** with identical labels. | Measured |
| Cost depends on agreement and workload | At ≤ 0.003% disagreement the TPU's warm cost per scan is **17.6% lower**; with first-call overhead it is cheaper only from **137 scans** per compiled session. | Projected |

---

## 02 — Research problem and contributions

One 133-class FP32 output volume for one brain is 5.4 GB. Datasheets quote peak arithmetic, but 3D inference also spends time on memory traffic, layout, stitching, dispatch and compilation, and makes implicit precision choices. This project measures how they combine on a Cloud TPU v6e-1 and an NVIDIA A100, with an Apple M4 Pro CPU baseline; accelerators were up to 54.7× (TPU) and 65.3× (A100) faster than the CPU at their best observed, unmatched-precision settings.

1. **A reproducible benchmark** of matched JAX and PyTorch models on three platforms, with a pinned scan, host-synchronized timing, shared hash-verified weights in the December validation, and float64 or CPU FP32 references. November runs lack some of this coverage: their width-8 weights were not kept and their width sweeps ran no numerics above width 1.
2. **Three performance regimes** across width, architecture, precision, batch size and full-pipeline execution.
3. **A precision characterization** of what "default", "high" and "highest" compute on each chip.
4. **An XProf profile** locating the TPU bottleneck in stitching, and a one-argument fix (−18.4% latency).
5. **Agreement-constrained throughput and cost analyses** separating warm latency, first-call overhead and projected cost.
6. **A record of compiler behavior that changes results**: eager fallback, recompilation, cache reuse across precisions, compile failures.

---

## 03 — Experimental methodology

<p align="center"><img src="assets/figures/methodology.svg" width="860" alt="Workflow: OpenNeuro ds000114 T1 MRI, then preprocessing, then three workloads. Experiment 1, a controlled 3D CNN, runs JAX and PyTorch on TPU v6e-1, an A100-PCIe on a university computing cluster, an A100-SXM4 on Colab (early runs) and the M4 Pro CPU. Experiment 2, MONAI UNesT whole-brain segmentation, and Experiment 3, six networks on one 96-cubed window, run PyTorch on TPU v6e-1 and the A100-PCIe, with CPU FP32 references. Outputs: measured latency and agreement, derived throughput, projected cost."></p>

| | TPU | GPU | CPU |
|---|---|---|---|
| Hardware | Cloud TPU v6e-1 (1 chip) | A100-PCIE-40GB on USC's high-performance computing cluster, run by the USC Center for Advanced Research Computing (CARC) (primary); A100-SXM4 on Colab (early runs) | Apple M4 Pro, 14 cores |
| Software | JAX 0.12.1 · PyTorch 2.13.0 + TorchTPU 0.3.0 · MONAI 1.6.1 · libtpu 0.0.53 → 0.0.54 | JAX 0.12.1 · PyTorch 2.13.0 (Inductor) · MONAI 1.6.1 | float64 / FP32 references |

**Workloads:** a width-scalable 3D CNN on 10,000 patches of 32³; whole-brain UNesT segmentation of six T1 scans; six networks on one 96³ window.

**Controls.** One weight file for both frameworks; timers stop when the full output is on the host (a one-element copy in Experiment 3); randomized interleaved rounds; static shapes; clean compile caches per precision; versions and flags recorded for every run.

**Precision labels are not portable.** "FP32" describes tensor storage, not the arithmetic inside a matmul or convolution:

| Label | TPU v6e (FP32 tensors) | A100 (FP32 tensors, PyTorch) |
|---|---|---|
| default | 1 bf16 pass | TF32 convolutions, FP32 matmuls |
| "high" | 3 bf16 passes | TF32 convolutions and matmuls |
| "highest" | 6 bf16 passes (≈ FP32) | full FP32 |

<sub>Matmuls and convolutions only; under JAX on the A100, default and "high" both use TF32. Cross-chip comparisons are therefore also stated at agreement thresholds. Details: [DETAILS.md](docs/DETAILS.md).</sub>

---

## 04 — Regime I: controlled CNN scaling

<p align="center"><img src="assets/figures/cnn-width-scaling.svg" width="880" alt="Two panels of median milliseconds per 10,000 patches on a log scale. Left, historical Nov 19 sweep, TPU v6e-1 against Colab A100 with different software: default TPU 46.4, 52.8, 61.7, 90.6 ms and A100 39.6, 63.5, 120.4, 273.2 ms at widths 1, 2, 4, 8; highest TPU 60.7, 89.3, 135.4, 244.0 ms and A100 56.7, 155.7, 527.5, 1958.3 ms. Right, matched JAX versions, TPU against A100-PCIe at widths 1 and 8 only, with widths 2 and 4 marked not measured: A100 1.145 to 1.154 times faster at width 1 default; TPU 3.415 to 3.449 times faster at width 8 default, 1.885 to 1.909 at high and 7.497 to 7.610 at highest."></p>

<sub>Left: historical sweep against a Colab A100 on different software, not used for primary ratios. Right: matched JAX versions (same JAX version and benchmark code; backend compilers differ) on the A100-PCIe, which covers widths 1 and 8 only.</sub>

- **The ranking flips with width.** At 1× the A100 is 1.15× faster; at 8× the TPU is 3.42–3.45× faster at default, 1.88–1.91× at "high" and 7.50–7.61× at "highest" (two sessions per chip, each at its fastest batch).
- **Scaling differs.** 60× more work cost the TPU ~2× the time and the A100 ~7.7×. At width 1 the TPU spends ~31–34 of ~46 ms extracting patches ([trace provenance](results/cloud-v6e-20261119-width-e90a44e/PROFILES.md)); the crossover mechanism was not isolated.
- **Caveats.** No A100-PCIe data at 2× and 4×; historical width-8 weights were not kept, so these rows are not a shared-weight comparison.

<details>
<summary><b>Patches per second by width and precision</b></summary>

| Width | Precision | TPU v6e-1 | A100-PCIe | Faster |
|---|---|---:|---:|---|
| 1× | default | 215,147–215,629 | 246,856–248,304 | A100 1.15× |
| 1× | "high" | 195,885 | 243,488–245,750 | A100 1.24–1.26× |
| 1× | "highest" | 164,690–164,857 | 168,493–168,863 | A100 1.02–1.03× (near tie) |
| 8× | default | 110,365–110,401 | 32,011–32,313 | **TPU 3.42–3.45×** |
| 8× | "high" | 60,874 | 31,892–32,296 | **TPU 1.88–1.91×** |
| 8× | "highest" | 40,990–40,999 | 5,388–5,467 | **TPU 7.50–7.61×** (243.9 vs 1,829 ms) |

On the TPU, JAX is about 1.3× faster than compiled PyTorch at default ([Nov 18](results/cloud-v6e-20261118-8194d4e/)). Sources: [throughput analysis](results/throughput-analysis-20261206/), [TPU width sweep](results/cloud-v6e-20261119-width-e90a44e/), [Colab sweep](results/colab-a100-20261119-width/), [A100-PCIe run 1](results/carc-a100-20261130-459e320/), [run 2](results/carc-a100-20261203-459e320/), [CPU](results/cpu-20261117/), [gather study](results/cloud-v6e-20261120-gather-a47ffa8/).

</details>

---

## 05 — Regime II: whole-brain segmentation

MONAI's pretrained UNesT (87M parameters) labels 133 structures. The bundle is configured for 96³ inputs, so MONAI slides a 96³ region of interest across the volume (196 windows, overlap 0.7), weights each window by its default constant importance map (all ones), accumulates logits and weights in two full-volume buffers and divides them; our pipeline then takes the argmax.

<p align="center"><img src="assets/figures/wholebrain-thresholds.svg" width="880" alt="Bar chart of seconds per scan at three agreement thresholds. Panel A, six scans, best available configurations, TPU 1 window per batch and A100 4: TPU 12.26, 12.26 and 18.03 s against A100 3.09, 10.94 and 10.94 s. Panel B, pilot scan at matched batch of 1 window: TPU 12.34, 12.34 and 18.13 s against A100 3.42, 15.63 and 15.63 s, so the TPU is 1.27 times faster at the 0.003 percent threshold. Each bar is labelled with precision, windows per batch, stitching and worst-case voxels."></p>

- **Best available configurations favor the A100** across six scans: 3.97× at ≤ 0.03%, 1.12× at ≤ 0.003%, 1.65× at ≤ 20 voxels. The TPU runs one window per batch because the TorchTPU compile crashes at 4 and 8.
- **At matched batch** (one window, pilot scan) the TPU is 1.27× faster at ≤ 0.003%; stitching, arithmetic and compiler still differ, on one scan and session per chip.
- **On the TPU, "high" is the efficient setting:** ~100× fewer differing voxels than default for 1.5× the time.

<details>
<summary><b>The same numbers as tables</b></summary>

**Best available configurations, all six scans** (agreement = worst-scan count of label voxels that differ from the CPU FP32 output of the same scan; 10,223,616 voxels per scan):

| Max. voxel disagreement | TPU v6e-1 (1 window/batch) | A100 (4 windows/batch) | Faster |
|---|---:|---:|---|
| ≤ 0.03% | 12.26 s — "high", 240 voxels | 3.09 s — "high", 3,002 voxels | A100 3.97× |
| ≤ 0.003% | 12.26 s — "high", 240 voxels | 10.94 s — "highest", 8 voxels | A100 1.12× |
| ≤ 20 voxels | 18.03 s — "highest", 19 voxels | 10.94 s — "highest", 8 voxels | A100 1.65× |

**Pilot scan, matched sliding-window batch (1 window per batch on both chips):**

| Max. voxel disagreement | TPU v6e-1 | A100 | Faster |
|---|---:|---:|---|
| ≤ 0.03% | 12.34 s | 3.42 s | A100 3.61× |
| ≤ 0.003% | 12.34 s ("high") | 15.63 s ("highest") | **TPU 1.27×** |
| ≤ 20 voxels | 18.13 s | 15.63 s | A100 1.16× |

By label, the A100 is faster at default (3.49 vs 8.12 s), "high" (3.9×) and "highest" (1.6×), and at default agrees about 10× more closely with the CPU (0.015–0.023% vs 0.18–0.28% of voxels). Sources: [throughput analysis](results/throughput-analysis-20261206/), [TPU six-scan precision sweep](results/exp2-stitch-precision-20261126-459e320/), [A100 run 2](results/carc-a100-20261203-459e320/), [compile probe](results/exp2-unest-20261123-compile-5ecfed0/).

</details>

<sub>Agreement = worst-scan count of label voxels that differ from the CPU FP32 output of the same scan. It is computational reproducibility, not segmentation accuracy.</sub>

---

## 06 — Numerical precision and reproducibility

<p align="center"><img src="assets/figures/numerics-by-width.svg" width="880" alt="Two log-scale panels, maximum absolute error and relative L2 error against float64, at CNN widths 1, 2, 4 and 8. Default precision sits near 1e-2, high near 4e-5, highest near 5e-7, with no trend across widths; JAX circles and compiled PyTorch triangles overlap; PyTorch was not run at width 1 and its batch-10,000 runs failed. Hollow squares show historical A100 JAX run 2 at widths 1 and 8, near 1e-3 at default and high and 1e-6 at highest. A dashed line marks the 1e-3 patch threshold."></p>

**TPU validation with shared weights (Dec 7).** JAX (widths 1–8) and compiled PyTorch (widths 2–8) at three precisions and four batch sizes, against float64 from the same hash-verified weights; every successful configuration compared (48/48 JAX, 27/36 PyTorch).

| Precision | Max abs error vs float64 | Relative L2 | Patches with error > 1e-3 |
|---|---|---|---|
| "highest" | 3.5e-7 – 5.6e-7 | 8.33e-8 – 1.63e-7 | 0 |
| "high" | 3.4e-5 – 5.0e-5 | 1.53e-5 – 1.72e-5 | 0 |
| default | 7.0e-3 – 8.7e-3 | 2.6e-3 – 4.3e-3 | 8,681 – 8,831 |

- **Precision dominates width;** error does not grow with width. At default, the two frameworks' maximum errors against float64 differ by ≤ 0.7% (error metrics, not a direct output comparison).
- **Nine compile failures behind exit code 0:** every compiled-PyTorch batch-10,000 run failed with `BackendCompilerFailed`, cause undetermined.
- **The weight-export backend matters:** TPU-exported weights differ from the CPU export by up to 3.6e-7, the size of the "highest" error.

<details>
<summary><b>A100 numerics, batch-10,000 history and timing reproduction</b></summary>

- **A100 (historical run 2, re-validated offline).** At width 8, "highest" agrees with float64 to 1.3e-6 – 2.5e-6, default and "high" to 9.3e-4. With JAX, default and "high" outputs are byte-identical in 6 of 7 batch configurations; the exception, width 1 at batch 250, differs by at most 3.5e-4 with the same 1.12e-3 error against float64. Compiled PyTorch's default and "high" outputs differ at every batch size. Run 2's width-8 weights were not kept, so byte-identity to the shared weights cannot be established.
- **Batch 10,000 earlier.** Earlier sessions had compiled it for the configurations run then (widths 1–8 at default; widths 1 and 8 at "high" and "highest"); widths 2 and 4 at "high" and "highest" had not been run at that batch before. The Dec 7 session also used libtpu 0.0.54.
- **Timing reproduction.** The three JAX configurations compared with the Nov 19 sweep agree within 1% (for example width 8 "highest" 244.0 → 244.1 ms); other configurations were not compared. Compiled-PyTorch width 8 default measured 134.9, 280.1 and 216.9 ms on three dates.

Sources: [TPU width validation](results/cloud-v6e-20261207-width-validation-f3c3994/), [A100 width re-validation](results/carc-a100-width-revalidation-20261206/).

</details>

---

## 07 — Regime III: architecture-dependent performance

Six networks, network only, one 96³ window at batch 1 (five with fixed-seed random weights; UNesT with its trained weights):

<p align="center"><img src="assets/figures/architecture-ratios.svg" width="860" alt="Diverging bar chart, log scale, of which chip is faster per network. At FP32 default the A100 is faster on all six: SegResNet 4.73, SwinUNETR-12 1.36, SwinUNETR-24 1.11, SwinUNETR-48 1.04 near tie, UNETR 1.41, UNesT 1.24 times. Below relative L2 1e-4: A100 faster on SegResNet 1.93, SwinUNETR-12 1.48 and UNETR 1.24 times; TPU faster on SwinUNETR-24 1.06 (near tie), SwinUNETR-48 2.17 and UNesT 1.74 times."></p>

- **At default the A100 is faster on all six** (1.04–4.7×) and ~10× closer to the CPU output.
- **Below 1e-4 the ranking splits** (TPU "high" vs A100 "highest"; no evaluated A100 setting lies between TF32 and FP32): the TPU wins SwinUNETR-48 and UNesT.
- **FLOPs do not predict latency:** 14× FLOP range, 15–35 ms TPU range; the best case reaches ~3% of the 918 TFLOP/s bf16 peak (derived).

<details>
<summary><b>Per-network latency</b></summary>

| Network | GFLOPs / window | Default: TPU / A100 (ms) | Below 1e-4 rel. L2: TPU "high" / A100 "highest" (ms) | Faster below 1e-4 |
|---|---:|---|---|---|
| SegResNet | 126 | 33.5 / **7.1** | 61.2 / **31.7** | A100 1.93× |
| SwinUNETR-12 | 47 | 24.8 / **18.3** | 49.0 / **33.2** | A100 1.48× |
| SwinUNETR-24 | 171 | 26.2 / **23.6** | **50.7** / 53.6 | TPU 1.06× (near tie) |
| SwinUNETR-48 | 647 | 35.3 / **33.8** | **60.2** / 130.5 | **TPU 2.17×** |
| UNETR | 150 | 16.7 / **11.9** | 40.7 / **32.9** | A100 1.24× |
| UNesT | 465 | 22.1 / **17.9** | **44.3** / 77.0 | **TPU 1.74×** |

Sources: [throughput analysis](results/throughput-analysis-20261206/), [TPU pilot](results/arch-pilot-20261127-10c2263/), [A100 pilot](results/carc-a100-arch-pilot-20261203-10a1189/).

</details>

---

## 08 — Throughput and computational cost

<p align="center"><img src="assets/figures/throughput-cost.svg" width="900" alt="Three panels. a: measured first-call and warm latency per scan, log scale: TPU high 406 and 12.26 s, TPU highest 532 and 18.03 s, A100 high 23 and 3.09 s, A100 highest 38 and 10.94 s, with derived scans per hour 294, 200, 1,166 and 329. b: projected warm cost per 1,000 scans: TPU 9.19, 9.19, 13.52 dollars and A100 3.15, 11.16, 11.16 dollars at the three thresholds. c: projected compile-once cost per scan against workload size at the 0.003 percent threshold; the curves cross at 136.04 scans, and the TPU is cheaper from 137."></p>

| UNesT, six scans | First call (s) | Warm (s/scan) | Scans/hour (derived) |
|---|---:|---:|---:|
| TPU "high", 1/batch | 399.5–406.3 | 12.26 | 294 |
| TPU "highest", 1/batch | 523.4–532.3 | 18.03 | 200 |
| A100 "high", 4/batch | 22.5–23.1 | 3.09 | 1,166 |
| A100 "highest", 4/batch | 37.7–38.4 | 10.94 | 329 |

<sub>First call = compilation, tracing, cache lookups, allocation and one inference, not compile-only time. Warm = mean of the six per-scan warm medians; scans/hour = 3,600 / that mean (total scans / total median time), a derived rate, not a measured hour.</sub>

- **Projected cost = hourly price ($/h) × execution time (s) / 3,600**, at 2026-12-06 on-demand list prices (TPU v6e-1 $2.70/h; `a2-highgpu-1g` $3.67/h). A100-PCIe times are priced as an A2 (SXM4) VM on which nothing ran; these are projections, not expenditure.
- **At ≤ 0.003%** the TPU is 1.12× slower but 17.6% cheaper per warm scan; at the other two thresholds the A100 is cheaper.
- **Amortization decides it.** If one uninterrupted process compiles once and reuses the program for *n* scans, the TPU becomes cheaper from **137 scans** (crossover 136.04), at the dated prices and the configurations selected at ≤ 0.003% (TPU "high" at 1 window per batch; A100 "highest" at 4). If every scan recompiles, the TPU is 7.8–12.9× more expensive. No run processed 137 scans.

<details>
<summary><b>Cost tables and exclusions</b></summary>

| Max. voxel disagreement | TPU per 1,000 scans (warm) | A100 per 1,000 scans (warm) | Cheaper |
|---|---:|---:|---|
| ≤ 0.03% | $9.19 | $3.15 | A100 (65.7% lower) |
| ≤ 0.003% | $9.19 | $11.16 | **TPU (17.6% lower)**, although 1.12× slower |
| ≤ 20 voxels | $13.52 | $11.16 | A100 (17.5% lower) |

Compile-once cost of *n* scans ($) = price ($/h) × [first call (s) + (*n* − 1) × warm (s)] / 3,600. In Experiment 1 the TPU is cheaper per patch in every matched-JAX-version row. Costs exclude data loading, preprocessing, storage, networking and idle time. Sources: [throughput analysis](results/throughput-analysis-20261206/), [cost analysis](results/cost-analysis-20261206/).

</details>

---

## 09 — Profiling and stitching optimization

<p align="center"><img src="assets/figures/unest-profile-breakdown.svg" width="880" alt="Stacked bar of TPU device time per volume, 9,884 ms, for the original UNesT pipeline: compiled network 41.2 percent, full-accumulator copies 35.0 percent, window adds 21.6 percent, constant weighting multiply (MONAI default, weight 1) 1.75 percent, final operations 0.36 percent. Stitching is 56.6 percent, 58.4 percent with weighting. Inside the network: convolution fusion 45.7, data formatting 26.8 and loop fusion 25.0 percent. The profile predates the buffered-stitching fix."></p>

An XProf trace of compiled UNesT on the TPU (input: a synthetic random volume with the pilot scan's shape, not the MRI; FP32 default, 1 window per batch, MONAI default stitching, before the fix) attributes **41.2%** of device time to the network, **56.6%** to stitching and **1.75%** to MONAI's constant-weight multiply (weight 1, not Gaussian).

- **Why stitching dominated.** The logits accumulator is **5.44 GB**. The compiled HLO for each window's stitching includes a full copy of the accumulator and full-shape dynamic-update-slices, measured at ~28.5 ms per window against ~0.6 ms to move the bytes one window touches (arithmetic estimate). Bytes actually moved are inferred, not measured.
- **Busy is not efficient.** Duty cycle was 99.1%; MXU utilization was not measurable. XProf classifies 89.2% of network time as HBM-bound, but estimated traffic is a third of peak: saturation is not established.
- **The fix.** `buffer_steps=1` in `sliding_window_inference` cut measured latency on the real pilot scan by **18.4%** (9.94 → 8.11 s), 18.4–18.8% on all six scans, with identical labels. The fixed path was not re-profiled.

<details>
<summary><b>Compiler behavior that changed results</b></summary>

- Dynamic-shape TorchTPU graphs were 1.7–380× slower than static ones; storage-offset guards forced recompilation and then a silent eager fallback.
- PyTorch's on-disk compile cache reused a program compiled at one matmul precision in a later process at another, silently producing default-precision results; recipes now clear caches per precision.
- The whole-network UNesT compile crashes at 4 windows per batch; nine batch-10,000 compiles failed on Dec 7.
- Cost-model estimates inside the network: ≈ 25.1 TFLOP/s (2.65% of XProf's 946.7 TFLOP/s roofline denominator) and ≈ 545 GB/s.

Sources: [UNesT profile](results/exp2-profile-20261125-d1ac7e0/), [stitching study](results/exp2-stitch-20261125-8f459e9/), [six-scan stitching](results/exp2-stitch-scans-20261125-899564e/), [dynamic-shape diagnostics](results/cloud-v6e-20261116-78ea3d2/), [precision-cache probe](results/exp2-stitch-precision-20261126-459e320/).

</details>

---

## 10 — Hypotheses and assessments

| Hypothesis | Finding | Assessment |
|---|---|---|
| Accelerators substantially outperform the CPU. | 54.7× (TPU), 65.3× (A100) at best observed settings; arithmetic differs. | **Supported** |
| The TPU matches or exceeds the A100. | A100 faster at 1× CNN width; TPU 3.4–7.5× faster at 8×; TPU faster on 2 of 6 networks below 1e-4 error. | **Workload-dependent** |
| TPU advantages carry over to a pretrained whole-brain model. | A100 1.12–3.97× faster in every six-scan best-available comparison; TPU faster only at matched batch on the pilot at ≤ 0.003%. | **Not supported**; **conditional** at matched batch |
| JAX outperforms PyTorch on the TPU. | ~1.3× faster at default; close at "highest"; JAX completed every Dec 7 configuration. | **Supported** at default |
| Default precision differs across platforms. | TPU default error ~7× (CNN, JAX) to ~10× (UNesT, pilot, PyTorch) the A100's. | **Supported** for the models tested |
| Numerical error grows with model width. | No systematic growth across widths 1–8 at any precision on the TPU. | **Not supported** |
| FLOPs predict latency. | 14× FLOP range, 15–35 ms TPU latency range; ~3% of peak. | **Not supported** |

---

## 11 — Conclusions

1. **Regime matters more than chip.** The A100 won small, low-intensity work and the best-available whole-brain pipeline; the TPU won wide convolutions and heavy networks when close agreement with FP32 was required.
2. **Compare at an agreement threshold, not a precision label.** "FP32" meant 1, 3 or 6 bf16 passes on the TPU and TF32 or full FP32 on the A100; the ranking changed with the threshold.
3. **Data movement and execution strategy, not arithmetic, dominated the TPU pipeline's time.** Stitching took more device time than the network, the evidence does not establish HBM saturation, and a one-argument change cut measured latency by 18.4%.
4. **Compilation is a first-class cost.** A 400–530 s first call makes the TPU projected-cheaper only after about 137 scans at the middle threshold; compiler limits, not hardware, set its UNesT batch size.
5. **Reproducibility needs explicit controls.** Pinned hashes, clean caches, explicit precision settings and float64 references exposed silent precision reuse, lost artifacts and failed compiles behind exit code 0.

---

## 12 — Limitations and future work

**Main limitations:** agreement is with computational references, not expert labels, on scans not registered to the bundle's MNI305 space; one chip of each kind and one session per configuration in Experiments 2 and 3; one TPU profile, on a synthetic input; no A100 data at CNN widths 2 and 4 with shared weights or with matched whole-brain stitching.

<details>
<summary><b>All limitations</b></summary>

| Category | Limitation |
|---|---|
| Clinical scope | No clinical accuracy, validity or suitability is claimed. Agreement is with CPU computations of the same model. Six non-skull-stripped T1 scans from one public dataset. The UNesT bundle's documentation says input should be registered to MNI305 space before inference; this study applied the bundle's own intensity normalization but did not register the scans, so its label maps are not representative of the model's intended accuracy. |
| Hardware | One TPU v6e-1 and one A100 40 GB (PCIe on the university cluster; SXM4 on Colab). Results may not transfer to other generations or multi-chip systems. |
| Sessions | Experiments 2 and 3 have one session per chip and configuration. Compiled-PyTorch TPU timings varied up to about 2× between sessions. |
| Comparability | Six-scan whole-brain comparisons use different windows per batch; the matched-batch comparison is pilot-only and still differs in stitching, arithmetic and compiler. |
| Experiment 1 | Random-weight CNN; matched-JAX-version A100 data exist only at widths 1 and 8. Historical width-8 weight files were not kept. |
| Experiment 3 | Network only, batch 1; five of six networks have random weights. |
| Profiling | One TPU profile, on a synthetic input of the pilot scan's shape, captured before the stitching fix. No A100 profile. MXU utilization not measured; bandwidth is a cost-model estimate. |
| Timing | First-call overhead is not compile-only time; compile caches were not fully controlled. |
| Cost | Projections from a dated list-price snapshot; A100 PCIe timings priced as A2 SXM4; no actual expenditure; untimed steps excluded. |
| Software | libtpu changed between sessions (0.0.53, 0.0.53.1, 0.0.53.2, 0.0.54); its effect is not isolated. Causes of the Dec 7 compile failures are unknown; one console log was lost. |

</details>

**Future work:** A100 validation at widths 2 and 4 and a matched-stitching whole-brain comparison; memory-aware stitching; layout work on the full-resolution convolutions; A100 and buffered-path profiling; newer accelerators and more datasets.

---

## 13 — Reproduction, repository and references

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[jax,torch,dev]"
pytest
mri-bench reference --num-patches 1000
mri-bench bench --framework jax --device cpu --num-patches 1000 --batch-sizes 250 1000
mri-bench compare
```

<sub>Python 3.10+ (native arm64 on Apple Silicon). The pilot scan downloads into `data/` on first use (about 40 MB) and is verified against its pinned SHA-256. Accelerator recipes: [`scripts/cloud/`](scripts/cloud/) and [`scripts/carc/`](scripts/carc/). Methods, timing boundaries and full results: [docs/DETAILS.md](docs/DETAILS.md). Claim sources: [docs/CLAIMS.md](docs/CLAIMS.md).</sub>

<details>
<summary><b>Regenerating analyses and figures; repository layout</b></summary>

```bash
python scripts/throughput_analysis.py   # regenerates results/throughput-analysis-20261206/
python scripts/cost_analysis.py         # regenerates results/cost-analysis-20261206/
python scripts/figures/make_figures.py  # regenerates the quantitative figures in assets/figures/
```

```text
src/mri_tpu_bench/   benchmark package: data, weights, JAX/PyTorch models, timing, numerics,
                     segmentation (seg.py), architecture pilot (arch.py), throughput, cost, CLI
scripts/cloud/       Cloud TPU recipes          scripts/carc/   USC cluster A100 jobs
results/             one folder per session or analysis, each with a README (raw arrays git-ignored)
assets/              README figures             docs/           detailed methods and claim sources
tests/               CPU-only pytest suite
```

</details>

<details>
<summary><b>References</b></summary>

- Gorgolewski KJ, Storkey A, Bastin ME, Whittle IR, Wardlaw JM, Pernet CR. *A test-retest fMRI dataset for motor, language and spatial attention functions* ([PMC3641991](http://www.ncbi.nlm.nih.gov/pmc/articles/PMC3641991/)). Dataset: [OpenNeuro ds000114](https://openneuro.org/datasets/ds000114), doi:10.18112/openneuro.ds000114.v1.0.2, CC0.
- MONAI Consortium, *wholeBrainSeg_Large_UNEST_segmentation*, bundle version 0.2.7, Apache-2.0: [Hugging Face tag 0.2.7](https://huggingface.co/MONAI/wholeBrainSeg_Large_UNEST_segmentation/tree/0.2.7) and [Model Zoo at commit 55fc1da](https://github.com/Project-MONAI/model-zoo/tree/55fc1da849a70ed35d2900561429c042a86d65de/models/wholeBrainSeg_Large_UNEST_segmentation); weights pinned by SHA-256 in `seg.py`. The bundle cites Yu et al., arXiv:2203.02430 (2022); Zhang et al., AAAI 2022; Huo et al., *NeuroImage* 194 (2019).
- [Cloud TPU v6e](https://docs.cloud.google.com/tpu/docs/v6e) and [Cloud TPU pricing](https://cloud.google.com/tpu/pricing).
- TorchTPU: [numerical precision](https://torchtpu.readthedocs.io/en/latest/numerical_precision/), [Introducing TorchTPU](https://pytorch.org/blog/introducing-torchtpu/).
- [MONAI](https://github.com/Project-MONAI/MONAI) 1.6.1 and [XProf](https://github.com/openxla/xprof).

</details>

<sub>All quantitative figures are generated from committed results (the hero from hash-verified local arrays listed in [SOURCES.md](assets/figures/SOURCES.md)); [docs/CLAIMS.md](docs/CLAIMS.md) maps every quantitative claim to its source, conditions and evidence type.</sub>
