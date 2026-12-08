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

> **Research question.** How do hardware architecture and software execution strategies affect the latency, throughput, computational cost and numerical reproducibility of 3D brain MRI inference?
>
> **Short answer.** No accelerator wins everywhere. Which chip is faster or cheaper depends on how much arithmetic the model does per byte it moves, on the numerical agreement the application needs, on whether the compiler can batch the work, and on how many scans share one compilation. Hardware specifications alone did not predict any of the three regimes found here.

---

## 01 — Summary of findings

<table>
<tr>
<td width="33%" valign="top"><h3>Regime I</h3><b>Controlled CNN scaling</b><br>The A100 is 1.15× faster at the base CNN width; at 8× width the TPU is <b>3.4× faster</b> at default precision and <b>7.5× faster</b> at "highest" (6-pass bf16 on the TPU, full FP32 on the A100). <sub>Measured, JAX; matched framework versions, each chip at its fastest batch size; width-8 weights were exported per job, not the shared files (§04).</sub></td>
<td width="33%" valign="top"><h3>Regime II</h3><b>Whole-brain segmentation</b><br>On six scans, the A100's best configurations are <b>1.1–4.0× faster</b> per brain at every agreement threshold. At a matched sliding-window batch on the pilot scan, the TPU is <b>1.27× faster</b> at ≤ 0.003% voxel disagreement. <sub>Measured; batch, stitching and arithmetic differ (§05).</sub></td>
<td width="33%" valign="top"><h3>Regime III</h3><b>Agreement-constrained architectures</b><br>At relative logit error below 1e-4 the TPU is faster on <b>SwinUNETR-48 (2.17×)</b> and <b>UNesT (1.74×)</b>, near-tied on SwinUNETR-24, and slower on three networks. At default precision the A100 is faster on all six. <sub>Measured, network only, batch 1.</sub></td>
</tr>
</table>

| | Key result | Evidence type |
|---|---|---|
| Accelerators vs CPU | Best observed: **54.7×** (TPU) and **65.3×** (A100) faster than the Apple M4 Pro CPU, 2.56 s vs 46.8 ms and 39.2 ms per 10,000 patches. The accelerators ran at default precision, the CPU in full FP32. | Measured (best observed, not matched precision) |
| Precision is a dial on agreement | For the CNN on the TPU (JAX and compiled TorchTPU, matmuls and convolutions), "high" cuts the maximum error against a float64 reference **176–239×** and "highest" **14,298–24,284×** relative to default, with no systematic growth in numerical error across the tested CNN widths (1–8). | Measured (Dec 7 validation, shared weights) |
| Stitching, not the network, dominated the profiled TPU pipeline | **58.4%** of TPU device time went to sliding-window stitching and its constant-weight multiply, **41.2%** to the network. One MONAI argument then cut measured end-to-end latency on the pilot scan by **18.4%** (9.94 s → 8.11 s) with identical labels. | Measured (XProf and stitching study, Nov 25) |
| Cost depends on agreement and workload size | At ≤ 0.003% voxel disagreement the TPU's projected warm cost per scan is **17.6% lower** despite being slower; counting first-call overhead, it becomes cheaper only from **137 scans** per compiled session. | Projected (list prices, 2026-12-06) |

---

## 02 — Research problem and contributions

Volumetric MRI models move large tensors: a single 133-class output volume for one brain is 5.4 GB in FP32. Accelerator datasheets quote peak arithmetic rates, but 3D inference pipelines also spend time on memory traffic, data layout, sliding-window stitching, host dispatch and compilation, and they make implicit choices about arithmetic precision. This project asks how those factors combine on two very different accelerators — a Google Cloud TPU v6e-1 (systolic matrix units, XLA compilation) and an NVIDIA A100 40 GB (CUDA cores and Tensor Cores) — with an Apple M4 Pro CPU as the baseline.

**Contributions**

1. A reproducible inference benchmark that runs matched JAX and PyTorch models on three platforms, with a pinned input scan, explicit host synchronization in every timed call, shared hash-verified weights in the December validation, and float64 or CPU FP32 reference outputs for the agreement results reported here. Historical runs do not all have this coverage: the November width-8 weights were exported per job and not kept, and the November width sweeps on the TPU and on Colab ran no numerics comparison above width 1 (§04, §06).
2. Three performance regimes, measured across model width, network architecture, precision setting, batch size and full-pipeline execution.
3. A numerical-precision characterization of both chips: what "default", "high" and "highest" actually compute, how far each is from a float64 reference, and why identical labels are not identical arithmetic.
4. An XProf profile of the TPU whole-brain pipeline that located the bottleneck in stitching, and a one-argument change that reduced measured end-to-end latency by 18.4%.
5. Agreement-constrained throughput and cost analyses that separate warm latency, first-call overhead, compilation amortization and projected cloud cost.
6. A record of compiler behavior that changes results — silent eager fallback, recompilation, dynamic-shape slowdowns, a compiled program reused across precision settings, and compile failures.

---

## 03 — Experimental methodology

<p align="center"><img src="assets/figures/methodology.svg" width="860" alt="Workflow: OpenNeuro ds000114 T1 MRI, then preprocessing, then three workloads. Experiment 1, a controlled 3D CNN, runs JAX and PyTorch on TPU v6e-1, an A100-PCIe on a university computing cluster, an A100-SXM4 on Colab (early runs) and the M4 Pro CPU. Experiment 2, MONAI UNesT whole-brain segmentation, and Experiment 3, six networks on one 96-cubed window, run PyTorch on TPU v6e-1 and the A100-PCIe, with CPU FP32 references. Outputs: measured latency and agreement, derived throughput, projected cost."></p>

| | TPU | GPU | CPU |
|---|---|---|---|
| Hardware | Cloud TPU v6e-1 (1 chip), us-east5-b; asia-northeast1-b for Experiment 3 | A100-PCIE-40GB on USC's high-performance computing cluster, run by the USC Center for Advanced Research Computing (CARC) (primary); A100-SXM4 on Colab (early, supporting) | Apple M4 Pro, 14 cores |
| Software | JAX 0.12.1 · PyTorch 2.13.0 + TorchTPU 0.3.0 · MONAI 1.6.1 · libtpu 0.0.53 → 0.0.54 across sessions | JAX 0.12.1 · PyTorch 2.13.0 (`torch.compile`, Inductor) · MONAI 1.6.1 | JAX, PyTorch (float64 references) |

**Controls.** Both frameworks load the same weight file and compute the same CNN (`tests/test_equivalence.py` checks agreement within 1e-5). Experiments 1 and 2 time each call until its full output is on the host (all 10,000 CNN outputs; the whole-volume label map); Experiment 3 ends each timed call with a one-element copy to the host as its synchronization point. Experiment 1 interleaves configurations in randomized rounds; each `bench` call is its own process; static shapes are used for `torch.compile`; precision-specific TorchTPU runs use clean compile caches. Every run records versions, device and flags in `run.json`.

**Precision labels are not portable.** "FP32" describes tensor storage, not the arithmetic inside a matmul or convolution:

| Label | TPU v6e (FP32 tensors) | A100 (FP32 tensors) |
|---|---|---|
| default | 1 bf16 pass | TF32 convolutions (cuDNN default), FP32 matmuls |
| "high" | 3 bf16 passes | TF32 convolutions and matmuls |
| "highest" | 6 bf16 passes (≈ FP32) | full FP32, no TF32 |

<sub>These labels set the arithmetic of matrix multiplications and convolutions only; they say nothing about other operations. TPU column: XLA's precision setting for FP32 operands, under JAX and TorchTPU alike. A100 column: PyTorch settings as recorded in each run; under JAX on the A100, default and "high" both use TF32. Each precision claim below is stated for the framework, backend and operations it was measured on.</sub>

Every cross-chip comparison is therefore stated at a **numerical-agreement threshold** as well as by label.

---

## 04 — Regime I: controlled CNN scaling

<p align="center"><img src="assets/figures/cnn-width-scaling.svg" width="880" alt="Two panels of median milliseconds per 10,000 patches on a log scale. Left, historical Nov 19 sweep, TPU v6e-1 against Colab A100 with different software: default TPU 46.4, 52.8, 61.7, 90.6 ms and A100 39.6, 63.5, 120.4, 273.2 ms at widths 1, 2, 4, 8; highest TPU 60.7, 89.3, 135.4, 244.0 ms and A100 56.7, 155.7, 527.5, 1958.3 ms. Right, matched JAX versions, TPU against A100-PCIe at widths 1 and 8 only, with widths 2 and 4 marked not measured: A100 1.145 to 1.154 times faster at width 1 default; TPU 3.415 to 3.449 times faster at width 8 default, 1.885 to 1.909 at high and 7.497 to 7.610 at highest."></p>

<sub>Left: historical sweep, TPU and Colab A100 on different software, not used for primary ratios. Right: the matched-JAX-version A100-PCIe comparison, which covers widths 1 and 8 only; widths 2 and 4 were not measured on the A100-PCIe, a limitation of this comparison.</sub>

**Matched framework versions on both chips** (JAX 0.12.1; TPU v6e-1 vs A100-PCIe; patches per second at each configuration's fastest batch size; ranges span two TPU sessions and two A100-PCIe jobs). "Matched JAX versions" here means the same JAX version and benchmark code, not identical backend compilers (XLA:TPU with libtpu vs XLA:GPU with CUDA) and not necessarily the same batch size: at 8× "high", for example, the TPU's fastest batch was 250 and the A100's 1,000–2,000. The historical width-8 rows are therefore neither a fully shared-weight nor a matched-batch comparison.

| Width | Precision | TPU v6e-1 | A100-PCIe | Faster |
|---|---|---:|---:|---|
| 1× | default | 215,147–215,629 | 246,856–248,304 | A100 1.15× |
| 1× | "high" | 195,885 | 243,488–245,750 | A100 1.24–1.26× |
| 1× | "highest" | 164,690–164,857 | 168,493–168,863 | A100 1.02–1.03× (near tie) |
| 8× | default | 110,365–110,401 | 32,011–32,313 | **TPU 3.42–3.45×** |
| 8× | "high" | 60,874 | 31,892–32,296 | **TPU 1.88–1.91×** |
| 8× | "highest" | 40,990–40,999 | 5,388–5,467 | **TPU 7.50–7.61×** (243.9 vs 1,829 ms) |

- **What changes with width.** 60× more parameters and FLOPs cost the TPU about 2× the time at default precision, but cost the A100 about 7.7×. At width 1 the TPU spends a fixed ~31–34 ms of its ~46 ms on extracting patches from the volume (XProf traces from the Nov 19 width sweep; [provenance](results/cloud-v6e-20261119-width-e90a44e/PROFILES.md)), which no batched-gather variant removed ([gather study](results/cloud-v6e-20261120-gather-a47ffa8/)). The extraction overhead and the scaling are measured; the mechanism behind the crossover, including why the TPU's time grows so slowly with width, was not isolated.
- **Where the crossover lies.** In the Colab sweep the TPU leads from 2× width. The matched-JAX-version A100-PCIe runs cover only 1× and 8×; the A100-PCIe was not measured at 2× and 4×, so where the crossover falls on it is not established.
- **PyTorch at 1× width** follows JAX: A100 1.29–1.35× faster at default, 1.23× at "highest". On the TPU, JAX is about 1.3× faster than compiled PyTorch at default precision ([Nov 18](results/cloud-v6e-20261118-8194d4e/)).
- **Weight provenance.** The historical 8× weights were exported inside each job and were not kept, so the historical width-8 outputs cannot be proven byte-identical to the shared weights used in the Dec 7 validation; their float64 agreement at "highest" (≤ 2.5e-6) is consistent with them (§06).

*Sources: [throughput analysis](results/throughput-analysis-20261206/) (`exp1_comparison.csv`), [TPU width sweep](results/cloud-v6e-20261119-width-e90a44e/), [Colab width sweep](results/colab-a100-20261119-width/), [A100-PCIe run 1](results/carc-a100-20261130-459e320/), [A100-PCIe run 2](results/carc-a100-20261203-459e320/), [CPU](results/cpu-20261117/).*

---

## 05 — Regime II: whole-brain segmentation

MONAI's pretrained UNesT (87M parameters) segments each scan into 133 structures. The bundle is configured for 96³ inputs, so MONAI's sliding-window inference runs it on a 96³ region of interest (ROI) that slides across the volume (196 overlapping windows at overlap 0.7). MONAI weights each window's prediction with its default constant importance map (all ones; no `mode` is passed), accumulates the weighted logits and the weights in two full-volume buffers, and divides one by the other. Our pipeline then takes the argmax over the 133 channels to produce the label map (`seg.py`).

<p align="center"><img src="assets/figures/wholebrain-thresholds.svg" width="880" alt="Bar chart of seconds per scan at three agreement thresholds. Panel A, six scans, best available configurations, TPU 1 window per batch and A100 4: TPU 12.26, 12.26 and 18.03 s against A100 3.09, 10.94 and 10.94 s. Panel B, pilot scan at matched batch of 1 window: TPU 12.34, 12.34 and 18.13 s against A100 3.42, 15.63 and 15.63 s, so the TPU is 1.27 times faster at the 0.003 percent threshold. Each bar is labelled with precision, windows per batch, stitching and worst-case voxels."></p>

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

</details>

- **These are practical best-available comparisons, not hardware-only ones.** The TPU runs one window per batch because the whole-network TorchTPU compile crashes at 4 and 8 windows per batch ([compile probe](results/exp2-unest-20261123-compile-5ecfed0/)); the A100's advantage at 4 is real and available.
- **The matched-batch row still differs** in stitching (TPU buffered, A100 MONAI default), precision arithmetic (3 bf16 passes vs full FP32) and compiler stack, and it rests on one scan and one session per chip.
- **By label**, the A100 is faster at default (3.49 vs 8.12 s, 2.3×), "high" (3.9×) and "highest" (1.6×). At default the A100 also agrees about 10× more closely with the CPU (0.015–0.023% vs 0.18–0.28% of voxels).
- **On the TPU, "high" is the efficient setting**: it cuts voxel disagreement about 100× (to 0.0014–0.0023%) for 1.5× the time.

*Agreement with a CPU reference is computational reproducibility, not segmentation accuracy. Sources: [throughput analysis](results/throughput-analysis-20261206/) (`exp2_comparison.csv`), [TPU six-scan precision sweep](results/exp2-stitch-precision-20261126-459e320/), [A100 run 2](results/carc-a100-20261203-459e320/).*

---

## 06 — Numerical precision and reproducibility

<p align="center"><img src="assets/figures/numerics-by-width.svg" width="880" alt="Two log-scale panels, maximum absolute error and relative L2 error against float64, at CNN widths 1, 2, 4 and 8. Default precision sits near 1e-2, high near 4e-5, highest near 5e-7, with no trend across widths; JAX circles and compiled PyTorch triangles overlap; PyTorch was not run at width 1 and its batch-10,000 runs failed. Hollow squares show historical A100 JAX run 2 at widths 1 and 8, near 1e-3 at default and high and 1e-6 at highest. A dashed line marks the 1e-3 patch threshold."></p>

**TPU validation with shared weights (Dec 7, 2026).** JAX at widths 1, 2, 4 and 8 and compiled PyTorch at widths 2, 4 and 8, each at three precisions and four batch sizes, against float64 CPU references built from the same SHA-256-verified weight files:

| Precision | Max. abs. error vs float64 | Relative L2 | Patches with error > 1e-3 (of 10,000) |
|---|---|---|---|
| "highest" | 3.5e-7 – 5.6e-7 | 8.33e-8 – 1.63e-7 | 0 |
| "high" | 3.4e-5 – 5.0e-5 | 1.53e-5 – 1.72e-5 | 0 |
| default | 7.0e-3 – 8.7e-3 | 2.6e-3 – 4.3e-3 | 8,681 – 8,831 |

- **48 of 48 JAX configurations succeeded; 27 of 36 compiled-PyTorch configurations succeeded.** All nine compiled-PyTorch runs at batch 10,000 failed with `BackendCompilerFailed` (cause not determined); in earlier sessions, batch 10,000 had compiled for the configurations run then (widths 1–8 at default; widths 1 and 8 at "high" and "highest"), but widths 2 and 4 at "high" and "highest" had not been run at that batch before. The process exit codes were all 0 — success was established from each run's records, not the exit code.
- **Precision dominates width.** Default/"high" error ratios are 176–239× (max abs) and default/"highest" 14,298–24,284×. Error does not grow systematically with width; at default, width 8 has the smallest max abs error. At default, the maximum absolute errors of JAX and compiled PyTorch against the common float64 reference differ by at most 0.7% at matching width, precision and batch; this compares error metrics, not the two frameworks' output arrays directly.
- **Weights.** The job verified the shared weight hashes before any benchmark ran. Weights re-exported on the TPU itself differ from the shared CPU export by up to 3.6e-7, so the backend that exports weights matters at this level.
- **Timing reproduced.** JAX timings match the Nov 19 sweep within 1% (for example, width 8 "highest" 244.0 → 244.1 ms). Compiled-PyTorch timings vary across sessions (width 8 default: 134.9, 280.1 and 216.9 ms on three dates). This session used libtpu 0.0.54 instead of 0.0.53.x; that change has not been isolated.

**A100 (historical run 2, re-validated offline).** At width 8, "highest" agrees with float64 to 1.3e-6 – 2.5e-6, and default/"high" to 9.3e-4. With JAX, default and "high" outputs are byte-identical in 6 of 7 batch configurations (the exception is width 1 at batch 250, which differs by at most 3.5e-4 but has the same 1.12e-3 error against float64) — consistent with JAX using TF32 at both labels. This does **not** hold for compiled PyTorch, whose default and "high" outputs differ at every batch size. Run 2's own width-8 weight file was not kept, so historical byte-identity cannot be established.

*Sources: [TPU width validation](results/cloud-v6e-20261207-width-validation-f3c3994/), [A100 width re-validation](results/carc-a100-width-revalidation-20261206/).*

---

## 07 — Regime III: architecture-dependent performance

Six network configurations, network only, one 96³ window at batch 1 (five use fixed-seed random weights; UNesT uses its trained weights):

<p align="center"><img src="assets/figures/architecture-ratios.svg" width="860" alt="Diverging bar chart, log scale, of which chip is faster per network. At FP32 default the A100 is faster on all six: SegResNet 4.73, SwinUNETR-12 1.36, SwinUNETR-24 1.11, SwinUNETR-48 1.04 near tie, UNETR 1.41, UNesT 1.24 times. Below relative L2 1e-4: A100 faster on SegResNet 1.93, SwinUNETR-12 1.48 and UNETR 1.24 times; TPU faster on SwinUNETR-24 1.06 (near tie), SwinUNETR-48 2.17 and UNesT 1.74 times."></p>

| Network | GFLOPs / window | Default: TPU / A100 (ms) | Below 1e-4 rel. L2: TPU "high" / A100 "highest" (ms) | Faster below 1e-4 |
|---|---:|---|---|---|
| SegResNet | 126 | 33.5 / **7.1** | 61.2 / **31.7** | A100 1.93× |
| SwinUNETR-12 | 47 | 24.8 / **18.3** | 49.0 / **33.2** | A100 1.48× |
| SwinUNETR-24 | 171 | 26.2 / **23.6** | **50.7** / 53.6 | TPU 1.06× (near tie) |
| SwinUNETR-48 | 647 | 35.3 / **33.8** | **60.2** / 130.5 | **TPU 2.17×** |
| UNETR | 150 | 16.7 / **11.9** | 40.7 / **32.9** | A100 1.24× |
| UNesT | 465 | 22.1 / **17.9** | **44.3** / 77.0 | **TPU 1.74×** |

- **At default precision the A100 is faster on all six** (1.04–4.7×; SwinUNETR-48's 1.04× is a near tie), and about 10× closer to the CPU output (relative L2 5–9e-4 vs 5–8e-3).
- **Below 1e-4 the comparison changes** because, among the A100 settings evaluated here, none lies between TF32 and full FP32, while the TPU's 3-pass "high" suffices. Below 1e-3, the A100 is faster on all six (2.0–8.6×).
- **FLOPs do not predict latency.** FLOPs vary 14× across the six configurations, yet TPU time per window spans only 15–35 ms at default; UNETR is the fastest network with 3× the FLOPs of SwinUNETR-12. Dividing FLOP counts (PyTorch `FlopCounterMode`) by measured time, the best TPU case reaches about 3% of the published v6e bf16 peak of 918 TFLOP/s — a derived estimate, not a hardware-counter measurement.

*Sources: [throughput analysis](results/throughput-analysis-20261206/) (`exp3_by_threshold.csv`, `exp3_by_label.csv`), [TPU pilot](results/arch-pilot-20261127-10c2263/), [A100 pilot](results/carc-a100-arch-pilot-20261203-10a1189/).*

---

## 08 — Throughput and computational cost

**Warm latency is not the whole cost.** The first call in a fresh process includes compilation, tracing, cache lookups, first-touch allocation and one full inference; it is first-call overhead, not compile-only time.

| UNesT, six scans | First call (s) | Warm (s/scan) | Equivalent sequential scans/hour (derived) |
|---|---:|---:|---:|
| TPU "high", 1/batch | 399.5–406.3 | 12.26 | 294 |
| TPU "highest", 1/batch | 523.4–532.3 | 18.03 | 200 |
| A100 "high", 4/batch | 22.5–23.1 | 3.09 | 1,166 |
| A100 "highest", 4/batch | 37.7–38.4 | 10.94 | 329 |

<sub>Warm s/scan is the mean of the six per-scan warm medians; scans per hour = 3,600 / that mean, which equals total scans divided by total median processing time. It is a derived rate, not a measured sustained hour of work.</sub>

<p align="center"><img src="assets/figures/throughput-cost.svg" width="900" alt="Three panels. a: measured first-call and warm latency per scan, log scale: TPU high 406 and 12.26 s, TPU highest 532 and 18.03 s, A100 high 23 and 3.09 s, A100 highest 38 and 10.94 s, with derived scans per hour 294, 200, 1,166 and 329. b: projected warm cost per 1,000 scans: TPU 9.19, 9.19, 13.52 dollars and A100 3.15, 11.16, 11.16 dollars at the three thresholds. c: projected compile-once cost per scan against workload size at the 0.003 percent threshold; the curves cross at 136.04 scans, and the TPU is cheaper from 137."></p>

**Projected cost** (Google Cloud on-demand list prices, us-east1, snapshot of 2026-12-06: TPU v6e-1 $2.70/h; `a2-highgpu-1g` $3.67/h — the TPU's hourly price is 0.735 of the A100's):

| Max. voxel disagreement | TPU per 1,000 scans (warm) | A100 per 1,000 scans (warm) | Cheaper |
|---|---:|---:|---|
| ≤ 0.03% | $9.19 | $3.15 | A100 (65.7% lower) |
| ≤ 0.003% | $9.19 | $11.16 | **TPU (17.6% lower)**, although 1.12× slower |
| ≤ 20 voxels | $13.52 | $11.16 | A100 (17.5% lower) |

- **Compilation amortization decides the economics.** If one process compiles once and serves N scans without interruption, the TPU at ≤ 0.003% becomes cheaper than the A100 from **137 scans** (modelled crossover at 136.04). This assumes the compiled program is reused for every scan, the 2026-12-06 list prices, and the agreement-eligible configurations selected at that threshold (TPU "high", 1 window per batch; A100 "highest", 4 windows per batch). If every scan recompiles, the TPU is 7.8–12.9× more expensive at every N. At ≤ 0.03% and ≤ 20 voxels the cheapest A100 configuration costs less at every N.
- **Experiment 1:** the TPU is cheaper per patch in every matched-JAX-version row, even at 1× width where it is slower; at 8× it costs 78–90% less.
- **What the projection is.** A100 times were measured on the university cluster's A100-PCIe and priced as a Google Cloud A2 (A100-SXM4); no benchmark ran on an A2 VM. Costs exclude data loading, preprocessing, storage, networking and idle VM time. No run processed 137 scans in one session. These are projections, not expenditure; no billing record exists for any platform.

*Sources: [throughput analysis](results/throughput-analysis-20261206/) (`amortized.csv`), [cost analysis](results/cost-analysis-20261206/) (`exp2_cost_by_threshold.csv`, `breakeven_workload.csv`, `inputs/prices.json`).*

---

## 09 — Profiling and software execution

<p align="center"><img src="assets/figures/unest-profile-breakdown.svg" width="880" alt="Stacked bar of TPU device time per volume, 9,884 ms, for the original UNesT pipeline: compiled network 41.2 percent, full-accumulator copies 35.0 percent, window adds 21.6 percent, constant weighting multiply (MONAI default, weight 1) 1.75 percent, final operations 0.36 percent. Stitching is 56.6 percent, 58.4 percent with weighting. Inside the network: convolution fusion 45.7, data formatting 26.8 and loop fusion 25.0 percent. The profile predates the buffered-stitching fix."></p>

An XProf trace of compiled UNesT on the TPU (input: a synthetic random volume with the pilot scan's shape, not the MRI; FP32 default, 1 window per batch, MONAI default stitching, Nov 25, before the stitching fix) attributes **41.2%** of device time to the network, **56.6%** to stitching (35.0% full-accumulator copies, 21.6% window adds) and **1.75%** to multiplying each window by MONAI's default constant importance map (weight 1, not Gaussian) — **58.4%** for stitching and weighting together.


- **Why stitching dominated.** The 133 × 256 × 156 × 256 FP32 logits accumulator is **5.44 GB**. In the compiled HLO (XLA's High Level Operations), the stitching programs that TorchTPU's eager path generated for each window include a full copy of the accumulator and dynamic-update-slices (writes of a window into the full-shape buffer); their measured time was about 28.5 ms per window, against about 0.6 ms to move the bytes one window actually touches (arithmetic estimate). The HLO and the durations are evidence; how many bytes actually crossed HBM is inferred, because a full-shape dynamic-update-slice can in principle be done in place.
- **Busy is not the same as efficient.** The device duty cycle was **99.1%**, but that measures activity, not useful work. MXU utilization was not measurable (no usable hardware counters).
- **Inside the network**, **89.2%** of time is in operations XProf classifies as HBM-bound. Dividing the XLA cost model's FLOP and byte counts by measured network time gives estimates of about **25.1 TFLOP/s** — 2.65% of the 946.7 TFLOP/s peak that XProf's roofline tool uses as its denominator, which differs from the 918 TFLOP/s bf16 figure in Google's published v6e specification — and about **545 GB/s**, roughly a third of the roofline tool's HBM peak (1,525.5 GiB/s). These are cost-model-derived estimates, not measured FLOP or bandwidth rates, and the HBM-bound classification is not evidence of bandwidth saturation.
- **The fix.** Passing `buffer_steps=1` to MONAI's `sliding_window_inference` reduced measured end-to-end latency on the pilot scan by **about 18.4%**, from **9.94 s to 8.11 s** (median of two timed volumes), with an identical label map. The 1.83 s saved is about a third of the stitching time the profile measured, but that comparison is an inference: the optimized pipeline was not re-profiled, so how much of the saving came from stitching is not measured.

**Compiler behavior that changed results:**
- Dynamic-shape (`auto`) TorchTPU graphs were **1.7–380× slower** than static ones; storage-offset guards caused repeated recompilation when slicing a shared tensor.
- PyTorch's on-disk compile cache **reused a program compiled at one matmul precision** in a later process at another, silently producing default-precision results; recipes now use a clean cache per precision.
- Silent eager fallback, a whole-network compile crash at 4 windows per batch, and the Dec 7 batch-10,000 compile failures.

*Sources: [UNesT profile](results/exp2-profile-20261125-d1ac7e0/) (`report.md`), [stitching study](results/exp2-stitch-20261125-8f459e9/), [dynamic-shape diagnostics](results/cloud-v6e-20261116-78ea3d2/), [precision-cache probe](results/exp2-stitch-precision-20261126-459e320/).*

---

## 10 — Hypotheses and assessments

| Hypothesis | Finding | Assessment |
|---|---|---|
| Accelerators substantially outperform the CPU. | 54.7× (TPU) and 65.3× (A100) faster at their best observed configurations; arithmetic settings differ. | **Supported** |
| The TPU matches or exceeds the A100. | A100 faster at 1× CNN width; TPU 3.4–7.5× faster at 8×; TPU faster on 2 of 6 networks below 1e-4 error. | **Workload-dependent** |
| TPU advantages carry over to a pretrained whole-brain model. | A100 faster in every six-scan best-available comparison (1.12–3.97×); TPU faster only at matched batch on the pilot at ≤ 0.003%. | **Not supported** for best-available deployment; **conditional** at matched batch |
| JAX outperforms PyTorch on the TPU. | JAX about 1.3× faster than compiled PyTorch at default precision; close at "highest"; JAX completed every Dec 7 configuration. | **Supported** at default precision |
| Default precision differs across platforms. | TPU default error is about 7× (CNN, JAX) to 10× (UNesT and architecture pilot, PyTorch) larger than the A100 default for the same framework. | **Supported** for the frameworks and models tested |
| Numerical error grows with model width. | No systematic growth across widths 1–8 at any precision on the TPU. | **Not supported** |
| FLOPs predict latency. | 14× FLOP range, 15–35 ms TPU latency range; ~3% of peak. | **Not supported** |

---

## 11 — Conclusions

1. **Regime matters more than chip.** The A100 wins small, low-intensity work and the best-available whole-brain pipeline; the TPU wins wide convolutions and heavy networks when the application needs close agreement with FP32.
2. **State comparisons at an agreement threshold, not a precision label.** For matmuls and convolutions, "FP32" meant 1, 3 or 6 bf16 passes on the TPU and TF32 or full FP32 on the A100, depending on framework and setting; the ranking changed with the threshold.
3. **Data movement and execution strategy, not arithmetic, dominated the TPU pipeline's time.** Stitching took more device time than the network; most network time was in operations XProf classifies as HBM-bound, although the available evidence does not establish bandwidth saturation; and a one-argument change reduced measured end-to-end latency by 18.4%.
4. **Compilation is a first-class cost.** A 400–530 s first call makes the TPU expensive for small workloads and cheaper only after about 137 scans at the middle threshold; compiler limits, not hardware, set the TPU's batch size for UNesT.
5. **Reproducibility needs explicit controls.** Pinned hashes, clean caches per precision, explicit precision settings and float64 references exposed problems — silent precision reuse, lost artifacts, failed compiles behind exit code 0 — that timings alone would have hidden.

---

## 12 — Limitations and future work

**Main limitations:** agreement is measured against computational references, not expert labels; one chip of each kind; one session per configuration in Experiments 2 and 3; and the study has no A100 measurements at CNN widths 2 and 4 with the shared weights, and no A100 whole-brain run with matched stitching.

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

**Future work:** A100 validation at widths 2 and 4 and a matched-batch, matched-stitching whole-brain comparison; fused or memory-aware stitching that avoids full-accumulator copies; layout and kernel work on the full-resolution convolution blocks; batch-size and memory scaling; A100 profiling; adaptive precision; newer accelerator generations and more MRI datasets.

---

## 13 — Reproduction, repository and references

<details>
<summary><b>Quickstart (local CPU)</b></summary>

Python 3.10 or newer; on Apple Silicon use native arm64 Python.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[jax,torch,dev]"
pytest
mri-bench reference --num-patches 1000
mri-bench bench --framework jax --device cpu --num-patches 1000 --batch-sizes 250 1000
mri-bench compare
python scripts/throughput_analysis.py   # regenerates results/throughput-analysis-20261206/
python scripts/cost_analysis.py         # regenerates results/cost-analysis-20261206/
```

The pilot scan downloads into `data/` on first use (about 40 MB) and is verified against its pinned SHA-256 on every load. Accelerator recipes: [`scripts/cloud/`](scripts/cloud/) (Cloud TPU) and [`scripts/carc/`](scripts/carc/) (A100 jobs on the USC cluster). Full methods: [docs/DETAILS.md](docs/DETAILS.md).

</details>

<details>
<summary><b>Repository layout</b></summary>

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

- Gorgolewski KJ, Storkey A, Bastin ME, Whittle IR, Wardlaw JM, Pernet CR. *A test-retest fMRI dataset for motor, language and spatial attention functions* ([PMC3641991](http://www.ncbi.nlm.nih.gov/pmc/articles/PMC3641991/)). Dataset: [OpenNeuro ds000114](https://openneuro.org/datasets/ds000114), doi:10.18112/openneuro.ds000114.v1.0.2, CC0 — MRI data.
- MONAI Model Zoo, [wholeBrainSeg_Large_UNEST_segmentation](https://github.com/Project-MONAI/model-zoo/tree/dev/models/wholeBrainSeg_Large_UNEST_segmentation), bundle version 0.2.7 (pinned with a weight checksum), Apache-2.0, MONAI Consortium — pretrained UNesT. The bundle cites Yu et al., arXiv:2203.02430 (2022); Zhang et al., AAAI 2022; Huo et al., *NeuroImage* 194 (2019).
- [Cloud TPU v6e](https://docs.cloud.google.com/tpu/docs/v6e) and [Cloud TPU pricing](https://cloud.google.com/tpu/pricing).
- [TorchTPU execution model](https://github.com/google-pytorch/torch_tpu/blob/main/docs/torchtpu_execution_model.md) and [numerical precision](https://github.com/google-pytorch/torch_tpu/blob/main/docs/numerical_precision.md).
- [XProf](https://github.com/openxla/xprof) — TPU profiling.

</details>

<sub>All quantitative figures above are generated from committed results in this repository (the hero image from hash-verified local arrays listed in [SOURCES.md](assets/figures/SOURCES.md)); [docs/CLAIMS.md](docs/CLAIMS.md) maps every quantitative claim to its source, conditions and evidence type.</sub>
