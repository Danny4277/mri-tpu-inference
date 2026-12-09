<h1 align="center">Accelerator-Aware Deep Learning for 3D Brain MRI Inference</h1>

<p align="center"><em>How hardware architecture, numerical precision, compilers and execution strategy shape the latency, throughput, cost and reproducibility of volumetric medical-imaging inference on Cloud TPU v6e, NVIDIA A100 and CPU</em></p>

<p align="center">
<b>Daniel Hernandez</b><br>
University of Southern California
</p>

<p align="center"><code>JAX</code> &nbsp; <code>PyTorch</code> &nbsp; <code>TorchTPU</code> &nbsp; <code>MONAI</code> &nbsp; <code>CUDA</code> &nbsp; <code>OpenXLA</code> &nbsp; <code>XProf</code></p>

<p align="center">
<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/figures/hero-segmentation.png">
  <img src="assets/figures/hero-segmentation.gif" width="880" alt="Animated coronal slices through the pilot T1 brain MRI, moving from anterior to posterior and back. Left: the MRI. Middle: the 133-structure UNesT label map predicted on the TPU v6e. Right: the prediction overlaid on the MRI. A slider marks the slice position; the caption reads model output, not ground truth.">
</picture>
</p>

<p align="center"><sub>The pilot scan (OpenNeuro ds000114) and the UNesT label map predicted on the TPU v6e (FP32 "high"; 201 voxels differ from the CPU output). Model output, not ground truth: the scan is not skull-stripped, and the study measures agreement between computations, not clinical accuracy. <a href="assets/figures/hero-segmentation.png">Static image</a> · <a href="scripts/figures/hero_gif.py">how it was made</a>.</sub></p>

> **Research question.** How do hardware architecture and software execution strategies affect the latency, throughput, computational cost and numerical reproducibility of 3D brain MRI inference?
>
> **Short answer.** No accelerator wins everywhere. The faster or cheaper chip depends on the model's arithmetic per byte moved, the numerical agreement required, whether the compiler can batch the work, and how many scans share one compilation. Hardware specifications alone predicted none of the three regimes found here.

---

## 01 — Summary of findings

<table>
<tr>
<td width="33%" valign="top"><h3>Regime I</h3><b>Controlled CNN scaling</b><br>The A100 is 1.09× faster at the base CNN width. Where the ranking flips depends on precision: the TPU leads from 2× width at default and "highest", from 4× at "high", and is <b>7.7× faster</b> at 8× width and "highest" (6-pass bf16 on the TPU, full FP32 on the A100). <sub>Measured, JAX; shared hash-verified weights and float64 references; each chip at its fastest tested batch size; A100 widths 1 and 8 are partial anchors (§04).</sub></td>
<td width="33%" valign="top"><h3>Regime II</h3><b>Whole-brain segmentation</b><br>On six scans, the A100's best configurations are <b>1.1–4.0× faster</b> per brain at every agreement threshold. With execution matched (1 window per batch, buffered stitching on both), the TPU is <b>1.28× faster</b> at ≤ 0.003% voxel disagreement, on every scan; the A100 stays faster at the other two thresholds. <sub>Measured; arithmetic and compilers still differ (§05).</sub></td>
<td width="33%" valign="top"><h3>Regime III</h3><b>Agreement-constrained architectures</b><br>At relative logit error below 1e-4 the TPU is faster on <b>SwinUNETR-48 (2.17×)</b> and <b>UNesT (1.74×)</b>, near-tied on SwinUNETR-24, and slower on three networks. At default precision the A100 is faster on all six. <sub>Measured, network only, batch 1.</sub></td>
</tr>
</table>

| | Key result | Evidence |
|---|---|---|
| Precision is a dial on agreement | On the TPU CNN, "high" cuts maximum error against float64 **176–239×** and "highest" **14,298–24,284×** vs default; no systematic numerical error growth across the tested widths. | Measured |
| Stitching dominated the TPU pipeline | **58.4%** of profiled device time was stitching and weighting, **41.2%** the network; one MONAI argument cut latency **18.4%** with identical labels. | Measured |
| Stitching was a TPU bottleneck, not a GPU one | On the A100, buffered stitching changed latency by under 0.4%; at FP32 "highest", convolution took **86%** of profiled GPU time. | Measured |
| Cost depends on agreement and workload | At ≤ 0.003% disagreement the TPU's warm cost per scan is **17.6% lower** than the best-available A100 configuration and **42.8% lower** under matched execution; with first-call overhead, a cost model projects it cheaper from roughly **137** or **38 scans** per compiled session, respectively (approximate projections under stated assumptions). | Projected |

---

## 02 — Research problem and contributions

One 133-class FP32 output volume for one brain is 5.4 GB. Datasheets quote peak arithmetic, but 3D inference also spends time on memory traffic, layout, stitching, dispatch and compilation, and makes implicit precision choices. This project measures how they combine on a Cloud TPU v6e-1 and an NVIDIA A100, with an Apple M4 Pro CPU baseline; accelerators were up to 54.7× (TPU) and 65.3× (A100) faster than the CPU at their best observed, unmatched-precision settings.

1. **A reproducible benchmark** of matched JAX and PyTorch models on three platforms, with a pinned scan, host-synchronized timing, shared hash-verified weights in the December validation on both accelerators, and float64 or CPU FP32 references. November runs lack some of this coverage: their width-8 weights were not kept and their width sweeps ran no numerics above width 1.
2. **Three performance regimes** across width, architecture, precision, batch size and full-pipeline execution.
3. **A precision characterization** of what "default", "high" and "highest" compute on each chip.
4. **An XProf profile** locating the TPU bottleneck in stitching, a one-argument fix (−18.4% latency), and A100 profiles showing the GPU pipeline is dominated by convolution instead.
5. **Agreement-constrained throughput and cost analyses** separating warm latency, first-call overhead and projected cost.
6. **A record of compiler behavior that changes results**: eager fallback, recompilation, cache reuse across precisions, compile failures.

**Functional versus performance portability.** Experiments 2 and 3 ran MONAI's PyTorch segmentation networks on the TPU through TorchTPU, a recently released native PyTorch backend for Cloud TPUs, without reimplementing them in JAX. PyTorch could already run on TPUs through PyTorch/XLA. Earlier PyTorch/XLA workflows could require more extensive source-code changes; TorchTPU's announcement presents the new backend as needing only minimal code changes, such as moving a model to the `tpu` device instead of `cuda`. The same announcement states that such a change alone does not achieve peak TPU performance, because a model's shapes, sharding and operations may be skewed toward GPU architectures ([Introducing TorchTPU](https://pytorch.org/blog/introducing-torchtpu/); [TorchTPU introduction](https://torchtpu.readthedocs.io/en/latest/intro_to_torchtpu/)). Many existing medical imaging workflows were developed and evaluated on GPUs; the UNesT bundle used here documents training and inference on a GPU with at least 24 GB of memory ([bundle documentation](https://huggingface.co/MONAI/wholeBrainSeg_Large_UNEST_segmentation/blob/main/docs/README.md)). This study therefore separates *functional portability* (the model runs on the TPU and its outputs agree with a reference) from *performance portability* (it runs efficiently there). The measured pipeline is not an unmodified port: it adds compilation, one window per batch (compilation failures at 4 and 8 windows per batch constrained the primary TPU whole-brain benchmark to it), explicit precision settings and, after profiling, buffered stitching. Its results describe that configuration, not the limit of what TPU-aware optimization could reach.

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

<p align="center"><img src="assets/figures/cnn-width-scaling.svg" width="880" alt="Two panels of median milliseconds per 10,000 patches on a log scale. Left, historical Nov 19 sweep, TPU v6e-1 against Colab A100 with different software: default TPU 46.4, 52.8, 61.7, 90.6 ms and A100 39.6, 63.5, 120.4, 273.2 ms at widths 1, 2, 4, 8; highest TPU 60.7, 89.3, 135.4, 244.0 ms and A100 56.7, 155.7, 527.5, 1958.3 ms. Right, shared weights and JAX 0.12.1, TPU against A100-PCIe at each chip's fastest tested batch: A100 1.09 times faster at width 1 default and width 2 high; TPU faster at width 2 default 1.29 and highest 1.89, width 4 default 2.22, high 1.45 and highest 4.26, and width 8 highest 7.67 times. A100 width 1 high and highest and width 8 default and high were not measured."></p>

<sub>Left: historical sweep against a Colab A100 on different software, not used for primary ratios. Right: both chips load the same hash-verified weights, run JAX 0.12.1 and are checked against the same float64 references; backend compilers differ.</sub>

- **The crossover depends on precision.** At default the A100 leads at 1× (1.09×) and the TPU from 2× (1.29×, then 2.22× at 4×). At "high" the A100 leads at 2× (1.09×) and the TPU at 4× (1.45×). At "highest" the TPU leads at every jointly tested width (2×, 4×, 8×: 1.89×, 4.26×, 7.67×); where that crossover lies is not established, because width 1 "highest" was not measured on the A100.
- **Scaling differs.** From 2× to 8× width at "highest", TPU time grew 2.7× and A100 time 11×. At width 1 the TPU spends ~31–34 of ~46 ms extracting patches ([trace provenance](results/cloud-v6e-20261119-width-e90a44e/PROFILES.md)); the crossover mechanism was not isolated.
- **Coverage.** The A100 covers widths 2 and 4 at every precision and batch size; width 1 at default only; width 8 at "highest", batch 2,000 only, so its best width-8 batch was not established. This is not a full four-width factorial.

<details>
<summary><b>Patches per second by width and precision; compiled PyTorch</b></summary>

| Width | Precision | TPU v6e-1 (best batch) | A100-PCIe (best batch) | Faster |
|---|---|---:|---:|---|
| 1× | default | 217,240 (250) | 236,605 (10,000) | A100 1.09× |
| 2× | default | 189,310 (250) | 147,020 (10,000) | **TPU 1.29×** |
| 2× | "high" | 135,218 (250) | 147,224 (10,000) | A100 1.09× |
| 2× | "highest" | 111,353 (250) | 58,858 (10,000) | **TPU 1.89×** |
| 4× | default | 162,164 (250) | 73,051 (10,000) | **TPU 2.22×** |
| 4× | "high" | 105,606 (250) | 72,874 (10,000) | **TPU 1.45×** |
| 4× | "highest" | 73,242 (250) | 17,213 (2,000) | **TPU 4.26×** |
| 8× | "highest" | 40,974 (2,000) | 5,343 (2,000 only) | **TPU 7.67×** (244.1 vs 1,871.8 ms) |

- **At matched batch size** the direction is the same in every row; width 1 default and width 2 "high" at batch 250 are near ties (A100 1.001× and 1.005×).
- **Historical rows (not shared weights).** Earlier A100-PCIe sessions also ran width 8 at default and "high" (309–314 ms; TPU 3.42–3.45× and 1.88–1.91× faster) and width 1 at "high" and "highest" (A100 1.24–1.26× faster and a near tie). They fill the gaps above but are not mixed into it.
- **Compiled PyTorch, width 8.** 9 of 12 A100 configurations ran; all three batch-10,000 runs ran out of GPU memory. At every matched configuration that ran, the TPU is faster: 1.38–1.54× at default, 1.24–1.31× at "high", 3.82–3.91× at "highest". On the A100 at "highest", batch 2,000, compiled PyTorch (1,316 ms) is 1.42× faster than JAX (1,872 ms).

On the TPU, JAX is about 1.3× faster than compiled PyTorch at default ([Nov 18](results/cloud-v6e-20261118-8194d4e/)). Sources: [throughput analysis, Dec 8](results/throughput-analysis-20261208/), [final A100 job](results/carc-a100-final-20261208-e14acb6/), [TPU width validation](results/cloud-v6e-20261207-width-validation-f3c3994/), [throughput analysis, Dec 6](results/throughput-analysis-20261206/), [Colab sweep](results/colab-a100-20261119-width/), [CPU](results/cpu-20261117/), [gather study](results/cloud-v6e-20261120-gather-a47ffa8/).

</details>

---

## 05 — Regime II: whole-brain segmentation

MONAI's pretrained UNesT (87M parameters) labels 133 structures. The bundle is configured for 96³ inputs, so MONAI slides a 96³ region of interest across the volume (196 windows, overlap 0.7), weights each window by its default constant importance map (all ones), accumulates logits and weights in two full-volume buffers and divides them; our pipeline then takes the argmax.

<p align="center"><img src="assets/figures/wholebrain-thresholds.svg" width="880" alt="Bar chart of seconds per scan at three agreement thresholds, mean over six scans. Panel A, best available configurations, TPU 1 window per batch and A100 4 with default stitching: TPU 12.26, 12.26 and 18.03 s against A100 3.09, 10.94 and 10.94 s. Panel B, matched execution, both 1 window per batch with buffered stitching: TPU 12.26, 12.26 and 18.03 s against A100 3.44, 15.74 and 15.74 s, so the A100 is 3.56 times faster at 0.03 percent, the TPU 1.28 times faster at 0.003 percent and the A100 1.15 times faster at 20 voxels, each on all six scans. Each bar is labelled with precision, windows per batch, stitching and worst-case voxels."></p>

- **Best available configurations favor the A100** across six scans: 3.97× at ≤ 0.03%, 1.12× at ≤ 0.003%, 1.65× at ≤ 20 voxels. The TPU runs one window per batch because the TorchTPU compile crashes at 4 and 8.
- **Matched execution** (one window per batch and buffered stitching on both chips, same six scans and weights): the A100 is 3.56× faster at ≤ 0.03%, the **TPU 1.28× faster at ≤ 0.003%**, and the A100 1.15× faster at ≤ 20 voxels. At each threshold the faster chip is faster on all six scans. The ≤ 0.003% result pairs three bf16 passes with full FP32; no evaluated A100 setting lies between TF32 and FP32.
- **The two comparisons answer different questions.** Batching 4 windows makes A100 "highest" about 1.4× faster (different sessions), which is why it wins the best-available comparison and loses the matched one.
- **On the TPU, "high" is the efficient setting:** ~100× fewer differing voxels than default for 1.5× the time.

<details>
<summary><b>The same numbers as tables</b></summary>

**Best available configurations, all six scans** (agreement = worst-scan count of label voxels that differ from the CPU FP32 output of the same scan; 10,223,616 voxels per scan):

| Max. voxel disagreement | TPU v6e-1 (1 window/batch) | A100 (4 windows/batch) | Faster |
|---|---:|---:|---|
| ≤ 0.03% | 12.26 s — "high", 240 voxels | 3.09 s — "high", 3,002 voxels | A100 3.97× |
| ≤ 0.003% | 12.26 s — "high", 240 voxels | 10.94 s — "highest", 8 voxels | A100 1.12× |
| ≤ 20 voxels | 18.03 s — "highest", 19 voxels | 10.94 s — "highest", 8 voxels | A100 1.65× |

**Matched execution, all six scans (1 window per batch, buffered stitching on both chips):**

| Max. voxel disagreement | TPU v6e-1 | A100 | Faster (six-scan mean) | Per-scan range |
|---|---:|---:|---|---|
| ≤ 0.03% | 12.26 s — "high", 240 voxels | 3.44 s — "high", 2,956 voxels | A100 3.56× | A100 3.54–3.58× on all 6 |
| ≤ 0.003% | 12.26 s — "high", 240 voxels | 15.74 s — "highest", 9 voxels | **TPU 1.28×** | TPU 1.27–1.29× on all 6 |
| ≤ 20 voxels | 18.03 s — "highest", 19 voxels | 15.74 s — "highest", 9 voxels | A100 1.15× | A100 1.08–1.16× on all 6 |

- **By label** the A100 is faster at default (3.92 vs 8.12 s), "high" (3.6×) and "highest" (1.15×), and at default agrees 7–10× more closely with the CPU (0.015–0.023% vs 0.18–0.28% of voxels).
- **Buffered stitching produced no measurable latency improvement in the tested A100 configurations.** Within one session it was 0.07–0.36% *slower* than MONAI's default in all five pairs tested; the same configuration measured in two sessions differed by up to 4.2%. On the TPU the same change cut latency by 18%.
- **Batch scaling (A100, pilot scan only).** At "highest", 2, 4 and 8 windows per batch take 14.03, 10.54 and 8.84 s (12 voxels at 8); default and "high" are fastest at 4 (3.49 and 3.11 s). Timed peak GPU memory rose from 8.4 to 15.3 GiB allocated and 20.5 GiB reserved at 8, the largest size tested; that is not a capacity limit. These are one scan and are not mixed with six-scan results.

Sources: [throughput analysis, Dec 8](results/throughput-analysis-20261208/), [final A100 job](results/carc-a100-final-20261208-e14acb6/), [throughput analysis, Dec 6](results/throughput-analysis-20261206/), [TPU six-scan precision sweep](results/exp2-stitch-precision-20261126-459e320/), [TPU six-scan stitching](results/exp2-stitch-scans-20261125-899564e/), [A100 run 2](results/carc-a100-20261203-459e320/), [compile probe](results/exp2-unest-20261123-compile-5ecfed0/).

</details>

<sub>Agreement = worst-scan count of label voxels that differ from the CPU FP32 output of the same scan. It is computational reproducibility, not segmentation accuracy.</sub>

---

## 06 — Numerical precision and reproducibility

<p align="center"><img src="assets/figures/numerics-by-width.svg" width="880" alt="Two log-scale panels, maximum absolute error and relative L2 error against float64, at CNN widths 1, 2, 4 and 8. Default precision sits near 1e-2, high near 4e-5, highest near 5e-7, with no trend across widths; JAX circles and compiled PyTorch triangles overlap; PyTorch was not run at width 1 and its batch-10,000 runs failed. Hollow markers show the A100-PCIe with the same weights and references (JAX squares at width 1 default, widths 2 and 4 at all precisions and width 8 highest; compiled PyTorch triangles at width 8): about 9e-4 to 1.1e-3 at default and high, 8e-7 to 2.2e-6 at highest. A dashed line marks the 1e-3 patch threshold."></p>

**TPU validation with shared weights (Dec 7).** JAX (widths 1–8) and compiled PyTorch (widths 2–8) at three precisions and four batch sizes, against float64 from the same hash-verified weights; every successful configuration compared (48/48 JAX, 27/36 PyTorch).

| Precision | Max abs error vs float64 | Relative L2 | Patches with error > 1e-3 |
|---|---|---|---|
| "highest" | 3.5e-7 – 5.6e-7 | 8.33e-8 – 1.63e-7 | 0 |
| "high" | 3.4e-5 – 5.0e-5 | 1.53e-5 – 1.72e-5 | 0 |
| default | 7.0e-3 – 8.7e-3 | 2.6e-3 – 4.3e-3 | 8,681 – 8,831 |

- **A100, same weights and references (Dec 8).** Default and "high" reach 9.1e-4 – 9.2e-4 at widths 2 and 4 (no patch over 1e-3) and 1.12e-3 at width 1 default (16–17 patches over 1e-3); "highest" reaches 8.2e-7 – 2.2e-6. The TPU's default error is 6–10× the A100's; its "highest" error (3.5e-7 – 5.6e-7) is smaller.
- **Precision dominates width;** no systematic numerical error growth across the tested widths. At default, the two frameworks' maximum errors against float64 differ by ≤ 0.7% (error metrics, not a direct output comparison).
- **Nine compile failures behind exit code 0:** every compiled-PyTorch batch-10,000 run failed with `BackendCompilerFailed`, cause undetermined.
- **The weight-export backend matters:** TPU-exported weights differ from the CPU export by up to 3.6e-7, the size of the "highest" error.

<details>
<summary><b>A100 numerics, batch-10,000 history and timing reproduction</b></summary>

- **A100 default and "high" under JAX** (Dec 8, widths 2 and 4): outputs are byte-identical in 6 of the 8 batch configurations; the other two differ by at most 3.5e-4. This holds for the configurations observed, not as a general rule. Compiled PyTorch at width 8 reaches 4.0e-4 at default, 9.3e-4 – 9.5e-4 at "high" and 7.9e-7 – 9.5e-7 at "highest".
- **A100 (historical run 2, re-validated offline).** At width 8, "highest" agrees with float64 to 1.3e-6 – 2.5e-6, default and "high" to 9.3e-4. Run 2's width-8 weights were not kept, so byte-identity to the shared weights cannot be established.
- **Batch 10,000 earlier.** Earlier sessions had compiled it for the configurations run then (widths 1–8 at default; widths 1 and 8 at "high" and "highest"); widths 2 and 4 at "high" and "highest" had not been run at that batch before. The Dec 7 session also used libtpu 0.0.54.
- **Timing reproduction.** The three JAX configurations compared with the Nov 19 sweep agree within 1% (for example width 8 "highest" 244.0 → 244.1 ms); other configurations were not compared. Compiled-PyTorch width 8 default measured 134.9, 280.1 and 216.9 ms on three dates.

Sources: [TPU width validation](results/cloud-v6e-20261207-width-validation-f3c3994/), [final A100 job](results/carc-a100-final-20261208-e14acb6/), [A100 width re-validation](results/carc-a100-width-revalidation-20261206/).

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

<p align="center"><img src="assets/figures/throughput-cost.svg" width="900" alt="Three panels. a: measured first-call and warm latency per scan, log scale: TPU high 406 and 12.26 s, TPU highest 532 and 18.03 s, A100 high at 1 window per batch 32 and 3.44 s and at 4 windows 23 and 3.09 s, A100 highest at 1 window 50 and 15.74 s and at 4 windows 38 and 10.94 s, with derived scans per hour. b: projected warm cost per 1,000 scans at the three thresholds: TPU 9.19, 9.19 and 13.52 dollars; A100 at 4 windows per batch 3.15, 11.16 and 11.16; A100 at 1 window per batch 3.51, 16.06 and 16.06. c: projected compile-once cost per scan against workload size at the 0.003 percent threshold; a cost model projects the TPU becoming cheaper than A100 highest at 1 window per batch from about 38 scans and than A100 highest at 4 windows from about 137 scans."></p>

| UNesT, six scans | First call (s) | Warm (s/scan) | Scans/hour (derived) |
|---|---:|---:|---:|
| TPU "high", 1/batch | 399.5–406.3 | 12.26 | 294 |
| TPU "highest", 1/batch | 523.4–532.3 | 18.03 | 200 |
| A100 "high", 1/batch (matched) | 28.3–32.1 | 3.44 | 1,046 |
| A100 "highest", 1/batch (matched) | 42.4–49.6 | 15.74 | 229 |
| A100 "high", 4/batch (best available) | 22.5–23.1 | 3.09 | 1,166 |
| A100 "highest", 4/batch (best available) | 37.7–38.4 | 10.94 | 329 |

<sub>First call = compilation, tracing, cache lookups, allocation and one inference, not compile-only time. Four TPU default first calls that reused a program compiled earlier in the same session are excluded from first-call overhead. A100 first calls used fresh TorchInductor caches, but Triton's kernel cache was not isolated. Warm = mean of the six per-scan warm medians; scans/hour = 3,600 / that mean (total scans / total median time), a derived rate, not a measured hour.</sub>

- **Projected cost = hourly price ($/h) × execution time (s) / 3,600**, at 2026-12-06 on-demand list prices (TPU v6e-1 $2.70/h; `a2-highgpu-1g` $3.67/h). A100-PCIe times are priced as an A2 (SXM4) VM on which nothing ran; these are projections, not expenditure.
- **At ≤ 0.003%** the TPU is 17.6% cheaper per warm scan than the best-available A100 configuration (although 1.12× slower) and 42.8% cheaper than the matched one. At ≤ 0.03% the A100 is cheaper in both comparisons. At ≤ 20 voxels the best-available A100 is cheaper, but under matched execution the TPU is 1.19× cheaper even though it is 1.15× slower.
- **Amortization decides it.** If one uninterrupted process compiles once and reuses the program for *n* scans, the cost model projects the TPU cheaper at ≤ 0.003% from roughly **137 scans** against the best-available A100 (crossover 136.04, recomputed unchanged) and roughly **38 scans** against the matched A100 (37.99). These are approximate model projections under their assumptions, not experimentally established thresholds. If every scan recompiles, the TPU is 6.0× (matched) to 7.8–12.9× (best available) more expensive. No run processed that many scans.

<details>
<summary><b>Cost tables and exclusions</b></summary>

| Max. voxel disagreement | TPU per 1,000 scans (warm) | A100, 4/batch (best available) | A100, 1/batch (matched) | Cheaper |
|---|---:|---:|---:|---|
| ≤ 0.03% | $9.19 | $3.15 | $3.51 | A100 in both |
| ≤ 0.003% | $9.19 | $11.16 | $16.06 | **TPU in both** (17.6% and 42.8% lower) |
| ≤ 20 voxels | $13.52 | $11.16 | $16.06 | A100 best available (17.5% lower); TPU matched (15.8% lower) |

Compile-once cost of *n* scans ($) = price ($/h) × [first call (s) + (*n* − 1) × warm (s)] / 3,600. In Experiment 1 the TPU is cheaper per patch in every shared-weight row, including width 1 default, where the A100 is 1.09× faster but 1.25× more expensive. Costs exclude data loading, preprocessing, storage, networking and idle time. Sources: [cost analysis, Dec 8](results/cost-analysis-20261208/), [throughput analysis, Dec 8](results/throughput-analysis-20261208/), [cost analysis, Dec 6](results/cost-analysis-20261206/), [throughput analysis, Dec 6](results/throughput-analysis-20261206/).

</details>

---

## 09 — Profiling and stitching optimization

<p align="center"><img src="assets/figures/unest-profile-breakdown.svg" width="880" alt="Stacked bar of TPU device time per volume, 9,884 ms, for the original UNesT pipeline: compiled network 41.2 percent, full-accumulator copies 35.0 percent, window adds 21.6 percent, constant weighting multiply (MONAI default, weight 1) 1.75 percent, final operations 0.36 percent. Stitching is 56.6 percent, 58.4 percent with weighting. Inside the network: convolution fusion 45.7, data formatting 26.8 and loop fusion 25.0 percent. The profile predates the buffered-stitching fix."></p>

An XProf trace of compiled UNesT on the TPU (input: a synthetic random volume with the pilot scan's shape, not the MRI; FP32 default, 1 window per batch, MONAI default stitching, before the fix) attributes **41.2%** of device time to the network, **56.6%** to stitching and **1.75%** to MONAI's constant-weight multiply (weight 1, not Gaussian).

- **Why stitching dominated.** The logits accumulator is **5.44 GB**. The compiled HLO for each window's stitching includes a full copy of the accumulator and full-shape dynamic-update-slices, measured at ~28.5 ms per window against ~0.6 ms to move the bytes one window touches (arithmetic estimate). Bytes actually moved are inferred, not measured.
- **Busy is not efficient.** Duty cycle was 99.1%; MXU utilization was not measurable. XProf classifies 89.2% of network time as HBM-bound, but estimated traffic is a third of peak: saturation is not established.
- **The fix.** `buffer_steps=1` in `sliding_window_inference` cut measured latency on the real pilot scan by **18.4%** (9.94 → 8.11 s), 18.4–18.8% on all six scans, with identical labels. The fixed path was not re-profiled.

**The A100 pipeline is dominated by the network instead.** torch.profiler on the real pilot scan with buffered stitching attributes, of the profiler's self-CUDA total:
- **86.3%** to cuDNN convolution at 1 window per batch, "highest" (13.5 of 15.7 s, FP32 kernels), and the accumulation ops of stitching (`add_` + `mul`) 2.4%;
- 45.7% to convolution and 10.9% to `add_` + `mul` at 4 windows per batch, default (TF32 kernels);
- one device-to-host copy of the logits per scan: 1.84 ms at 1 window per batch, "highest", and 3.40 ms at 4 windows per batch, default.

This says where GPU time went, not that the hardware is compute-bound: no hardware counters were collected. It is not a matched reproduction of the TPU profile, which used a synthetic input, MONAI's original stitching and default precision, so the percentages are not directly comparable.

<details>
<summary><b>Compiler behavior that changed results</b></summary>

- Dynamic-shape TorchTPU graphs were 1.7–380× slower than static ones; storage-offset guards forced recompilation and then a silent eager fallback.
- PyTorch's on-disk compile cache reused a program compiled at one matmul precision in a later process at another, silently producing default-precision results; recipes now clear caches per precision.
- The whole-network UNesT compile crashes at 4 windows per batch; nine batch-10,000 compiles failed on Dec 7. On the A100, the three compiled-PyTorch batch-10,000 runs ran out of GPU memory (a 23.43 GiB request with about 19.1 GiB free).
- Cost-model estimates inside the network: ≈ 25.1 TFLOP/s (2.65% of XProf's 946.7 TFLOP/s roofline denominator) and ≈ 545 GB/s.

Sources: [UNesT profile](results/exp2-profile-20261125-d1ac7e0/), [A100 profiles](results/carc-a100-final-20261208-e14acb6/), [stitching study](results/exp2-stitch-20261125-8f459e9/), [six-scan stitching](results/exp2-stitch-scans-20261125-899564e/), [dynamic-shape diagnostics](results/cloud-v6e-20261116-78ea3d2/), [precision-cache probe](results/exp2-stitch-precision-20261126-459e320/).

</details>

---

## 10 — Hypotheses and assessments

| Hypothesis | Finding | Assessment |
|---|---|---|
| Accelerators substantially outperform the CPU. | 54.7× (TPU), 65.3× (A100) at best observed settings; arithmetic differs. | **Supported** |
| The TPU matches or exceeds the A100. | A100 faster at 1× CNN width (default) and 2× ("high"); TPU faster from 2× at default and "highest", from 4× at "high", up to 7.7× at 8×; TPU faster on 2 of 6 networks below 1e-4 error. | **Workload- and precision-dependent** |
| TPU advantages carry over to a pretrained whole-brain model. | A100 1.12–3.97× faster in every six-scan best-available comparison. With matched execution, TPU 1.28× faster at ≤ 0.003% on all six scans; A100 faster at the other two thresholds. | **Not supported** for best available; **supported at ≤ 0.003%** with matched execution |
| JAX outperforms PyTorch on the TPU. | ~1.3× faster at default; close at "highest"; JAX completed every Dec 7 configuration. | **Supported** at default |
| Default precision differs across platforms. | TPU default error 6–10× the A100's (CNN, JAX, shared weights); 7–10× more differing voxels (UNesT, six scans). | **Supported** for the models tested |
| Numerical error grows with model width. | No systematic numerical error growth across the tested widths (1–8) at any precision on the TPU. | **Not supported** |
| FLOPs predict latency. | 14× FLOP range, 15–35 ms TPU latency range; ~3% of peak. | **Not supported** |

---

## 11 — Conclusions

1. **Regime matters more than chip.** The A100 won small, low-intensity work and the best-available whole-brain pipeline; the TPU won the wider CNN configurations, the matched whole-brain pipeline at ≤ 0.003%, and selected segmentation networks evaluated in this study (SwinUNETR-48 and UNesT, network only) when close agreement with FP32 was required.
2. **Compare at an agreement threshold, not a precision label.** "FP32" meant 1, 3 or 6 bf16 passes on the TPU and TF32 or full FP32 on the A100; the ranking changed with the threshold.
3. **Bottlenecks are chip-specific.** On the TPU, stitching took more device time than the network and a one-argument change cut latency by 18.4%; the evidence does not establish HBM saturation. On the A100 the same change produced no measurable latency improvement in the tested A100 configurations, and convolution took most GPU time.
4. **Compilation and batching are first-class costs.** With a 400–530 s first call, the cost model projects the TPU cheaper at the middle threshold only after roughly 38 scans (matched) or 137 (A100 batching 4 windows), approximate projections under stated assumptions; compilation failures held the TPU to 1 window per batch.
5. **Reproducibility needs explicit controls.** Pinned hashes, clean caches, explicit precision settings and float64 references exposed silent precision reuse, lost artifacts and failed compiles behind exit code 0.

---

## 12 — Limitations and future work

**Main limitations:** agreement is with computational references, not expert labels, on scans not registered to the bundle's MNI305 space; one chip of each kind and one session per configuration in Experiments 2 and 3; one TPU profile, on a synthetic input; A100 CNN coverage is complete only at widths 2 and 4; precision labels mean different arithmetic on each chip.

<details>
<summary><b>All limitations</b></summary>

| Category | Limitation |
|---|---|
| Clinical scope | No clinical accuracy, validity or suitability is claimed. Agreement is with CPU computations of the same model. Six non-skull-stripped T1 scans from one public dataset. The UNesT bundle's documentation says input should be registered to MNI305 space before inference; this study applied the bundle's own intensity normalization but did not register the scans, so its label maps are not representative of the model's intended accuracy. |
| Hardware | One TPU v6e-1 and one A100 40 GB (PCIe on the university cluster; SXM4 on Colab). Results may not transfer to other generations or multi-chip systems. |
| Sessions | Experiments 2 and 3 have one session per chip and configuration. Compiled-PyTorch TPU timings varied up to about 2× between sessions; one identical A100 whole-brain configuration differed by 4.2% between sessions. |
| Comparability | The best-available whole-brain comparison uses different windows per batch and stitching. The matched comparison equalizes both, but arithmetic and compilers still differ, and the A100 at 2–8 windows per batch has pilot-only data with no TPU counterpart. |
| Experiment 1 | Random-weight CNN. Shared-weight A100 data cover widths 2 and 4 fully, width 1 at default only and width 8 at "highest", batch 2,000 only; the best A100 width-8 batch was not established. Historical width-8 weight files were not kept. |
| Experiment 3 | Network only, batch 1; five of six networks have random weights. |
| Profiling | One TPU profile, on a synthetic input of the pilot scan's shape, captured before the stitching fix. A100 profiles are torch.profiler operator tables only: Nsight Compute could not run (no counter permission), and three Nsight Systems reports are preserved but not analyzed. MXU and Tensor Core utilization not measured; TPU bandwidth is a cost-model estimate. |
| Timing | First-call overhead is not compile-only time; compile caches were not fully controlled. |
| Cost | Projections from a dated list-price snapshot; A100 PCIe timings priced as A2 SXM4; no actual expenditure; untimed steps excluded. |
| Software | libtpu changed between sessions (0.0.53, 0.0.53.1, 0.0.53.2, 0.0.54); its effect is not isolated. Causes of the Dec 7 compile failures are unknown; one console log was lost. |

</details>

**Future work:** A100 CNN coverage at widths 1 and 8 across precisions and batch sizes; TPU whole-brain batching above 1 window; memory-aware stitching; layout work on the full-resolution convolutions; buffered-path TPU profiling and A100 hardware-counter profiling; repeated sessions; newer accelerators and more datasets.

**TPU-aware optimization of existing PyTorch models.** A systematic study of how far existing PyTorch medical imaging models can be optimized for TPUs while staying in PyTorch: channels-last tensor layouts, which TorchTPU's documentation recommends over PyTorch's default channel-first layout for CNNs; window batch sizes and shapes the compiler accepts; fused accumulation of window outputs; targeted work on the convolutions that dominate network time; precision chosen per operation from the required agreement threshold; and, where compiled code stays inefficient, custom Pallas kernels called from PyTorch ([TorchTPU: custom kernels](https://torchtpu.readthedocs.io/en/latest/custom_kernels/)). These are hypotheses to test, not measured results; a TPU-specific redesign is not guaranteed to be faster.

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
python scripts/throughput_analysis_20261208.py   # regenerates results/throughput-analysis-20261208/
python scripts/cost_analysis_20261208.py         # regenerates results/cost-analysis-20261208/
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
- TorchTPU: [Introducing TorchTPU](https://pytorch.org/blog/introducing-torchtpu/), [introduction](https://torchtpu.readthedocs.io/en/latest/intro_to_torchtpu/), [numerical precision](https://torchtpu.readthedocs.io/en/latest/numerical_precision/), [custom kernels](https://torchtpu.readthedocs.io/en/latest/custom_kernels/).
- MONAI UNesT bundle [documentation](https://huggingface.co/MONAI/wholeBrainSeg_Large_UNEST_segmentation/blob/main/docs/README.md).
- [MONAI](https://github.com/Project-MONAI/MONAI) 1.6.1 and [XProf](https://github.com/openxla/xprof).

</details>

<sub>All quantitative figures are generated from committed results (the hero from hash-verified local arrays listed in [SOURCES.md](assets/figures/SOURCES.md)); [docs/CLAIMS.md](docs/CLAIMS.md) maps every quantitative claim to its source, conditions and evidence type.</sub>
