<h1 align="center">Accelerator-Aware Deep Learning for 3D Brain MRI Inference</h1>

<p align="center"><em>Investigating Hardware Performance, Numerical Precision, and Computational Efficiency</em></p>

<p align="center"><code>JAX</code> &nbsp; <code>PyTorch</code> &nbsp; <code>TorchTPU</code> &nbsp; <code>MONAI</code> &nbsp; <code>CUDA</code> &nbsp; <code>OpenXLA</code></p>

> **Key research insight:** Accelerator performance is not determined by hardware alone. Model architecture, computational intensity, numerical precision and software execution collectively influence the efficiency of 3D medical imaging workloads.

<table>
<tr>
<td align="center" width="50%"><img src="assets/mri-input.png" alt="Coronal slice of the pilot T1 brain MRI from OpenNeuro ds000114" width="360"><br><b>Input — 3D Brain MRI</b></td>
<td align="center" width="50%"><img src="assets/mri-segmentation.png" alt="UNesT whole-brain segmentation of the same slice, computed on the TPU v6e" width="360"><br><b>Output — Whole-brain segmentation</b></td>
</tr>
</table>

<p align="center"><sub>Real data from this project: the same slice of the pilot scan (OpenNeuro ds000114) and UNesT's 133-structure segmentation of it, computed on the TPU v6e. The scan is not skull-stripped, so a few labels fall outside the brain. The benchmark measures agreement between chips, not anatomical accuracy.</sub></p>

---

## 01 — Research Problem

Three-dimensional medical imaging needs substantial computational resources because of the size and complexity of volumetric data. Specialized accelerators offer large computational capability, but their practical performance depends on model architecture, software execution and numerical precision.

Understanding how these interact is essential for building efficient, reproducible and cost-effective medical imaging pipelines.

**Research question:** How do hardware architecture and software execution strategies affect the latency, throughput, computational cost and numerical reproducibility of 3D brain MRI inference?

---

## 02 — Experimental Methodology

<table>
<tr><td colspan="3" align="center"><b>Real Brain MRI Data</b><br><a href="https://openneuro.org/datasets/ds000114">OpenNeuro ds000114</a></td></tr>
<tr><td colspan="3" align="center">↓</td></tr>
<tr>
<td align="center" width="33%"><sub>Experiment 1</sub><br><b>Controlled CNN</b><h2>10,000</h2>MRI patches<br><sub>Model scaling and compilation</sub></td>
<td align="center" width="33%"><sub>Experiment 2</sub><br><b>MONAI UNesT</b><h2>133</h2>Brain structures<br><sub>Whole-brain segmentation</sub></td>
<td align="center" width="33%"><sub>Architecture pilot</sub><br><b>Network analysis</b><h2>6</h2>Model configurations<br><sub>Architectural bottlenecks</sub></td>
</tr>
<tr><td colspan="3" align="center">↓</td></tr>
<tr>
<td align="center"><b>TPU</b><br>Google v6e-1</td>
<td align="center"><b>GPU</b><br>NVIDIA A100 40 GB</td>
<td align="center"><b>CPU</b><br>Apple M4 Pro</td>
</tr>
<tr><td colspan="3" align="center">↓</td></tr>
<tr><td colspan="3" align="center"><b>Performance Evaluation</b><br>Latency · Throughput · Precision · Memory · Cost</td></tr>
</table>

<sub>Hardware and framework coverage varies by experiment: Experiment 1 compares JAX and PyTorch on all three platforms; Experiment 2 and the architecture pilot use PyTorch/MONAI on the TPU and the A100. The matched A100 runs use USC CARC with the same software versions as the TPU.</sub>

> **Experimental reproducibility.** Controlled comparisons use shared model weights, identical inputs, the same timing end point (output on the host), interleaved randomized benchmark rounds (Experiment 1), and validation against common reference outputs. Hardware, software versions, execution settings and results are recorded with every run to support independent reproduction.

---

## 03 — Preliminary Results

<table>
<tr>
<td width="50%"><h2>54–66×</h2><b>Accelerator speedup over CPU</b><br>Best observed configurations: 2.56 s on the CPU, 47 ms on the TPU and 39 ms on the A100.<br><sub>The accelerators use default precision and the CPU uses full FP32, so these are best-observed performance comparisons, not matched-precision speedups. Sources: the Experiment 1 runs of Nov 16–18 (<a href="results/cpu-20261117/">CPU</a>, <a href="results/cloud-v6e-20261118-8194d4e/">TPU</a>, <a href="results/colab-a100-20261116/">A100</a>). The width chart below is a separate Nov 19 sweep (46.4 and 39.6 ms at base width).</sub></td>
<td width="50%"><h2>7.5–8×</h2><b>TPU speed advantage</b><br>Over the A100 at 8× CNN width, under explicit FP32 precision settings.<br><sub>8.0× on Colab; 7.5× on USC CARC with the same software versions as the TPU.</sub></td>
</tr>
<tr>
<td><h2>~100×</h2><b>Lower voxel disagreement</b><br>Using high versus default TPU precision for UNesT.</td>
<td><h2>2.3×</h2><b>A100 speed advantage on whole-brain UNesT</b><br>3.49 s vs 8.1 s per brain at default precision, six scans, same software. The A100 is also faster at "high", at "highest" and at matched agreement (1.1×).</td>
</tr>
</table>

### Finding 01 — Hardware performance crossover

<p align="center"><img src="assets/width-crossover.svg" alt="Median time per 10,000 MRI patches by CNN width. Default FP32: TPU 46, 53, 62, 91 ms; A100 40, 64, 120, 273 ms. True FP32: TPU 61, 89, 135, 244 ms; A100 57, 156, 528, 1,958 ms." width="760"></p>

The relative advantage changes with the computational workload.
- The A100 leads at the smallest width.
- The TPU leads from 2× width. Its advantage grows to 3× at default precision and 8× under explicit FP32 settings.

The crossover reproduced on USC CARC with the same software versions on both chips: at 8× width the TPU was 3.4× faster at default precision and 7.5× at explicit FP32, and two separate A100 jobs agreed within 1–2%.

*Numerical agreement with the reference was verified at the base model width; extending it to larger widths is future work. Sources: [model-width sweep](results/colab-a100-20261119-width/), [matched CARC runs](results/carc-a100-20261130-459e320/) and [their rerun](results/carc-a100-20261203-459e320/).*

### Finding 02 — Whole-brain segmentation: precision versus latency on both chips

<p align="center"><img src="assets/precision-tradeoff.svg" alt="Compiled UNesT, whole brain, six scans, seconds per brain and voxels differing from CPU FP32. Default: TPU 8.1 s, 0.18–0.28%; A100 3.49 s, 0.015–0.023%. High: TPU 12.2 s, 0.0014–0.0023%; A100 3.09 s, 0.019–0.029%. Highest: TPU 17.0–18.3 s, 8–19 voxels; A100 10.9 s, 3–8 voxels." width="760"></p>

- **For whole-brain UNesT, the A100 is faster at every precision setting**: 2.3× at default, 3.9× at "high" and 1.6× at "highest".
- Raising the TPU's precision to "high" makes its segmentations nearly identical to the reference, but the A100 reaches the same agreement faster with full FP32: 10.9 s vs 12.2 s (1.1×).
- At default precision the A100 also agrees about 10× more closely with the CPU reference.

*Sources: [TPU six-scan precision sweep](results/exp2-stitch-precision-20261126-459e320/), [A100 matched runs](results/carc-a100-20261203-459e320/).*

### Finding 03 — Architectural performance bottlenecks

<table>
<tr>
<td align="center" width="33%"><h2>14×</h2>FLOP variation<br><sub>across six network configurations</sub></td>
<td align="center" width="33%"><h2>1.04–4.7×</h2>A100 lead per window at default precision<br><sub>smallest on the largest network</sub></td>
<td align="center" width="33%"><h2>2 of 6</h2>Networks faster on the TPU<br><sub>at errors below 1e-4: SwinUNETR-48 (2.2×) and UNesT (1.7×)</sub></td>
</tr>
</table>

| Network (per 96³ window) | Default: TPU / A100 | Full FP32 ("highest"): TPU / A100 | Error below 1e-4: TPU "high" / A100 "highest" |
| --- | --- | --- | --- |
| SegResNet | 33.5 / **7.1** ms | 93.8 / **31.7** ms | 61.2 / **31.7** ms |
| SwinUNETR-12 | 24.8 / **18.3** ms | 75.2 / **33.2** ms | 49.0 / **33.2** ms |
| SwinUNETR-24 | 26.2 / **23.6** ms | 76.3 / **53.6** ms | **50.7** / 53.6 ms |
| SwinUNETR-48 | 35.3 / **33.8** ms | **86.7** / 130.5 ms | **60.2** / 130.5 ms |
| UNETR | 16.7 / **11.9** ms | 67.9 / **32.9** ms | 40.7 / **32.9** ms |
| UNesT | 22.1 / **17.9** ms | **69.0** / 77.0 ms | **44.3** / 77.0 ms |

- At default precision and in bf16, the A100 is faster on all six networks. Its lead shrinks as the network grows: 4.7× on the convolution-only SegResNet, 1.04× on SwinUNETR-48.
- The TPU leads only at high precision on the heaviest networks, the same pattern as the Experiment 1 width sweep.
- On the TPU, 89% of UNesT's network time is memory-bound operations, and time per window barely follows FLOPs on either chip.

<p align="center"><img src="assets/unest-profile.svg" alt="UNesT on the TPU v6e: 89% of network execution time is memory-bound operations, 11% other operations" width="760"></p>

*Batch 1, network only; five of the six networks have random weights. Sources: [TPU architecture pilot](results/arch-pilot-20261127-10c2263/), [A100 architecture pilot](results/carc-a100-arch-pilot-20261203-10a1189/), [UNesT profile](results/exp2-profile-20261125-d1ac7e0/).*

### Finding 04 — Compiler behavior and reproducibility

Silent eager fallback, recompilation overhead, shape-dependent performance (1.7–380× slower with dynamic shapes) and precision-cache reuse all show that software execution has to be controlled in accelerator benchmarking. *Sources: [dynamic-shape diagnostics](results/cloud-v6e-20261116-78ea3d2/), [precision-cache probe](results/exp2-stitch-precision-20261126-459e320/).*

*Preliminary results through December 3, 2026. Voxel disagreement measures numerical agreement with CPU FP32, not clinical segmentation accuracy.*

---

## 04 — Hypotheses & Experimental Findings

| Research hypothesis | Experimental finding | Assessment |
| --- | --- | --- |
| Hardware accelerators substantially outperform CPUs. | In Experiment 1, the best configuration on each platform is 54× faster on the TPU and 66× faster on the A100 than on the CPU: 2.56 s vs. 47 ms and 39 ms. The accelerators run at their default precision. | **Supported** |
| TPU inference matches or exceeds GPU performance. | The A100 leads at the smallest CNN width (1.07–1.89×). The TPU leads at larger widths: at 8× width it is 3–3.4× faster at default precision and 7.5–8× faster at true FP32. Across six segmentation networks the A100 is faster at default precision; the TPU is faster at true FP32 on the two heaviest. | **Workload-dependent** |
| TPU advantages generalize to pretrained medical imaging models. | With matched software and settings on six scans, whole-brain UNesT is faster on the A100 at every precision: 3.49 vs. 8.1 s at default, 10.9 vs. 17.0–18.3 s at "highest", and 10.9 vs. 12.2 s at matched agreement. | **Not supported** for this workload |
| JAX provides stronger inference performance on the TPU than PyTorch. | In the controlled benchmark, JAX is about 1.3× faster than compiled PyTorch at default precision. At true FP32 the two are close: 71–92 ms vs. 83–93 ms. | **Supported** (at default precision) |
| Default numerical precision differs across accelerator platforms. | At default settings, the TPU's outputs differ more from the reference than the A100's in both experiments: 7.7e-3 vs. 1.1e-3 maximum error in Experiment 1, 0.18–0.28% vs. 0.015–0.023% of UNesT voxels, and about 10× higher logit error on all six pilot networks. | **Supported** |

---

## 05 — Discussion & Research Implications

**Accelerator performance is workload-dependent.** No single accelerator outperforms the others in every configuration tested. Model size, computational intensity and execution strategy determine which platform is fastest.

**For 3D brain MRI segmentation as tested, the A100 has the advantage.** With matched software, whole-brain UNesT runs faster on the A100 at every precision setting and at matched agreement, and the A100 runs all six pilot networks faster at default precision. The TPU's advantage appears in compute-heavy work at high precision: the 8× wide CNN, and SwinUNETR-48 and UNesT network-only at full FP32 or at errors below 1e-4. These results come from one chip of each kind at batch size 1 per window.

**Numerical precision must be explicitly controlled.** An FP32 tensor datatype does not guarantee full FP32 arithmetic inside accelerator operations. Under the default settings evaluated here, TPU matrix multiplication uses a single bf16 pass, while the A100 uses TF32. Tensor storage precision and internal computational precision are not the same, so meaningful accelerator comparisons need explicit precision settings and validation against common reference outputs.

**Theoretical performance does not guarantee practical efficiency.**
- Six 3D segmentation network configurations take 15–35 ms per window on the TPU and 7–34 ms on the A100 at default precision, despite a 14× variation in FLOPs.
- The highest effective throughput reaches about 3% of the TPU's theoretical bf16 peak, counting convolution and matrix-multiplication FLOPs.
- Profiling UNesT attributes 89% of network execution time to memory-bound operations. This suggests that data movement, rather than arithmetic throughput, may be the main bottleneck for this workload.
- The A100's lead is largest on the convolution-only SegResNet (4.7×) and smallest on the largest network (1.04×). Profiling both chips is needed to explain why.

**Software execution is a critical performance factor.**
- Framework choice and compilation mode change TPU performance: JAX is 1.3× faster than compiled PyTorch, and shape-generic graphs were 1.7–380× slower than static ones.
- Compiler behavior also affected reproducibility: a cached program silently ran at the wrong precision.
- Hardware capabilities alone do not predict inference efficiency.

**Research contribution.** This study establishes a reproducible benchmarking methodology for evaluating 3D medical imaging inference across heterogeneous computing platforms. It characterizes how model architecture, numerical precision and compiler behavior influence performance, providing a foundation for hardware-aware execution strategies that balance inference efficiency, numerical reliability and computational cost.

---

## 06 — Research Limitations

The main limitations: agreement is measured against computational reference outputs rather than expert labels, the architecture pilot is network-only at batch size 1, and the study covers one generation of each accelerator. Expand the table below for all eleven categories.

<details>
<summary><b>Limitation details</b></summary>

| Category | Limitation |
| --- | --- |
| Hardware generalizability | The study evaluates a Google TPU v6e-1 (single chip), an NVIDIA A100 40 GB (Ampere architecture) and an Apple M4 Pro. Findings may not generalize to other accelerator generations, such as the NVIDIA H100, or to multi-chip configurations. |
| Environmental reproducibility | The first A100 runs used Colab (A100-SXM4), where hardware and software are not fully controlled. The matched runs on USC CARC used an A100-PCIE-40GB with the same software versions as the TPU, and reproduced the Colab Experiment 1 pattern. |
| Experimental comparability | In the width sweep, numerical agreement was checked only at the base width. Compiled PyTorch at 8× width ran out of host memory on CARC, so that configuration has no A100 number. "Default" and "high" mean different arithmetic on the two chips, so the comparisons report both time and agreement. |
| Clinical validation | Numerical agreement is measured against computational reference outputs, not expert-annotated segmentation labels. |
| Dataset diversity | Whole-brain segmentation experiments use six T1 MRI scans from a single public dataset. The scans are not skull-stripped. |
| Architecture analysis | The architecture pilot is network-only, at batch size 1, without stitching. Five of its six networks use randomly initialized weights. Neither chip has been profiled across all six networks. |
| Task scope | Experiment 1 uses a randomly initialized CNN. It measures computational performance, not clinical task performance. At base width, most of its TPU time goes to patch extraction. |
| Timing scope | Warm inference latency excludes compilation. Compilation is recorded separately and takes up to about 9 minutes on the TPU (UNesT at "highest"), which matters for small or one-off workloads. |
| Memory measurement | Peak memory is recorded only where a backend reports it, and reporting methods differ, so memory is not compared across platforms. |
| Economic evaluation | Cost is based on published pricing: $2.70 per chip-hour for the TPU v6e in us-east1/us-east5 ([Cloud TPU pricing](https://cloud.google.com/tpu/pricing)). Matched cost-per-scan comparisons are not yet complete. |
| Software maturity | TorchTPU (0.3.0) is still evolving, so the observed compiler behavior may be specific to the versions evaluated. |

</details>

---

## 07 — Future Research Directions

**Experimental validation**

1. Check numerical agreement at the larger CNN widths, and rerun compiled PyTorch at 8× width on the A100 with more host memory.
2. Test larger batches and multi-window batches in the architecture pilot, where the TPU's advantage on compute-heavy work may grow.

**Performance optimization**

3. Profile both accelerators across the six networks to identify bottlenecks: memory bandwidth, tensor layouts, kernel execution and compute utilization.
4. Reduce patch-extraction and data-movement overhead in the smaller-model workloads.

**Practical deployment**

5. Measure inference throughput and cost per scan at comparable levels of numerical agreement.
6. Document TorchTPU's compilation, recompilation and precision-cache behavior, to improve the reproducibility of accelerator benchmarks.

*Longer term: additional MRI datasets and newer accelerator generations.*

---

## 08 — Technical Documentation

Expand the sections below for detailed evidence, experimental controls, reproduction instructions and references. The [full write-up](docs/DETAILS.md) lists the results folder behind each claim.

<details>
<summary><b>Detailed experimental findings and evidence</b></summary>

### Finding 1 — Accelerator performance depends on model size

At 1× width, the A100 is 1.07–1.89× faster than the TPU. The reported sweep shows the TPU taking the lead around the 2×–4× width range. At 8× width:

| Precision | TPU v6e | A100 | TPU speedup |
| --- | ---: | ---: | ---: |
| Default | 91 ms | 273 ms | 3.0× |
| True FP32 | 244 ms | 1,958 ms | 8.0× |

*Lower latency is better. Default FP32 matmul precision differs across devices; the true FP32 comparison controls this precision distinction.*

With the same software versions on both chips (JAX, USC CARC A100-PCIE-40GB), 8× width takes 90.6 vs 309.5 ms at default (TPU 3.4×), 164.3 vs 309.6 ms at "high" (1.9×) and 243.9 vs 1,829.0 ms at "highest" (7.5×). A second CARC job reproduced the A100 numbers within 1–2%.

Evidence: [CPU results](results/cpu-20261117/), [model-width sweep](results/colab-a100-20261119-width/), [CARC run 1](results/carc-a100-20261130-459e320/), [CARC run 2](results/carc-a100-20261203-459e320/).

### Finding 2 — Precision affects both speed and output agreement

On the TPU, the default FP32 matmul setting uses one BF16 pass; the A100 default uses TF32 in the reported configurations. For Experiment 1, the reported numerical error is 7.7e-3 on the TPU versus about 1e-3 on the A100.

In Experiment 2, compiled UNesT on six scans, with the same software versions on both chips:

| Precision | TPU v6e-1 per volume | A100 per volume | TPU voxels differing from CPU FP32 | A100 voxels differing |
| --- | ---: | ---: | --- | --- |
| Default | 8.1 s | **3.49 s** | 0.18–0.28% | 0.015–0.023% |
| `high` | 12.2 s | **3.09 s** | 0.0014–0.0023% | 0.019–0.029% |
| `highest` | 17.0–18.3 s | **10.9 s** | 8–19 voxels | 3–8 voxels |

On the TPU, "high" is 3 bf16 passes and "highest" is 6. On the A100, default runs the convolutions in TF32, "high" adds TF32 matmuls and "highest" is full FP32, so "high" is faster than default there. For at most 0.003% of voxels differing, the A100 ("highest", 10.9 s) is 1.1× faster than the TPU ("high", 12.2 s). The stitching fix that helped the TPU makes no difference on the A100. Compilation takes 22–41 s on the A100 and 80–530 s on the TPU. Voxel disagreement measures numerical reproducibility relative to a reference implementation, not clinical accuracy against ground-truth annotations.

Evidence: [six-scan stitching results](results/exp2-stitch-scans-20261125-899564e/), [TPU six-scan precision sweep](results/exp2-stitch-precision-20261126-459e320/), [A100 matched runs](results/carc-a100-20261203-459e320/).

### Finding 3 — Framework and compiler behavior matter

JAX is about 1.3× faster than compiled PyTorch on the TPU at default precision in the controlled benchmark. Compiler behavior also introduces practical pitfalls:

- Dynamic-shape graphs were 1.7–380× slower than static-shape graphs on TorchTPU 0.3.0.
- Storage-offset guards can trigger repeated recompilation when passing slices of a shared coordinate tensor; separate tensors avoid this particular issue.
- Silent eager fallback and a whole-network compile crash at four windows per batch were observed during development.
- PyTorch's on-disk compilation cache reused a program compiled at one matmul precision in a later process at a different precision, silently producing default-precision results. Precision recipes now use a clean cache for each precision.

Evidence: [framework benchmark](results/cloud-v6e-20261118-8194d4e/), [dynamic-shape diagnostics](results/cloud-v6e-20261116-78ea3d2/), [precision sweep](results/exp2-stitch-precision-20261126-459e320/).

### Finding 4 — FLOPs alone do not explain TPU latency

The architecture pilot covers SegResNet, SwinUNETR at three sizes, UNETR and UNesT. These six network configurations take 15–35 ms per 96³ window at default precision despite a 14× range in FLOPs. The best observed case reaches approximately 3% of the v6e's published 918 BF16 TFLOP/s peak ([hardware specifications](https://docs.cloud.google.com/tpu/docs/v6e)).

Across all six configurations, relative numerical error separates by precision: approximately 0.5–0.8% at default precision, 3e-5 at `high`, and 2e-6 at `highest`.

On the A100 the same six networks take 7–34 ms per window at default precision, so the A100 is faster on every network there (1.04–4.7×) and in bf16 (1.3–4.6×). At full FP32 the TPU is faster on SwinUNETR-48 (1.5×) and UNesT (1.12×). The A100's default error is about 10× lower than the TPU's (5–9e-4), but it has no setting between TF32 and full FP32, so for errors below 1e-4 it must run "highest" while the TPU can run "high"; there the TPU is faster on SwinUNETR-48 (2.2×) and UNesT (1.7×), about even on SwinUNETR-24, and slower on the other three.

Evidence: [TPU architecture pilot](results/arch-pilot-20261127-10c2263/), [A100 architecture pilot](results/carc-a100-arch-pilot-20261203-10a1189/).

</details>

<details>
<summary><b>Experiment 1 — model and execution configurations</b></summary>

### Experiment 1 — Technical details

### Execution configurations

| Platform | JAX | PyTorch |
| --- | --- | --- |
| TPU v6e | `jax.jit` + `vmap` / `lax.map` | TorchTPU eager, DeferAndFuse, `torch.compile(backend="tpu")` |
| GPU | `jax.jit` | CUDA eager, `torch.compile` |
| CPU | `jax.jit` | Eager |

- **Data:** 10,000 random 32³ patches from `ds114_sub009_highres.nii` (256×156×256), seed 42. The T1 scans are from [OpenNeuro ds000114](https://openneuro.org/datasets/ds000114).
- **Model:** randomly initialized 3D CNN with three Conv3d (stride 2) / LayerNorm / GELU blocks, global mean pooling and Dense(64); 74,048 parameters at base width.
- **Variables:** batch size (100–10,000), model width (1×–8×), dtype (FP32, BF16), matmul precision (default, high, highest), execution mode.
- **Metrics:** first-call compilation time; warm latency (median, standard deviation, bootstrap 95% CI); throughput; peak memory where available; output difference against a float64 reference.

</details>

<details>
<summary><b>Reproducibility methodology</b></summary>

### Reproducibility methodology

### Equivalent models and inputs

- Both models load identical weights from `weights/brain_cnn_seed0.npz` in Flax layout. The PyTorch implementation matches asymmetric SAME padding, channel-wise LayerNorm with epsilon 1e-6, and tanh-approximated GELU. `tests/test_equivalence.py` checks output agreement within 1e-5.
- Patch extraction is inside the compiled function in both frameworks: JAX uses `lax.dynamic_slice` inside `jax.jit`; PyTorch gathers patches inside `PatchModel`. Both read the same float32 volume values and compute in the selected dtype.

### Compilation and timing

- `torch.compile` uses `dynamic=False` by default (controlled by `--compile-dynamic`), allowing one static graph per batch size. Coordinate chunks use separate tensors to avoid the storage-offset guard issue.
- Every timing ends when the full `(N, 64)` output is on the host, regardless of device or framework.
- Each configuration is compiled first; first-call time is recorded separately. Warm measurements use interleaved randomized rounds, with configuration order shuffled in each round (`timing.py`).
- Each `bench` call runs in a separate process so JAX and PyTorch do not hold the accelerator simultaneously.
- Precision-specific TorchTPU recipes use clean compiler caches to avoid cross-precision program reuse.

### Numerical references and environment

- Experiment 1 reference outputs are computed with CPU PyTorch in float64 (`mri-bench reference`). `mri-bench compare` evaluates saved outputs against this reference.
- UNesT segmentation comparisons use CPU FP32 as the numerical reference.
- Every run captures package versions, device kind and `TORCH_TPU_*` flags in `run.json`.

</details>

<details>
<summary><b>Quickstart and accelerator environments</b></summary>

### Quickstart (local, CPU)

Python 3.10 or newer. On Apple Silicon, use native arm64 Python rather than an Intel or Rosetta build.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[jax,torch,dev]"
pytest

mri-bench reference --num-patches 1000
mri-bench bench --framework jax --device cpu --num-patches 1000 --batch-sizes 250 1000
mri-bench bench --framework torch --device cpu --num-patches 1000 --batch-sizes 250 1000 --mode eager
mri-bench compare
```

The scan downloads into `data/` on first use (about 40 MB, SHA-256 verified) and is never committed.

### Accelerator environments

- **Google Cloud TPU:** see [`scripts/cloud/`](scripts/cloud/) for VM setup, sweeps and diagnostic scripts.
- **USC CARC:** see [`scripts/carc/`](scripts/carc/) for A100 batch jobs.
- **Colab:** open [`notebooks/colab_pilot.ipynb`](notebooks/colab_pilot.ipynb) through File → Open notebook → GitHub, then run setup and the section for the active runtime. The repository is public, so no GitHub token is needed. Results are written to `MyDrive/mri-tpu-inference/results/`.

Colab is a pilot environment: hardware and software versions can vary between sessions. Controlled accelerator runs provide the basis for final comparisons. TorchTPU installation on a Cloud TPU VM is documented; installation in Colab remains to be verified in this project.

</details>

<details>
<summary><b>Repository layout</b></summary>

### Repository layout

```text
src/mri_tpu_bench/
  data.py          Scan download, normalization and coordinate sampling
  weights.py       Shared weights and Flax/PyTorch layout conversion
  jax_model.py     Flax model and vmap/lax.map pipelines
  torch_model.py   Matched PyTorch model and TorchTPU support
  timing.py        Interleaved benchmark harness and bootstrap CI
  numerics.py      Output comparison metrics
  environment.py   Hardware and software environment capture
  seg.py           UNesT bundle, preprocessing and sliding-window segmentation
  arch.py          Architecture pilot, FLOP counts and logit comparison
  cli.py           mri-bench command-line interface
notebooks/         Colab pilot
scripts/cloud/     Cloud TPU setup, sweeps and diagnostics
scripts/carc/      A100 jobs on USC CARC
weights/           Shared model weights (committed, ~300 KB)
results/           JSONL/CSV run summaries; raw .npy outputs ignored
tests/             CPU-only pytest suite; no download required
```

</details>

<details>
<summary><b>Development and references</b></summary>

### Development

```bash
ruff check . && ruff format --check . && pytest
```

CI runs these checks on every push and pull request. Work on a branch and open a pull request into `main`. After editing the notebook generator, regenerate the notebook:

```bash
python scripts/make_notebook.py notebooks/colab_pilot.ipynb
```

## References

- [OpenNeuro ds000114](https://openneuro.org/datasets/ds000114) — MRI dataset.
- [Cloud TPU pricing](https://cloud.google.com/tpu/pricing) and [TPU v6e specifications](https://docs.cloud.google.com/tpu/docs/v6e).
- [TorchTPU VM setup](https://github.com/google-pytorch/torch_tpu/blob/main/docs/get_started_on_a_vm.md) — installation (`pip install torch_tpu`, Python 3.12) and `device="tpu"`.
- [TorchTPU execution model](https://github.com/google-pytorch/torch_tpu/blob/main/docs/torchtpu_execution_model.md) — eager, DeferAndFuse (`TORCH_TPU_DEFER_AND_FUSE=1`), and `torch.compile(backend="tpu")`.
- [TorchTPU numerical precision](https://github.com/google-pytorch/torch_tpu/blob/main/docs/numerical_precision.md) — default FP32 matmul precision uses one BF16 pass; `high` uses three passes and `highest` uses six.

</details>
