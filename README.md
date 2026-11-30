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

<sub>Hardware and framework coverage varies by experiment: Experiment 1 compares JAX and PyTorch; Experiment 2 uses PyTorch/MONAI; the architecture pilot is currently TPU-only.</sub>

> **Experimental reproducibility.** Controlled comparisons use shared model weights, identical inputs, the same timing end point (output on the host), interleaved randomized benchmark rounds (Experiment 1), and validation against common reference outputs. Hardware, software versions, execution settings and results are recorded with every run to support independent reproduction.

---

## 03 — Preliminary Results

<table>
<tr>
<td width="50%"><h2>54–66×</h2><b>Accelerator speedup over CPU</b><br>Best observed configurations: 2.56 s on the CPU, 47 ms on the TPU and 39 ms on the A100.<br><sub>The accelerators use default precision and the CPU uses full FP32, so these are best-observed performance comparisons, not matched-precision speedups. Sources: the Experiment 1 runs of Nov 16–18 (<a href="results/cpu-20261117/">CPU</a>, <a href="results/cloud-v6e-20261118-8194d4e/">TPU</a>, <a href="results/colab-a100-20261116/">A100</a>). The width chart below is a separate Nov 19 sweep (46.4 and 39.6 ms at base width).</sub></td>
<td width="50%"><h2>8×</h2><b>TPU speed advantage</b><br>Over the A100 at 8× CNN width, under explicit FP32 precision settings.</td>
</tr>
<tr>
<td><h2>~100×</h2><b>Lower voxel disagreement</b><br>Using high versus default TPU precision for UNesT.</td>
<td><h2>14×</h2><b>FLOP variation</b><br>Across six model configurations, despite TPU window latencies of 15–35 ms.</td>
</tr>
</table>

### Finding 01 — Hardware performance crossover

<p align="center"><img src="assets/width-crossover.svg" alt="Median time per 10,000 MRI patches by CNN width. Default FP32: TPU 46, 53, 62, 91 ms; A100 40, 64, 120, 273 ms. True FP32: TPU 61, 89, 135, 244 ms; A100 57, 156, 528, 1,958 ms." width="760"></p>

The relative advantage changes with the computational workload.
- The A100 leads at the smallest width.
- The TPU leads from 2× width. Its advantage grows to 3× at default precision and 8× under explicit FP32 settings.

*Numerical agreement with the reference was verified at the base model width; extending it to larger widths is future work. Source: [model-width sweep](results/colab-a100-20261119-width/).*

### Finding 02 — Numerical precision versus latency

<p align="center"><img src="assets/precision-tradeoff.svg" alt="Compiled UNesT on TPU v6e, seconds per brain and disagreement with CPU FP32: default 8.1 s and 0.18–0.28% of voxels; high 12.2 s and 0.0014–0.0023%; highest 17.0–18.3 s and 8–19 voxels." width="760"></p>

Raising the TPU's matmul precision makes its segmentations nearly identical to the reference output, at a cost in time. All three times are measured. *Source: [six-scan precision sweep](results/exp2-stitch-precision-20261126-459e320/).*

### Finding 03 — Architectural performance bottlenecks

<table>
<tr>
<td align="center" width="33%"><h2>14×</h2>FLOP variation<br><sub>across six network configurations</sub></td>
<td align="center" width="33%"><h2>15–35 ms</h2>TPU latency per window<br><sub>same six configurations</sub></td>
<td align="center" width="33%"><h2>89%</h2>UNesT memory-bound time<br><sub>share of network execution time</sub></td>
</tr>
</table>

<p align="center"><img src="assets/unest-profile.svg" alt="UNesT on the TPU v6e: 89% of network execution time is memory-bound operations, 11% other operations" width="760"></p>

Theoretical compute does not translate directly into practical efficiency. *Sources: [architecture pilot](results/arch-pilot-20261127-10c2263/), [UNesT profile](results/exp2-profile-20261125-d1ac7e0/).*

### Finding 04 — Compiler behavior and reproducibility

Silent eager fallback, recompilation overhead, shape-dependent performance (1.7–380× slower with dynamic shapes) and precision-cache reuse all show that software execution has to be controlled in accelerator benchmarking. *Sources: [dynamic-shape diagnostics](results/cloud-v6e-20261116-78ea3d2/), [precision-cache probe](results/exp2-stitch-precision-20261126-459e320/).*

*Preliminary results through November 27, 2026. Voxel disagreement measures numerical agreement with CPU FP32, not clinical segmentation accuracy.*

---

## 04 — Hypotheses & Experimental Findings

| Research hypothesis | Experimental finding | Assessment |
| --- | --- | --- |
| Hardware accelerators substantially outperform CPUs. | In Experiment 1, the best configuration on each platform is 54× faster on the TPU and 66× faster on the A100 than on the CPU: 2.56 s vs. 47 ms and 39 ms. The accelerators run at their default precision. | **Supported** |
| TPU inference matches or exceeds GPU performance. | The A100 leads at the smallest CNN width (1.07–1.89×). The TPU leads at larger widths: at 8× width it is 3× faster at default precision and 8× faster at true FP32. | **Workload-dependent** |
| TPU advantages generalize to pretrained medical imaging models. | Preliminary UNesT results favor the A100: 3.20 s vs. 8.1 s per brain. Comparisons at matched execution settings and precision are still pending. | **Inconclusive** |
| JAX provides stronger inference performance on the TPU than PyTorch. | In the controlled benchmark, JAX is about 1.3× faster than compiled PyTorch at default precision. At true FP32 the two are close: 71–92 ms vs. 83–93 ms. | **Supported** (at default precision) |
| Default numerical precision differs across accelerator platforms. | At default settings, the TPU's outputs differ more from the reference than the A100's in both experiments: 7.7e-3 vs. about 1e-3 maximum error in Experiment 1, and 0.22% vs. 0.019% of UNesT voxels. | **Supported** |

---

## 05 — Discussion & Research Implications

**Accelerator performance is workload-dependent.** No single accelerator outperforms the others in every configuration tested. Model size, computational intensity and execution strategy determine which platform is fastest.

**Numerical precision must be explicitly controlled.** An FP32 tensor datatype does not guarantee full FP32 arithmetic inside accelerator operations. Under the default settings evaluated here, TPU matrix multiplication uses a single bf16 pass, while the A100 uses TF32. Tensor storage precision and internal computational precision are not the same, so meaningful accelerator comparisons need explicit precision settings and validation against common reference outputs.

**Theoretical performance does not guarantee practical efficiency.**
- Six 3D segmentation network configurations take 15–35 ms per window on the TPU, despite a 14× variation in FLOPs.
- The highest effective throughput reaches about 3% of the TPU's theoretical bf16 peak, counting convolution and matrix-multiplication FLOPs.
- Profiling UNesT attributes 89% of network execution time to memory-bound operations. This suggests that data movement, rather than arithmetic throughput, may be the main bottleneck for this workload.
- Further profiling is needed to find out whether this holds for the other architectures.

**Software execution is a critical performance factor.**
- Framework choice and compilation mode change TPU performance: JAX is 1.3× faster than compiled PyTorch, and shape-generic graphs were 1.7–380× slower than static ones.
- Compiler behavior also affected reproducibility: a cached program silently ran at the wrong precision.
- Hardware capabilities alone do not predict inference efficiency.

**Research contribution.** This study establishes a reproducible benchmarking methodology for evaluating 3D medical imaging inference across heterogeneous computing platforms. It characterizes how model architecture, numerical precision and compiler behavior influence performance, providing a foundation for hardware-aware execution strategies that balance inference efficiency, numerical reliability and computational cost.

---

## 06 — Research Limitations

The main limitations: the whole-brain GPU comparison is not yet matched, agreement is measured against computational reference outputs rather than expert labels, and the study covers one generation of each accelerator. Expand the table below for all eleven categories.

<details>
<summary><b>Limitation details</b></summary>

| Category | Limitation |
| --- | --- |
| Hardware generalizability | The study evaluates a Google TPU v6e-1 (single chip), an NVIDIA A100 40 GB (Ampere architecture) and an Apple M4 Pro. Findings may not generalize to other accelerator generations, such as the NVIDIA H100, or to multi-chip configurations. |
| Environmental reproducibility | The GPU runs for Experiment 1 used Colab, where hardware and software configurations are not fully controlled. The A100 and TPU software versions were not identical. |
| Experimental comparability | Fully matched A100 whole-brain segmentation experiments are still pending. The existing A100 UNesT run predates the stitching fix used on the TPU. In the width sweep, numerical agreement was checked only at the base width. |
| Clinical validation | Numerical agreement is measured against computational reference outputs, not expert-annotated segmentation labels. |
| Dataset diversity | Whole-brain segmentation experiments use six T1 MRI scans from a single public dataset. The scans are not skull-stripped. |
| Architecture analysis | The architecture pilot is TPU-only, at batch size 1. Five of its six networks use randomly initialized weights. |
| Task scope | Experiment 1 uses a randomly initialized CNN. It measures computational performance, not clinical task performance. At base width, most of its TPU time goes to patch extraction. |
| Timing scope | Warm inference latency excludes compilation. Compilation is recorded separately and takes up to about 9 minutes on the TPU (UNesT at "highest"), which matters for small or one-off workloads. |
| Memory measurement | Peak memory is recorded only where a backend reports it, and reporting methods differ, so memory is not compared across platforms. |
| Economic evaluation | Cost is based on published pricing: $2.70 per chip-hour for the TPU v6e in us-east1/us-east5 ([Cloud TPU pricing](https://cloud.google.com/tpu/pricing)). Matched cost-per-scan comparisons are not yet complete. |
| Software maturity | TorchTPU (0.3.0) is still evolving, so the observed compiler behavior may be specific to the versions evaluated. |

</details>

---

## 07 — Future Research Directions

**Experimental validation**

1. Complete matched-precision A100 experiments on USC CARC, with the same inference and stitching settings as the TPU runs.
2. Extend the architecture pilot to NVIDIA GPUs, to find out whether the observed bottlenecks are specific to the hardware.

**Performance optimization**

3. Profile accelerator execution across the six networks to identify bottlenecks: memory bandwidth, tensor layouts, kernel execution and compute utilization.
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

Evidence: [CPU results](results/cpu-20261117/), [model-width sweep](results/colab-a100-20261119-width/).

### Finding 2 — Precision affects both speed and output agreement

On the TPU, the default FP32 matmul setting uses one BF16 pass; the A100 default uses TF32 in the reported configurations. For Experiment 1, the reported numerical error is 7.7e-3 on the TPU versus about 1e-3 on the A100.

In Experiment 2, default-precision UNesT output differs from CPU FP32 in about 0.22% of voxels on the TPU versus 0.019% on the A100. On the TPU, increasing compilation precision substantially reduces this disagreement:

| TPU precision | Time per volume | Disagreement with CPU FP32 |
| --- | ---: | --- |
| Default | 8.1 s | 0.22% of voxels |
| `high` | 12.2 s (~1.5× default) | 0.0014–0.0023% of voxels |
| `highest` | ~2.25× default | 8–19 voxels |

The compiled A100 UNesT pilot measured 3.20 s per volume versus 8.1 s on the TPU. The TPU result includes a stitching fix that the earlier A100 run did not use; this is not yet a matched-configuration comparison. Voxel disagreement measures numerical reproducibility relative to a reference implementation, not clinical accuracy against ground-truth annotations.

Evidence: [controlled GPU results](results/colab-a100-20261116/), [UNesT pilot](results/exp2-unest-20261117/), [six-scan stitching results](results/exp2-stitch-scans-20261125-899564e/), [six-scan precision sweep](results/exp2-stitch-precision-20261126-459e320/).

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

These are network-only TPU measurements; the corresponding A100 runs are required before attributing the observed latency floor to the TPU rather than the models.

Evidence: [architecture pilot](results/arch-pilot-20261127-10c2263/).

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
- **Colab:** open [`notebooks/colab_pilot.ipynb`](notebooks/colab_pilot.ipynb) through File → Open notebook → GitHub, then run setup and the section for the active runtime. The private repository requires a read-only GitHub token stored in Colab Secrets as `GITHUB_TOKEN`. Results are written to `MyDrive/mri-tpu-inference/results/`.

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
