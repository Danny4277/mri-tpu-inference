# Full details: 3D Brain MRI Inference on TPU, GPU and CPU

The short version is the [project poster](../README.md). This page has every result, the method and how to run the code.

**How do hardware and framework affect the latency, throughput, cost and numerical
reproducibility of 3D brain MRI inference?**

Every experiment runs the same models and weights on three platforms, with JAX and with PyTorch
(TorchTPU on the TPU):

| Platform | Role |
|---|---|
| **Google Cloud TPU v6e-1** | System under study ($2.70 per chip-hour in us-east1/us-east5 [1]) |
| **NVIDIA A100 40GB** | GPU reference (Colab, and the USC CARC cluster) |
| **Apple M4 Pro, 14 cores** | CPU reference |

```mermaid
flowchart LR
    W["Same weights"] --> J["JAX"]
    W --> P["PyTorch / TorchTPU"]
    J --> T["TPU v6e-1"]
    J --> G["A100 40GB"]
    J --> C["M4 Pro CPU"]
    P --> T
    P --> G
    P --> C
    T & G & C --> M["Latency, throughput, cost,<br/>agreement with a full-precision reference"]
```

* **Experiment 1, a controlled benchmark:** a 74k-parameter 3D CNN on 10,000 patches of 32³ from
  a T1 brain scan. Batch size, model width (1x to 8x), dtype and matmul precision are swept.
* **Experiment 2, a real model:** MONAI's pretrained UNesT (87M parameters), whole-brain
  segmentation into 133 structures, on six T1 scans from OpenNeuro ds000114.
* **Architecture pilot:** six 3D segmentation networks (SegResNet, SwinUNETR at three sizes,
  UNETR, UNesT), network only, per 96³ window, on the TPU and the A100.

## Expected vs found

| Expectation going in | Result | Evidence |
|---|---|---|
| Accelerators far outpace the CPU | **Confirmed.** The M4 Pro's best is 2.56 s per 10,000 patches, about 50x the TPU and 60x the A100. | `results/cpu-20261117/` |
| The TPU matches or beats the A100 | **Depends on model size.** At 1x width the A100 is 1.07-1.89x faster. From 2x-4x width the TPU leads, and at 8x it is 3.0x faster at default precision (91 vs 273 ms) and 8.0x at true fp32 (244 vs 1,958 ms). With matched software on USC CARC: 3.4x and 7.5x. | `results/colab-a100-20261119-width/`, `results/carc-a100-20261130-459e320/` |
| ...on a real model | **No, for this workload.** With matched software and settings on six scans, whole-brain UNesT is faster on the A100 at every precision: 3.49 vs 8.1 s per volume at default, 3.09 vs 12.2 s at "high", 10.9 vs 17.0-18.3 s at "highest", and 10.9 vs 12.2 s at matched agreement. | `results/carc-a100-20261203-459e320/`, `results/exp2-stitch-precision-20261126-459e320/` |
| ...across segmentation networks | **Mostly not.** Network only, batch 1: the A100 is faster on all six networks at default (1.04-4.7x) and in bf16. At full fp32 the TPU is faster on SwinUNETR-48 (1.5x) and UNesT (1.12x); for errors below 1e-4 (TPU "high" vs A100 "highest") it is faster on those two (2.2x, 1.7x). | `results/carc-a100-arch-pilot-20261203-10a1189/`, `results/arch-pilot-20261127-10c2263/` |
| JAX is strongest on the TPU | **Confirmed.** JAX is 1.3x faster than compiled PyTorch at default precision. | `results/cloud-v6e-20261118-8194d4e/` |
| The TPU's default precision is lower than the GPU's | **Confirmed.** Default fp32 is one bf16 pass on the TPU and TF32 on the A100. Experiment 1 error: 7.7e-3 vs 1.1e-3. UNesT: 0.18-0.28% vs 0.015-0.023% of voxels changed vs CPU fp32, about 10x more. | `results/carc-a100-20261130-459e320/`, `results/carc-a100-20261203-459e320/` |

## Latest findings (2026-12-03): the matched A100 runs on USC CARC

* **Whole-brain UNesT is faster on the A100 at every precision** (six scans, compiled, same
  versions as the TPU): 3.49 vs 8.1 s per volume at default, 3.09 vs 12.2 s at "high", 10.9 vs
  17.0-18.3 s at "highest". At matched agreement (at most 0.003% of voxels off CPU fp32) the A100
  is 1.1x faster. The stitching fix makes no difference on the A100. Results are in
  `results/carc-a100-20261203-459e320/`.
* **Architecture pilot on the A100.** 7-34 ms per window at default, faster than the TPU on every
  network; the lead shrinks from 4.7x (SegResNet) to 1.04x (SwinUNETR-48). At full fp32 the TPU
  wins on SwinUNETR-48 and UNesT. Results are in `results/carc-a100-arch-pilot-20261203-10a1189/`.
* **Experiment 1 reproduced.** A second CARC job matched the first within 1-2%.

## Earlier findings (2026-11-26 and 27)

* **Compiled precision on the TPU (UNesT, six scans).**
  * "high": 0.0014-0.0023% of voxels differ from CPU fp32. That is about 100x fewer than the
    default, for 1.5x the time (12.2 s vs 8.1 s per volume).
  * "highest": 8-19 voxels differ, for 2.25x the time.
  * Results are in `results/exp2-stitch-precision-20261126-459e320/`.
* **A TorchTPU pitfall: compiled programs reused across precisions.**
  * PyTorch's on-disk compile cache reused a program compiled at one
    `set_float32_matmul_precision` in a later process at a different one. The run then
    silently gave default-precision results.
  * Every recipe now runs each precision with a clean cache.
* **Architecture pilot: TPU time barely follows model size.**
  * All six networks take 15-35 ms per window at default precision, although their FLOPs
    differ 14x.
  * The best case reaches about 3% of the v6e's 918 bf16 TFLOP/s peak [2].
  * The precision levels separate cleanly on every network: default about 0.5-0.8% relative
    error, "high" about 3e-5, "highest" about 2e-6.
  * Results are in `results/arch-pilot-20261127-10c2263/`.

## What cannot be concluded yet

* **Why the TPU trails at default precision on these networks.** Neither chip has been profiled
  across all six networks.
* **Numerical agreement at larger CNN widths**, and compiled PyTorch at 8x width on the A100 (it
  ran out of host memory).
* **Cost per scan.** Not yet computed for the A100.

## Future work

1. Test larger and multi-window batches in the architecture pilot.
2. Profile both chips' per-window time (full-resolution, few-channel layers or layout padding).
3. Remove the patch-extraction loop that dominates Experiment 1 at 1x width.
4. Report cost per scan at matched accuracy.
5. Report the TorchTPU issues found: silent eager fallback, recompiles on dynamic shapes, the
   precision reused through the compile cache, and the whole-network compile crash at 4 windows
   per batch.

[1] https://cloud.google.com/tpu/pricing
[2] https://docs.cloud.google.com/tpu/docs/v6e

## Experiment 1 in detail


| | JAX | PyTorch |
|---|---|---|
| **TPU v6e** | `jax.jit` + `vmap` / `lax.map` | TorchTPU: eager, DeferAndFuse, `torch.compile(backend="tpu")` |
| **GPU** | `jax.jit` | CUDA: eager, `torch.compile` |
| **CPU** | `jax.jit` | eager |

* **Workload:** 10,000 random 32³ patches from one T1 brain MRI (`ds114_sub009_highres.nii`, shape 256×156×256), seed 42.
* **Model:** a 3D CNN with 3 × (Conv3d stride 2, LayerNorm, GELU), global mean and Dense(64), 74,048 parameters, randomly initialised.
* **Variables:** batch size (100 to 10,000), precision (fp32, bf16), matmul precision (default, high, highest), execution mode.
* **Metrics:** first-call (compile) time; warm latency (median, std, bootstrap 95% CI); throughput; peak memory where the backend reports it; output difference against a float64 reference.

## Methodology

* **Identical weights everywhere.** `weights/brain_cnn_seed0.npz` holds the weights in Flax layout, and both models load them. The PyTorch model is matched to Flax's conventions:
  * asymmetric "SAME" padding;
  * LayerNorm over channels, eps 1e-6;
  * tanh-approximated GELU.

  `tests/test_equivalence.py` checks that the two outputs agree to within 1e-5.
* **Patch extraction inside the compiled function in both frameworks.** JAX slices each patch with `lax.dynamic_slice` inside `jax.jit`. PyTorch gathers the patches inside `PatchModel`, so `torch.compile` compiles extraction and the CNN as one graph. Both read a float32 volume's values and compute in the chosen dtype, so the patches are identical.
* **Static shapes for `torch.compile`.** Compile mode uses `dynamic=False` by default (`--compile-dynamic`), so Dynamo builds one graph per batch size. Each chunk of coordinates is its own tensor, since TorchTPU's Dynamo guards on storage offset and recompiles for every slice of a shared tensor. On TorchTPU 0.3.0 the shape-generic (`auto`) graphs were 1.7 to 380 times slower (`results/cloud-v6e-20261116-78ea3d2/`).
* **Same end point for every timing.** Each run ends when the full (N, 64) output is on the host, for every framework and device.
* **Interleaved, randomised rounds.** Each configuration is compiled first and its first-call time recorded. It is then warmed up and timed over R rounds, with the order shuffled every round, so drift during a session affects all configurations equally (`timing.py`).
* **One process per framework.** Each `bench` call is a separate process, so JAX and PyTorch never hold the accelerator at the same time.
* **float64 reference.** PyTorch on CPU in float64 computes the reference outputs (`mri-bench reference`). `mri-bench compare` scores every saved output against it.
* **Full environment record.** Every run saves package versions, device kind and `TORCH_TPU_*` flags in `run.json`.

## Repository layout

```
src/mri_tpu_bench/
  data.py         scan download (checksum-pinned), normalisation, coordinate sampling
  weights.py      framework-neutral weights and Flax <-> PyTorch layout conversion
  jax_model.py    Flax model, vmap / lax.map pipelines
  torch_model.py  PyTorch model matched to Flax, chunked pipeline, TorchTPU support
  timing.py       interleaved benchmark harness with bootstrap CI
  numerics.py     output comparison metrics
  environment.py  version and hardware capture
  seg.py          Experiment 2: UNesT bundle, preprocessing, sliding-window segmentation
  arch.py         architecture pilot: network builders, FLOP counts, logit comparison
  cli.py          `mri-bench` command line
notebooks/colab_pilot.ipynb   Colab pilot (generated by scripts/make_notebook.py)
scripts/cloud/                Cloud TPU VM setup, sweep and diagnostic scripts (see its README)
scripts/carc/                 A100 jobs on the USC CARC cluster
weights/                      shared model weights (committed, 300 KB)
results/                      run summaries (JSONL/CSV committed; raw .npy outputs ignored)
tests/                        pytest suite (CPU only, no download needed)
```

## Quickstart (local, CPU)

Python 3.10 or newer. On Apple Silicon, use a native arm64 Python, not an Intel or Rosetta build, or jaxlib will fail.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[jax,torch,dev]"
pytest
mri-bench reference --num-patches 1000
mri-bench bench --framework jax   --device cpu --num-patches 1000 --batch-sizes 250 1000
mri-bench bench --framework torch --device cpu --num-patches 1000 --batch-sizes 250 1000 --mode eager
mri-bench compare
```

The scan downloads into `data/` on first use (about 40 MB, SHA-256 verified) and is never committed.

## Colab pilot

Open `notebooks/colab_pilot.ipynb` in Colab: File, then Open notebook, then the GitHub tab. Run setup, then the section for the current runtime (TPU, GPU or CPU). The repo is public, so the notebook clones it without a token. Results go to `MyDrive/mri-tpu-inference/results/`.

**Caveats:**
* Colab is a pilot environment. Hardware and software versions are not under our control and can change between sessions, so the final numbers will come from Cloud runs.
* TorchTPU's documentation covers installation on a Cloud TPU VM (`pip install torch_tpu`, Python 3.12). Installation on Colab is not documented and is still to be verified.

## TorchTPU references

* [Get started on a VM](https://github.com/google-pytorch/torch_tpu/blob/main/docs/get_started_on_a_vm.md): install steps and `device="tpu"`.
* [Execution model](https://github.com/google-pytorch/torch_tpu/blob/main/docs/torchtpu_execution_model.md): strict eager, DeferAndFuse (`TORCH_TPU_DEFER_AND_FUSE=1`), `torch.compile(backend="tpu")`.
* [Numerical precision](https://github.com/google-pytorch/torch_tpu/blob/main/docs/numerical_precision.md): the default fp32 matmul precision is a single bf16 pass; `high` uses 3 passes and `highest` uses 6.

## Development

* `ruff check . && ruff format --check . && pytest` must pass. CI runs the same checks on every push and pull request.
* Work on a branch and open a pull request into `main`.
* Regenerate the notebook after editing `scripts/make_notebook.py`:

  ```bash
  python scripts/make_notebook.py notebooks/colab_pilot.ipynb
  ```
