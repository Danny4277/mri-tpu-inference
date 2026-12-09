# Full details: 3D brain MRI inference on TPU, GPU and CPU

The [README](../README.md) is the summary. This page records the methods, timing boundaries, coverage and caveats behind every number in it, and how to run the code. Each number is mapped to its source in [CLAIMS.md](CLAIMS.md); measured results live in [`results/`](../results/) and are not changed here.

**Question.** How do hardware, framework, numerical precision and execution strategy affect the latency, throughput, projected cost and numerical agreement of 3D brain MRI inference?

## 1. Platforms and software coverage

| Platform | Role | Software |
|---|---|---|
| Google Cloud TPU v6e-1 (one chip), us-east5-b; asia-northeast1-b for Experiment 3 | System under study | JAX 0.12.1; PyTorch 2.13.0 + TorchTPU 0.3.0; MONAI 1.6.1; libtpu 0.0.53, 0.0.53.1, 0.0.53.2 or 0.0.54 depending on the session |
| NVIDIA A100-PCIE-40GB on USC's high-performance computing cluster, run by the USC Center for Advanced Research Computing (CARC) | Primary GPU | JAX 0.12.1; PyTorch 2.13.0 (`torch.compile`, Inductor); MONAI 1.6.1; final job: driver 580.159.04 (CUDA 13.0), torch 2.13.0+cu130 |
| NVIDIA A100-SXM4-40GB on Google Colab | Early runs only (Nov 16–19), historical context | Colab's own versions, which differ from the TPU's |
| Apple M4 Pro, 14 cores | CPU baseline and float64 / FP32 reference outputs | JAX, PyTorch |

"Matched JAX versions" means the same JAX version and benchmark code on the TPU and the A100-PCIe. It does not mean the same compiler backend (XLA:TPU with libtpu vs XLA:GPU with CUDA) or the same batch size. Colab results are never mixed into the primary ratios. libtpu changed between TPU sessions, and its effect has not been isolated.

## 2. Workloads

* **Experiment 1, controlled CNN.** A 3D CNN of three blocks (stride-2 Conv3d, LayerNorm, GELU), a global mean and Dense(64); 74,048 parameters at width 1. A `width` multiplier scales the channels; width 8 has about 60× the parameters and FLOPs. Input: 10,000 patches of 32³ cut from one T1 scan (`ds114_sub009_highres.nii`, 256 × 156 × 256) at seed-42 coordinates. Swept: batch size (100–10,000), dtype (fp32, bf16), matmul precision (default, "high", "highest"), framework and execution mode. Weights are random (seeded).
* **Experiment 2, whole-brain segmentation.** MONAI's pretrained UNesT (87M parameters, bundle `wholeBrainSeg_Large_UNEST_segmentation` version 0.2.7 ([Hugging Face tag 0.2.7](https://huggingface.co/MONAI/wholeBrainSeg_Large_UNEST_segmentation/tree/0.2.7)), weights pinned by SHA-256 `79a52ccd…c422` in `seg.py`) segments each scan into 133 structures. Six T1 scans from OpenNeuro ds000114: the pilot and sub-01 to sub-05 (ses-test), each pinned by hash. Preprocessing is the bundle's own inference normalization (`NormalizeIntensityd`, z-score over non-zero voxels) applied to the native-space scan. The bundle's documentation says input should be registered to MNI305 space before inference; this study did not register the scans, so the label maps are not representative of the model's intended accuracy. They are used only to measure agreement between computations.
* **Experiment 3, architecture pilot.** Six network configurations (SegResNet, UNETR, UNesT, SwinUNETR at feature sizes 12, 24 and 48), network only, one 96³ window at batch 1. Five use fixed-seed random weights; UNesT uses its pretrained weights.

### Sliding-window inference (Experiment 2)

The bundle is configured for 96³ inputs, so MONAI's `sliding_window_inference` runs UNesT on a 96³ region of interest (ROI) that slides across the volume at overlap 0.7: 7 × 4 × 7 = 196 windows on a 256 × 156 × 256 scan. For each window MONAI:

1. multiplies the prediction by an importance map. No call in this repository passes `mode`, so MONAI 1.6.1 uses its default `mode="constant"`, for which `compute_importance_map` returns ones. The multiply still runs (`tt_jit_mul` in the profile); the weighting is **constant, not Gaussian**;
2. adds the weighted logits into a 1 × 133 × 256 × 156 × 256 FP32 buffer (5.44 GB) and the weights into a one-channel count map.

At the end MONAI divides the logits buffer by the count map and returns weighted-average logits. **Our code then takes the argmax** over the 133 channels, casts to uint8 and copies the label map to the host (`seg.py`). The cost-analysis README's timing-boundary table describes this stitching as "Gaussian-weighted"; that wording is wrong and is recorded as a correction in CLAIMS row 69 rather than edited in the historical record.

## 3. Controls

* **Weights.** Both CNN implementations load one `.npz` in Flax layout; `tests/test_equivalence.py` checks agreement within 1e-5. In the December validation (`cloud-v6e-20261207-width-validation-f3c3994`) each width's weight file was SHA-256-pinned and the job verified the hashes before running. The November width sweeps exported weights inside each job and did not keep them, so their weights cannot be shown identical to the shared files.
* **References.** float64 CPU outputs for Experiment 1; CPU FP32 label maps (Experiment 2) and logits (Experiment 3) for the larger models.
* **Static shapes and clean caches.** `torch.compile` runs use `dynamic=False`; each coordinate chunk is its own tensor; precision-specific TorchTPU runs use empty compile caches.
* **Scheduling.** Experiment 1 times each configuration's first call separately, then runs two untimed warm-ups and ten timed rounds with the order shuffled each round. Each `bench` call is its own process.
* **Records.** Every run writes package versions, device kind and flags to `run.json`. Success is established from these records, not process exit codes.

### Historical vs shared-weight coverage

| Data | Weights | Numerics coverage |
|---|---|---|
| Nov 16–19 TPU and Colab runs, including the width sweeps | Exported in each job, not kept | float64 comparison at width 1 only; none above width 1 |
| A100-PCIe runs 1 and 2 (Nov 30, Dec 3) | Exported in each job; run 2's width-8 file not kept | Run 1: width 1 only. Run 2: re-validated offline at widths 1 and 8 (`carc-a100-width-revalidation-20261206`) |
| Dec 7 TPU validation | Shared, SHA-256-verified | Every successful configuration (48 of 48 JAX, 27 of 36 compiled PyTorch) at widths 1, 2, 4, 8 against float64; the 9 failed configurations produced no outputs to compare |
| Dec 8 A100-PCIe final job | The same shared files, hash-verified in the job; each run records the file it loaded | JAX: widths 2 and 4 complete (3 precisions × 4 batch sizes), width 1 default (4 batch sizes), width 8 "highest" batch 2,000; compiled PyTorch width 8 (9 of 12). Every output against the same float64 references |
| Experiments 2 and 3 | Pinned bundle weights; seeded random weights | Every reported configuration against a CPU FP32 reference |

## 4. Timing boundaries

| Experiment | Inside the timed interval | Outside it |
|---|---|---|
| 1 | Patch extraction from the device-resident volume, the network, and the copy of all 10,000 outputs to the host | Volume upload, weight loading; compilation except in the first call |
| 2 | `sliding_window_inference` over all windows, the argmax, the uint8 cast and the copy of the label map to the host | Reading and normalizing the scan, upload, bundle loading; compilation except in the first call |
| 3 | One network call on a device-resident window, then a one-element host copy as the synchronization point | Window upload, weight loading, the full-output comparison |

**Host dispatch vs device time.** TorchTPU dispatches asynchronously. In Experiment 2 the host *returns* from `sliding_window_inference` after about 0.14 s (0.143 s unprofiled, 0.168 s profiled); the following argmax-plus-copy interval, timed separately in Python, takes 9.833–9.839 s unprofiled (9.816 s profiled). In the XProf trace, the host's `CopyTpuToCpu` event lasts 9,815.6 ms. The interval and the event are measured differently and are reported separately. A timer stopped at the return would report a speedup that does not exist, which is why every timing ends at a host copy.

**First call.** The first call in a fresh process includes compilation, tracing, cache lookups, first-touch allocation and one full inference. It is first-call overhead, not compile-only time, and compile caches were not fully controlled in every session.

## 5. Precision settings by backend

| Label | TPU v6e, FP32 tensors (JAX and TorchTPU) | A100, FP32 tensors (PyTorch) |
|---|---|---|
| default | 1 bf16 pass | TF32 convolutions (cuDNN default), FP32 matmuls |
| "high" | 3 bf16 passes | TF32 convolutions and matmuls |
| "highest" | 6 bf16 passes (≈ FP32) | full FP32 (cuDNN TF32 switched off) |

These settings govern matmuls and convolutions only. Under JAX on the A100, default and "high" both behave as TF32. `torch.set_float32_matmul_precision` does not control cuDNN convolutions, which have their own TF32 switch (`configure_cuda` in `torch_model.py`). The TorchTPU documentation describes the setting for matmuls; that it also changes convolution results on the TPU is observed in our outputs, not documented for TorchTPU 0.3.0.

Statements about the A100's intermediate precision refer to the settings evaluated here: among them, none lies between TF32 and full FP32. They are not a statement about every arithmetic mode the hardware supports.

## 6. Results

### 6.1 Experiment 1: CNN scaling

Shared weights and float64 references, JAX 0.12.1 on both chips; TPU from the Dec 7 validation, A100-PCIe from the Dec 8 final job; each chip at its fastest tested batch size (`throughput-analysis-20261208/cnn_best_tested.csv`). Ratios are computed from unrounded medians.

| Width | Precision | TPU v6e-1, ms (batch) | A100-PCIe, ms (batch) | Faster |
|---|---|---:|---:|---|
| 1× | default | 46.03 (250) | 42.26 (10,000) | A100 1.09× |
| 2× | default | 52.82 (250) | 68.02 (10,000) | TPU 1.29× |
| 2× | "high" | 73.95 (250) | 67.92 (10,000) | A100 1.09× |
| 2× | "highest" | 89.80 (250) | 169.90 (10,000) | TPU 1.89× |
| 4× | default | 61.67 (250) | 136.89 (10,000) | TPU 2.22× |
| 4× | "high" | 94.69 (250) | 137.22 (10,000) | TPU 1.45× |
| 4× | "highest" | 136.53 (250) | 580.95 (2,000) | TPU 4.26× |
| 8× | "highest" | 244.06 (2,000) | 1,871.78 (2,000 only) | TPU 7.67× |

* **The crossover depends on precision:** between widths 1 and 2 at default, between 2 and 4 at "high". At "highest" the TPU leads at every jointly tested width (2, 4 and 8), but the crossover location is not established (width 1 "highest" was not measured on the A100 in this job).
* **Matched batch** (`cnn_matched_batch.csv`): same direction in every row; width 1 default and width 2 "high" at batch 250 are near ties (A100 1.001× and 1.005×).
* **Coverage.** A100 width 1 "high"/"highest" and width 8 default/"high" were not run with the shared weights. The width-8 anchor tested batch 2,000 only, so the A100's best width-8 batch is not established. This is not a complete four-width factorial.
* **Historical rows, kept separate** (`cnn_width8_historical.csv`, `throughput-analysis-20261206/exp1_comparison.csv`): A100-PCIe runs 1 and 2 measured width 8 at default and "high" in 309–314 ms (TPU 3.42–3.45× and 1.88–1.91× faster) and width 1 at "high" (A100 1.24–1.26×) and "highest" (near tie), with weights exported per job. Their width-8 "highest" (1,829–1,856 ms) agrees with the shared-weight anchor (1,872 ms) within 2.5%.
* **Compiled PyTorch, width 8 (A100).** 9 of 12 configurations ran; all three batch-10,000 runs failed with CUDA out-of-memory (§6.6). TPU faster at every matched configuration that ran: default 1.38–1.54×, "high" 1.24–1.31×, "highest" 3.82–3.91×. At "highest", batch 2,000, A100 compiled PyTorch took 1,316.3 ms and A100 JAX 1,871.8 ms in the same job (PyTorch 1.42× faster).
* From width 2 to 8 at "highest", TPU time grew 2.7× and A100 time 11×.
* At width 1 the TPU spends about 31–34 ms of ~46 ms extracting patches; XLA lowers the per-patch `lax.dynamic_slice` under `vmap` to a serial loop (~3.1–3.4 µs per patch). Source: XProf traces from the Nov 19 width sweep, documented in [`PROFILES.md`](../results/cloud-v6e-20261119-width-e90a44e/PROFILES.md). Four batched `lax.gather` variants did not remove it (`cloud-v6e-20261120-gather-a47ffa8`).
* **What is and is not established:** the extraction overhead and the scaling are measured; the mechanism behind the crossover, including why the TPU's time grows so slowly with width, was not isolated.
* In the historical Colab sweep (different software) the TPU led from width 2 at default and "highest". On the TPU, JAX is about 1.3× faster than compiled PyTorch at default (`cloud-v6e-20261118-8194d4e`). Best observed accelerator vs CPU: 54.7× (TPU) and 65.3× (A100), at default precision against full-FP32 CPU, so not at matched precision.

### 6.2 Numerical agreement at all widths (Dec 7 validation, TPU)

JAX at widths 1, 2, 4, 8 and compiled PyTorch at widths 2, 4, 8, each at three precisions and four batch sizes, against float64 with shared weights. The ranges cover every successful configuration (48 JAX, 27 compiled PyTorch); the nine failed batch-10,000 PyTorch configurations have no outputs:

| Precision | Max abs error | Relative L2 | Patches with error > 1e-3 |
|---|---|---|---|
| default | 7.0e-3 – 8.7e-3 | 2.6e-3 – 4.3e-3 | 8,681 – 8,831 |
| "high" | 3.4e-5 – 5.0e-5 | 1.53e-5 – 1.72e-5 | 0 |
| "highest" | 3.5e-7 – 5.6e-7 | 8.33e-8 – 1.63e-7 | 0 |

* "High" cuts the maximum error 176–239× relative to default, "highest" 14,298–24,284×. No systematic numerical error growth across the tested widths; at default, width 8 has the smallest maximum error.
* **JAX vs compiled PyTorch.** At matching width, precision and batch, their maximum absolute errors against the common float64 reference differ by at most 0.7% at default (≤ 10% at "high", ≤ 9% at "highest"; relative L2 by < 0.05%, ≤ 0.1% and ≤ 13%). This compares error metrics; no direct comparison of the two frameworks' output arrays was made.
* Weights re-exported on the TPU differ from the shared CPU export by up to 3.6e-7, the same order as the "highest" error.
* For the three JAX configurations compared with the Nov 19 sweep, timings agreed within 1%: width 1 default batch 250 (46.4 → 46.0 ms), width 8 default batch 250 (90.6 → 90.4 ms) and width 8 "highest" batch 2,000 (244.0 → 244.1 ms). Other configurations were not compared. Compiled-PyTorch width 8 default measured 134.9, 280.1 and 216.9 ms on three dates.

**A100-PCIe, shared weights (Dec 8).** Against the same float64 references (`carc-a100-final-20261208-e14acb6/cnn_numerics.csv`):

| A100 configuration | Max abs error | Patches with error > 1e-3 |
|---|---|---|
| JAX width 1 default | 1.12e-3 | 16–17 |
| JAX widths 2 and 4, default and "high" | 9.1e-4 – 9.2e-4 | 0 |
| JAX "highest" (widths 2, 4, 8) | 8.2e-7 – 2.19e-6 | 0 |
| Compiled PyTorch width 8: default / "high" / "highest" | 4.0e-4 / 9.3e-4 – 9.5e-4 / 7.9e-7 – 9.5e-7 | 0 |

* The zero-patch statements cover these configurations only. The TPU's default error is 6–10× the A100's; at "highest" the TPU's error is smaller.
* **Default vs "high" under JAX:** outputs are byte-identical in 6 of the 8 width-2/4 batch configurations; width 2 batch 250 and width 4 batch 2,000 differ by at most 2.19e-4 and 3.49e-4 (`cnn_default_vs_high_identity.csv`). This is an observation for these configurations, not a general rule.
* Re-exporting the weights on the A100 (JAX on GPU) and on the cluster CPU did not reproduce the shared files byte for byte (largest differences 3.3e-7 and 8.9e-8); no benchmark used those exports.

**A100 (run 2, re-validated offline).** At width 8, "highest" agrees with float64 to 1.3e-6 – 2.5e-6, default and "high" to 9.3e-4. With JAX, default and "high" outputs are byte-identical in 6 of 7 batch configurations at widths 1 and 8. **The exception is width 1 at batch 250**, where they differ by at most 3.5e-4 and have the same 1.12e-3 error against float64. Compiled PyTorch's default and "high" outputs differ at every batch size. Run 2's width-8 weight file was not kept, so its byte-identity to the shared weights cannot be established; its "highest" agreement is consistent with them.

### 6.3 Experiment 2: whole-brain segmentation

Agreement is the worst-scan count of label voxels differing from the CPU FP32 output of the same scan (10,223,616 voxels per scan).

**Best available configurations, six scans** (TPU 1 window per batch, buffered stitching; A100 4 windows per batch, MONAI default stitching):

| Threshold | TPU v6e-1 | A100-PCIe | Faster |
|---|---:|---:|---|
| ≤ 0.03% | 12.26 s ("high", 240 voxels) | 3.09 s ("high", 3,002 voxels) | A100 3.97× |
| ≤ 0.003% | 12.26 s ("high", 240 voxels) | 10.94 s ("highest", 8 voxels) | A100 1.12× |
| ≤ 20 voxels | 18.03 s ("highest", 19 voxels) | 10.94 s ("highest", 8 voxels) | A100 1.65× |

**Matched execution, six scans** (1 window per batch and buffered stitching on both chips, same scans and UNesT weights; A100 from the Dec 8 job; `throughput-analysis-20261208/wholebrain_matched_*.csv`):

| Threshold | TPU v6e-1 | A100-PCIe | Faster (sum of per-scan medians) | Per scan |
|---|---:|---:|---|---|
| ≤ 0.03% | 12.26 s ("high", 240 voxels) | 3.44 s ("high", 2,956 voxels) | A100 3.56× | A100 on all 6, 3.54–3.58× |
| ≤ 0.003% | 12.26 s ("high", 240 voxels) | 15.74 s ("highest", 9 voxels) | TPU 1.28× | TPU on all 6, 1.27–1.29× |
| ≤ 20 voxels | 18.03 s ("highest", 19 voxels) | 15.74 s ("highest", 9 voxels) | A100 1.15× | A100 on all 6, 1.08–1.16× |

* Both selected configurations meet each threshold on every scan, so the per-scan and aggregate eligibility agree. Arithmetic (3 bf16 passes vs full FP32) and compilers still differ, and each chip ran in one session.
* The best-available and matched comparisons are kept separate. They differ mainly because A100 "highest" at 4 windows per batch (10.94 s, Dec 3, default stitching) is about 1.4× faster than at 1 window (15.74 s, Dec 8).
* The pilot-only comparison reported earlier (TPU 12.34 s vs A100 15.63 s at 1 window per batch, A100 with default stitching) is consistent: the Dec 8 pilot at "highest" took 15.67 s.
* By label the A100 is faster at default (3.92 vs 8.12 s), "high" (3.56×) and "highest" (1.15×). At default the A100 agrees 7–10× more closely (0.015–0.023% vs 0.18–0.28% of voxels).
* **A100 first calls** (fresh process, fresh TorchInductor cache, Triton cache not isolated): 28.3–32.1 s at default and "high", 42.4–49.6 s at "highest". The first step's 49.6 s is the largest; later "highest" steps took 42.4–42.6 s.
* **A100 memory:** first call 18.7 GiB (20.1 GB) peak allocated; timed runs 8.4 GiB (9.0 GB) allocated, 8.9–10.6 GiB reserved; host RSS about 1.9 GiB.

**A100 batch scaling, pilot scan only** (`pilot_batch_scaling_a100.csv`; not merged with six-scan results):

| Precision | 1 / 2 / 4 / 8 windows per batch (s/scan) | Voxels ≠ CPU | Timed peak GPU memory, allocated / reserved (GiB) |
|---|---|---|---|
| default | 3.92 / 3.66 / 3.49 / 3.82 | 1,940–1,972 | 8.4 / 8.9 → 15.3 / 20.5 |
| "high" | 3.45 / 3.25 / 3.11 / 3.40 | 2,539–2,620 | 8.4 / 8.9 → 15.3 / 20.5 |
| "highest" | 15.67 / 14.03 / 10.54 / 8.84 | 5–12 | 8.4 / 10.6 → 15.3 / 20.1 |

First-call peaks were 18.7–19.8 GiB allocated; host RSS stayed at 1.8–2.2 GiB. 8 windows per batch is the largest size tested, not a capacity limit (40 GB card). The TPU has no counterpart above 1 window per batch.

**Network only, A100** (`network_batch_scaling_a100.csv`): per-window time barely changes with batch at default (UNesT 16.6 → 15.2 ms, SwinUNETR-48 33.1 → 31.9 ms from batch 2 to 8) but falls 46% (UNesT 68.9 → 37.4 ms) and 52% (SwinUNETR-48 123.0 → 59.3 ms) at "highest". Timed peak allocated memory reaches 4.7 GiB (UNesT) and 6.6 GiB (SwinUNETR-48) at batch 8.

* On the TPU, "high" cuts voxel disagreement about 100× (to 0.0014–0.0023%) for 1.5× the time.
* The TPU runs 1 window per batch because the whole-network compile crashes at 4 and 8 (§6.6).

### 6.4 Buffered stitching

Passing `buffer_steps=1, buffer_dim=-1` to `sliding_window_inference` groups the 196 windows into 7 overlapping slabs of 28 along z. Each window is added into a 2.04 GB slab instead of the 5.44 GB accumulator, and each slab is added into the accumulator once.

| Stitching, compiled UNesT, FP32, pilot scan | s per volume (median of 2) | Voxels differing from default |
|---|---:|---:|
| MONAI default | 9.94 | — |
| `buffer_steps=1, buffer_dim=-1` | **8.11** (−18.4%; 9.9396 → 8.1137 s) | **0** |
| Own window loop, compiled add | 12.27 | 0 |
| `buffer_steps=4, buffer_dim=-1` | 52.89 | 0 |

* On all six scans the fix is 18.4–18.8% faster in FP32, with a label map identical to the default's; with bf16 it reaches 6.97–7.04 s (`exp2-stitch-scans-20261125-899564e`).
* **On the A100 the fix produced no measurable latency improvement in the tested A100 configurations.** Within one session (Dec 3, pilot), buffered stitching was 0.07–0.36% slower than the default in all five pairs (fp32 and bf16; 1 and 4 windows per batch; default and "highest"). The same buffered configuration measured on Dec 3 and Dec 8 differed by +0.45%, +0.01% and −4.2%, so session variability exceeds any stitching effect (`a100_stitching_comparison.csv`).
* The 1.83 s saved is about a third of the stitching and weighting time in the pre-fix profile. The buffered path was not profiled, so how much of the saving came from stitching, and whether it moves less memory, are inferences.

### 6.5 Profiling: what is measured and what is inferred

One XProf trace (session `2026_11_25_03_50_13`, xprof 2.24.2; `exp2-profile-20261125-d1ac7e0`). Configuration: compiled UNesT, FP32 default, 1 window per batch, MONAI default stitching, before the buffered fix. **Input: a synthetic random volume** (`torch.randn`, seed 0) with the pilot scan's shape, not the MRI. Work per window depends on shape, not values.

| Evidence | Statement |
|---|---|
| **Measured** (trace durations) | Per volume: network 41.2% of device time (20.80 ms per window), `tt_jit_copy__as_strided` 35.0%, `tt_jit_add_as_strided_inverse` 21.6%, constant-weight multiply 1.75%; stitching 56.6%, 58.4% with weighting. Duty cycle 99.1%. Per call: `copy.4` 7.53 ms, its dynamic-update-slice 8.84 ms, `copy_add_fusion` 1.77 ms, the add program's dynamic-update-slice ≈ 9.0 ms. |
| **HLO text** | The copy program copies the full `f32[1,133,256,156,256]` buffer and dynamic-update-slices the window region into it, with no `input_output_alias`. The add program declares `may-alias` and ends in a full-shape dynamic-update-slice. Window offsets are compile-time constants, so there is one program per offset. |
| **Inferred** | That these programs come from MONAI's `out[idx] += p` (the trace has no source metadata). That the aliased update still costs about a full-buffer pass. How many bytes actually crossed HBM: a full-shape dynamic-update-slice does not by itself prove a given amount of physical traffic, because XLA can perform one in place. |
| **Cost-model estimates** | Network: ≈ 25.1 TFLOP/s (2.65% of the 946.7 TFLOP/s roofline denominator, which differs from Google's published 918 TFLOP/s bf16 figure) and ≈ 545 GB/s (about a third of the 1,525.5 GiB/s roofline HBM peak). |
| **Classification, not saturation** | XProf classifies 89.2% of network time as HBM-bound. The available evidence does not establish that HBM bandwidth was saturated: the estimated traffic is about a third of peak and the program-level roofline point is at 30% of HBM bandwidth. |
| **Not measured** | MXU utilization (no usable hardware counters). The buffered path. |

A back-of-the-envelope floor for one window's accumulator slice (≈ 940 MB read and written) at the roofline HBM peak is about 0.6 ms, against ≈ 28.5 ms measured per window for the stitching programs. The floor is arithmetic, not a measurement.

**A100 profiles (Dec 8).** torch.profiler operator tables on the real pilot scan with buffered stitching, plus network-only and JAX CNN profiles (`carc-a100-final-20261208-e14acb6/profiling_summary.csv`). Percentages are of the profiler's "Self CUDA time total" for that run:

| Profiled run | Timed wall | Self-CUDA total | `aten::cudnn_convolution` | `add_` + `mul` | Device-to-host copy |
|---|---:|---:|---:|---:|---|
| Whole brain, 1 window/batch, "highest" | 15.67 s | 15,692 ms | 13,548 ms (86.3%) | 382 ms (2.4%) | 1 copy, 1.84 ms |
| Whole brain, 4 windows/batch, default | 3.52 s | 3,509 ms | 1,603 ms (45.7%) | 384 ms (10.9%) | 1 copy, 3.40 ms |
| Network only, batch 2, "highest": UNesT / SwinUNETR-48 | — | 383 / 766 ms | 88.6% / 87.0% | — | — |
| Network only, batch 2, default: UNesT / SwinUNETR-48 | — | 85 / 164 ms | 49.8% / 36.7% | — | — |

* **Measured:** the operator times and copy events above; kernel names (FP32 implicit-GEMM kernels at "highest", TF32 at default).
* **Inferred:** that `add_` and `mul` outside the compiled network are the stitching accumulation and weighting (2–11% of GPU time).
* **Not established:** whether the GPU is compute-bound. Convolution dominating GPU time does not show that the hardware's arithmetic units were saturated; Nsight Compute could not run (GPU performance counters not permitted), so no occupancy, Tensor Core or bandwidth figures exist. Three Nsight Systems reports are preserved but not analyzed.
* **Not comparable with the TPU profile:** that profile used a synthetic input, MONAI's original stitching, FP32 default and 1 window per batch, with XProf's device-time boundaries. The A100 profiles use the real scan, buffered stitching and torch.profiler's self-CUDA totals. Percentages from the two are not directly comparable.
* **JAX CNN traces (width 1 and 8, default, batch 2,000):** summed kernel time 39.3 and 307.7 ms against timed medians of 41.2 and 310.0 ms, assuming each capture covers one sweep, which was not verified.

**Experiment 1 profiling provenance.** The width-1 extraction figures come from eight XProf traces of the Nov 19 width sweep. They are preserved outside git; capture command, software, configuration and SHA-256 hashes are in [`PROFILES.md`](../results/cloud-v6e-20261119-width-e90a44e/PROFILES.md).

### 6.6 Compiler behavior and failures

* **Dynamic shapes.** `torch.compile(dynamic=auto)` graphs on TorchTPU 0.3.0 were 1.7–380× slower than static ones (`cloud-v6e-20261116-78ea3d2`).
* **Storage-offset guards and silent eager fallback.** Slicing one shared coordinate tensor made Dynamo recompile per chunk until its limit (64), then run eagerly without error. An early "highest is ignored at small batch" finding came from this fallback.
* **Compile cache reused across precisions.** With PyTorch's on-disk FX graph and AOTAutograd caches on, a process at a new matmul precision reused a program compiled at another, silently producing default-precision results (`exp2-stitch-precision-20261126-459e320`). Recipes now clear caches per precision.
* **UNesT at 4 and 8 windows per batch.** The whole-network TorchTPU compile crashes with `CollapsedBoundIsAdmissible ... Scaled window bound is not full coverage nor a power of 2`, triggered by the `nestViT` transformer levels (`exp2-unest-20261123-compile-5ecfed0`, `exp2-stock-bundle-20261125-5828737`). The stock bundle runs eagerly at 4 windows per batch (14.80 s per scan).
* **Dec 7 batch-10,000 failures.** All nine compiled-PyTorch configurations at batch 10,000 (widths 2, 4, 8 × three precisions) failed at their first call with `BackendCompilerFailed`, while every process exited 0. Earlier sessions had compiled batch 10,000 for the configurations run then (widths 1, 2, 4, 8 at default; widths 1 and 8 at "high" and "highest"); widths 2 and 4 at "high" and "highest" had not been run at that batch before. The session also differed in libtpu (0.0.54) and empty caches. The cause is not determined; the full console log was lost.
* **A100 batch-10,000 failures (Dec 8).** The three compiled-PyTorch width-8 runs at batch 10,000 failed with CUDA out-of-memory (a 23.43 GiB allocation with about 19.1 GiB free), recorded inside their steps; the processes exited 0. Session peak GPU memory of the successful runs was 25.0 GB (default, "high") and 22.7 GB ("highest"). The host-memory failure of an earlier attempt did not recur: the job's batch-step peak RSS was 43.06 GiB of the 64 GB reserved.

### 6.7 Experiment 3: architectures

At default precision the A100 is faster on all six (1.04–4.7×; SwinUNETR-48 is a near tie). Below relative L2 1e-4 (TPU "high" vs A100 "highest") the TPU is faster on SwinUNETR-48 (2.17×) and UNesT (1.74×), near-tied on SwinUNETR-24 (1.06×), and slower on SegResNet, SwinUNETR-12 and UNETR. FLOPs per window vary 14× while TPU latency at default spans 15–35 ms; the best TPU case reaches about 3% of the published 918 TFLOP/s bf16 peak (a FLOP-count estimate). Sources: `arch-pilot-20261127-10c2263`, `carc-a100-arch-pilot-20261203-10a1189`.

## 7. Throughput and projected cost

| UNesT, six scans | First call (s) | Warm (s/scan) | Scans per hour (derived) |
|---|---:|---:|---:|
| TPU "high", 1/batch | 399.5–406.3 | 12.26 | 294 |
| TPU "highest", 1/batch | 523.4–532.3 | 18.03 | 200 |
| A100 "high", 1/batch, buffered (matched) | 28.3–32.1 | 3.44 | 1,046 |
| A100 "highest", 1/batch, buffered (matched) | 42.4–49.6 | 15.74 | 229 |
| A100 "high", 4/batch (best available) | 22.5–23.1 | 3.09 | 1,166 |
| A100 "highest", 4/batch (best available) | 37.7–38.4 | 10.94 | 329 |

**Derived throughput.** Warm s/scan is the mean of the six per-scan warm medians, and scans per hour = 3,600 / that mean, equivalently total scans / total median processing time (`scripts/throughput_analysis.py`). It is not 3,600 divided by a median across scans, and not a measured hour of work. TPU first calls that reused a program compiled earlier in the same session (four default-precision scans, 13.6–14.4 s) are listed but never used as first-call overhead (`scripts/throughput_analysis_20261208.py`).

**Projected cost.** Cost ($) = hourly price ($/h) × execution time (s) / 3,600 (`cost.prorated_cost`), with no rounding or minimum billing. Prices: Google Cloud on-demand list prices, us-east1, snapshot of 2026-12-06: TPU v6e-1 $2.70/h; `a2-highgpu-1g` $3.67/h. A100 times were measured on the A100-PCIe and priced as an A2 (A100-SXM4) VM on which no benchmark ran. Warm cost per 1,000 scans: TPU $9.19 / $9.19 / $13.52 and A100 $3.15 / $11.16 / $11.16 at ≤ 0.03%, ≤ 0.003% and ≤ 20 voxels. At ≤ 0.003% the TPU is 17.6% cheaper per warm scan although 1.12× slower. Against the matched A100 (1 window per batch, buffered: $3.51 / $16.06 / $16.06) the TPU is 42.8% cheaper at ≤ 0.003% and 15.8% cheaper at ≤ 20 voxels, where it is 1.15× slower; the A100 stays cheaper at ≤ 0.03% (`cost-analysis-20261208`). In Experiment 1 the TPU is cheaper per patch in every shared-weight row, including width 1 default (A100 1.09× faster, 1.25× more expensive).

**First-call amortization.** Compile-once cost of *n* scans ($) = hourly price ($/h) × [first call (s) + (*n* − 1) × warm (s)] / 3,600; the first inference is inside the first call. At ≤ 0.003% the model projects the TPU cheaper from roughly **137 scans** (crossover at 136.04). This holds only if the compiled program is reused for every scan, the process runs without interruption, the 2026-12-06 prices apply, and the configurations are the agreement-eligible ones selected at that threshold (TPU "high", 1 window per batch; A100 "highest", 4 windows per batch). If every scan recompiles, the TPU is 7.8–12.9× more expensive at every *n*; at the other two thresholds the cheapest A100 configuration costs less at every *n*. Recomputed from the same inputs on Dec 8, the crossover is unchanged (136.04). **Under matched execution** (TPU "high" vs A100 "highest", both 1 window per batch and buffered, A100 first call 49.6 s) the TPU is projected cheaper from roughly **38 scans** (37.99); TPU "highest" vs A100 "highest" crosses at about 139 scans (138.3). All three crossovers are approximate model projections under their stated assumptions, not experimentally established thresholds. If every scan recompiles, the matched TPU "high" is 6.0× more expensive. No run processed that many scans in one session. Costs exclude data loading, preprocessing, storage, networking and idle time; no billing record exists.

## 8. Limitations

| Category | Limitation |
|---|---|
| Clinical scope | Agreement with CPU computations of the same model, not expert labels. Six non-skull-stripped T1 scans from one dataset, in native space rather than the bundle's expected MNI305 space. No clinical claim. |
| Hardware and sessions | One chip of each kind; one session per chip and configuration in Experiments 2 and 3; compiled-PyTorch TPU timings varied up to about 2× between sessions; one identical A100 whole-brain configuration differed by 4.2% between sessions. |
| Partial A100 coverage | Shared-weight A100 CNN data: widths 2 and 4 complete; width 1 default only; width 8 "highest" at batch 2,000 only (best batch not established). A100 whole-brain batch scaling is pilot-only. |
| Historical coverage | November runs: per-job weights not kept; no numerics above width 1. |
| Comparability | The best-available whole-brain comparison uses different windows per batch and stitching. The matched comparison equalizes both on six scans, but arithmetic and compilers still differ; precision labels mean different arithmetic on each chip. |
| Experiments 1 and 3 | Random-weight CNN; five of six architecture-pilot networks use random weights. |
| Profiling | One TPU profile on a synthetic input, before the stitching fix. A100: torch.profiler operator tables only; no hardware counters (Nsight Compute not permitted); Nsight Systems reports not analyzed. MXU and Tensor Core utilization not measured; FLOP and bandwidth rates are cost-model estimates; bytes moved are inferred. |
| Timing | First-call overhead is not compile-only time; compile caches were not fully controlled (the A100 Triton cache was not isolated). A100 whole-brain timed runs recorded memory; profiled and unprofiled times agree within about 1%. |
| Cost | Projections from a dated price snapshot; PCIe timings priced as SXM4; untimed steps excluded. |
| Software | libtpu varied between sessions; the Dec 7 compile failures are unexplained. |

**Future work:** shared-weight A100 coverage at widths 1 and 8 across precisions and batch sizes; TPU whole-brain batching above 1 window; profiling the buffered TPU path and A100 hardware counters; repeated sessions; fused or memory-aware stitching; layout and kernel work on the full-resolution convolution blocks; newer accelerators and more datasets.

## 9. Repository layout

```
src/mri_tpu_bench/
  data.py         scan download (checksum-pinned), normalisation, coordinate sampling
  weights.py      framework-neutral weights and Flax <-> PyTorch layout conversion
  jax_model.py    Flax model, vmap / lax.map pipelines
  torch_model.py  PyTorch model matched to Flax, chunked pipeline, TorchTPU and CUDA settings
  timing.py       interleaved benchmark harness with bootstrap CI
  numerics.py     output comparison metrics
  environment.py  version and hardware capture
  seg.py          Experiment 2: UNesT bundle, preprocessing, sliding-window segmentation, argmax
  arch.py         Experiment 3: network builders, FLOP counts, logit comparison
  throughput.py   derived throughput      cost.py   cost and break-even model
  cli.py          `mri-bench` command line
scripts/cloud/    Cloud TPU recipes          scripts/carc/   A100 jobs on the university cluster
scripts/figures/  figure generators          assets/figures/ README figures
weights/          shared model weights       results/        committed run summaries
docs/             this page, CLAIMS.md       tests/          pytest suite (CPU only)
```

## 10. Quickstart (local CPU)

Python 3.10 or newer; on Apple Silicon use a native arm64 Python.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[jax,torch,dev]"
pytest
mri-bench reference --num-patches 1000
mri-bench bench --framework jax   --device cpu --num-patches 1000 --batch-sizes 250 1000
mri-bench bench --framework torch --device cpu --num-patches 1000 --batch-sizes 250 1000 --mode eager
mri-bench compare
```

The pilot scan downloads into `data/` on first use (about 40 MB) and is verified against its pinned SHA-256 on every load.

The Colab notebook (`notebooks/colab_pilot.ipynb`, generated by `scripts/make_notebook.py`) reproduces the early pilot runs. Colab hardware and software are not under our control, so its results are historical context only.

## 11. References

* Gorgolewski KJ, Storkey A, Bastin ME, Whittle IR, Wardlaw JM, Pernet CR. *A test-retest fMRI dataset for motor, language and spatial attention functions* ([PMC3641991](http://www.ncbi.nlm.nih.gov/pmc/articles/PMC3641991/)). Dataset: [OpenNeuro ds000114](https://openneuro.org/datasets/ds000114), doi:10.18112/openneuro.ds000114.v1.0.2, CC0.
* MONAI Consortium, *wholeBrainSeg_Large_UNEST_segmentation*, bundle version 0.2.7, Apache-2.0: [Hugging Face tag 0.2.7](https://huggingface.co/MONAI/wholeBrainSeg_Large_UNEST_segmentation/tree/0.2.7) (the copy MONAI downloads) and [Model Zoo at commit 55fc1da](https://github.com/Project-MONAI/model-zoo/tree/55fc1da849a70ed35d2900561429c042a86d65de/models/wholeBrainSeg_Large_UNEST_segmentation). Model weights SHA-256 `79a52ccd77bc35d05410f39788a1b063af3eb3b809b42241335c18aed27ec422`. The bundle cites Yu et al., arXiv:2203.02430 (2022); Zhang et al., AAAI 2022; Huo et al., *NeuroImage* 194 (2019).
* [MONAI](https://github.com/Project-MONAI/MONAI) 1.6.1: `monai/inferers/utils.py`, `monai/data/utils.py`.
* [Cloud TPU v6e](https://docs.cloud.google.com/tpu/docs/v6e) and [Cloud TPU pricing](https://cloud.google.com/tpu/pricing).
* TorchTPU: [numerical precision](https://torchtpu.readthedocs.io/en/latest/numerical_precision/), [Introducing TorchTPU](https://pytorch.org/blog/introducing-torchtpu/).
* NVIDIA, [Accelerating AI Training with TF32 Tensor Cores](https://developer.nvidia.com/blog/accelerating-ai-training-with-tf32-tensor-cores/) (2021).
* [XProf](https://github.com/openxla/xprof).

## Development

`ruff check . && ruff format --check . && pytest` must pass; CI runs the same checks on every push and pull request. Regenerate the notebook after editing `scripts/make_notebook.py` with `python scripts/make_notebook.py notebooks/colab_pilot.ipynb`.
