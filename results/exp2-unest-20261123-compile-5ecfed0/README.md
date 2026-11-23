# Experiment 2: compiled TorchTPU run of MONAI UNesT, TPU v6e-1 (2026-11-23)

`scripts/cloud/tpu_seg_compile.sh` at 5ecfed0 on a v6e-1 in us-east5-b (torch 2.13.0,
torch_tpu 0.3.0, libtpu 0.0.53.1, monai 1.6.1). Pilot T1 scan, 196 windows of 96³, overlap 0.7.
Timed runs: 1 warm-up and 3 timed rounds (median shown); probes: 1 round. Label maps compared
with the full-fp32 CPU run of 2026-11-16 (`seg_agreement.csv`; the `.npy` maps are not in git).
`probe_log.tsv` has every step's exit code; 134 is the compiler abort.

## Getting it to compile

| Probe | Result |
|---|---|
| Whole network, 4 windows per batch (the bundle's setting; 2026-11-18) | crash |
| Whole network, 8 windows per batch | crash |
| Whole network, **2** windows per batch | compiles; 11.69 s (1 round) |
| Whole network, **1** window per batch | **compiles: one graph, no graph breaks** |
| Each top-level block alone (4 windows) | only `nestViT` crashes |
| Inside `nestViT` | only `nestViT.levels` (the transformer levels) crashes |

Every crash is the same XLA check failure (`fusion_emitter.cc:3281 CollapsedBoundIsAdmissible
... Scaled window bound is not full coverage nor a power of 2`). It depends on the window batch
size, and only the transformer levels trigger it. Two workarounds therefore exist: compile the
whole network at 1 or 2 windows per batch, or compile everything except `nestViT.levels`
("regional", `seg --compile-skip nestViT.levels`, at the bundle's 4 windows).

## Speed (seconds per volume, median of 3)

| TPU v6e-1 mode | fp32 (default) | bf16 | "high" | "highest" |
|---|---|---|---|---|
| **Compiled, whole network, 1 window/batch** | **9.95** | **8.92** | 9.94* | 9.92* |
| Compiled, regional (`nestViT.levels` eager), 4/batch | 12.44 | 11.54 | 12.54* | 12.51* |
| DeferAndFuse | 10.72 | | | |
| Eager | 14.45 | 12.20 | 17.15 | 21.10 |

\* The precision setting did not take effect in compiled code (see below), so these are not
"high"/"highest" timings.

* The best compiled TPU run is 9.95 s fp32 and 8.92 s bf16. That is 1.08x faster than
  DeferAndFuse and 1.45x faster than eager in fp32. The A100 compiled run was 3.20 s fp32 and
  2.11 s bf16 at 4 windows per batch (`results/exp2-unest-20261117/`), so it is still about
  3.1x faster (fp32) and 4.2x faster (bf16).
* The first call after the compile cache was warm took 16.6 s fp32 and 84 s bf16. The first
  probe, with a cold cache, took 82 s. DeferAndFuse's first call was 407 s.
* DeferAndFuse (10.72 s) and eager (14.45 s) reproduce the single-round numbers from
  2026-11-18 (10.66 s and 14.02 s) to within 0.06 s and 0.43 s.

## Agreement with the CPU fp32 reference

| Run | Voxels differing | Min Dice | Max volume change |
|---|---|---|---|
| Eager "highest" | 0.0001% (12 voxels) | 0.9999 | 0.03% |
| **Eager "high"** | **0.002% (202 voxels)** | **0.9993** | **0.11%** |
| Eager default | 0.225% | 0.983 | 2.09% |
| Compiled whole, default / "high" / "highest" | 0.225%, identical maps | 0.983 | 1.86% |
| Compiled regional, "high" / "highest" | 0.18% | 0.987 | 2.55% |
| DeferAndFuse | 0.223% | 0.983 | 1.86% |
| Compiled whole, bf16 | 0.486% | 0.967 | 3.07% |
| A100 default (TF32), for comparison | 0.019% | 0.998 | 0.22% |

* **"high" (3 bf16 passes) is nearly as accurate as "highest" for a smaller time cost.** In
  eager mode it costs 1.19x over default; "highest" costs 1.46x. It changes 202 voxels, against
  23,049 at default. That is about 10x fewer than the A100's default TF32 (0.019%).
* **Compiled TorchTPU ignored the precision setting.** The whole-network compiled label maps
  at default, "high" and "highest" are identical voxel for voxel and match default precision,
  with the same time. With regional compile, only the eager `nestViT.levels` part picked it up
  (0.18%). The same-day Exp. 1 run (`results/cloud-v6e-20261123-high-5ecfed0/`) shows the likely
  cause: the first precision compiled in a VM session is reused by later compiles (there
  "highest" ran first and default inherited it), and here default-precision probes ran first.
  It is not fully isolated. Either compiled convolutions do not read
  `torch.set_float32_matmul_precision`, or a default-precision program compiled earlier in the
  session was reused, as on 2026-11-18. One TorchTPU doc page lists the ops that read the setting (matmul, linear, attention) without
  convolutions; another names convolutions as MXU ops
  (github.com/google-pytorch/tpu-agent-suite: `.../torch_tpu/doc-concepts/mxu-precision-modes.md`;
  github.com/google-pytorch/torch_tpu: `docs/numerical_precision.md`). The suggested next test is the scoped
  `torch.tpu.precision(...)` context in a fresh VM session.
