# Experiment 1: "high" matmul precision, TPU v6e-1 (2026-11-23)

`scripts/cloud/tpu_high.sh` at 5ecfed0 on a v6e-1 in us-east5-b (jax 0.12.1, torch 2.13.0,
torch_tpu 0.3.0, libtpu 0.0.53.1). 10,000 patches of 32³, fp32, batch sizes 250-10,000, 2 warm-up
calls and 10 timed rounds. Width 1 outputs are compared with the float64 CPU reference
(`numerics_high.csv`); width 8 (`high_w8/`) is timed only. On the TPU, default is 1 bf16 pass,
"high" 3 and "highest" 6 (TorchTPU docs; the JAX mapping is measured here, not documented).

## JAX: "high" is a near-fp32 middle setting

| Precision | Max error vs float64 (width 1) | Width 1, ms (best batch) | Width 8, ms (best batch) |
|---|---|---|---|
| default | 7.7e-3 | 46.5 | 90.6 |
| **"high"** | **4.1e-5** | **51.1 (1.10x)** | **164.3 (1.81x)** |
| "highest" | 4.7e-7 | 60.7 (1.31x) | 243.9 (2.69x) |

* "high" cuts the error 190x for 10% more time at width 1, where the model is a small part of
  the time. At width 8 the cost tracks the extra MXU passes more closely: 1.8x for "high" and
  2.7x for "highest", below the nominal 3x and 6x.
* Errors match earlier sessions (default 7.7e-3, "highest" ~4e-7), and default and "highest"
  times match the width and gather sweeps to within 0.1 ms.

## PyTorch compile: the first precision compiled is reused

| Order run | Requested | Max error (width 1) | Width 1, ms | Width 8, ms |
|---|---|---|---|---|
| 1st | "highest" | 4.3e-7 | 89.7 | 263.0 |
| 2nd | "high" | 4.3e-7 | 88.7 | 254.9 |
| 3rd | default | 4.3e-7 | 86.3 | 255.0 |

All three compiled PyTorch runs gave identical outputs at true-fp32 accuracy and the same time.
Default-precision compile measured 7.7e-3 error at 62.7-65.9 ms in earlier sessions where it ran
first. So the precision of the first compile in a VM session is reused by later compiles of the
same graph, in separate processes. On 2026-11-18 the order was reversed and "highest" got the
default program. The same thing happened in the 2026-11-23 Exp. 2 run: default-precision probes
compiled first, and the later "high"/"highest" compiled runs matched default voxel for voxel
(`results/exp2-unest-20261123-compile-5ecfed0/`). This points to a cached compiled program reused
across processes regardless of `torch.set_float32_matmul_precision`, consistent with the
open torch_tpu issue #6393 noted in `results/cloud-v6e-20261118-8194d4e/`. JAX is not affected. A
fair compiled-PyTorch "high" timing needs a fresh VM, or a cleared compile cache, per precision.
