# XProf traces from the 2026-11-19 width sweep: provenance note

Documentation only. The traces are not in git, and this note adds no new analysis.

## Capture

- **Job:** `job-20261119022414-5b239e`, `scripts/cloud/tpu_width_sweep.sh` at commit `e90a44e` (recorded in the job's `commit.txt`).
- **Hardware:** Cloud TPU v6e-1 (`device_kind` "TPU v6 lite" in `run.json`), us-east5-b.
- **Software,** from `run.json` `environment.packages`: jax / jaxlib 0.12.1, flax 0.12.12, libtpu 0.0.53.1, numpy 2.5.5, python 3.12.16. torch 2.13.0 and torch_tpu 0.3.0 were installed but are not used by these JAX runs. `env_flags` is empty.
- **Times** (`run.json` `timestamp_utc`): width 1 started 2026-11-19 02:37:26 UTC and width 8 at 02:38:03 UTC.
- **Command:** one process per width, the last loop of the script:
  `bench --framework jax --device tpu --weights weights/width{1,8}.npz --batch-sizes 250 10000 --dtypes fp32 bf16 --repeats 3 --profile-dir …/width{1,8}`.
- **Configuration** (`run.json` `config`):
  - 10,000 patches of 32³ from the pilot scan;
  - `--scan` not given, so `data.load_mri` uses `ds114_sub009_highres.nii`;
  - seed 42, static shapes, `matmul_precision` default, 2 warm-ups, 3 timed repeats.
- **Weights:** `weights/width{1,8}.npz` were exported inside the job by `export-weights` and were not kept. Their hashes are unknown, so these are not the shared, hash-pinned weights of the December validation.
- **What each trace covers:** after timing, `cli._profile_jax` wraps one extra call per configuration in `jax.profiler.trace`. The call returns a host array, so each trace covers one full call, ending at the host copy.

## The eight traces

Paths are relative to the job's `x/results/profiles/`; `<host>` replaces the VM's host id. Each directory also holds `ALL_HOSTS.op_stats_v2.pb`, `<host>.trace.json.gz` and one `*.hlo_proto.pb`.

| Width | Batch | dtype | Trace (`.xplane.pb`) | Bytes | SHA-256 | Median of the 3 timed repeats in the same process (ms) |
|---|---:|---|---|---:|---|---:|
| 1 | 250 | fp32 | `width1/bs250-fp32/plugins/profile/2026_11_19_02_37_26/<host>.xplane.pb` | 6,989,408 | `4dcb2a8d257bdb6168787f811bae97a51923a746f2fabdb37de417479b13e6a5` | 46.44 |
| 1 | 250 | bf16 | `width1/bs250-bf16/plugins/profile/2026_11_19_02_37_27/<host>.xplane.pb` | 6,973,446 | `3121e6d6280f25ea73d61a6eff51552442cf57a91a7f13f4ab1501d6c49c2925` | 45.53 |
| 1 | 10,000 | fp32 | `width1/bs10000-fp32/plugins/profile/2026_11_19_02_37_28/<host>.xplane.pb` | 7,328,824 | `e25a6fec680cd841327966e116b0904264204795449d04216dcd8c713fd5d5ff` | 50.64 |
| 1 | 10,000 | bf16 | `width1/bs10000-bf16/plugins/profile/2026_11_19_02_37_29/<host>.xplane.pb` | 7,371,229 | `1ed7d877c10003cc9e2e1f7917bcd2ec119d37f1cd6e2dfb4f67a911afdfec96` | 58.78 |
| 8 | 250 | fp32 | `width8/bs250-fp32/plugins/profile/2026_11_19_02_38_04/<host>.xplane.pb` | 7,070,117 | `956a021b1e903f94960d93a312966a3955e337a50bca88d5f522e650e14c28a3` | 90.59 |
| 8 | 250 | bf16 | `width8/bs250-bf16/plugins/profile/2026_11_19_02_38_05/<host>.xplane.pb` | 7,029,191 | `e9234220dc6c4504f84185e276c2493b8b542197b64c4f41804d5df0a64c9a44` | 82.56 |
| 8 | 10,000 | fp32 | `width8/bs10000-fp32/plugins/profile/2026_11_19_02_38_06/<host>.xplane.pb` | 7,339,912 | `da86991cc5a02ab2d087b81328cbcc71c3d5e434347ae8a240181843388b635c` | 138.59 |
| 8 | 10,000 | bf16 | `width8/bs10000-bf16/plugins/profile/2026_11_19_02_38_07/<host>.xplane.pb` | 7,375,994 | `d69e5adc63946ca4e9fc3ef029f7830edde9e7866126d32d97ce3ffe2b0610c6` | 121.96 |

The medians come from the profiling processes' own `summary.jsonl`, 3 repeats each. They are not the 10-repeat medians in this directory's README.

All eight hashes were checked on 2026-12-07 against the local backup manifest. The traces are preserved locally only.

## What rests on them

- The 31–34 ms of patch extraction at width 1, and the ≈ 3.1–3.4 µs per patch of the serial `dynamic_slice` loop: `src/mri_tpu_bench/jax_model.py` docstring (XProf, 2026-11-19) and `docs/CLAIMS.md` R10.
- No other committed number uses these traces. An uncommitted, unreviewed per-trace analysis exists locally. Its FLOP-rate and MXU estimates are not used anywhere.
