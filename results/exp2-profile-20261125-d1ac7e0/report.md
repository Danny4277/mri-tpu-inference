# XProf profile: compiled MONAI UNesT whole-brain segmentation, TPU v6e-1, fp32, sw_batch_size 1

Run `20261114T012919Z-36d8ed54d563`. Measured with xprof 2.24.2 (`/Users/danielhernandez/.tpu-agent-venv/bin/python`).

## What ran and how
- Capture wrapper `capture_seg.py` imports the unmodified `profile_seg_workload.py` (its `PaddedPredictor`, constants and UNesT bundle) and repeats its setup: `torch.compile(net, backend="tpu", dynamic=False)`, `sliding_window_inference(roi 96^3, sw_batch_size=1, overlap=0.7)`, then argmax, uint8 and `.cpu().numpy()`. `LIBTPU_INIT_ARGS=--xla_xprof_register_llo_debug_info=true` was set before torch_tpu was imported (no custom-call tracing).
- Order: 1 warm-up volume, then 2 unprofiled timed volumes, then 2 volumes under `torch.profiler.profile(activities=[CPU, PrivateUse1], experimental_config=TpuProfilerConfig(host_tracer_level=2, device_tracer_level=1, python_tracer_level=0))`. Only the 2 timed volumes are in the trace. A last unprofiled volume then timed every predictor call on the host.
- Ran through `compute run` on the gce_tpu_vm profile (v6e-1, torch 2.13.0, libtpu 0.0.53.1, monai 1.6.1). Trace: `prof_logs/plugins/profile/2026_11_25_03_50_13/t1v-n-ec483ff6-w-0.xplane.pb`, 239.5 MB. Each XProf read took 1-3 s.

### Wall-clock (measured, `timings.json`)
| | total s | sliding_window_inference returns s | argmax + .cpu() s |
|---|---|---|---|
| warm-up (compiles) | 85.66 | 71.03 | 14.64 |
| unprofiled 1 / 2 | 9.976 / 9.982 | 0.143 / 0.143 | 9.833 / 9.839 |
| profiled 1 / 2 | 9.984 / 9.998 | 0.168 / 0.169 | 9.816 / 9.828 |

The profiler adds about 0.1% to wall time. `sliding_window_inference` returns after only 0.14 s because every op is queued asynchronously. The host then blocks for 9.83 s in `.cpu()` while the device drains the queue. Each predictor call takes 0.42 ms of host time (median; min 0.39 ms, max 1.54 ms), 82.9 ms per volume in total for 196 calls. torch_tpu's process exit stats: `num_compilations=599`, `num_cache_hits=4154 (87.3%)`.

## What the trace covers
- One host (`/host:CPU`) and one device (`/device:TPU:0`, TPU v6 Lite, 1 core). This is the whole v6e-1, so there is no other tensor-parallel group.
- TPU:0 has 353,604 XLA op occurrences. That is the sum of `occurrences` over the get_hlo_stats rows, and equals the `XLA Ops` line event count in check_kernel_profiling; the 43,641 `counters_0` events are not included. There are 1,976 XLA Modules events.
- The trace window holds the 2 timed volumes: 392 network executions (2 x 196 windows).

## (1) TPU busy vs idle (measured)
| quantity | value | tool |
|---|---|---|
| device duty cycle | 99.1% | get_overview / get_kpi_metrics |
| device idle | 0.9% (IDLE row 179.15 ms over the trace) | get_overview, get_top_hlo_ops |
| total device op time | 19,768.6 ms = 9,884 ms per volume | get_device_time_attribution |
| wall time per volume | 9.98-10.00 s | timings.json |

The TPU is busy almost all of the time, and per-volume latency is device execution time. Host dispatch gaps between the 196 window calls are negligible: the host queues ahead (0.42 ms per call against roughly 50 ms of device work per window). There is no host-to-device transfer per volume, because the input is already on the device. Device time for the final divide, argmax, and int64 and uint8 conversion is about 36 ms per volume (tt_jit_div 23.7, tt_jit_argmax 7.2, tt_jit_zeros 4.6, tt_jit_to_copy 0.3 ms). check_host_boundness returned `INSUFFICIENT_DATA`, because the trace has no step markers.

### Where device time goes, per volume (measured; get_hlo_stats grouped by HLO module from list_hlo_modules)
| part | ms per volume | % of device time | per window |
|---|---|---|---|
| compiled UNesT forward (module `patchEmbed3D_L174_split0_fwd`, 1 program) | 4,077.1 | 41.2% | 20.80 ms |
| stitching: `tt_jit_copy__as_strided` (195 programs, one per window offset) | 3,464.2 | 35.0% | 17.7 ms |
| stitching: `tt_jit_add_as_strided_inverse` (392 programs: 196 for the output and 196 for the count map) | 2,133.6 | 21.6% | 10.9 ms |
| importance-map weighting `tt_jit_mul` | 173.4 | 1.75% | 0.88 ms |
| final divide, argmax, zeros, to_copy, etc. | about 36 | 0.36% | - |
| idle | about 90 | 0.9% | - |

**Sliding-window stitching takes 58.4% of device time (about 5.77 s per volume), more than the network.** This is what makes up the "TPU busy" figure. HLO text (`hlo/*.txt`) shows the mechanism:
- `tt_jit_copy__as_strided`: `copy.4` is a full copy of the f32[1,133,256,156,256] logits accumulator (5.44 GB), 7.53 ms per call. `as_strided_inverse.0` then dynamic-update-slices a 96^3 slice of that same buffer back into it, 8.84 ms per call, and `as_strided.0` slices it, 1.38 ms. The module has no `input_output_alias`.
- `tt_jit_add_as_strided_inverse`: `copy_add_fusion` adds the window prediction into the slice and changes its layout from {4,3,2,1,0} to {4,2,3,1,0} (1.77 ms per call). A full-buffer `as_strided_inverse.0` DUS follows (about 9.0 ms per call), even though this module does declare `may-alias`.
- Each window offset is a different compiled program with its offsets baked in as constants. These programs account for most of the 599 compilations in the warm-up.
- Inferred origin. The trace carries no source metadata for these modules; the attribution comes from the module names, the shapes, and MONAI 1.6.1 source read on the VM (`monai_utils_lines.txt`): `monai/inferers/utils.py:396` `out[ensure_tuple(idx_zm)] += p`, inside `_compute_coords`, called from line 324. Python runs this as getitem, an in-place add on the view, and setitem (`copy_`). torch_tpu's eager path lowers the add and the setitem to the two programs above. The weighting is line 322 (`sw_device_buffer[ss] *= w_t`, tt_jit_mul), the count map is line 310, and the final divide is line 334.
- Moving the bytes a window actually touches would take about 0.6 ms: reading and writing the 133x96^3 fp32 slice is 2 x 470 MB, at 1638 GB/s, the get_roofline_model peak of 1525.5 GiB/s. The measured cost is about 28.5 ms per window. This floor is arithmetic on the measured shapes, not a measurement.

## (2) Inside the compiled network (measured)
Per window: 522.6 GFLOP by the XLA cost model (get_top_hlo_ops) in 20.80 ms, which is 25.1 TFLOP/s, 2.65% of the 946.7 TFLOP/s peak (computed: network flops / network self time / peak_flop_rate). Bytes accessed run at 544.8 GB/s, about 33% of HBM peak. 89.2% of network time is in ops get_hlo_stats classes `bound_by: HBM`, 5.9% in Compute-bound ops, and the rest in VMEM-bound ops.

By UNesT part, in ms per volume (get_hlo_stats tf_op_name prefix):
| UNesT part | ms/vol | % of network | % of device |
|---|---|---|---|
| decoder1 (UNesTBlock at 96^3: UnetResBlock conv1/conv2/conv3 + InstanceNorm + LeakyReLU) | 1605.9 | 39.4% | 16.2% |
| encoder1 (UNesTConvBlock at 96^3 on the 1-channel input) | 1195.0 | 29.3% | 12.1% |
| out (UnetOutBlock, 1x1x1 conv to 133 channels + layout copies) | 582.4 | 14.3% | 5.9% |
| nestViT (NestTransformer3D: patch embedding + transformer attention/MLP blocks) | 344.0 | 8.4% | 3.5% |
| decoder2 | 186.8 | 4.6% | 1.9% |
| decoder3 / decoder4 / decoder5 | 44.7 / 31.2 / 14.5 | 2.2% | 0.9% |
| encoder2 / 3 / 4 / 10 | 8.1 / 20.8 / 15.1 / 7.9 | 1.3% | 0.5% |
| ops with no framework op name | 20.8 | 0.5% | 0.2% |

Patch embedding (`patchEmbed3D.py`) is 78.5 ms per volume (0.8% of device time). The transformer blocks are a small part. The cost sits in the full-resolution (96^3) conv blocks and the 133-channel output. Network time by category: convolution fusion 45.7%, data formatting (layout copies) 26.8%, loop fusion (InstanceNorm and LeakyReLU elementwise) 25.0%. In decoder1: conv 716.8, loop 458.7, data formatting 380.1 ms per volume. In out: data formatting 434.7, conv 147.7 ms per volume.

### Top 20 device ops by self time (get_top_hlo_ops; IDLE excluded), with provenance and fusion
| # | trace name | HLO op | UNesT part (tf_op) | source | per call us | roofline (get_roofline_model) | fused with |
|---|---|---|---|---|---|---|---|
| 1 | select_reduce_fusion.3 | fusion (kOutput) | decoder1 conv_block conv1 | monai/networks/blocks/dynunet_block.py:101 | 1989.6 | HBM, OI 401.4, 7.53% roofline, 5.59% compute | convolution + 2 reduce (InstanceNorm stats) + select/multiply |
| 2 | select_reduce_fusion.7 | fusion | encoder1 layer conv1 (Cin=1) | dynunet_block.py:101 | 1549.9 | HBM, OI 14.6, 4.83%, 0.12% compute (1178 GFLOP/s) | convolution + reduces |
| 3 | copy.1006 | copy (not fused) | out conv | dynunet_block.py:268 | 1079.9 | HBM 53.2% | - |
| 4 | select_reduce_fusion.1 | fusion | decoder1 conv2 | dynunet_block.py:104 | 1021.6 | HBM, OI 274.7, 11.0% | convolution + reduces |
| 5 | select_reduce_fusion.5 | fusion | encoder1 conv2 | dynunet_block.py:104 | 1021.0 | HBM, OI 274.7, 11.0% | convolution + reduces |
| 6 | copy.1007 | copy | out conv (to f32[1,133,96,96,96] NCDHW) | dynunet_block.py:268 | 922.5 | HBM 62.3% | - |
| 7 | broadcast_multiply_fusion | fusion | importance-map weighting (tt_jit_mul) | empty in trace (inferred utils.py:322) | 884.4 | HBM 65.2% | broadcast, multiply |
| 8 | broadcast_add_fusion | fusion (convolution fusion) | out 1x1x1 conv to 133 ch | dynunet_block.py:268 | 753.4 | HBM, OI 14.5, 42.7% | convolution, add (bias) |
| 9-12 | subtract_multiply_fusion(.1/.2/.3) | fusion | InstanceNorm norm2/norm3 in decoder1/encoder1 | dynunet_block.py:105, :109 | 676.6 / 675.9 / 621.7 / 621.6 | HBM ~22% | subtract, multiply, broadcast |
| 13-14 | fusion.18 / fusion.20 | fusion | LeakyReLU (+norm) encoder1/decoder1 | dynunet_block.py:103 | 500.3 / 500.0 | HBM 22.5% | select, subtract, multiply, compare (leaky_relu) |
| 15 | fusion.2227 | fusion | decoder1 conv3 (1x1x1 residual) | dynunet_block.py:107 | 464.7 | HBM 29.8% | convolution + reduces |
| 16-20 | copy.994 / .990 / .998 / .1000 / .1002 | copy (layout transpose) | InstanceNorm / conv3 in encoder1 and decoder1 | dynunet_block.py:105-109 | 452.6 / 448.8 / 448.3 / 417.9 / 408.9 | HBM 30-34% | - |

The stitching ops never appear in the per-op ranking, because each one is split across about 196 per-offset programs. Aggregated (get_hlo_stats): `copy__as_strided/as_strided_inverse.0` 3,448.9 ms total, 8.84 ms per call; `copy.4` 2,935.4 ms, 7.53 ms per call; `add_as_strided_inverse/as_strided_inverse.0` 3,515.4 ms, about 9.0 ms per output call; `copy_add_fusion` 695.6 ms, 1.77 ms per call; `as_strided.0` 537.7 ms, 1.38 ms per call. All rows, including fusion contents, are in `hot_ops.json`.

Every network op's stack carries the frames `profile_seg_workload.py:48` (PaddedPredictor.forward) and `monai/inferers/utils.py:264` (the predictor call). The source line is the MONAI block line, so it is real metadata, not torch_tpu wrapper lines.

### MXU and roofline (measured)
- `mxu_utilization_percent`: get_overview and get_kpi_metrics report "0.0%". get_kernel_utilization returned hardware-counter utilization for one kernel only (`ones.1`), so the trace has no usable per-kernel MXU counters. Treat "0.0%" as "not measured", not as zero MXU work. In its place: program compute_efficiency is 1.09% (get_roofline_model), and the network alone reaches 2.65% of peak FLOP/s (computed above).
- Program roofline (get_roofline_model): bound_by HBM, operational intensity 18.07 FLOP/byte against an HBM ridge of 577.96, roofline efficiency 30.04%, HBM bandwidth 458.27 GiB/s (30.04% of 1525.5).
- The convolutions sit far below both roofs. Even the highest-intensity conv (decoder1 conv1, OI 401) reaches 5.6% of peak compute. Only `fusion.35` is compute-bound (22.9%). The data-formatting copies reach 30-62% of HBM bandwidth. Inferred: the 32-channel 3D convs at 96^3, and the Cin=1 first conv, map poorly to the 2x(256x256) MXUs, and XLA puts layout transposes around InstanceNorm.

## What the profile could not see
- MXU utilization (see above; no usable counters). FLOPs are XLA cost-model values: `flops_provenance: xla_cost_model`, with no opaque custom calls. The only custom calls are XLA-internal (`ConcatBitcast`; `X64Combine`/`X64SplitLow` for argmax's int64 result), 1.5 ms in total. There are no Pallas or Mosaic kernels.
- No source metadata for the eager stitching programs. The attribution to `utils.py:396/322/310/334` is inferred.
- Host side: the trace carries host events, but no step markers (check_host_boundness `INSUFFICIENT_DATA`). The host dispatch numbers come from the instrumentation pass, not from XProf.
- Compile time: the warm-up volume (85.7 s, 599 compilations) is outside the trace.
- sw_batch_size > 1 was not measured: it crashes the compiler, per the request.

## Ranked levers (rank: per-volume latency; device time is wall time here)
| # | kind | share of device time | source_tool | what | next step |
|---|---|---|---|---|---|
| 1 | other (eager sliding-window stitching) | 58.4% (copy_ program 35.0% + add program 21.6% + weighting 1.75%) | get_hlo_stats + list_hlo_modules | `out[idx] += p` runs as 2 eager programs per window that copy or DUS the full 5.44 GB fp32 133-channel accumulator, about 28.5 ms per window against a byte floor of about 0.6 ms | Keep the accumulation from touching the whole buffer per window. Options: MONAI's `buffer_steps`/`buffer_dim` (utils.py:280-285, 320 accumulate into a slab, then write one slice per slab); a compiled/donated accumulate with traced offsets (one program, in place); or a lower-precision or smaller accumulator. Not measured here. |
| 2 | kernel-block (full-res conv blocks: decoder1 + encoder1) | 28.3% (16.2 + 12.1) | get_hlo_stats | 96^3 UnetResBlock convs + InstanceNorm + LeakyReLU, HBM-bound, 4.8-11% of roofline; top op select_reduce_fusion.3 is 7.53% of roofline | Tune the full-res conv path: layout and channel count for the MXU, bf16 activations, fusing norm into the conv. No Pallas kernel file exists: these are XLA fusions. |
| 3 | other (layout copies in the network) | 11.0% (data formatting 2,183.8 ms of 19,768.6) | get_hlo_stats | transposes around InstanceNorm and the out conv; overlaps lever 2 | Look for layouts that avoid the {1,0,4,3,2} to {4,3,2,1,0} transposes |
| 4 | other (133-channel fp32 output head) | 5.9% (out block) + 3.5% (copy_add_fusion relayout) | get_hlo_stats | 1x1x1 conv to 133 ch + 2 full-tensor transposes, then relayout again for stitching | Emit output in the accumulator's layout or dtype, or fold the weighting into the compiled graph |
| 5 | host-critical-path | 0.9% | get_overview | device idle | none needed |
| 6 | recompilation-padding | 0% of steady state | timings / torch_tpu stats | 599 compilations in warm-up (85.7 s), one stitching program per window offset | affects first-volume latency only |

The batch-size lever (sw_batch_size 4) could not be measured, because the compiler crash blocks it.

## Artifacts
- Raw tool outputs: `out/*.json`; HLO text: `hlo/*.txt`; rows: `hot_ops.json`; timings: `timings.json`; MONAI source lines: `monai_utils_lines.txt`; capture script: `capture_seg.py`.
