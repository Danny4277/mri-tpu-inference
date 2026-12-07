# Running Experiment 1 on a Cloud TPU VM

These scripts ran the TPU part of the Colab notebook on a Cloud TPU v6e-1 in
November 2026. Jobs go through the TPU agent suite's `compute` command
(`gce_tpu_vm` backend), which copies a script and its inputs to the VM and runs it there.

| File | What it does |
|---|---|
| `setup_venv.sh` | Builds `~/tpu_venv` on the VM: Python 3.12, `torch_tpu` (brings its torch), the suite's TPU requirements (JAX, libtpu, ...), `flax>=0.12.7`, `nibabel`. Ends with a matmul on the TPU in PyTorch and JAX. |
| `tpu_sweep.sh` | The notebook's TPU section: JAX at default and `highest` matmul precision; PyTorch in compile, DeferAndFuse and eager modes; PyTorch compile at `highest`; then the float64 reference and `numerics.csv`. Packs `results/` into `tpu_results.tar.gz`. |
| `tpu_seg.sh` | Experiment 2: MONAI UNesT whole-brain segmentation on the TPU (PyTorch compile fp32 and bf16, compile at `highest`, DeferAndFuse, eager), each step capped at 20 minutes. Packs `results/` into `seg_results.tar.gz`; the label maps in `results/seg/*/outputs/` are compared on the host with `mri-bench seg-compare`. |
| `tpu_width_sweep.sh` | Experiment 1b: the patch CNN at 1x, 2x, 4x and 8x the channels (`export-weights --width`), JAX at default and `highest` precision and PyTorch compile, fp32 and bf16, batch sizes 250-10,000; then XProf traces of JAX at widths 1 and 8 (`bench --profile-dir`). Packs `results/` into `width_results.tar.gz`. Notebook section 8 is the matching A100 run. |
| `tpu_gather_sweep.sh` | Experiment 1b tuned tier: JAX at widths 1/2/4/8 with each patch-extraction method (`bench --gather`; slice, planes and block by default, since index and rows are far slower on the TPU; set `GATHERS` to change), each step capped at 10 minutes, fp32 and bf16, plus `highest` at widths 1 and 8; then XProf traces at width 1 for each method run. Packs `results/` into `gather_results.tar.gz`. Notebook section 9 is the matching A100 run. |
| `tpu_seg_compile.sh` | Experiment 2, compiled: works around the 2026-11-18 XLA crash. Tries whole-network compile at window batch sizes 1/2/8, compiles one UNesT block at a time (then one child of each crashing block) to find what crashes, then times a regional compile (`seg --compile-skip`) of everything else at `highest`, `high`, default and bf16, plus eager and DeferAndFuse, 3 rounds each. Logs every probe's exit code to `results/probe_log.tsv`; packs `seg_compile_results.tar.gz`. |
| `tpu_high.sh` | Experiment 1: `high` matmul precision (3 bf16 passes) next to default and `highest`, JAX and PyTorch compile, widths 1 and 8; width 1 compared with the float64 reference (`numerics_high.csv`). Packs `high_results.tar.gz`. Notebook section 10 is the matching A100 run. |
| `tpu_seg_scans.sh` | Experiment 2 replication on five more T1 scans (OpenNeuro ds000114 sub-01..05, ses-test; checksums in `ds000114_scans.sha256`, uploaded as `scans.tar.gz`): compiled whole network at 1 window per batch (fp32, bf16) and eager default/"high"/"highest", 3 rounds each. Packs `scans_results.tar.gz`. CPU fp32 references are made locally with `seg --device cpu --mode eager --scan ...`. |
| `tpu_stock_bundle.sh` | Experiment 2, stock: the MONAI bundle's own `inference.json` (SlidingWindowInferer, 4 windows per batch, postprocessing, SaveImaged) with only the device switched to TPU, via `scripts/stock_bundle.py`; eager, then `torch.compile(backend="tpu")`. Pilot scan run 4 times, end-to-end time per scan. Packs `stock_results.tar.gz`. |
| `tpu_stitch_test.sh` | Experiment 2: compiled UNesT (fp32, 1 window per batch) on the pilot scan with different sliding-window stitching (MONAI default, MONAI `buffer_steps` 1 and 4, an own loop with a compiled add, static and dynamic), via `scripts/stitch_test.py`. Packs `stitch_results.tar.gz`. |
| `tpu_stitch_scans.sh` | Experiment 2: the stitching fix (MONAI `buffer_steps=1`) with bf16 on the pilot, and default fp32, fix fp32 and fix bf16 on ds000114 sub-01..05, via `scripts/stitch_test.py`. Needs `scans.tar.gz`. Packs `stitch_scans_results.tar.gz`. |
| `gpu_setup_venv.sh` | Not a TPU recipe: builds `~/gpu_venv` on a Google Cloud A100 VM (`a2-highgpu-1g`) with the TPU runs' pinned versions (torch 2.13.0, jax 0.12.1 with CUDA 12, monai 1.6.1). Run it over ssh after the NVIDIA driver is up. |
| `gpu_a100_run.sh` | Not a TPU recipe: one controlled A100 run, started over ssh with `nohup`. Experiment 1 at default/"high"/"highest" (widths 1 and 8, JAX and compiled PyTorch, width 1 vs the float64 reference); Experiment 2 on the pilot at 4 and 1 windows per batch (default/"high"/"highest", bf16, eager); the five ds000114 scans at default/"high"/"highest". Inductor caches off. Packs `gpu_results.tar.gz`. |
| `tpu_stitch_precision.sh` | Experiment 2: compiled UNesT with the stitching fix at `highest` and `high`, each compiled from scratch (own empty cache dir, PyTorch compile caches and torch_tpu's shared-memory tier off), on the pilot (plus default as a control) and ds000114 sub-01..05; then a probe of whether PyTorch's on-disk compile cache is what reuses programs across precisions. Lists cache locations after every step (`cache_probe.txt`). Needs `scans.tar.gz`. Packs `stitch_precision_results.tar.gz`. |
| `tpu_arch_pilot.sh` | Architecture pilot: network-only time per 96^3 window and error against CPU fp32 for SegResNet, SwinUNETR (feature size 12/24/48), UNETR and UNesT (1 -> 133 channels; random weights except UNesT), fp32 at `highest`/`high`/default and bf16, via `scripts/arch_pilot.py`. Each step compiled from scratch with clean caches, capped at 15 minutes. Packs `arch_pilot_results.tar.gz`. |
| `tpu_width_validation.sh` | Task 4B: the patch CNN at widths 1/2/4/8 with the shared weight files the final CARC A100 job uses (`final-weights.tar.gz` from `scripts/carc/package_final.sh`, hashes checked against `scripts/carc/final_expected.json` before any TPU work). Weights also exported on the TPU and hash-compared. JAX at `highest`/`high`/default and compiled PyTorch (widths 2/4/8, `highest` first), fp32, batch sizes 250-10,000, outputs saved; each step its own process with clean compile caches, capped at 10 minutes. Outputs are compared on the Mac with the float64 references. Packs `width_validation_results.tar.gz`. |
| `diagnose_layers.py` | Per-stage timing (fp32 vs bf16) and per-layer error against float64 with `highest` precision, eager vs compiled. |

## Cost rules

The VM bills for as long as it exists (v6e on-demand: $2.70 per chip-hour in us-east1
and us-east5, from https://cloud.google.com/tpu/pricing). Create it only when ready
to run, and delete it as soon as results are downloaded. The study's cap is $150 of
credits without explicit approval.

## Steps

The VM is created and deleted by hand (`gcloud`), not by the suite.

```bash
PROJECT=<your-gcp-project>
gcloud compute tpus tpu-vm create mri-bench-v6e --zone=us-east5-b \
  --accelerator-type=v6e-1 --version=v2-alpha-tpuv6e --project=$PROJECT
gcloud compute tpus tpu-vm scp scripts/cloud/setup_venv.sh mri-bench-v6e:~/ \
  --zone=us-east5-b --project=$PROJECT
gcloud compute tpus tpu-vm ssh mri-bench-v6e --zone=us-east5-b \
  --project=$PROJECT --command='bash ~/setup_venv.sh'
```

The compute profile's `python_interpreter` is `~/tpu_venv/bin/python3`. From the
workspace that holds `.tpu-agent-suite/` (the `tpu-work` folder), package the commit
under test and submit the sweep:

```bash
git -C mri-tpu-inference archive --format=tar.gz -o /tmp/repo.tar.gz HEAD
RT=~/.tpu-agent-suite/packages/tpu-agent-suite@0.7.0/framework/runtime.py
python3 $RT compute --package tpu-agent-suite@0.7.0 submit \
  --recipe mri-tpu-inference/scripts/cloud/tpu_sweep.sh --name mri-tpu-sweep \
  --input /tmp/repo.tar.gz:repo.tar.gz --output tpu_results.tar.gz \
  -- "$(git -C mri-tpu-inference rev-parse --short HEAD)"
python3 $RT compute --package tpu-agent-suite@0.7.0 job wait --job-id <id> --until done --timeout 590
python3 $RT compute --package tpu-agent-suite@0.7.0 job artifacts --job-id <id>
```

Then delete the VM:

```bash
gcloud compute tpus tpu-vm delete mri-bench-v6e --zone=us-east5-b \
  --project=$PROJECT --quiet
```

## Notes

* The VM never clones the repo: each job gets a `git archive` tarball of the commit under
  test, and the commit it was built from is written to `results/commit.txt`.
* The full sweep took about 25 minutes on a v6e-1, and the VM setup about 10 minutes.
