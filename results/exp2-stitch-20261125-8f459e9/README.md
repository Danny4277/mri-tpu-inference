# Experiment 2: sliding-window stitching alternatives on TPU v6e-1 (2026-11-25)

`scripts/cloud/tpu_stitch_test.sh` at 8f459e9 on a v6e-1 in us-east5-b (torch 2.13.0, torch_tpu
0.3.0, monai 1.6.1). `scripts/stitch_test.py` runs compiled UNesT (whole network, fp32, 1 window
per batch) on the pilot scan and changes only how window outputs are added into the volume.
Each variant is its own process: 1 warm-up and 2 timed volumes; the median is shown.

| Stitching | s per volume | Voxels differing from MONAI default |
|---|---|---|
| MONAI `sliding_window_inference` (default; the benchmark) | 9.94 | - |
| **MONAI, `buffer_steps=1, buffer_dim=-1`** | **8.11 (-18%)** | **0** |
| Own window loop, the add compiled (static offsets) | 12.27 | 0 |
| MONAI, `buffer_steps=4, buffer_dim=-1` | 52.89 | 0 |
| Own window loop, compiled with `dynamic=True` | not run: torch_tpu raises NotImplementedError | - |

* **One argument to MONAI's own function saves 1.8 s per volume with an identical label map.**
  Every variant that ran gives the same labels; each differs from the CPU fp32 reference in
  23,051 voxels (0.225%, min Dice 0.983).
* **It recovers about a third of the stitching cost** the profile measured (about 5.8 s), not
  all of it.
* **Compiling the add was slower.** Likely the compiled in-place add still copies the whole
  accumulator; not profiled.
* The own loop was checked on CPU against MONAI first (same 196 windows, maximum difference 0.0).
* Not tested: the slab buffer combined with bf16, other `buffer_dim` values, or more scans.

The label maps (`*/label.npy`) are git-ignored.
