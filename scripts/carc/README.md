# USC CARC Discovery (A100 40 GB)

The controlled A100 run of `scripts/cloud/gpu_a100_run.sh` as a Slurm job, for when Colab and
Google Cloud GPUs are not available. Everything lives in `~/mri_bench`, inside a home directory
set to 700, so other users of the shared allocation cannot read it; they can see only the job
name (`bench`), user, node and run time in `squeue`.

1. From the Mac, copy the inputs (as a `git archive` tarball of the commit under test):
   `scp repo.tar.gz scans.tar.gz scripts/carc/setup.sh <carc-user>@discovery.usc.edu:~/mri_bench/`
2. On the login node: `cd ~/mri_bench && bash setup.sh` (venv, pinned versions, downloads).
3. Submit: `cd ~/mri_bench && sbatch -A <your_allocation> repo/scripts/carc/a100_job.sbatch`; watch with `squeue --me`.
4. When it ends, copy back `~/mri_bench/gpu_results.tar.gz` and `~/mri_bench/bench-<jobid>.out`.

Cost: 1 A100 (8 SU/min) + 4 CPUs (4) + 24 GB (6) = 18 SU per minute, about 2,700 SU for two and a
half hours. The job stops itself after 4 hours at most (4,320 SU).

## Architecture pilot on the A100

`arch_pilot_job.sbatch` is the GPU side of `results/arch-pilot-20261127-10c2263/`: the same six
networks, windows and precisions as the TPU run, one process per step with clean compile caches.
It runs in its own folder, `~/mri_bench/arch`, and imports the package from there through
`PYTHONPATH`, so it does not touch `~/mri_bench/repo` or the main job's results and can be queued
next to it. It reuses the venv from `setup.sh`, plus `einops`. The steps to package, unpack and
submit it are at the top of the script. It requests 2 hours at most (about 2,160 SU at 18 SU per
minute); the TPU run of the same 24 steps took about 61 minutes.
