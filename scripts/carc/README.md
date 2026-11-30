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
