#!/usr/bin/env bash
# USC CARC Discovery: the controlled A100 run (scripts/cloud/gpu_a100_run.sh) as one batch job on
# an A100 40 GB, the card most Colab runs used. Run scripts/carc/setup.sh on the login node first.
# Submit:   cd ~/mri_bench && sbatch repo/scripts/carc/a100_job.sbatch
# Results:  ~/mri_bench/gpu_results.tar.gz   Log: ~/mri_bench/bench-<jobid>.out
#SBATCH --job-name=bench
#SBATCH --account=anakano_429
#SBATCH --partition=gpu
#SBATCH --constraint=a100-40gb
#SBATCH --gpus-per-task=a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
set -uo pipefail
# Size CPU thread pools to the job's 4 CPUs, not the node's cores (GPU timings are unaffected).
N=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=$N OMP_NUM_THREADS=$N MKL_NUM_THREADS=$N NUMEXPR_NUM_THREADS=$N
cd ~/mri_bench
module load gcc 2>/dev/null || true  # Triton builds a small launcher with the C compiler
COMMIT=$(cat repo/.commit 2>/dev/null || echo unknown)
PY=~/mri_bench/venv/bin/python3 UNPACKED=1 bash repo/scripts/cloud/gpu_a100_run.sh "$COMMIT"
