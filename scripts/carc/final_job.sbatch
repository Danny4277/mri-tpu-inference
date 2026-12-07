#!/usr/bin/env bash
# USC CARC Discovery: the final consolidated A100 job (one job, every remaining measurement).
# Stage and check it first with final_preflight.sh (README.md in this folder). Submit from the
# workspace, which must hold repo/, scans/ and nothing from earlier runs:
#   cd ~/mri_bench/final-<commit> && sbatch -A <allocation> repo/scripts/carc/final_job.sbatch
# Resource profiles (same job; override at submission, the defaults below are "primary"):
#   primary   --mem=64G --time=03:00:00                                       (all stages)
#   reduced   --mem=32G --time=03:00:00 --export=ALL,FINAL_PROFILE=reduced    (no Stage 6)
#   essential --mem=32G --time=02:00:00 --export=ALL,FINAL_PROFILE=essential  (Stages 0-3)
# Results: <workspace>/run/ (results/, logs/, archive/, state.json, step_log.tsv), written as
# each step finishes. Slurm log: <workspace>/final-<jobid>.out
#SBATCH --job-name=final
#SBATCH --partition=gpu
#SBATCH --constraint=a100-40gb
#SBATCH --gpus-per-task=a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=%x-%j.out
set -uo pipefail
WS=${FINAL_WS:-${SLURM_SUBMIT_DIR:?}}
PROFILE=${FINAL_PROFILE:-primary}
PY=${FINAL_PY:-$HOME/mri_bench/venv/bin/python3}
cd "$WS/repo" || { echo "no $WS/repo: run final_preflight.sh first"; exit 1; }
[ -e "$WS/run/state.json" ] && [ "${FINAL_RESUME:-0}" != 1 ] && {
  echo "$WS/run/state.json exists: this workspace already ran (FINAL_RESUME=1 to resume)"; exit 1; }
# Size CPU thread pools to the job's CPUs, not the node's cores (as in runs 1-3).
N=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=$N OMP_NUM_THREADS=$N MKL_NUM_THREADS=$N NUMEXPR_NUM_THREADS=$N
module load gcc 2>/dev/null || true  # Triton builds a small launcher with the C compiler
# This workspace's code, not the editable install the shared venv points at (~/mri_bench/repo).
export PYTHONPATH="$WS/repo/src${PYTHONPATH:+:$PYTHONPATH}"
RESUME=(); [ "${FINAL_RESUME:-0}" = 1 ] && RESUME=(--resume)
echo "final job ${SLURM_JOB_ID:-?} on $(hostname), profile $PROFILE, workspace $WS"
# exec: the driver becomes the batch process, so Slurm's USR1 (10 min before the limit) and
# SIGTERM reach it directly; it then stops the running step and preserves everything.
exec "$PY" scripts/carc/final_driver.py run --manifest scripts/carc/final_manifest.json \
  --workspace "$WS/run" --profile "$PROFILE" --repo "$WS/repo" --scans "$WS/scans" \
  --python "$PY" --reserve-s 900 "${RESUME[@]}"
