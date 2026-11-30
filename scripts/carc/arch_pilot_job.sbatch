#!/usr/bin/env bash
# USC CARC Discovery: the architecture pilot (scripts/arch_pilot.py) on an A100 40 GB, the GPU
# side of results/arch-pilot-20261127-10c2263/ (TPU v6e-1). Same six networks (SegResNet,
# SwinUNETR 12/24/48, UNETR, UNesT; 1 -> 133 channels), same 2 real 96^3 windows of the pilot
# scan, batch 1, network only. Per model: fp32 at "highest", "high" and default, then bf16. Each
# step is its own process with an empty TORCHINDUCTOR_CACHE_DIR and the FX graph and AOTAutograd
# caches off, so no compiled program is reused across precisions. Each step is capped at 15
# minutes; a failure is logged and the next one runs.
#
# It runs in ~/mri_bench/arch, apart from ~/mri_bench/repo and ~/mri_bench/results, so it can be
# queued while the main A100 job (a100_job.sbatch) is pending or running. It reuses the venv from
# setup.sh (conda Python with headers) and the pilot scan and UNesT bundle setup.sh downloaded.
#
# On the Mac, package the commit with its hash in .commit and copy it over:
#   git archive --add-virtual-file=.commit:"$(git rev-parse --short HEAD)" -o repo-arch.tar.gz HEAD
#   scp repo-arch.tar.gz <carc-user>@discovery.usc.edu:mri_bench/
# Login node, once:
#   ~/mri_bench/venv/bin/python3 -m pip install -q "einops>=0.8"
#   mkdir -p ~/mri_bench/arch && cd ~/mri_bench/arch && rm -rf repo && mkdir repo \
#     && tar -xzf ../repo-arch.tar.gz -C repo && cp -r ../repo/data repo/
# Submit:   cd ~/mri_bench/arch && sbatch -A <your_allocation> repo/scripts/carc/arch_pilot_job.sbatch
# Results:  ~/mri_bench/arch/arch_pilot_results.tar.gz   Log: ~/mri_bench/arch/archpilot-<jobid>.out
#SBATCH --job-name=archpilot
#SBATCH --partition=gpu
#SBATCH --constraint=a100-40gb
#SBATCH --gpus-per-task=a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
set -uo pipefail
N=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=$N OMP_NUM_THREADS=$N MKL_NUM_THREADS=$N NUMEXPR_NUM_THREADS=$N
module load gcc 2>/dev/null || true  # Triton builds a small launcher with the C compiler
cd ~/mri_bench/arch
PY=~/mri_bench/venv/bin/python3
OUT="$PWD/results/arch_pilot"
rm -rf results && mkdir -p "$OUT"
cd repo
"$PY" -c "import os, sys, sysconfig; sys.exit(not os.path.exists(sysconfig.get_paths()['include'] + '/Python.h'))" \
  || { echo "the venv's Python has no Python.h: rebuild it with setup.sh"; exit 1; }
"$PY" -c "import einops" || { echo "einops missing: pip install einops into the venv"; exit 1; }
# Import this checkout's package through PYTHONPATH. Do not pip install it: the venv is shared with
# a100_job.sbatch, whose editable install points at ~/mri_bench/repo.
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
"$PY" -c "import mri_tpu_bench, sys; f = mri_tpu_bench.__file__; print('package:', f); sys.exit('/arch/repo/' not in f)" \
  || { echo "mri_tpu_bench is not imported from ~/mri_bench/arch/repo"; exit 1; }
cat .commit 2>/dev/null > "$OUT/../commit.txt" || echo unknown > "$OUT/../commit.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$OUT/../gpu.txt"
"$PY" -c "import importlib.metadata as m; [print(p, m.version(p)) for p in ['torch','monai','einops','numpy']]" | tee "$OUT/../versions.txt"
LOG="$OUT/../step_log.tsv"; printf 'model\tprecision\tdtype\texit\tseconds\n' > "$LOG"
step() {  # step <model> <precision> <dtype>
  echo "=== $(date -u +%H:%M:%S) $1 $2 $3"
  local t0=$SECONDS rc
  (
    export TORCHINDUCTOR_CACHE_DIR; TORCHINDUCTOR_CACHE_DIR=$(mktemp -d)
    export TORCHINDUCTOR_FX_GRAPH_CACHE=0 TORCHINDUCTOR_AUTOGRAD_CACHE=0
    timeout 900 "$PY" scripts/arch_pilot.py --device cuda --model "$1" --precision "$2" \
      --dtype "$3" --out "$OUT/$1/$3-$2" 2>&1 | tail -15
    rc=${PIPESTATUS[0]}
    rm -rf "$TORCHINDUCTOR_CACHE_DIR"
    exit "$rc"
  )
  rc=$?; echo "=== exit $rc"
  printf '%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$rc" "$((SECONDS - t0))" >> "$LOG"
}
for m in segresnet swinunetr12 swinunetr24 swinunetr48 unetr unest; do
  step "$m" highest fp32
  step "$m" high fp32
  step "$m" default fp32
  step "$m" default bf16
done
cd .. && tar -czf arch_pilot_results.tar.gz results && echo "packed $(du -h arch_pilot_results.tar.gz | cut -f1)"
