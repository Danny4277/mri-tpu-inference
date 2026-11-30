#!/usr/bin/env bash
# One controlled A100 run on Google Cloud (pinned versions, one card for everything), to replace
# the Colab GPU numbers where they matter and add "high" precision:
#   1. Experiment 1 at default, "high" and "highest", widths 1 and 8, JAX and compiled PyTorch;
#      width 1 compared with the float64 CPU reference.
#   2. Experiment 2 on the pilot scan: compiled at 4 windows per batch (the bundle's) and at 1
#      (the TPU's), default / "high" / "highest", plus bf16 and eager default.
#   3. The five ds000114 scans: compiled, 4 windows per batch, default / "high" / "highest".
#   4. The TPU stitching test (scripts/stitch_test.py --device cuda): MONAI default vs
#      buffer_steps=1 on the pilot at 4 and 1 windows per batch, fp32 and bf16; then buffer_steps=1
#      at 4 windows per batch, fp32, on the five scans. So the GPU gets the same fix the TPU got.
#      Then both at "highest" (true fp32) on the pilot, the matched-accuracy pair for cost per scan.
# The Inductor caches are off so no compiled program is reused across precisions.
# Each step is its own process capped at 20 minutes; a failed step is logged and the next runs.
# Usage (on the VM, next to repo.tar.gz and scans.tar.gz):
#   nohup bash gpu_a100_run.sh <commit> > gpu_run.log 2>&1 &
# On USC CARC, scripts/carc/a100_job.sbatch calls it with PY set and UNPACKED=1 (the login node
# already unpacked repo/ and scans/ and downloaded the pilot scan and the bundle into repo/data).
set -uo pipefail
PY="${PY:-$HOME/gpu_venv/bin/python3}"
export TORCHINDUCTOR_FX_GRAPH_CACHE=0 TORCHINDUCTOR_AUTOGRAD_CACHE=0
ROOT="$PWD/results"
rm -rf results && mkdir -p "$ROOT"
if [ "${UNPACKED:-0}" != 1 ]; then
  rm -rf repo scans && mkdir -p repo scans
  tar -xzf repo.tar.gz -C repo && tar -xzf scans.tar.gz -C scans
fi
(cd scans && sha256sum -c ../repo/scripts/cloud/ds000114_scans.sha256) || { echo "scan checksum mismatch"; exit 1; }
cd repo
[ "${UNPACKED:-0}" = 1 ] || "$PY" -m pip install -q -e . --no-deps
echo "${1:?pass the commit the tarball was built from}" > "$ROOT/commit.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$ROOT/gpu.txt"
"$PY" -c "import importlib.metadata as m; [print(p, m.version(p)) for p in ['torch','jax','jaxlib','flax','monai','numpy']]" > "$ROOT/versions.txt"
LOG="$ROOT/step_log.tsv"; printf 'step\texit\n' > "$LOG"
step() {
  echo "=== $(date -u +%H:%M:%S) $*"
  timeout 1200 "$PY" -m mri_tpu_bench "$@" 2>&1 | tail -8
  local rc=${PIPESTATUS[0]}; echo "=== exit $rc"; printf '%s\t%s\n' "$*" "$rc" >> "$LOG"
}

# 1. Experiment 1
BS="--batch-sizes 250 1000 2000 10000 --repeats 10"
step export-weights --width 8 --out weights/width8.npz
for prec in default high highest; do
  step bench --framework jax --device cuda $BS --dtypes fp32 --matmul-precision $prec --out "$ROOT/exp1/w1"
  step bench --framework torch --device cuda --mode compile $BS --dtypes fp32 --matmul-precision $prec --out "$ROOT/exp1/w1"
  step bench --framework jax --device cuda --weights weights/width8.npz $BS --dtypes fp32 --matmul-precision $prec --out "$ROOT/exp1/w8"
  step bench --framework torch --device cuda --mode compile --weights weights/width8.npz $BS --dtypes fp32 --matmul-precision $prec --out "$ROOT/exp1/w8"
done
step reference --out "$ROOT/exp1/reference_fp64.npy"
step compare --reference "$ROOT/exp1/reference_fp64.npy" --results "$ROOT/exp1/w1" --out "$ROOT/exp1/numerics.csv"

# 2. Experiment 2, pilot scan
TIMED="--repeats 3 --warmup 1"
for sw in 4 1; do
  step seg --device cuda --mode compile --sw-batch-size $sw --dtypes fp32 bf16 $TIMED --out "$ROOT/exp2/pilot"
  for prec in high highest; do
    step seg --device cuda --mode compile --sw-batch-size $sw --dtypes fp32 --matmul-precision $prec $TIMED --out "$ROOT/exp2/pilot"
  done
done
step seg --device cuda --mode eager --dtypes fp32 $TIMED --out "$ROOT/exp2/pilot"

# 3. Experiment 2, five more scans
for f in $(ls ../scans/*.nii.gz | sort); do
  sub=$(basename "$f" | cut -d_ -f1)
  for prec in default high highest; do
    step seg --device cuda --scan "$f" --mode compile --dtypes fp32 --matmul-precision $prec $TIMED --out "$ROOT/exp2/$sub"
  done
done
# 4. Stitching: the TPU's fix (MONAI buffer_steps=1) on the GPU
stitch() {  # stitch <out name> <scan path or ""> <variant> <dtype> <windows per batch> [precision]
  echo "=== $(date -u +%H:%M:%S) stitch $*"
  scan_arg=(); [ -n "$2" ] && scan_arg=(--scan "$2")
  timeout 1200 "$PY" scripts/stitch_test.py --device cuda --variant "$3" --dtype "$4" \
    --sw-batch-size "$5" --precision "${6:-default}" --volumes 3 "${scan_arg[@]}" \
    --out "$ROOT/stitch/$1/$3-$4-sw$5-${6:-default}" 2>&1 | tail -4
  local rc=${PIPESTATUS[0]}; echo "=== exit $rc"; printf 'stitch %s\t%s\n' "$*" "$rc" >> "$LOG"
}
for sw in 4 1; do
  for dt in fp32 bf16; do
    stitch pilot "" monai "$dt" "$sw"
    stitch pilot "" monai_buf1 "$dt" "$sw"
  done
done
for f in $(ls ../scans/*.nii.gz | sort); do
  stitch "$(basename "$f" | cut -d_ -f1)" "$f" monai_buf1 fp32 4
done
stitch pilot "" monai fp32 4 highest
stitch pilot "" monai_buf1 fp32 4 highest
cd .. && tar -czf gpu_results.tar.gz results && echo "packed $(du -h gpu_results.tar.gz | cut -f1)"
