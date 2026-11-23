#!/usr/bin/env bash
# Experiment 1 on a Cloud TPU v6e-1: "high" matmul precision (3 bf16 passes on the TPU) next to
# default (1 pass) and "highest" (6 passes), for JAX and compiled PyTorch.
# Width 1 (the original CNN): timing and error against the float64 CPU reference.
# Width 8: timing only (a float64 reference at width 8 is too slow on the VM's CPU).
# PyTorch compile at "high" and "highest" runs before any default-precision compile: on
# 2026-11-18 a later "highest" run reused the default-precision program.
# Each bench is its own process, capped at 10 minutes; a failed step is logged and the next runs.
# Usage (on the VM, next to repo.tar.gz from `git archive`): tpu_high.sh <commit>
set -uo pipefail
PY="$TPU_AGENT_SUITE_PYTHON"
OUT="$PWD/results/high"
OUT8="$PWD/results/high_w8"
mkdir -p "$OUT" "$OUT8"
rm -rf repo && mkdir repo && tar -xzf repo.tar.gz -C repo && cd repo
"$PY" -m pip install -q -e . --no-deps
echo "${1:?pass the commit the tarball was built from}" > "$OUT/../commit.txt"
BS="--batch-sizes 250 1000 2000 10000 --repeats 10"
step() { echo "=== $(date -u +%H:%M:%S) $*"; timeout 600 "$PY" -m mri_tpu_bench "$@" 2>&1 | grep -vE '^I0000|^W0000|^WARNING: All log' | tail -10; echo "=== exit ${PIPESTATUS[0]}"; }
step export-weights --width 8 --out weights/width8.npz
for prec in highest high; do
  step bench --framework torch --device tpu --mode compile $BS --dtypes fp32 --matmul-precision $prec --out "$OUT"
  step bench --framework torch --device tpu --mode compile --weights weights/width8.npz $BS --dtypes fp32 --matmul-precision $prec --out "$OUT8"
done
step bench --framework torch --device tpu --mode compile $BS --dtypes fp32 --out "$OUT"
step bench --framework torch --device tpu --mode compile --weights weights/width8.npz $BS --dtypes fp32 --out "$OUT8"
for prec in default high highest; do
  step bench --framework jax --device tpu $BS --dtypes fp32 --matmul-precision $prec --out "$OUT"
  step bench --framework jax --device tpu --weights weights/width8.npz $BS --dtypes fp32 --matmul-precision $prec --out "$OUT8"
done
step reference --out "$OUT/../reference_fp64.npy"
step compare --reference "$OUT/../reference_fp64.npy" --results "$OUT" --out "$OUT/../numerics_high.csv"
cd .. && tar -czf high_results.tar.gz results && echo "packed $(du -h high_results.tar.gz | cut -f1)"
