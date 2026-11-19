#!/usr/bin/env bash
# Experiment 1b on a Cloud TPU v6e-1: the same patch CNN at 1x, 2x, 4x and 8x the channels
# (74k to 4.5M parameters), plus XProf traces of the JAX runs at widths 1 and 8.
# Static shapes and warm-up as in tpu_sweep.sh; every width gets fp32 (default precision),
# bf16 and, for JAX, true fp32 ("highest"), so the A100 run in the notebook can be matched.
# Each bench is its own process. A failed step (e.g. out of memory) is logged and the next runs.
# Usage (on the VM, next to repo.tar.gz from `git archive`): tpu_width_sweep.sh <commit>
set -uo pipefail
PY="$TPU_AGENT_SUITE_PYTHON"
OUT="$PWD/results/width"
PROF="$PWD/results/profiles"
mkdir -p "$OUT" "$PROF"
rm -rf repo && mkdir repo && tar -xzf repo.tar.gz -C repo && cd repo
"$PY" -m pip install -q -e . --no-deps
echo "${1:?pass the commit the tarball was built from}" > "$OUT/../commit.txt"
BS="--batch-sizes 250 1000 2000 10000 --repeats 10"
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$PY" -m mri_tpu_bench "$@" 2>&1 | grep -vE '^I0000|^W0000|^WARNING: All log' | tail -12; echo "=== exit ${PIPESTATUS[0]}"; }
for w in 1 2 4 8; do
  W="weights/width$w.npz"
  step export-weights --width "$w" --out "$W"
  step bench --framework jax --device tpu --weights "$W" $BS --dtypes fp32 bf16 --out "$OUT"
  step bench --framework jax --device tpu --weights "$W" $BS --dtypes fp32 --matmul-precision highest --out "$OUT"
  step bench --framework torch --device tpu --mode compile --weights "$W" $BS --dtypes fp32 bf16 --out "$OUT"
done
# Profiles: one traced call per config, after its own warm-up and timing (short runs).
for w in 1 8; do
  step bench --framework jax --device tpu --weights "weights/width$w.npz" --batch-sizes 250 10000 \
    --dtypes fp32 bf16 --repeats 3 --out "$PROF/runs" --profile-dir "$PROF/width$w"
done
cd .. && tar -czf width_results.tar.gz results && echo "packed $(du -h width_results.tar.gz | cut -f1)"
