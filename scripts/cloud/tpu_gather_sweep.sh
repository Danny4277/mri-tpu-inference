#!/usr/bin/env bash
# Experiment 1b, tuned tier, on a Cloud TPU v6e-1: the JAX patch CNN at widths 1/2/4/8 with each
# patch-extraction method (`bench --gather`): slice (the original per-patch dynamic_slice, which
# XLA runs as a serial loop on TPU) and one lax.gather per batch reading voxels (index), rows,
# planes or whole blocks. fp32 (default precision) and bf16 at every width; true fp32 ("highest")
# at widths 1 and 8; then XProf traces at width 1, batch 250, for every method.
# Each bench is its own process, capped at 10 minutes. A failed or timed-out step (e.g. out of
# memory) is logged and the next runs.
# index and rows are left out by default: on the v6e-1 (2026-11-19, jax 0.12.1) index took
# 3-9 s per call at most batch sizes (slice: ~50 ms) and rows had not finished its first
# configuration after 51 minutes. Pass GATHERS="${GATHERS:-slice planes block}" to run them.
# Usage (on the VM, next to repo.tar.gz from `git archive`): tpu_gather_sweep.sh <commit>
set -uo pipefail
PY="$TPU_AGENT_SUITE_PYTHON"
OUT="$PWD/results/gather"
PROF="$PWD/results/profiles"
mkdir -p "$OUT" "$PROF"
rm -rf repo && mkdir repo && tar -xzf repo.tar.gz -C repo && cd repo
"$PY" -m pip install -q -e . --no-deps
echo "${1:?pass the commit the tarball was built from}" > "$OUT/../commit.txt"
GATHERS="${GATHERS:-slice planes block}"
BS="--batch-sizes 250 1000 2000 10000 --repeats 10"
step() { echo "=== $(date -u +%H:%M:%S) $*"; timeout 600 "$PY" -m mri_tpu_bench "$@" 2>&1 | grep -vE '^I0000|^W0000|^WARNING: All log' | tail -10; echo "=== exit ${PIPESTATUS[0]}"; }
for w in 1 2 4 8; do
  step export-weights --width "$w" --out "weights/width$w.npz"
done
for w in 1 2 4 8; do
  for g in $GATHERS; do
    step bench --framework jax --device tpu --weights "weights/width$w.npz" --gather "$g" $BS --dtypes fp32 bf16 --out "$OUT"
  done
done
for w in 1 8; do
  for g in $GATHERS; do
    step bench --framework jax --device tpu --weights "weights/width$w.npz" --gather "$g" $BS --dtypes fp32 --matmul-precision highest --out "$OUT"
  done
done
for g in $GATHERS; do
  step bench --framework jax --device tpu --weights weights/width1.npz --gather "$g" --batch-sizes 250 \
    --dtypes fp32 --repeats 3 --out "$PROF/runs" --profile-dir "$PROF/width1-$g"
done
cd .. && tar -czf gather_results.tar.gz results && echo "packed $(du -h gather_results.tar.gz | cut -f1)"
