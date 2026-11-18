#!/usr/bin/env bash
# Experiment 1, TPU section of notebooks/colab_pilot.ipynb, on a Cloud TPU v6e-1.
# Each bench is its own process. A failed step is logged and the next one still runs.
# Usage (on the VM, next to repo.tar.gz from `git archive`): tpu_sweep.sh <commit>
set -uo pipefail
PY="$TPU_AGENT_SUITE_PYTHON"
OUT="$PWD/results/tpu"
mkdir -p "$OUT"
rm -rf repo && mkdir repo && tar -xzf repo.tar.gz -C repo && cd repo
"$PY" -m pip install -q -e . --no-deps
echo "${1:?pass the commit the tarball was built from}" > "$OUT/../commit.txt"
SWEEP="--batch-sizes 100 250 500 1000 2000 10000 --dtypes fp32 bf16 --repeats 10"
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$PY" -m mri_tpu_bench "$@" 2>&1 | grep -vE '^I0000|^W0000|^WARNING: All log' | tail -30; echo "=== exit ${PIPESTATUS[0]}"; }
step bench --framework jax --device tpu $SWEEP --out "$OUT"
step bench --framework jax --device tpu $SWEEP --matmul-precision highest --out "$OUT"
# PyTorch compile at highest runs first: run after the default-precision compile it returned
# the default-precision program (2026-11-18; torch_tpu issue #6393-like reuse across processes).
step bench --framework torch --device tpu --mode compile $SWEEP --matmul-precision highest --out "$OUT"
# compile uses static shapes (--compile-dynamic false, the default): one graph per config.
for mode in compile defer_fuse eager; do
  step bench --framework torch --device tpu --mode $mode $SWEEP --out "$OUT"
done
# float64 CPU reference (10,000 patches) and comparison of every saved TPU output.
step reference --out "$OUT/../reference_fp64.npy"
step compare --reference "$OUT/../reference_fp64.npy" --results "$OUT" --out "$OUT/../numerics.csv"
cd .. && tar -czf tpu_results.tar.gz results && echo "packed $(du -h tpu_results.tar.gz | cut -f1)"
