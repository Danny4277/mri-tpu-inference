#!/usr/bin/env bash
# Experiment 2 on a Cloud TPU v6e-1: pretrained MONAI UNesT whole-brain segmentation of the
# pilot T1 scan (196 windows of 96^3, overlap 0.7, 4 windows per batch). Each step is its own
# process, capped at 20 minutes so a stuck or very slow mode cannot run up the VM bill.
# Usage (on the VM, next to repo.tar.gz from `git archive`): tpu_seg.sh <commit>
set -uo pipefail
PY="$TPU_AGENT_SUITE_PYTHON"
OUT="$PWD/results/seg"
mkdir -p "$OUT"
rm -rf repo && mkdir repo && tar -xzf repo.tar.gz -C repo && cd repo
"$PY" -m pip install -q -e . --no-deps
echo "${1:?pass the commit the tarball was built from}" > "$OUT/../commit.txt"
step() { echo "=== $(date -u +%H:%M:%S) $*"; timeout 1200 "$PY" -m mri_tpu_bench "$@" 2>&1 | grep -vE '^I0000|^W0000|^WARNING: All log' | tail -30; echo "=== exit ${PIPESTATUS[0]}"; }
step seg --device tpu --mode compile --dtypes fp32 bf16 --repeats 3 --warmup 1 --out "$OUT"
step seg --device tpu --mode compile --dtypes fp32 --matmul-precision highest --repeats 3 --warmup 1 --out "$OUT"
step seg --device tpu --mode defer_fuse --dtypes fp32 --repeats 1 --warmup 0 --out "$OUT"
step seg --device tpu --mode eager --dtypes fp32 --repeats 1 --warmup 0 --out "$OUT"
# torch.compile crashed in the XLA TPU compiler on 2026-11-18 (libtpu 0.0.53.1), so full
# precision and bf16 also run eagerly.
step seg --device tpu --mode eager --dtypes fp32 --matmul-precision highest --repeats 1 --warmup 0 --out "$OUT"
step seg --device tpu --mode eager --dtypes bf16 --repeats 1 --warmup 0 --out "$OUT"
cd .. && tar -czf seg_results.tar.gz results && echo "packed $(du -h seg_results.tar.gz | cut -f1)"
