#!/usr/bin/env bash
# Experiment 2 replication on a Cloud TPU v6e-1: the pilot's TPU settings on five more T1 scans
# from the same public dataset (OpenNeuro ds000114 sub-01..05, ses-test), to check that the
# agreement and timing results are not specific to one scan.
# Per scan: compiled whole network at 1 window per batch, fp32 and bf16 (the setting that compiles,
# see results/exp2-unest-20261123-compile-5ecfed0); eager default, "high" and "highest" (compiled
# code does not honor the precision setting). 1 warm-up and 3 timed rounds each.
# Only default-precision code is compiled, so the cross-process precision reuse cannot occur.
# Inputs next to the recipe: repo.tar.gz (git archive) and scans.tar.gz (data/ds000114/*.nii.gz).
# Usage: tpu_seg_scans.sh <commit>
set -uo pipefail
PY="$TPU_AGENT_SUITE_PYTHON"
OUT="$PWD/results/scans"
mkdir -p "$OUT"
rm -rf repo scans && mkdir repo scans && tar -xzf repo.tar.gz -C repo && tar -xzf scans.tar.gz -C scans
(cd scans && sha256sum -c ../repo/scripts/cloud/ds000114_scans.sha256) || { echo "scan checksum mismatch"; exit 1; }
cd repo
"$PY" -m pip install -q -e . --no-deps
echo "${1:?pass the commit the tarball was built from}" > "$OUT/../commit.txt"
step() { echo "=== $(date -u +%H:%M:%S) $*"; timeout 1200 "$PY" -m mri_tpu_bench seg --device tpu "$@" 2>&1 | grep -vE '^I0000|^W0000|^WARNING: All log' | tail -6; echo "=== exit ${PIPESTATUS[0]}"; }
TIMED="--repeats 3 --warmup 1"
for f in $(ls ../scans/*.nii.gz | sort); do
  sub=$(basename "$f" | cut -d_ -f1)
  step --scan "$f" --mode compile --sw-batch-size 1 --dtypes fp32 bf16 $TIMED --out "$OUT/$sub"
  step --scan "$f" --mode eager --dtypes fp32 $TIMED --out "$OUT/$sub"
  step --scan "$f" --mode eager --dtypes fp32 --matmul-precision high $TIMED --out "$OUT/$sub"
  step --scan "$f" --mode eager --dtypes fp32 --matmul-precision highest $TIMED --out "$OUT/$sub"
done
cd .. && tar -czf scans_results.tar.gz results && echo "packed $(du -h scans_results.tar.gz | cut -f1)"
