#!/usr/bin/env bash
# Experiment 2 on a Cloud TPU v6e-1: get a compiled TorchTPU run of MONAI UNesT despite the XLA
# crash seen on 2026-11-18 (fusion_emitter.cc CollapsedBoundIsAdmissible, libtpu 0.0.53.1), then
# time it against eager and DeferAndFuse with 3 rounds each, at default, "high" and "highest"
# precision and in bf16.
#   1. whole-network compile at window batch sizes 1, 2 and 8 (4, the bundle's, crashed);
#   2. compile one top-level block at a time to find the block(s) that crash;
#   3. inside each crashing block, compile one child at a time to narrow it down;
#   4. compile everything except the crashing parts (regional compile), timed;
#   5. if a window batch size compiled whole in step 1, time that too;
#   6. eager and DeferAndFuse, 3 rounds each.
# A crash aborts its process, so every probe is its own process; each is capped at 20 minutes.
# Usage (on the VM, next to repo.tar.gz from `git archive`): tpu_seg_compile.sh <commit>
set -uo pipefail
PY="$TPU_AGENT_SUITE_PYTHON"
OUT="$PWD/results/seg"
PROBE="$PWD/results/probe"
mkdir -p "$OUT" "$PROBE"
rm -rf repo && mkdir repo && tar -xzf repo.tar.gz -C repo && cd repo
"$PY" -m pip install -q -e . --no-deps
echo "${1:?pass the commit the tarball was built from}" > "$OUT/../commit.txt"
LOG="$OUT/../probe_log.tsv"
printf 'step\targs\texit\n' > "$LOG"
step() {  # step <label> <seg args...>; sets RC
  local label="$1"; shift
  echo "=== $(date -u +%H:%M:%S) [$label] seg $*"
  timeout 1200 "$PY" -m mri_tpu_bench seg --device tpu "$@" 2>&1 \
    | grep -vE '^I0000|^W0000|^WARNING: All log' | tail -12
  RC=${PIPESTATUS[0]}
  echo "=== exit $RC"
  printf '%s\t%s\t%s\n' "$label" "$*" "$RC" >> "$LOG"
}
children() {  # dotted paths of a module's direct children
  "$PY" - "$1" <<'PY'
import sys
from mri_tpu_bench import seg
net = seg.load_unest(seg.fetch_bundle())
mod = dict(net.named_modules())[sys.argv[1]] if sys.argv[1] != "." else net
prefix = "" if sys.argv[1] == "." else sys.argv[1] + "."
print(" ".join(prefix + n for n, _ in mod.named_children()))
PY
}
ONE="--dtypes fp32 --repeats 1 --warmup 0 --out $PROBE"

# 1. whole network at other window batch sizes
WHOLE_OK=""
for b in 1 2 8; do
  step "whole-sw$b" --mode compile --sw-batch-size "$b" $ONE
  [ "$RC" = 0 ] && [ -z "$WHOLE_OK" ] && WHOLE_OK="$b"
done

# 2. one top-level block at a time
BLOCKS=$(children .)
echo "blocks: $BLOCKS"
CRASH_BLOCKS=""
for blk in $BLOCKS; do
  step "only-$blk" --mode compile --compile-only "$blk" $ONE
  [ "$RC" != 0 ] && CRASH_BLOCKS="$CRASH_BLOCKS $blk"
done
echo "crashing blocks:${CRASH_BLOCKS:- none}"

# 3. narrow each crashing block to its crashing children (or keep the block if none crash alone)
SKIP=""
for blk in $CRASH_BLOCKS; do
  found=""
  for child in $(children "$blk"); do
    step "only-$child" --mode compile --compile-only "$child" $ONE
    [ "$RC" != 0 ] && found="$found $child"
  done
  SKIP="$SKIP ${found:-$blk}"
done
SKIP=$(echo $SKIP)
echo "left eager: ${SKIP:-nothing}"

# 4. regional compile, timed. "highest" and "high" run before default: on 2026-11-18 a
# default-precision compile was reused by a later "highest" run of the same graph.
TIMED="--repeats 3 --warmup 1 --out $OUT"
if [ -n "$SKIP" ]; then
  REG="--mode compile --compile-skip $SKIP"
else
  REG="--mode compile"  # nothing crashed alone: try the whole network again at batch 4
fi
step regional-highest $REG --dtypes fp32 --matmul-precision highest $TIMED
step regional-high $REG --dtypes fp32 --matmul-precision high $TIMED
step regional-default $REG --dtypes fp32 bf16 $TIMED

# 5. whole-network compile at the first window batch size that worked
if [ -n "$WHOLE_OK" ]; then
  W="--mode compile --sw-batch-size $WHOLE_OK"
  step "whole-sw$WHOLE_OK-highest" $W --dtypes fp32 --matmul-precision highest $TIMED
  step "whole-sw$WHOLE_OK-high" $W --dtypes fp32 --matmul-precision high $TIMED
  step "whole-sw$WHOLE_OK-default" $W --dtypes fp32 bf16 $TIMED
fi

# 6. eager and DeferAndFuse with 3 timed rounds (2026-11-18 had single rounds)
step eager-default --mode eager --dtypes fp32 bf16 $TIMED
step eager-high --mode eager --dtypes fp32 --matmul-precision high $TIMED
step eager-highest --mode eager --dtypes fp32 --matmul-precision highest $TIMED
step defer_fuse --mode defer_fuse --dtypes fp32 $TIMED

echo "whole-network batch size that compiled: ${WHOLE_OK:-none}; left eager: ${SKIP:-nothing}"
cd .. && tar -czf seg_compile_results.tar.gz results && echo "packed $(du -h seg_compile_results.tar.gz | cut -f1)"
