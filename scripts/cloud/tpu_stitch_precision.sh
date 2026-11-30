#!/usr/bin/env bash
# Experiment 2 on a Cloud TPU v6e-1: compiled UNesT with the stitching fix (MONAI buffer_steps=1,
# 1 window per batch) at matmul precision "highest" and "high", each compiled from scratch, on the
# pilot and ds000114 sub-01..05, via scripts/stitch_test.py. Fills the gap left by torch_tpu
# reusing the first precision compiled in a VM session (results/cloud-v6e-20261123-high-5ecfed0/).
#
# Clean steps: every run gets its own empty TORCHINDUCTOR_CACHE_DIR, the FX graph and AOTAutograd
# caches off, torch_tpu's shared-memory tier off and /dev/shm/torch_tpu_cache removed. Per scan the
# order is highest, then high (pilot: then default as a control), so a reused program would show as
# a later run reproducing an earlier run's labels. The host checks each label map against the CPU
# fp32 reference and the eager "high"/"highest" maps from exp2-scans-20261123.
#
# Reuse probe (pilot, 1 timed volume): default then highest sharing one cache dir, first with
# PyTorch's caches on (as in the earlier sessions), then with them off. If highest reproduces
# default only in the first pair, the reuse comes from PyTorch's on-disk compile cache.
# cache_probe.txt lists the cache locations and their sizes after every step.
#
# Inputs next to the recipe: repo.tar.gz (git archive) and scans.tar.gz (data/ds000114/*.nii.gz).
# Usage: tpu_stitch_precision.sh <commit>
set -uo pipefail
PY="$TPU_AGENT_SUITE_PYTHON"
OUT="$PWD/results/stitch_precision"
mkdir -p "$OUT"
rm -rf repo scans && mkdir repo scans && tar -xzf repo.tar.gz -C repo && tar -xzf scans.tar.gz -C scans
(cd scans && sha256sum -c ../repo/scripts/cloud/ds000114_scans.sha256) || { echo "scan checksum mismatch"; exit 1; }
cd repo
"$PY" -m pip install -q -e . --no-deps
echo "${1:?pass the commit the tarball was built from}" > "$OUT/../commit.txt"
"$PY" -c "import importlib.metadata as m; [print(p, m.version(p)) for p in ['torch','torch_tpu','monai','libtpu']]" | tee "$OUT/../versions.txt"
"$PY" -c "from mri_tpu_bench import data, seg; data.fetch_default_scan(); seg.fetch_bundle()" > /dev/null 2>&1
LOG="$OUT/../step_log.tsv"; printf 'scan\tprecision\tcache\texit\n' > "$LOG"
PROBE="$OUT/../cache_probe.txt"
caches() {  # caches <label>: where compile caches live and how big they are
  {
    echo "--- $1"
    env | grep -E '^(TORCH_TPU_|TORCHINDUCTOR_|XLA_|LIBTPU_|JAX_)' | sort
    du -sh /tmp/torchinductor_* /dev/shm/torch_tpu_cache ~/.cache/torch* ~/.cache/jax* \
      ~/.cache/libtpu* /tmp/jax* /tmp/libtpu* 2>/dev/null
  } >> "$PROBE"
}
caches "before any step"

run() {  # run <scan name> <scan path or ""> <precision> <cache: clean|probe-on|probe-off> <volumes> <out>
  echo "=== $(date -u +%H:%M:%S) $1 $3 $4"
  scan_arg=(); [ -n "$2" ] && scan_arg=(--scan "$2")
  timeout 1200 "$PY" scripts/stitch_test.py --variant monai_buf1 --dtype fp32 --precision "$3" \
    --volumes "$5" "${scan_arg[@]}" --out "$6" 2>&1 | grep -vE '^I0000|^W0000|^WARNING: All log' | tail -4
  rc=${PIPESTATUS[0]}; echo "=== exit $rc"; printf '%s\t%s\t%s\t%s\n' "$1" "$3" "$4" "$rc" >> "$LOG"
  caches "after $1 $3 $4"
}
clean() {  # clean <scan name> <scan path or ""> <precision>
  rm -rf /dev/shm/torch_tpu_cache
  (
    export TORCHINDUCTOR_CACHE_DIR; TORCHINDUCTOR_CACHE_DIR=$(mktemp -d)
    export TORCHINDUCTOR_FX_GRAPH_CACHE=0 TORCHINDUCTOR_AUTOGRAD_CACHE=0
    export TORCH_TPU_TIER2_COMPILATION_CACHE=disabled
    run "$1" "$2" "$3" clean 3 "$OUT/$1/fix-$3"
    rm -rf "$TORCHINDUCTOR_CACHE_DIR"
  )
}

# 1. Clean runs
clean pilot "" highest
clean pilot "" high
clean pilot "" default
for f in $(ls ../scans/*.nii.gz | sort); do
  sub=$(basename "$f" | cut -d_ -f1)
  clean "$sub" "$f" highest
  clean "$sub" "$f" high
done

# 2. Reuse probe on the pilot
rm -rf /dev/shm/torch_tpu_cache
(
  export TORCHINDUCTOR_CACHE_DIR; TORCHINDUCTOR_CACHE_DIR=$(mktemp -d)
  run pilot "" default probe-on 1 "$OUT/probe/caches-on-1-default"
  run pilot "" highest probe-on 1 "$OUT/probe/caches-on-2-highest"
  rm -rf "$TORCHINDUCTOR_CACHE_DIR"
)
rm -rf /dev/shm/torch_tpu_cache
(
  export TORCHINDUCTOR_CACHE_DIR; TORCHINDUCTOR_CACHE_DIR=$(mktemp -d)
  export TORCHINDUCTOR_FX_GRAPH_CACHE=0 TORCHINDUCTOR_AUTOGRAD_CACHE=0
  run pilot "" default probe-off 1 "$OUT/probe/caches-off-1-default"
  run pilot "" highest probe-off 1 "$OUT/probe/caches-off-2-highest"
  rm -rf "$TORCHINDUCTOR_CACHE_DIR"
)
cd .. && tar -czf stitch_precision_results.tar.gz results && echo "packed $(du -h stitch_precision_results.tar.gz | cut -f1)"
